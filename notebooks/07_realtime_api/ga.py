# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Real-time API (GA features only)
# MAGIC
# MAGIC Recipes 01-06 are batch SQL over a volume. This one is the **request/response** version an app or external
# MAGIC client would use: send one file or one question, get the result back in seconds. Everything here is plain HTTPS
# MAGIC with a Databricks token, so the same code runs from a notebook, a Databricks App, or a laptop.
# MAGIC
# MAGIC | Need | GA API | Measured (Nov 2026) |
# MAGIC |---|---|---|
# MAGIC | Parse a document | `POST /api/2.0/ai-functions/ai-parse-document` | 1-page W-2: 7-10 s; 15-page paper: 48 s; 28-slide PPTX: 101 s |
# MAGIC | Extract fields / classify | `POST /api/2.0/ai-functions/ai-extract`, `.../ai-classify` | measured below |
# MAGIC | Search | `POST /api/2.0/vector-search/indexes/{index}/query` | measured below |
# MAGIC | Embed a query for audio / video search | `POST /serving-endpoints/{clap,clip}_embedding_endpoint/invocations` | measured below |
# MAGIC | Transcribe speech | `POST /serving-endpoints/whisper_large_v3/invocations` | ~5 s for a 34 s clip on GPU_SMALL |
# MAGIC
# MAGIC REST limits: 100 pages / 100 MB per document (SQL allows 500 pages); rate limits ai-parse-document ~250/min,
# MAGIC ai-extract 120/min, ai-classify 1,200/min per workspace. For bulk or very large decks use the async batches API
# MAGIC (`07_realtime_api/beta`). `ai_transcribe` and `ai_prep_search` have no REST endpoint; that notebook calls them through SQL.
# MAGIC
# MAGIC Requires the `ga` notebooks of 01, 05 and 06 to have built their indexes.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import base64, io, json, time
import requests
import pandas as pd

HOST = w.config.host.rstrip("/")
RUN_WHISPER = True       # set False to skip (first call after idle waits for scale-from-zero)
TIMINGS = []


def call(method, path, body=None, timeout=600, label=None):
    """Plain HTTPS call with an explicit timeout (the SDK's 60 s read timeout is too short for long documents)."""
    t0 = time.time()
    r = requests.request(method, HOST + path, headers=w.config.authenticate(), json=body, timeout=timeout)
    el = time.time() - t0
    r.raise_for_status()
    if label:
        TIMINGS.append({"call": label, "seconds": round(el, 2)})
        print(f"{label}: {el:.1f}s")
    return r.json()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 - Parse one document sent inline (base64 data URL, nothing uploaded first)
# MAGIC The response is HTTP 200 **even when parsing fails**, so always check `error_status`.

# COMMAND ----------

pdf_bytes = open(f"{VOL}/w2_sample/W2_XL_input_clean_2993.pdf", "rb").read()   # stand-in for a user upload
parsed = call("POST", "/api/2.0/ai-functions/ai-parse-document",
              {"content": "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode(),
               "options": {"version": "2.0"}}, label="ai-parse-document (1-page PDF, inline)")
assert not parsed.get("error_status"), parsed["error_status"]
els = parsed["document"]["elements"]
print(len(parsed["document"]["pages"]), "page(s),", len(els), "elements")
display(pd.DataFrame([{"id": e["id"], "type": e["type"], "content": (e.get("content") or "")[:120]} for e in els]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 - Extract fields from the parsed document
# MAGIC `content` takes the **parse response object** (or plain text), not a file. `schema` is a field -> type map.

# COMMAND ----------

extracted = call("POST", "/api/2.0/ai-functions/ai-extract", {
    "content": parsed,
    "schema": {
        "employee_name": {"type": "string", "description": "employee's full name"},
        "employer_name": {"type": "string", "description": "employer's name (box c)"},
        "wages": {"type": "number", "description": "box 1 wages, tips, other compensation"},
        "federal_income_tax_withheld": {"type": "number", "description": "box 2"},
        "tax_year": {"type": "integer"},
        "state": {"type": "string", "description": "two-letter state code (box 15)"},
    },
    "options": {"version": "2.1", "enable_confidence_scores": True},
}, label="ai-extract")
print(json.dumps(extracted["response"], indent=1)[:1500])

# COMMAND ----------

classified = call("POST", "/api/2.0/ai-functions/ai-classify", {
    "content": parsed,
    "labels": {"w2": "US W-2 wage and tax statement", "1099": "US 1099 contractor form",
               "invoice": "a commercial invoice", "research_paper": "an academic paper"},
    "options": {"version": "2.1", "enable_confidence_scores": True},
}, label="ai-classify")
print(json.dumps(classified["response"], indent=1))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 - Real-time search + an answer (RAG in two calls)
# MAGIC Query the recipe 01 index, then hand the top chunks to a small LLM. Swap the index for any recipe's.

# COMMAND ----------

question = "What were the box 1 wages on the W-2 issued by Hall Ltd Group?"
res = call("POST", f"/api/2.0/vector-search/indexes/{FQ}.w2_chunks_ga_index/query",
           {"query_text": question, "query_type": "HYBRID", "num_results": 3,
            "columns": ["source_path", "chunk_to_retrieve"]}, label="vector search query (W-2 index)")
hits = res["result"]["data_array"]
context = "\n\n".join(f"[{h[0].rsplit('/', 1)[-1]}]\n{h[1]}" for h in hits)
answer = call("POST", "/serving-endpoints/databricks-claude-haiku-5-5/invocations", {
    "messages": [{"role": "system", "content": "Answer only from the context. Cite the file name."},
                 {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    "max_tokens": 200}, label="LLM answer (claude-haiku-5-5)")
content = answer["choices"][0]["message"]["content"]
# newer chat models return a list of content blocks (reasoning + text); keep only the text
print(content if isinstance(content, str) else "".join(b.get("text", "") for b in content if b.get("type") == "text"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 - Real-time audio and video search
# MAGIC Embed the query text with the CLAP / CLIP endpoint (text mode), then query the recipe 05 / 06 index with the vector.

# COMMAND ----------

def embed(endpoint, field, text, label):
    return call("POST", f"/serving-endpoints/{endpoint}/invocations",
                {"dataframe_records": [{field: text}]}, label=label)["predictions"][0]


# sound: vector only (no text to keyword-match); video: hybrid = CLIP vector + keyword match on scene captions
for endpoint, index, q, qtype in [(CLAP_ENDPOINT, "sound_chunks_ga_index", "glass breaking", "ANN"),
                                  (CLIP_ENDPOINT, "video_chunks_ga_index", "a chef lifting a giant salt shaker", "HYBRID")]:
    v = embed(endpoint, "text", q, f"embed query ({endpoint})")
    body = {"query_vector": v, "query_type": qtype, "num_results": 2, "columns": ["chunk_to_retrieve"]}
    if qtype == "HYBRID":
        body["query_text"] = q
    r = call("POST", f"/api/2.0/vector-search/indexes/{FQ}.{index}/query", body, label=f"vector search query ({index})")
    print(f"  '{q}' ->", [row[0][:110] for row in r["result"]["data_array"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5 - (Optional) Speech to text with the Whisper endpoint
# MAGIC Send audio bytes as base64 in the `audio` column (`dataframe_records`). Longer than 30 s is fine: the model cuts it into 30 s windows.

# COMMAND ----------

if RUN_WHISPER:
    import numpy as np, soundfile as sf
    y, sr = sf.read(f"{VOL}/speech_samples/librivox_es_la_zorra_y_las_uvas.wav", always_2d=True)
    y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * 16000 / sr)), np.arange(len(y)), y.mean(axis=1))
    buf = io.BytesIO(); sf.write(buf, y.astype("float32"), 16000, format="WAV", subtype="PCM_16")
    out = call("POST", f"/serving-endpoints/{WHISPER_ENDPOINT}/invocations",
               {"dataframe_records": [{"audio": base64.b64encode(buf.getvalue()).decode()}]}, timeout=900, label="whisper (52 s Spanish clip)")
    print(out["predictions"][0][:300])

# COMMAND ----------

display(pd.DataFrame(TIMINGS))
