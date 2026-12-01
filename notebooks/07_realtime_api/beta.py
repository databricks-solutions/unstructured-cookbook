# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Real-time and async API (with Beta features)
# MAGIC
# MAGIC | Need | API | Stage |
# MAGIC |---|---|---|
# MAGIC | Bulk parse / extract / classify without managing compute | `POST /api/2.0/ai-functions/batches` + poll `GET .../batches/{name}` | **Beta** (preview *AI Functions Asynchronous API*) |
# MAGIC | Functions with **no REST endpoint**: `ai_transcribe`, `ai_prep_search` | `POST /api/2.0/sql/statements` (GA API) running the Beta function | function is Beta |
# MAGIC | Search the Beta in-table vector index | same Statements API, `APPROX NEAREST` | Beta |
# MAGIC
# MAGIC Measured 2026-11-27: async batch of 10 W-2s = 53 s end to end (32 s processing), 10/10 succeeded.
# MAGIC Async limits: 50,000 requests and 200 MiB per input JSONL, 20 unfinished batches per workspace, failed items not retried.
# MAGIC
# MAGIC Plain HTTPS + token, so the same calls work from an app or a laptop. Needs `04_audio_speech/beta` to have run.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

dbutils.widgets.text("warehouse_id", "")  # SQL warehouse ID (SQL Warehouses -> your warehouse -> Overview)
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id")
assert WAREHOUSE_ID, "Set the warehouse_id widget to a SQL warehouse ID"

import json, time
import requests
import pandas as pd

HOST = w.config.host.rstrip("/")
TIMINGS = []
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.api_batches")
BATCH_DIR = f"{VOL}/api_batches"


def call(method, path, body=None, timeout=600, label=None, raw=None, headers=None):
    t0 = time.time()
    h = w.config.authenticate()
    h.update(headers or {})
    r = requests.request(method, HOST + path, headers=h, json=body, data=raw, timeout=timeout)
    el = time.time() - t0
    if not r.ok:
        raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
    if label:
        TIMINGS.append({"call": label, "seconds": round(el, 2)})
        print(f"{label}: {el:.1f}s")
    return r.json() if r.content else {}


def run_sql(statement, params=None, label=None):
    """SQL Statement Execution API: waits up to 50 s inline, then polls. Returns rows (JSON_ARRAY)."""
    t0 = time.time()
    r = call("POST", "/api/2.0/sql/statements", {
        "statement": statement, "warehouse_id": WAREHOUSE_ID, "wait_timeout": "50s", "on_wait_timeout": "CONTINUE",
        "parameters": [{"name": k, "value": str(v)} for k, v in (params or {}).items()]})
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        time.sleep(2)
        r = call("GET", f"/api/2.0/sql/statements/{r['statement_id']}")
    if r["status"]["state"] != "SUCCEEDED":
        raise RuntimeError(r["status"])
    if label:
        TIMINGS.append({"call": label, "seconds": round(time.time() - t0, 2)})
        print(f"{label}: {time.time() - t0:.1f}s")
    return r.get("result", {}).get("data_array", [])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 - Async batch: parse a whole folder of PDFs
# MAGIC Input is a JSONL file in a volume, one line per document: `{"custom_id": ..., "body": {"path": "/Volumes/..."}}`
# MAGIC (the API rejects a `content` key here). Output lands in `<output_ref>/<batch>_output.jsonl`.

# COMMAND ----------

files = [f.path.replace("dbfs:", "") for f in dbutils.fs.ls(f"{VOL}/w2_sample") if f.path.endswith(".pdf")]
jsonl = "\n".join(json.dumps({"custom_id": p.rsplit("/", 1)[-1], "body": {"path": p}}) for p in files) + "\n"
dbutils.fs.put(f"{BATCH_DIR}/w2_requests.jsonl", jsonl, overwrite=True)

t0 = time.time()
batch = call("POST", "/api/2.0/ai-functions/batches", {
    "endpoint": "ai_parse_document", "input_ref": f"{BATCH_DIR}/w2_requests.jsonl",
    "params": {"options": {"version": "2.0"}}, "output_ref": f"{BATCH_DIR}/output/"})
print("submitted", batch["name"], batch["status"])
while True:
    b = call("GET", f"/api/2.0/ai-functions/batches/{batch['name']}")
    if b["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
        break
    time.sleep(10)
TIMINGS.append({"call": f"async batch, {len(files)} PDFs", "seconds": round(time.time() - t0, 1)})
print(b["status"], b.get("request_counts"), f"{time.time() - t0:.0f}s")

# COMMAND ----------

out = [json.loads(l) for l in open(b["output_ref"]).read().splitlines() if l.strip()]
display(pd.DataFrame([{"custom_id": o["custom_id"], "error": o.get("error"),
                       "elements": len(((o.get("response") or {}).get("document") or {}).get("elements", []))} for o in out]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 - Real-time transcription: upload a clip, run `ai_transcribe` through the Statements API
# MAGIC Files API `PUT` to a volume, then one SQL statement. Returns timestamped, speaker-labelled segments.

# COMMAND ----------

clip = open(f"{VOL}/speech_samples/ami_meeting_is1009a.wav", "rb").read()     # stand-in for a user upload (AMI, CC BY 4.0)
up = f"{BATCH_DIR}/uploads/clip_{int(time.time())}.wav"
call("PUT", f"/api/2.0/fs/files{up}?overwrite=true", raw=clip, headers={"Content-Type": "application/octet-stream"},
     label=f"Files API upload ({len(clip) / 1e6:.1f} MB)")
rows = run_sql("SELECT to_json(ai_transcribe(content)) FROM read_files(:p, format => 'binaryFile')", {"p": up},
               label="ai_transcribe via Statements API")
t = json.loads(rows[0][0])
print(f"duration {t['response']['duration_seconds']:.1f}s, {len(t['response']['segments'])} segments")
for s in t["response"]["segments"][:4]:
    print(f"  [{s['start']:.1f}-{s['end']:.1f}s spk {s.get('speaker_id')}] {s['text'][:120]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3 - Real-time chunking: `ai_parse_document` + `ai_prep_search` on an uploaded PDF in one statement

# COMMAND ----------

pdf = open(f"{VOL}/w2_sample/W2_XL_input_clean_2993.pdf", "rb").read()
up_pdf = f"{BATCH_DIR}/uploads/doc_{int(time.time())}.pdf"
call("PUT", f"/api/2.0/fs/files{up_pdf}?overwrite=true", raw=pdf, headers={"Content-Type": "application/octet-stream"})
rows = run_sql("""SELECT to_json(ai_prep_search(ai_parse_document(content, map('version', '2.0'))))
                  FROM read_files(:p, format => 'binaryFile')""", {"p": up_pdf}, label="parse + ai_prep_search via Statements API")
chunks = json.loads(rows[0][0])["document"]["contents"]
print(len(chunks), "chunks;", "first chunk_to_embed:\n", chunks[0]["chunk_to_embed"][:500])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4 - Real-time search on the Beta in-table vector index
# MAGIC One parameterized statement embeds the question and runs `APPROX NEAREST` against recipe 04's table.
# MAGIC (A single inline query falls back to brute force; fine at this size, use a queries table for batches.)

# COMMAND ----------

rows = run_sql(f"""
WITH q AS (SELECT CAST(ai_query('{TEXT_EMBED_ENDPOINT}', :question) AS ARRAY<FLOAT>) AS embedding)
SELECT c.metadata['recording'], c.metadata['start_s'], round(vector_cosine_similarity(q.embedding, c.embedding), 4) AS score,
       left(c.chunk_to_retrieve, 160)
FROM q INNER JOIN {FQ}.speech_chunks_beta c
  APPROX NEAREST 3 BY SIMILARITY vector_cosine_similarity(q.embedding, c.embedding)
ORDER BY score DESC""", {"question": "Who invented the television?"}, label="APPROX NEAREST via Statements API")
display(pd.DataFrame(rows, columns=["recording", "start_s", "score", "chunk"]))

# COMMAND ----------

display(pd.DataFrame(TIMINGS))
