# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - AI Functions REST API (GA features only)
# MAGIC
# MAGIC Recipes 01-06 run AI Functions as batch SQL over a volume. Three of those functions also have a **REST endpoint**, so an app or
# MAGIC script can send one file and get the result back in seconds. Plain HTTPS with a Databricks token: the same code runs
# MAGIC from a notebook, a Databricks App, or a laptop.
# MAGIC
# MAGIC | Function | REST endpoint | Rate limit (per workspace) |
# MAGIC |---|---|---|
# MAGIC | `ai_parse_document` | `POST /api/2.0/ai-functions/ai-parse-document` | not stated in the docs |
# MAGIC | `ai_extract` | `POST /api/2.0/ai-functions/ai-extract` | 120/min |
# MAGIC | `ai_classify` | `POST /api/2.0/ai-functions/ai-classify` | 1,200/min |
# MAGIC
# MAGIC The fourth AI Function with a REST endpoint, `ai_decide` (Beta), is in `07_rest_api/ai_decide_beta`. Functions without one
# MAGIC (`ai_transcribe`, `ai_prep_search`, ...) are SQL only. REST limit: 100 pages / 100 MB per document (SQL allows 500 pages).
# MAGIC Docs: [AI Functions](https://docs.databricks.com/aws/en/large-language-models/ai-functions).

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import base64, json, time
import requests
import pandas as pd

HOST = w.config.host.rstrip("/")
TIMINGS = []


def call(path, body, timeout=600, label=None):
    """POST with an explicit timeout (the SDK's 60 s read timeout is too short for long documents)."""
    t0 = time.time()
    r = requests.post(HOST + path, headers=w.config.authenticate(), json=body, timeout=timeout)
    el = time.time() - t0
    if not r.ok:
        raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
    if label:
        TIMINGS.append({"call": label, "seconds": round(el, 2)})
        print(f"{label}: {el:.1f}s")
    return r.json()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 - Parse one document sent inline (base64 data URL, nothing uploaded first)
# MAGIC `content` also takes a volume path (`/Volumes/...`) for a file that is already in Unity Catalog. The response is HTTP 200 **even when parsing fails**, so always check `error_status`.

# COMMAND ----------

pdf_bytes = open(f"{VOL}/w2_sample/W2_XL_input_clean_2993.pdf", "rb").read()   # stand-in for a user upload
parsed = call("/api/2.0/ai-functions/ai-parse-document",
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

extracted = call("/api/2.0/ai-functions/ai-extract", {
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

# MAGIC %md
# MAGIC ## 3 - Classify the parsed document
# MAGIC `labels` is a list, or a label -> description map (descriptions help the model).

# COMMAND ----------

classified = call("/api/2.0/ai-functions/ai-classify", {
    "content": parsed,
    "labels": {"w2": "US W-2 wage and tax statement", "1099": "US 1099 contractor form",
               "invoice": "a commercial invoice", "research_paper": "an academic paper"},
    "options": {"version": "2.1", "enable_confidence_scores": True},
}, label="ai-classify")
print(json.dumps(classified["response"], indent=1))

# COMMAND ----------

display(pd.DataFrame(TIMINGS))
