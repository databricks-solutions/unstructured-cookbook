# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - AI Functions REST API (with Beta features)
# MAGIC
# MAGIC **`ai_decide` (Beta)** answers questions about any document: a yes/no probability (`noul`), one label out of
# MAGIC several (`choice`), or a position on an ordered scale (`score`). It is the fourth AI Function with a REST endpoint;
# MAGIC the GA three (parse, extract, classify) are in `07_rest_api/ai_functions`.
# MAGIC
# MAGIC | Function | REST endpoint | Rate limit (per workspace) |
# MAGIC |---|---|---|
# MAGIC | `ai_parse_document` (GA, to get the text) | `POST /api/2.0/ai-functions/ai-parse-document` | not stated in the docs |
# MAGIC | **`ai_decide` (Beta)** | `POST /api/2.0/ai-functions/ai-decide` | 1,200/min |
# MAGIC
# MAGIC **Version:** option version `2.0` takes typed `state` blocks (text, JSON, images); where it is not enabled yet
# MAGIC for your workspace, use `1.0`, which takes plain text. `1.0` is deprecated and unsupported from 2027-02-01.
# MAGIC Docs: [ai_decide](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_decide).

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import base64, json, time
import requests
import pandas as pd

HOST = w.config.host.rstrip("/")
TIMINGS = []


def call(path, body, timeout=600, label=None):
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
# MAGIC ## 1 - Parse the document (GA endpoint) and keep its text

# COMMAND ----------

pdf_bytes = open(f"{VOL}/w2_sample/W2_XL_input_clean_2993.pdf", "rb").read()   # stand-in for a user upload
parsed = call("/api/2.0/ai-functions/ai-parse-document",
              {"content": "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode(),
               "options": {"version": "2.0"}}, label="ai-parse-document (1-page PDF, inline)")
assert not parsed.get("error_status"), parsed["error_status"]
text = "\n".join(e.get("content") or "" for e in parsed["document"]["elements"])
print(len(text), "characters;", text[:300])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 - Ask `ai_decide` three kinds of questions in one call
# MAGIC Each question has an id, a `type` and `instructions`; `choice` and `score` also need `criteria`.
# MAGIC Text + questions must fit in 32 KiB of UTF-8, so the text is cut by bytes, not characters.

# COMMAND ----------

QUESTIONS = {   # general enough for any document, not only W-2s
    "personal_data": {"type": "noul", "instructions": "Does the document contain personal data (names, IDs, addresses)?"},
    "next_step": {"type": "choice", "instructions": "What should happen next with this document?",
                  "criteria": {"file_it": "complete and clear: file it",
                               "needs_review": "unclear or incomplete: a person should check it",
                               "reject": "wrong document or unusable"}},
    "readability": {"type": "score", "instructions": "How readable is the document?",
                    "criteria": ["Hard to read", "Partly readable", "Clearly readable"]},
}
decided = call("/api/2.0/ai-functions/ai-decide",
               {"state": text.encode()[:24000].decode(errors="ignore"), "questions": QUESTIONS, "options": {"version": "1.0"}}, label="ai-decide")
print(json.dumps(decided["response"]["answers"], indent=1))

# COMMAND ----------

display(pd.DataFrame(TIMINGS))
