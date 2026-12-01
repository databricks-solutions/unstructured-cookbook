# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - W2 PDFs (GA features only)
# MAGIC
# MAGIC `ai_parse_document` -> one chunk per layout element -> **Databricks AI Search** (managed embeddings) -> search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (model called once, `IF NOT EXISTS`); page images saved by `imageOutputPath` | `w2_parsed_raw` (VARIANT), volume `w2_images` |
# MAGIC | Explode elements | `w2_parsed` |
# MAGIC | Chunk (1 element = 1 chunk, file name as context) | `w2_chunks_ga` |
# MAGIC | Index + search | `w2_chunks_ga_index` |
# MAGIC
# MAGIC Data: 10 synthetic W-2s, Kaggle "Fake W-2 (US Tax Form) Dataset" (CC0). See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

SRC = f"{VOL}/w2_sample"
display(dbutils.fs.ls(SRC))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Parse every PDF once
# MAGIC `CREATE TABLE IF NOT EXISTS` means re-running the notebook never re-calls the model.

# COMMAND ----------

IMG = f"{VOL}/w2_images"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.w2_images")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS w2_parsed_raw AS
SELECT path AS file_path,
       ai_parse_document(content, map('version', '2.0', 'imageOutputPath', '{IMG}')) AS parsed,
       current_timestamp() AS parsed_at
FROM read_files('{SRC}', format => 'binaryFile')
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE w2_parsed AS
# MAGIC SELECT r.file_path,
# MAGIC        el.value:id::INT                      AS element_id,
# MAGIC        el.value:type::STRING                 AS element_type,
# MAGIC        el.value:content::STRING              AS content,
# MAGIC        ROUND(el.value:confidence::DOUBLE, 3) AS confidence,
# MAGIC        el.value:bbox                         AS bbox,
# MAGIC        r.parsed:metadata                     AS doc_metadata,
# MAGIC        r.parsed_at
# MAGIC FROM w2_parsed_raw r, LATERAL variant_explode(r.parsed:document.elements) AS el

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT element_type, count(*) AS elements, round(avg(confidence), 3) AS avg_confidence
# MAGIC FROM w2_parsed GROUP BY ALL ORDER BY elements DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Chunk: one element = one chunk
# MAGIC A W-2 is one page and its key boxes come back as one `table` element, so element-level chunks keep
# MAGIC each box intact. The file name is prepended to `chunk_to_embed` so every chunk knows which form it is from.
# MAGIC (In the 2026-11-26 eval this scored hit@1 = 100% on 9 W-2 questions.)

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _w2_chunks_ga AS
# MAGIC SELECT sha2(concat(file_path, '#', element_id), 256)                        AS chunk_id,
# MAGIC        concat('W-2 form ', regexp_extract(file_path, '[^/]+$', 0), '\n', content) AS chunk_to_embed,
# MAGIC        content                                                              AS chunk_to_retrieve,
# MAGIC        file_path                                                            AS source_path,
# MAGIC        element_id                                                           AS chunk_index,
# MAGIC        map('element_type', element_type,
# MAGIC            'confidence',   CAST(confidence AS STRING),
# MAGIC            'page_id',      bbox:[0].page_id::STRING)                         AS metadata
# MAGIC FROM w2_parsed
# MAGIC WHERE length(trim(content)) > 0

# COMMAND ----------

write_table("w2_chunks_ga", "_w2_chunks_ga")   # in place: keeps the table id its Databricks AI Search index follows

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT count(*) AS chunks, count(DISTINCT source_path) AS files, round(avg(length(chunk_to_embed))) AS avg_chars
# MAGIC FROM w2_chunks_ga

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Index with Databricks AI Search
# MAGIC Delta Sync index with **managed embeddings**: Databricks AI Search calls `databricks-qwen3-embedding-0-6b` on
# MAGIC `chunk_to_embed` for us. TRIGGERED pipeline = re-sync only when this notebook runs.

# COMMAND ----------

INDEX = f"{FQ}.w2_chunks_ga_index"
ensure_delta_sync_index(INDEX, f"{FQ}.w2_chunks_ga", primary_key="chunk_id",
                        columns_to_sync=["chunk_to_retrieve", "source_path", "chunk_index"],
                        embedding_source_column="chunk_to_embed")
wait_for_index(INDEX, spark.table("w2_chunks_ga").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Search
# MAGIC `HYBRID` = vector similarity + keyword match, which helps with exact strings like employer names.

# COMMAND ----------

import pandas as pd

for q in ["What were the box 1 wages on the W-2 issued by Hall Ltd Group?",
          "Which W-2 shows state income tax for Ohio?"]:
    hits = vs_search(INDEX, ["source_path", "chunk_to_retrieve"], query_text=q, k=3)
    print(f"\nQ: {q}")
    display(pd.DataFrame([{"score": round(h["score"], 4), "file": h["source_path"].rsplit("/", 1)[-1],
                           "chunk": h["chunk_to_retrieve"][:300]} for h in hits]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional - draw the parsed bounding boxes on one W-2
# MAGIC `imageOutputPath` saved each page as an image; the element boxes are in that image's pixel space.

# COMMAND ----------

import json
from PIL import Image, ImageDraw

FILE = "W2_XL_input_clean_2990.pdf"
uri = spark.sql(f"""SELECT p.value:image_uri::STRING AS uri FROM w2_parsed_raw r,
                    LATERAL variant_explode(r.parsed:document.pages) p
                    WHERE r.file_path LIKE '%{FILE}' AND p.value:id::INT = 0""").first()["uri"]
img = Image.open(uri.replace("dbfs:", "")).convert("RGB")
draw = ImageDraw.Draw(img, "RGBA")
COLORS = {"title": (255, 87, 34), "text": (33, 150, 243), "table": (76, 175, 80), "figure": (156, 39, 176),
          "page_header": (255, 193, 7), "page_footer": (158, 158, 158), "caption": (233, 30, 99)}
for r in spark.sql(f"SELECT element_type, bbox::STRING AS bbox FROM w2_parsed WHERE file_path LIKE '%{FILE}'").collect():
    for bb in json.loads(r["bbox"] or "[]"):
        c = COLORS.get(r["element_type"], (100, 100, 100))
        draw.rectangle(bb["coord"], fill=c + (60,), outline=c + (220,), width=2)
display(img)
