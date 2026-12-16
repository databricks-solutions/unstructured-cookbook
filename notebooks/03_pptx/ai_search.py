# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - PowerPoint (GA features only)
# MAGIC
# MAGIC `ai_parse_document` -> **1 slide = 1 chunk** (title prepended) -> Databricks AI Search -> search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (once, `IF NOT EXISTS`) | `pptx_parsed_raw`, slide images in volume `pptx_images` |
# MAGIC | Explode elements (`slide_id` = `bbox[0].page_id`) | `pptx_parsed` |
# MAGIC | Aggregate per slide | `pptx_chunks` (slide view used by the app), `pptx_chunks_ga` (search schema) |
# MAGIC | Index + search | `pptx_chunks_ga_index` |
# MAGIC
# MAGIC Data: NASA "Interactive PowerPoint Slides to Be Used in Public Engagement" (28 slides), Courtesy NASA/JPL-Caltech (JPL Image Use Policy). See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

SRC = f"{VOL}/pptx"
IMG = f"{VOL}/pptx_images"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.pptx_images")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS pptx_parsed_raw AS
SELECT path AS file_path,
       ai_parse_document(content, map('version', '2.0',
                                      'descriptionElementTypes', 'figure',
                                      'imageOutputPath', '{IMG}')) AS parsed,
       current_timestamp() AS parsed_at
FROM read_files('{SRC}', format => 'binaryFile')
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE pptx_parsed AS
# MAGIC SELECT r.file_path,
# MAGIC        el.value:id::INT                                                 AS element_id,
# MAGIC        el.value:bbox[0].page_id::INT                                    AS slide_id,
# MAGIC        el.value:type::STRING                                            AS element_type,
# MAGIC        el.value:content::STRING                                         AS content,
# MAGIC        el.value:description::STRING                                     AS description,
# MAGIC        COALESCE(el.value:description::STRING, el.value:content::STRING) AS text_to_embed,
# MAGIC        ROUND(el.value:confidence::DOUBLE, 3)                            AS confidence,
# MAGIC        el.value:bbox                                                    AS bbox,
# MAGIC        r.parsed_at
# MAGIC FROM pptx_parsed_raw r, LATERAL variant_explode(r.parsed:document.elements) AS el

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - One chunk per slide
# MAGIC A slide is the atomic unit people cite ("slide 12 says..."), so we never split or merge slides.
# MAGIC Elements are joined in reading order; the slide title is prepended to the embedded text.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE pptx_chunks AS
# MAGIC SELECT file_path, slide_id,
# MAGIC        MAX(CASE WHEN element_type IN ('title', 'section_header') THEN content END) AS slide_title,
# MAGIC        ARRAY_JOIN(TRANSFORM(ARRAY_SORT(COLLECT_LIST(
# MAGIC            CASE WHEN text_to_embed IS NOT NULL THEN STRUCT(element_id AS id, text_to_embed AS txt) END)),
# MAGIC            x -> x.txt), '\n')                                                   AS slide_text,
# MAGIC        ROUND(AVG(confidence), 3)                                                AS avg_confidence,
# MAGIC        COUNT(*)                                                                 AS element_count
# MAGIC FROM pptx_parsed GROUP BY file_path, slide_id

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _pptx_chunks_ga AS
# MAGIC SELECT sha2(concat(file_path, '#', slide_id), 256)                                   AS chunk_id,
# MAGIC        concat('Slide ', slide_id + 1, coalesce(concat(': ', slide_title), ''), '\n', slide_text) AS chunk_to_embed,
# MAGIC        slide_text                                                                   AS chunk_to_retrieve,
# MAGIC        file_path                                                                    AS source_path,
# MAGIC        slide_id                                                                     AS chunk_index,
# MAGIC        map('slide_number', CAST(slide_id + 1 AS STRING), 'slide_title', slide_title,
# MAGIC            'element_count', CAST(element_count AS STRING))                          AS metadata
# MAGIC FROM pptx_chunks WHERE length(trim(slide_text)) > 0

# COMMAND ----------

write_table("pptx_chunks_ga", "_pptx_chunks_ga")   # in place: keeps the table id its Databricks AI Search index follows

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT chunk_index + 1 AS slide, metadata['slide_title'] AS title, length(chunk_to_retrieve) AS chars
# MAGIC FROM pptx_chunks_ga ORDER BY chunk_index

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Index + search

# COMMAND ----------

import pandas as pd

INDEX = f"{FQ}.pptx_chunks_ga_index"
ensure_delta_sync_index(INDEX, f"{FQ}.pptx_chunks_ga", primary_key="chunk_id",
                        columns_to_sync=["chunk_to_retrieve", "source_path", "chunk_index"],
                        embedding_source_column="chunk_to_embed")
wait_for_index(INDEX, spark.table("pptx_chunks_ga").count())

# COMMAND ----------

for q in ["How big is the Hubble Space Telescope mirror?",
          "How many Earths would it take to equal the weight of the Sun?",
          "What analogy compares the size of a planet to a star?"]:
    hits = vs_search(INDEX, ["chunk_index", "chunk_to_retrieve"], query_text=q, k=3)
    print(f"\nQ: {q}")
    display(pd.DataFrame([{"score": round(h["score"], 4), "slide": int(h["chunk_index"]) + 1,
                           "chunk": h["chunk_to_retrieve"][:250]} for h in hits]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional - show the matching slide image
# MAGIC `ai_parse_document` saved one image per slide; link a search hit back to its picture.

# COMMAND ----------

from PIL import Image

SLIDE = 12   # 1-based slide number from a search hit
uri = spark.sql(f"""SELECT p.value:image_uri::STRING AS uri
                    FROM pptx_parsed_raw r, LATERAL variant_explode(r.parsed:document.pages) p
                    WHERE p.value:id::INT = {SLIDE - 1}""").first()["uri"]
display(Image.open(uri.replace("dbfs:", "")))
