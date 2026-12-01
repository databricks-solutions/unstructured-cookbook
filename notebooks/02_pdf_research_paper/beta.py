# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Research paper PDFs (with Beta features)
# MAGIC
# MAGIC `ai_parse_document` -> **`ai_prep_search` (Beta)** -> embeddings with `ai_query` -> **vector optimization
# MAGIC (Beta)** on the UC table -> `APPROX NEAREST` search in plain SQL. No Databricks AI Search endpoint needed.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (shared with the `ga` notebook, `IF NOT EXISTS`) | `research_parsed_raw` |
# MAGIC | `ai_prep_search` (LLM-powered, called once, `IF NOT EXISTS`) | `research_prep_raw` |
# MAGIC | Explode + embed | `research_chunks_beta` (row tracking on) |
# MAGIC | Vector index + search | `research_chunks_beta_idx`, `research_queries_beta` |
# MAGIC
# MAGIC **Preview flags** (workspace admin, Previews page): *AI Prep Search*. Data: arXiv 2302.13971 (LLaMA) and 2201.11903 (Chain-of-Thought), CC BY 4.0. The vector index needs DBR 19+ / current serverless.
# MAGIC
# MAGIC Trade-off seen in the 2026-11-26 eval on two earlier papers: `ai_prep_search` makes ~13 large chunks per paper
# MAGIC (avg ~4.5K chars). Best hit@1 of the raw tracks (42%), but at an equal context budget section chunking does as well or better.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

SRC = f"{VOL}/research_papers"
IMG = f"{VOL}/research_papers_images"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.research_papers_images")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS research_parsed_raw AS
SELECT path AS file_path,
       ai_parse_document(content, map('version', '2.0', 'dpi', '300',
                                      'descriptionElementTypes', 'figure',
                                      'imageOutputPath', '{IMG}')) AS parsed,
       current_timestamp() AS parsed_at
FROM read_files('{SRC}', format => 'binaryFile')
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - `ai_prep_search`: parsed document -> search-ready chunks
# MAGIC Input is the `ai_parse_document` VARIANT. Output is `document.contents[]`, each with `chunk_id`,
# MAGIC `chunk_position`, `chunk_to_embed` (header + summary + content) and `chunk_to_retrieve` (content).

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS research_prep_raw AS
# MAGIC SELECT file_path, ai_prep_search(parsed) AS prepped, current_timestamp() AS prepped_at
# MAGIC FROM research_parsed_raw

# COMMAND ----------

drop_vector_index("research_chunks_beta_idx")   # an indexed table cannot be replaced while the index exists
spark.sql(f"""
CREATE OR REPLACE TABLE research_chunks_beta TBLPROPERTIES ('delta.enableRowTracking' = 'true') AS
SELECT c.value:chunk_id::STRING          AS chunk_id,
       c.value:chunk_to_embed::STRING    AS chunk_to_embed,
       c.value:chunk_to_retrieve::STRING AS chunk_to_retrieve,
       p.file_path                       AS source_path,      -- pass the path through explicitly
       c.value:chunk_position::INT       AS chunk_index,
       map('chunker', 'ai_prep_search')  AS metadata,
       CAST(ai_query('{TEXT_EMBED_ENDPOINT}', c.value:chunk_to_embed::STRING) AS ARRAY<FLOAT>) AS embedding
FROM research_prep_raw p, LATERAL variant_explode(p.prepped:document.contents) AS c
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT count(*) AS chunks, count(DISTINCT source_path) AS files,
# MAGIC        round(avg(length(chunk_to_embed))) AS avg_embed_chars, max(size(embedding)) AS dim
# MAGIC FROM research_chunks_beta

# COMMAND ----------

# MAGIC %md
# MAGIC What `ai_prep_search` adds to `chunk_to_embed`: title, arXiv id, section list, table summaries, a document line.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT regexp_extract(source_path, '[^/]+$', 0) AS file, chunk_index, left(chunk_to_embed, 600) AS embed_text_head
# MAGIC FROM research_chunks_beta ORDER BY file, chunk_index LIMIT 3

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Vector optimization (Beta) + search
# MAGIC The index lives with the table (Predictive Optimization refreshes it). Queries go in a row-tracked table so
# MAGIC `APPROX NEAREST` can use the index; an inline CTE also works but falls back to brute force.

# COMMAND ----------

create_vector_index("research_chunks_beta_idx", "research_chunks_beta")
write_queries_table("research_queries_beta",
                    ['How many tokens was LLaMA-65B trained on?',
                     'What is chain-of-thought prompting?',
                     'Which table shows results on the GSM8K benchmark?'],
                    embed_sql=f"ai_query('{TEXT_EMBED_ENDPOINT}', query_text)")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT q.query_text,
# MAGIC        regexp_extract(c.source_path, '[^/]+$', 0)                   AS file,
# MAGIC        round(vector_cosine_similarity(q.embedding, c.embedding), 4) AS score,
# MAGIC        left(c.chunk_to_retrieve, 300)                               AS chunk
# MAGIC FROM research_queries_beta q
# MAGIC INNER JOIN research_chunks_beta c
# MAGIC   APPROX NEAREST 3 BY SIMILARITY vector_cosine_similarity(q.embedding, c.embedding)
# MAGIC ORDER BY q.qid, score DESC
