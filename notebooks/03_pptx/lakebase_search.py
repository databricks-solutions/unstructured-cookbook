# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - PowerPoint (Lakebase Search)
# MAGIC
# MAGIC `ai_parse_document` -> **1 slide = 1 chunk** (title prepended) -> embeddings with `ai_query` -> **Lakebase Search**
# MAGIC (`lakebase_ann` + `lakebase_bm25` in Postgres) -> vector, keyword and hybrid search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (shared with the `ai_search` notebook, `IF NOT EXISTS`) | `pptx_parsed_raw`, slide images in volume `pptx_images` |
# MAGIC | Explode elements (`slide_id` = `bbox[0].page_id`) | `pptx_parsed` |
# MAGIC | Aggregate per slide (same as `ai_search`) + embed with `ai_query` | `pptx_chunks`, `pptx_chunks_lakebase` |
# MAGIC | Load into Postgres, then index | Postgres `unstructured_cookbook.pptx_chunks` |
# MAGIC | Search: vector, BM25, hybrid | |
# MAGIC
# MAGIC **Prerequisite:** a Lakebase project (`lakebase_project` widget) with **Settings > Lakebase Search** enabled.
# MAGIC Enabling it restarts the project's computes and cannot be undone. GA features only.
# MAGIC
# MAGIC Data: NASA "Interactive PowerPoint Slides to Be Used in Public Engagement" (28 slides), Courtesy NASA/JPL-Caltech (JPL Image Use Policy). See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install "psycopg[binary]" --quiet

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
# MAGIC CREATE OR REPLACE TEMP VIEW _pptx_chunks_v AS
# MAGIC SELECT sha2(concat(file_path, '#', slide_id), 256)                                   AS chunk_id,
# MAGIC        concat('Slide ', slide_id + 1, coalesce(concat(': ', slide_title), ''), '\n', slide_text) AS chunk_to_embed,
# MAGIC        slide_text                                                                   AS chunk_to_retrieve,
# MAGIC        file_path                                                                    AS source_path,
# MAGIC        slide_id                                                                     AS chunk_index,
# MAGIC        map('slide_number', CAST(slide_id + 1 AS STRING), 'slide_title', slide_title,
# MAGIC            'element_count', CAST(element_count AS STRING))                          AS metadata
# MAGIC FROM pptx_chunks WHERE length(trim(slide_text)) > 0

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Embed with `ai_query`
# MAGIC Lakebase has no managed embeddings: we compute the vectors in Delta with the same model the `ai_search` notebook
# MAGIC uses (`databricks-qwen3-embedding-0-6b`, 1024 dimensions), and embed queries with it too.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE pptx_chunks_lakebase AS
SELECT *, CAST(ai_query('{TEXT_EMBED_ENDPOINT}', chunk_to_embed) AS ARRAY<FLOAT>) AS embedding
FROM _pptx_chunks_v
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Load into Postgres, then index
# MAGIC Plain Postgres DDL: a `VECTOR(1024)` column for `lakebase_ann`, and a generated `tsvector` column on `chunk_to_embed` for
# MAGIC `lakebase_bm25` (it stays in step with every write). Load first, index second: BM25 computes its corpus statistics
# MAGIC when the index is built. The table is rebuilt on every run.

# COMMAND ----------

LB = lb_connect()
TABLE = "pptx_chunks"
pg(f"DROP TABLE IF EXISTS {TABLE}")
pg(f"""
CREATE TABLE {TABLE} (
  chunk_id          TEXT PRIMARY KEY,
  chunk_to_embed    TEXT,
  chunk_to_retrieve TEXT,
  source_path       TEXT,
  chunk_index       INT,
  metadata          JSONB,
  embedding         VECTOR({TEXT_EMBED_DIM}),
  chunk_tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('{TS_CONFIG}', chunk_to_embed)) STORED
)""")
copy_to_lakebase(TABLE, spark.table("pptx_chunks_lakebase"))

# COMMAND ----------

pg(f"CREATE INDEX {TABLE}_ann ON {TABLE} USING lakebase_ann (embedding vector_cosine_ops)")
pg(f"CREATE INDEX {TABLE}_bm25 ON {TABLE} USING lakebase_bm25 (chunk_tsv)")
pg(f"ANALYZE {TABLE}")
display(pg("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s", (LB_SCHEMA, TABLE)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Search: vector, BM25 and hybrid
# MAGIC `lb_search` in `_config` runs one Postgres query per mode:
# MAGIC - **vector**: `ORDER BY embedding <=> query_vector` (cosine distance, lower = closer)
# MAGIC - **bm25**: `chunk_tsv <@> to_bm25query(...)` (BM25, lower = more relevant)
# MAGIC - **hybrid**: Reciprocal Rank Fusion of both (higher = better). The per-leg limit, the RRF constant and any
# MAGIC   per-leg weights are plain SQL you can change.

# COMMAND ----------

for q in ['How big is the Hubble Space Telescope mirror?',
          'How many Earths would it take to equal the weight of the Sun?',
          'What analogy compares the size of a planet to a star?']:
    qv = embed_with(TEXT_EMBED_ENDPOINT, None, q)   # same model as the chunks
    hits = pd.concat([lb_search(TABLE, q, qv, mode=m) for m in ("vector", "bm25", "hybrid")])
    print(f"\nQ: {q}")
    display(hits.assign(slide=hits.chunk_index + 1, chunk=hits.chunk_to_retrieve.str[:250])
                [["mode", "rank", "score", "slide", "chunk"]])

# COMMAND ----------

LB.close()
