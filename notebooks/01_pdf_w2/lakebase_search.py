# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - W2 PDFs (Lakebase Search)
# MAGIC
# MAGIC `ai_parse_document` -> one chunk per layout element -> embeddings with `ai_query` -> **Lakebase Search**
# MAGIC (`lakebase_ann` vector index + `lakebase_bm25` keyword index in Postgres) -> vector, keyword and hybrid search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (shared with the `ai_search` notebook, `IF NOT EXISTS`) | `w2_parsed_raw` (VARIANT), volume `w2_images` |
# MAGIC | Explode elements | `w2_parsed` |
# MAGIC | Chunk (same as `ai_search`) + embed with `ai_query` | `w2_chunks_lakebase` |
# MAGIC | Load into Postgres, then index | Postgres `unstructured_cookbook.w2_chunks` |
# MAGIC | Search: vector, BM25, hybrid | |
# MAGIC
# MAGIC **Prerequisite:** a Lakebase project (`lakebase_project` widget) with **Settings > Lakebase Search** enabled.
# MAGIC Enabling it restarts the project's computes and cannot be undone. GA features only.
# MAGIC
# MAGIC Data: 10 synthetic W-2s, Kaggle "Fake W-2 (US Tax Form) Dataset" (CC0). See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install "psycopg[binary]" --quiet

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

# MAGIC %md
# MAGIC ## Step 2 - Chunk: one element = one chunk
# MAGIC Same rule as the `ai_search` notebook: a W-2's key boxes come back as one `table` element, so element-level chunks
# MAGIC keep each box intact, and the file name is prepended to `chunk_to_embed`.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _w2_chunks AS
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

# MAGIC %md
# MAGIC ## Step 3 - Embed with `ai_query`
# MAGIC Lakebase has no managed embeddings: we compute the vectors in Delta with the same model the `ai_search` notebook
# MAGIC uses (`databricks-qwen3-embedding-0-6b`, 1024 dimensions), and embed queries with it too.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE w2_chunks_lakebase AS
SELECT *, CAST(ai_query('{TEXT_EMBED_ENDPOINT}', chunk_to_embed) AS ARRAY<FLOAT>) AS embedding
FROM _w2_chunks
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT count(*) AS chunks, count(DISTINCT source_path) AS files, max(size(embedding)) AS dim
# MAGIC FROM w2_chunks_lakebase

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Load into Postgres, then index
# MAGIC Plain Postgres DDL: a `VECTOR(1024)` column for `lakebase_ann`, and a generated `tsvector` column for `lakebase_bm25`
# MAGIC (it stays in step with every write). Load first, index second: BM25 computes its corpus statistics when the
# MAGIC index is built. The table is rebuilt on every run.

# COMMAND ----------

LB = lb_connect()
TABLE = "w2_chunks"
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
copy_to_lakebase(TABLE, spark.table("w2_chunks_lakebase"))

# COMMAND ----------

pg(f"CREATE INDEX {TABLE}_ann ON {TABLE} USING lakebase_ann (embedding vector_cosine_ops)")
pg(f"CREATE INDEX {TABLE}_bm25 ON {TABLE} USING lakebase_bm25 (chunk_tsv)")
pg(f"ANALYZE {TABLE}")
display(pg("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s", (LB_SCHEMA, TABLE)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Search: vector, BM25 and hybrid
# MAGIC `lb_search` in `_config` runs one Postgres query per mode:
# MAGIC - **vector**: `ORDER BY embedding <=> query_vector` (cosine distance, lower = closer)
# MAGIC - **bm25**: `chunk_tsv <@> to_bm25query(...)` (BM25, lower = more relevant)
# MAGIC - **hybrid**: Reciprocal Rank Fusion of both (higher = better). The per-leg limit, the RRF constant and any
# MAGIC   per-leg weights are plain SQL you can change.

# COMMAND ----------

for q in ["What were the box 1 wages on the W-2 issued by Hall Ltd Group?",
          "Which W-2 shows state income tax for Ohio?"]:
    qv = embed_with(TEXT_EMBED_ENDPOINT, None, q)   # same model as the chunks
    hits = pd.concat([lb_search(TABLE, q, qv, mode=m) for m in ("vector", "bm25", "hybrid")])
    print(f"\nQ: {q}")
    display(hits.assign(file=hits.source_path.str.rsplit("/", n=1).str[-1], chunk=hits.chunk_to_retrieve.str[:300])
                [["mode", "rank", "score", "file", "chunk"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional - it is just SQL: vector search with a filter
# MAGIC The `WHERE` clause is enforced by Postgres, so a filter is a hard boundary, not a relevance hint.

# COMMAND ----------

qv = embed_with(TEXT_EMBED_ENDPOINT, None, "state income tax")
display(pg(f"""
SELECT regexp_replace(source_path, '^.*/', '') AS file, metadata->>'element_type' AS element_type,
       round((embedding <=> %(v)s::vector)::numeric, 4) AS distance, left(chunk_to_retrieve, 200) AS chunk
FROM {TABLE}
WHERE metadata->>'element_type' = 'table'
ORDER BY embedding <=> %(v)s::vector
LIMIT 3""", {"v": "[" + ",".join(map(str, qv)) + "]"}))

# COMMAND ----------

LB.close()
