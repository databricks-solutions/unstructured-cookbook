# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Research paper PDFs (Lakebase Search)
# MAGIC
# MAGIC `ai_parse_document` (300 DPI, AI figure descriptions, page images) -> **section-aware chunking** -> embeddings with
# MAGIC `ai_query` -> **Lakebase Search** (`lakebase_ann` + `lakebase_bm25` in Postgres) -> vector, keyword and hybrid search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (shared with the `ai_search` notebook, `IF NOT EXISTS`) | `research_parsed_raw`, page images in volume `research_papers_images` |
# MAGIC | Explode elements | `research_parsed` |
# MAGIC | Chunk by section (same as `ai_search`) + embed with `ai_query` | `research_chunks_lakebase` |
# MAGIC | Load into Postgres, then index | Postgres `unstructured_cookbook.research_chunks` |
# MAGIC | Search: vector, BM25, hybrid | |
# MAGIC
# MAGIC **Prerequisite:** a Lakebase project (`lakebase_project` widget) with **Settings > Lakebase Search** enabled.
# MAGIC Enabling it restarts the project's computes and cannot be undone. GA features only.
# MAGIC
# MAGIC Data: arXiv 2302.13971 (LLaMA) and 2201.11903 (Chain-of-Thought Prompting), both CC BY 4.0. See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install "psycopg[binary]" --quiet

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

SRC = f"{VOL}/research_papers"
IMG = f"{VOL}/research_papers_images"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.research_papers_images")
display(dbutils.fs.ls(SRC))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Parse once
# MAGIC - `descriptionElementTypes=figure` adds an AI description to every figure (figures have no OCR text)
# MAGIC - `imageOutputPath` saves page images and fills `pages[].image_uri`

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS research_parsed_raw AS
SELECT path AS file_path,
       ai_parse_document(content, map('version', '2.0',
                                      'descriptionElementTypes', 'figure',
                                      'imageOutputPath', '{IMG}')) AS parsed,
       current_timestamp() AS parsed_at
FROM read_files('{SRC}', format => 'binaryFile')
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE research_parsed AS
# MAGIC SELECT r.file_path,
# MAGIC        el.value:id::INT                                                 AS element_id,
# MAGIC        el.value:type::STRING                                            AS element_type,
# MAGIC        el.value:content::STRING                                         AS content,
# MAGIC        el.value:description::STRING                                     AS description,
# MAGIC        COALESCE(el.value:description::STRING, el.value:content::STRING) AS text_to_embed,  -- figures: description
# MAGIC        ROUND(el.value:confidence::DOUBLE, 3)                            AS confidence,
# MAGIC        el.value:bbox                                                    AS bbox,
# MAGIC        r.parsed:metadata                                                AS doc_metadata,
# MAGIC        r.parsed_at
# MAGIC FROM research_parsed_raw r, LATERAL variant_explode(r.parsed:document.elements) AS el

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT element_type, count(*) AS n, round(avg(length(text_to_embed))) AS avg_chars
# MAGIC FROM research_parsed GROUP BY ALL ORDER BY n DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Section-aware chunking
# MAGIC Raw elements are too small to answer questions on their own (median paragraph ~250 chars) and lose their
# MAGIC section context. Rules, applied per paper in element order:
# MAGIC - drop `page_header`, `page_footer`, `page_number`
# MAGIC - a `section_header` starts a new chunk and becomes the section name
# MAGIC - `table` and `figure` (+ its following `caption`) are kept whole as their own chunk
# MAGIC - text is packed up to `MAX_CHARS`, never splitting a paragraph
# MAGIC - `chunk_to_embed` = `"<paper title> > <section>"` + text, so every chunk carries its context

# COMMAND ----------

import pandas as pd

MAX_CHARS = 1500
SKIP = {"page_header", "page_footer", "page_number"}
OUT_SCHEMA = ("chunk_index INT, chunk_to_embed STRING, chunk_to_retrieve STRING, source_path STRING, "
              "section STRING, kind STRING, element_ids STRING, page_id STRING")


def chunk_paper(pdf: pd.DataFrame) -> pd.DataFrame:
    pdf = pdf.sort_values("element_id")
    path = pdf["file_path"].iloc[0]
    titles = pdf.loc[pdf.element_type == "title", "text_to_embed"]
    title = titles.iloc[0].strip() if len(titles) else path.rsplit("/", 1)[-1]
    out, buf, ids, section, page, kind = [], [], [], "Front matter", None, "text"

    def flush():
        nonlocal buf, ids, kind
        if buf:
            body = "\n".join(buf)
            out.append((len(out), f"{title} > {section}\n{body}", body, path, section, kind,
                        ",".join(map(str, ids)), page))
        buf, ids, kind = [], [], "text"

    for r in pdf.itertuples():
        t, txt = r.element_type, (r.text_to_embed or "").strip()
        if t in SKIP or not txt:
            continue
        if t == "section_header":
            flush(); section = txt; page = r.page_id; continue
        if t in ("table", "figure"):
            flush(); buf, ids, kind, page = [txt], [r.element_id], t, r.page_id
            if t == "table":
                flush()
            continue
        if t == "caption" and kind == "figure":          # keep a figure and its caption together
            buf.append(txt); ids.append(r.element_id); flush(); continue
        if kind == "figure":
            flush()
        if buf and sum(map(len, buf)) + len(txt) > MAX_CHARS:
            flush()
        if not buf:
            page = r.page_id
        buf.append(txt); ids.append(r.element_id)
    flush()
    return pd.DataFrame(out, columns=[c.split()[0] for c in OUT_SCHEMA.split(", ")])


elements = spark.sql("SELECT file_path, element_id, element_type, text_to_embed, bbox:[0].page_id::STRING AS page_id "
                     "FROM research_parsed")
chunks = elements.groupBy("file_path").applyInPandas(chunk_paper, schema=OUT_SCHEMA)
chunks.createOrReplaceTempView("_research_chunks")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _research_chunks_v AS
# MAGIC SELECT sha2(concat(source_path, '#', chunk_index), 256) AS chunk_id,
# MAGIC        chunk_to_embed, chunk_to_retrieve, source_path, chunk_index,
# MAGIC        map('section', section, 'kind', kind, 'element_ids', element_ids, 'page_id', page_id) AS metadata
# MAGIC FROM _research_chunks

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Embed with `ai_query`
# MAGIC Lakebase has no managed embeddings: we compute the vectors in Delta with the same model the `ai_search` notebook
# MAGIC uses (`databricks-qwen3-embedding-0-6b`, 1024 dimensions), and embed queries with it too.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE research_chunks_lakebase AS
SELECT *, CAST(ai_query('{TEXT_EMBED_ENDPOINT}', chunk_to_embed) AS ARRAY<FLOAT>) AS embedding
FROM _research_chunks_v
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT regexp_extract(source_path, '[^/]+$', 0) AS paper, count(*) AS chunks, max(size(embedding)) AS dim
# MAGIC FROM research_chunks_lakebase GROUP BY ALL ORDER BY paper

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Load into Postgres, then index
# MAGIC Plain Postgres DDL: a `VECTOR(1024)` column for `lakebase_ann`, and a generated `tsvector` column on `chunk_to_embed` for
# MAGIC `lakebase_bm25` (it stays in step with every write). Load first, index second: BM25 computes its corpus statistics
# MAGIC when the index is built. The table is rebuilt on every run.

# COMMAND ----------

LB = lb_connect()
TABLE = "research_chunks"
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
copy_to_lakebase(TABLE, spark.table("research_chunks_lakebase"))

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

for q in ['How many tokens was LLaMA-65B trained on?',
          'What is chain-of-thought prompting?',
          'Which table shows results on the GSM8K benchmark?']:
    qv = embed_with(TEXT_EMBED_ENDPOINT, None, q)   # same model as the chunks
    hits = pd.concat([lb_search(TABLE, q, qv, mode=m) for m in ("vector", "bm25", "hybrid")])
    print(f"\nQ: {q}")
    display(hits.assign(paper=hits.source_path.str.rsplit("/", n=1).str[-1], chunk=hits.chunk_to_retrieve.str[:300])
                [["mode", "rank", "score", "paper", "chunk"]])

# COMMAND ----------

LB.close()
