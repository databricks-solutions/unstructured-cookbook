# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Research paper PDFs (GA features only)
# MAGIC
# MAGIC `ai_parse_document` (300 DPI, AI figure descriptions, page images) -> **section-aware chunking** ->
# MAGIC Databricks AI Search (managed embeddings) -> search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Parse (once, `IF NOT EXISTS`) | `research_parsed_raw`, page images in volume `research_papers_images` |
# MAGIC | Explode elements | `research_parsed` |
# MAGIC | Chunk by section (`applyInPandas`, one group per paper) | `research_chunks_ga` |
# MAGIC | Index + search | `research_chunks_ga_index` |
# MAGIC
# MAGIC Data: arXiv 2302.13971 (LLaMA) and 2201.11903 (Chain-of-Thought Prompting), both CC BY 4.0. See `DATA_SOURCES.md`.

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
# MAGIC - `dpi=300` for dense layouts and small figures (default 200)
# MAGIC - `descriptionElementTypes=figure` adds an AI description to every figure (figures have no OCR text)
# MAGIC - `imageOutputPath` saves page images and fills `pages[].image_uri`

# COMMAND ----------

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
# MAGIC CREATE OR REPLACE TEMP VIEW _research_chunks_ga AS
# MAGIC SELECT sha2(concat(source_path, '#', chunk_index), 256) AS chunk_id,
# MAGIC        chunk_to_embed, chunk_to_retrieve, source_path, chunk_index,
# MAGIC        map('section', section, 'kind', kind, 'element_ids', element_ids, 'page_id', page_id) AS metadata
# MAGIC FROM _research_chunks

# COMMAND ----------

write_table("research_chunks_ga", "_research_chunks_ga")   # in place: keeps the table id its Databricks AI Search index follows

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT regexp_extract(source_path, '[^/]+$', 0) AS paper, metadata['kind'] AS kind, count(*) AS chunks,
# MAGIC        round(avg(length(chunk_to_retrieve))) AS avg_chars, max(length(chunk_to_retrieve)) AS max_chars
# MAGIC FROM research_chunks_ga GROUP BY ALL ORDER BY paper, kind

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Index + search

# COMMAND ----------

INDEX = f"{FQ}.research_chunks_ga_index"
ensure_delta_sync_index(INDEX, f"{FQ}.research_chunks_ga", primary_key="chunk_id",
                        columns_to_sync=["chunk_to_retrieve", "source_path", "chunk_index"],
                        embedding_source_column="chunk_to_embed")
wait_for_index(INDEX, spark.table("research_chunks_ga").count())

# COMMAND ----------

for q in ["How many tokens was LLaMA-65B trained on?",
          "What is chain-of-thought prompting?",
          "Which table shows results on the GSM8K benchmark?"]:
    hits = vs_search(INDEX, ["source_path", "chunk_to_retrieve"], query_text=q, k=3)
    print(f"\nQ: {q}")
    display(pd.DataFrame([{"score": round(h["score"], 4), "paper": h["source_path"].rsplit("/", 1)[-1],
                           "chunk": h["chunk_to_retrieve"][:300]} for h in hits]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional - page image with element boxes
# MAGIC Page images were saved by `imageOutputPath`; boxes are in the same pixel space.

# COMMAND ----------

import json
from PIL import Image, ImageDraw

PAGE = 2   # 0-based
row = spark.sql(f"""SELECT r.file_path, p.value:image_uri::STRING AS uri
                    FROM research_parsed_raw r, LATERAL variant_explode(r.parsed:document.pages) p
                    WHERE r.file_path LIKE '%2302.13971%' AND p.value:id::INT = {PAGE}""").first()
img = Image.open(row["uri"].replace("dbfs:", "")).convert("RGB")
draw = ImageDraw.Draw(img, "RGBA")
COLORS = {"table": (255, 80, 80, 70), "figure": (80, 200, 80, 70), "section_header": (255, 165, 0, 80)}
for r in spark.sql(f"SELECT element_type, bbox::STRING b FROM research_parsed WHERE file_path = '{row['file_path']}'").collect():
    for bb in json.loads(r["b"] or "[]"):
        if bb.get("page_id") == PAGE:
            c = COLORS.get(r["element_type"], (80, 80, 255, 40))
            draw.rectangle(bb["coord"], fill=c, outline=c[:3] + (220,), width=2)
display(img)
