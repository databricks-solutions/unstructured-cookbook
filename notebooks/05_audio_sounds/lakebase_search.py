# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Non-speech audio / sound effects (Lakebase Search)
# MAGIC
# MAGIC Audio -> **CLAP** embeddings (`clap_embedding_endpoint`) -> **zero-shot labels** against the 200-class FSD50K
# MAGIC vocabulary -> **Lakebase Search** (`lakebase_ann` on the 512-dim CLAP vectors, `lakebase_bm25` on the labels) ->
# MAGIC **text-to-audio search**. Steps 1-3 are identical to the `ai_search` notebook and share its tables.
# MAGIC No LLM calls: one small GPU model does labelling and search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Embed each clip once (incremental) | `sound_embeddings` |
# MAGIC | Embed the label vocabulary once | `sound_label_vocab` |
# MAGIC | Zero-shot top-3 labels + accuracy vs ground truth | view `sound_predictions` |
# MAGIC | Chunks (1 clip = 1 chunk) | `sound_chunks_lakebase` |
# MAGIC | Load into Postgres, then index | Postgres `unstructured_cookbook.sound_chunks` |
# MAGIC | Search: vector, BM25, hybrid | |
# MAGIC
# MAGIC **Prerequisite:** a Lakebase project (`lakebase_project` widget) with **Settings > Lakebase Search** enabled.
# MAGIC Enabling it restarts the project's computes and cannot be undone. GA features only.
# MAGIC Run after the `ai_search` notebook, not at the same time (shared tables).
# MAGIC
# MAGIC **Model:** `laion/clap-htsat-unfused` (Apache-2.0), served by `model_setup/clap_model.py` on `GPU_SMALL`.
# MAGIC Data: 20 FSD50K clips (14 CC0, 6 CC-BY; attribution in `_manifest_fsd50k.json`). See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install "psycopg[binary]" --quiet

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

SRC = f"{VOL}/sound_effects"
import json
import pandas as pd
# Spark treats files starting with "_" as hidden, so read the small metadata files with plain Python
manifest = pd.DataFrame(json.load(open(f"{SRC}/_manifest_fsd50k.json")))
spark.createDataFrame(manifest[["file", "label", "labels", "mids", "license", "title", "uploader", "freesound_url"]]) \
     .createOrReplaceTempView("sound_manifest")
display(spark.sql("SELECT file, label, license, uploader, title FROM sound_manifest ORDER BY label"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Embed audio with CLAP (new files only)
# MAGIC `ai_query` sends `base64(content)` to the custom endpoint; it returns a 512-dim L2-normalized vector.

# COMMAND ----------

spark.sql("CREATE TABLE IF NOT EXISTS sound_embeddings (source_path STRING, embedding ARRAY<FLOAT>, embedded_at TIMESTAMP)")
spark.sql(f"""
INSERT INTO sound_embeddings
SELECT f.path,
       CAST(ai_query('{CLAP_ENDPOINT}', named_struct('audio_b64', base64(f.content)), returnType => 'ARRAY<DOUBLE>') AS ARRAY<FLOAT>),
       current_timestamp()
FROM read_files('{SRC}', format => 'binaryFile', pathGlobFilter => '*.wav') f
LEFT ANTI JOIN sound_embeddings e ON e.source_path = f.path
""")
spark.sql("SELECT count(*) AS clips, max(size(embedding)) AS dim FROM sound_embeddings").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Zero-shot labels
# MAGIC Embed each label as text ("the sound of a dog barking" style), then pick the labels closest to each clip.
# MAGIC Swap in your own label list (AudioSet's 527 classes, product-specific sounds, ...) with no training.

# COMMAND ----------

vocab = pd.read_csv(f"{SRC}/_fsd50k_vocabulary.csv", header=None, names=["idx", "label", "mid"])
spark.createDataFrame(vocab).createOrReplaceTempView("_vocab")
spark.sql(f"""
CREATE TABLE IF NOT EXISTS sound_label_vocab AS
SELECT label, mid, prompt,
       CAST(ai_query('{CLAP_ENDPOINT}', named_struct('text', prompt), returnType => 'ARRAY<DOUBLE>') AS ARRAY<FLOAT>) AS embedding
FROM (SELECT label, mid, concat('the sound of ', lower(replace(replace(label, '_and_', ' and '), '_', ' '))) AS prompt FROM _vocab)
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW sound_predictions AS
# MAGIC WITH s AS (
# MAGIC   SELECT e.source_path, v.label, vector_cosine_similarity(e.embedding, v.embedding) AS sim,
# MAGIC          row_number() OVER (PARTITION BY e.source_path ORDER BY vector_cosine_similarity(e.embedding, v.embedding) DESC) AS rk
# MAGIC   FROM sound_embeddings e CROSS JOIN sound_label_vocab v
# MAGIC )
# MAGIC SELECT source_path,
# MAGIC        max(CASE WHEN rk = 1 THEN label END)                                                        AS top1,
# MAGIC        round(max(CASE WHEN rk = 1 THEN sim END), 3)                                                AS top1_sim,
# MAGIC        transform(array_sort(collect_list(CASE WHEN rk <= 3 THEN struct(rk, label) END)), x -> x.label) AS top3
# MAGIC FROM s GROUP BY source_path

# COMMAND ----------

# MAGIC %md
# MAGIC Accuracy against FSD50K ground truth. FSD50K labels are hierarchical (e.g. `Bark, Dog, Domestic_animals_and_pets,
# MAGIC Animal`), so a prediction counts when it is anywhere on the clip's label path.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT m.label AS truth, p.top1, p.top1_sim, p.top3,
# MAGIC        array_contains(split(m.labels, ','), p.top1)                       AS top1_ok,
# MAGIC        exists(p.top3, l -> array_contains(split(m.labels, ','), l))        AS top3_ok
# MAGIC FROM sound_predictions p JOIN sound_manifest m ON regexp_extract(p.source_path, '[^/]+$', 0) = m.file
# MAGIC ORDER BY top1_ok, truth

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT round(avg(CAST(array_contains(split(m.labels, ','), p.top1) AS INT)), 2)                 AS top1_accuracy,
# MAGIC        round(avg(CAST(exists(p.top3, l -> array_contains(split(m.labels, ','), l)) AS INT)), 2)  AS top3_accuracy,
# MAGIC        count(*) AS clips, (SELECT count(*) FROM sound_label_vocab) AS candidate_labels
# MAGIC FROM sound_predictions p JOIN sound_manifest m ON regexp_extract(p.source_path, '[^/]+$', 0) = m.file

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Chunks: one clip = one chunk
# MAGIC The audio itself is what gets embedded (`chunk_to_embed` points at the file); the predicted labels and the
# MAGIC Freesound title are the text a user sees.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _sound_chunks_v AS
# MAGIC SELECT sha2(e.source_path, 256)                                         AS chunk_id,
# MAGIC        e.source_path                                                     AS chunk_to_embed,
# MAGIC        concat('[Sound: ', array_join(p.top3, ', '), '] ', m.title)       AS chunk_to_retrieve,
# MAGIC        e.source_path, 0                                                  AS chunk_index,
# MAGIC        map('modality', 'audio', 'top1', p.top1, 'top3', array_join(p.top3, ','),
# MAGIC            'ground_truth', m.label, 'license', m.license, 'uploader', m.uploader,
# MAGIC            'freesound_url', m.freesound_url)                             AS metadata,
# MAGIC        e.embedding
# MAGIC FROM sound_embeddings e
# MAGIC JOIN sound_predictions p USING (source_path)
# MAGIC LEFT JOIN sound_manifest m ON regexp_extract(e.source_path, '[^/]+$', 0) = m.file

# COMMAND ----------

spark.sql("CREATE OR REPLACE TABLE sound_chunks_lakebase AS SELECT * FROM _sound_chunks_v")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Load into Postgres, then index
# MAGIC Plain Postgres DDL: a `VECTOR(512)` column for `lakebase_ann`, and a generated `tsvector` column on `chunk_to_retrieve` for
# MAGIC `lakebase_bm25` (it stays in step with every write). Load first, index second: BM25 computes its corpus statistics
# MAGIC when the index is built. The table is rebuilt on every run.

# COMMAND ----------

LB = lb_connect()
TABLE = "sound_chunks"
pg(f"DROP TABLE IF EXISTS {TABLE}")
pg(f"""
CREATE TABLE {TABLE} (
  chunk_id          TEXT PRIMARY KEY,
  chunk_to_embed    TEXT,
  chunk_to_retrieve TEXT,
  source_path       TEXT,
  chunk_index       INT,
  metadata          JSONB,
  embedding         VECTOR({CLAP_DIM}),
  chunk_tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('{TS_CONFIG}', chunk_to_retrieve)) STORED
)""")
copy_to_lakebase(TABLE, spark.table("sound_chunks_lakebase"))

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

for q in ["a dog barking angrily", "glass breaking", "rain falling on a roof", "a crowd of people clapping"]:
    qv = embed_with(CLAP_ENDPOINT, "text", q)   # same CLAP model as the clips, text mode
    hits = pd.concat([lb_search(TABLE, q, qv, mode=m) for m in ("vector", "bm25", "hybrid")])
    print(f"\nQ: {q}")
    display(hits.assign(file=hits.source_path.str.rsplit("/", n=1).str[-1], labels=hits.chunk_to_retrieve.str[:150])
                [["mode", "rank", "score", "file", "labels"]])

# COMMAND ----------

from IPython.display import Audio
top = lb_search(TABLE, "glass breaking", embed_with(CLAP_ENDPOINT, "text", "glass breaking"), mode="vector", k=1)
display(Audio(filename=top.source_path[0].replace("dbfs:", "")))

# COMMAND ----------

LB.close()
