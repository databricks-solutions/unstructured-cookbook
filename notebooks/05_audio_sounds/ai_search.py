# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Non-speech audio / sound effects (GA features only)
# MAGIC
# MAGIC Audio -> **CLAP** embeddings (`clap_embedding_endpoint`) -> **zero-shot labels** against the 200-class FSD50K
# MAGIC vocabulary -> Databricks AI Search (self-managed 512-dim vectors) -> **text-to-audio search**.
# MAGIC No LLM calls: one small GPU model does labelling and search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Embed each clip once (incremental) | `sound_embeddings` |
# MAGIC | Embed the label vocabulary once | `sound_label_vocab` |
# MAGIC | Zero-shot top-3 labels + accuracy vs ground truth | view `sound_predictions` |
# MAGIC | Chunks (1 clip = 1 chunk) | `sound_chunks_ga` |
# MAGIC | Index + search | `sound_chunks_ga_index` |
# MAGIC
# MAGIC **Model:** `laion/clap-htsat-unfused` (Apache-2.0), served by `model_setup/clap_model.py` on `GPU_SMALL`.
# MAGIC It hears a ~10 s window per clip; for longer audio, cut it into windows first.
# MAGIC Data: 20 FSD50K clips (14 CC0, 6 CC-BY; attribution in `_manifest_fsd50k.json`). See `DATA_SOURCES.md`.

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
# MAGIC CREATE OR REPLACE TEMP VIEW _sound_chunks_ga AS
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

write_table("sound_chunks_ga", "_sound_chunks_ga")   # in place: keeps the table id its Databricks AI Search index follows

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Index (self-managed vectors) + text-to-audio search
# MAGIC The query text goes through the **same** CLAP endpoint in text mode, so query and clips share one space.

# COMMAND ----------

import pandas as pd

INDEX = f"{FQ}.sound_chunks_ga_index"
ensure_delta_sync_index(INDEX, f"{FQ}.sound_chunks_ga", primary_key="chunk_id",
                        columns_to_sync=["chunk_to_retrieve", "source_path"],
                        embedding_vector_column="embedding", embedding_dimension=512)
wait_for_index(INDEX, spark.table("sound_chunks_ga").count())

# COMMAND ----------

for q in ["a dog barking angrily", "glass breaking", "rain falling on a roof", "a crowd of people clapping"]:
    hits = vs_search(INDEX, ["source_path", "chunk_to_retrieve"], query_vector=embed_with(CLAP_ENDPOINT, "text", q),
                     k=3, query_type="ANN")
    print(f"\nQ: {q}")
    display(pd.DataFrame([{"score": round(h["score"], 4), "file": h["source_path"].rsplit("/", 1)[-1],
                           "labels": h["chunk_to_retrieve"][:150]} for h in hits]))

# COMMAND ----------

from IPython.display import Audio
top = vs_search(INDEX, ["source_path"], query_vector=embed_with(CLAP_ENDPOINT, "text", "glass breaking"), k=1, query_type="ANN")[0]
display(Audio(filename=top["source_path"].replace("dbfs:", "")))
