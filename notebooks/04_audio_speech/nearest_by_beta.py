# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Speech audio (with Beta features)
# MAGIC
# MAGIC WAV -> **`ai_transcribe` (Beta)** (timestamps + speaker ids, no endpoint to manage) -> **coverage check** ->
# MAGIC time-window chunks -> embeddings with `ai_query` -> **vector optimization (Beta)** -> `APPROX NEAREST`.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Transcribe new files only (incremental) | `speech_transcribe_raw` |
# MAGIC | Coverage check (finds silently dropped speech) | query below |
# MAGIC | Chunk by `WINDOW_S`-second windows of segments | `speech_chunks_beta` (row tracking on) |
# MAGIC | Vector index + search | `speech_chunks_beta_idx`, `speech_queries_beta` |
# MAGIC
# MAGIC **Preview flag:** *AI Transcribe*. Limits: MP3/WAV/FLAC/Opus/M4A, English + Spanish, 1 h / 512 MB per call, no video.
# MAGIC Measured 2026-11-26: 4-14 s per clip, 9.4% WER vs Whisper (verbatim style keeps "um/uh"), and **deterministic
# MAGIC dropped spans** (14 s missing in one clip). Always run the coverage check.
# MAGIC
# MAGIC Data: 5 recordings, all commercially usable (AMI meetings CC BY 4.0 with 2-4 speakers, VOA Learning English public
# MAGIC domain, a Spanish LibriVox fable, public domain); details in `_manifest_speech.json` and `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import json
import pandas as pd

SRC = f"{VOL}/speech_samples"
WINDOW_S = 45          # seconds of speech per chunk
GAP_FLAG_S = 3.0       # untranscribed gaps longer than this are reported
# Spark skips files starting with "_", so read the small manifest with Python
manifest = pd.DataFrame(json.load(open(f"{SRC}/_manifest_speech.json")))
spark.createDataFrame(manifest[["file", "title", "language", "kind", "license", "url"]]).createOrReplaceTempView("speech_manifest")
display(manifest[["file", "title", "language", "kind", "license"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - `ai_transcribe` (only files not transcribed yet)
# MAGIC No downsampling needed: it takes the raw file bytes (`BINARY`) and returns a VARIANT with
# MAGIC `response.segments[] {start, end, speaker_id, text}` and `response.duration_seconds`.

# COMMAND ----------

spark.sql("""CREATE TABLE IF NOT EXISTS speech_transcribe_raw
             (file_path STRING, transcript VARIANT, transcribed_at TIMESTAMP)""")
# a recording whose transcription failed is retried on the next run, not skipped forever
spark.sql("DELETE FROM speech_transcribe_raw WHERE transcript:error_message::STRING IS NOT NULL")
spark.sql(f"""
INSERT INTO speech_transcribe_raw
SELECT f.path, ai_transcribe(f.content), current_timestamp()
FROM read_files('{SRC}', format => 'binaryFile', pathGlobFilter => '*.wav') f
LEFT ANTI JOIN speech_transcribe_raw t ON t.file_path = f.path
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW speech_segments AS
# MAGIC SELECT t.file_path,
# MAGIC        m.title AS recording, m.language,
# MAGIC        t.transcript:response.duration_seconds::DOUBLE AS duration_s,
# MAGIC        s.pos                                          AS seg_index,
# MAGIC        s.value:start::DOUBLE                          AS start_s,
# MAGIC        s.value:end::DOUBLE                            AS end_s,
# MAGIC        s.value:speaker_id::STRING                     AS speaker_id,
# MAGIC        s.value:text::STRING                           AS text
# MAGIC FROM speech_transcribe_raw t
# MAGIC JOIN speech_manifest m ON regexp_extract(t.file_path, '[^/]+$', 0) = m.file,
# MAGIC LATERAL variant_explode(t.transcript:response.segments) AS s
# MAGIC WHERE t.transcript:error_message::STRING IS NULL   -- VARIANT null is not SQL NULL until cast

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Coverage check
# MAGIC `coverage` = transcribed seconds / audio seconds. A gap longer than a few seconds inside speech usually means
# MAGIC `ai_transcribe` skipped it. Re-route low-coverage files to the GA Whisper path, or flag them.

# COMMAND ----------

spark.sql(f"""
WITH s AS (
  SELECT *, lag(end_s, 1, 0D) OVER (PARTITION BY file_path ORDER BY start_s) AS prev_end
  FROM speech_segments
)
SELECT recording, round(max(duration_s), 1) AS duration_s, count(*) AS segments,
       count(DISTINCT speaker_id) AS speakers,
       round(sum(end_s - start_s) / max(duration_s), 2) AS coverage,
       collect_list(CASE WHEN start_s - prev_end > {GAP_FLAG_S}
                         THEN concat(round(prev_end, 1), '-', round(start_s, 1), ' s') END) AS long_gaps,
       count_if(speaker_id IS NULL) AS segments_without_speaker
FROM s GROUP BY recording ORDER BY coverage
""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Time-window chunks
# MAGIC Segments are grouped into `WINDOW_S`-second windows. Each chunk keeps `start_s` / `end_s`, so a search hit
# MAGIC can jump straight to that moment in the audio.

# COMMAND ----------

drop_vector_index("speech_chunks_beta_idx")
spark.sql(f"""
CREATE OR REPLACE TABLE speech_chunks_beta TBLPROPERTIES ('delta.enableRowTracking' = 'true') AS
WITH w AS (
  SELECT file_path, recording, language, CAST(floor(start_s / {WINDOW_S}) AS INT) AS chunk_index,
         min(start_s) AS start_s, max(end_s) AS end_s,
         array_join(transform(sort_array(collect_list(struct(seg_index, text))), x -> x.text), ' ') AS text,
         array_join(array_distinct(collect_list(speaker_id)), ',') AS speaker_ids
  FROM speech_segments GROUP BY ALL
)
SELECT sha2(concat(file_path, '#', chunk_index), 256) AS chunk_id,
       concat('[Recording: ', recording, '] ', text)  AS chunk_to_embed,
       text                                           AS chunk_to_retrieve,
       file_path                                      AS source_path,
       chunk_index,
       map('recording', recording, 'language', language, 'start_s', CAST(round(start_s, 1) AS STRING),
           'end_s', CAST(round(end_s, 1) AS STRING), 'speaker_ids', speaker_ids) AS metadata,
       CAST(ai_query('{TEXT_EMBED_ENDPOINT}', concat('[Recording: ', recording, '] ', text)) AS ARRAY<FLOAT>) AS embedding
FROM w
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT metadata['recording'] AS recording, chunk_index, metadata['start_s'] AS start_s, metadata['end_s'] AS end_s,
# MAGIC        metadata['speaker_ids'] AS speakers,
# MAGIC        left(chunk_to_retrieve, 140) AS preview
# MAGIC FROM speech_chunks_beta ORDER BY recording, chunk_index LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Vector index + search

# COMMAND ----------

create_vector_index("speech_chunks_beta_idx", "speech_chunks_beta")
write_queries_table("speech_queries_beta",
                    ["Who invented the television?",
                     "When did the Wright brothers first fly?",
                     "What are they designing in the meeting?",
                     "¿Por qué la zorra no comió las uvas?"],
                    embed_sql=f"ai_query('{TEXT_EMBED_ENDPOINT}', query_text)")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT q.query_text, c.metadata['recording'] AS recording,
# MAGIC        concat(c.metadata['start_s'], '-', c.metadata['end_s'], ' s')  AS at,
# MAGIC        round(vector_cosine_similarity(q.embedding, c.embedding), 4)   AS score,
# MAGIC        left(c.chunk_to_retrieve, 200)                                 AS chunk
# MAGIC FROM speech_queries_beta q
# MAGIC INNER JOIN speech_chunks_beta c
# MAGIC   APPROX NEAREST 3 BY SIMILARITY vector_cosine_similarity(q.embedding, c.embedding)
# MAGIC ORDER BY q.qid, score DESC
