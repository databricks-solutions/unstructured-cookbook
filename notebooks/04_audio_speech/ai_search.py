# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Speech audio (GA features only)
# MAGIC
# MAGIC Audio -> 16 kHz mono **30 s pieces** -> **Whisper Large v3** serving endpoint via `ai_query` -> one chunk per piece
# MAGIC (with start / end time) -> Databricks AI Search (managed embeddings) -> search.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Cut each file into `PIECE_S` pieces and transcribe new ones only (incremental) | `speech_whisper_raw` |
# MAGIC | Chunks: one piece = one chunk, recording title as context | `speech_chunks_ga` |
# MAGIC | Index + search | `speech_chunks_ga_index` |
# MAGIC
# MAGIC **Why 30 s pieces:** 30 s is Whisper's native window, so each piece is one model pass, every chunk keeps its start / end
# MAGIC time, and requests stay small (`ai_query` caps a request at 16 MB).
# MAGIC
# MAGIC **Endpoint:** `whisper_large_v3` is our own Whisper Large v3 (Apache-2.0) from `model_setup/whisper_model.py`, fp16 on
# MAGIC `GPU_SMALL` (T4): ~5 s for a 34 s clip. It refuses to start without a GPU. We don't use `system.ai.whisper_large_v3`
# MAGIC because endpoints created from it in Nov 2026 silently ran on CPU (~80 s for the same clip).
# MAGIC
# MAGIC Data: 5 recordings, all commercially usable (AMI meetings CC BY 4.0, VOA Learning English public domain, LibriVox
# MAGIC public domain); details in `_manifest_speech.json` and `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install soundfile --quiet

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import io, json
import numpy as np
import pandas as pd
import soundfile as sf

SRC = f"{VOL}/speech_samples"
PIECE_S = 30
# Spark skips files starting with "_", so read the small manifest with Python
manifest = pd.DataFrame(json.load(open(f"{SRC}/_manifest_speech.json")))
spark.createDataFrame(manifest[["file", "title", "language", "kind", "license", "url"]]).createOrReplaceTempView("speech_manifest")
display(manifest[["file", "title", "language", "kind", "license"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Cut into 30 s pieces and transcribe (files not done yet)

# COMMAND ----------

def pieces(b: bytes):
    """Yield (index, start_s, end_s, 16 kHz mono WAV bytes) for each PIECE_S window."""
    y, sr = sf.read(io.BytesIO(b), always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * 16000 / sr)), np.arange(len(y)), y)
    step = PIECE_S * 16000
    for i, s in enumerate(range(0, len(y), step)):
        seg = y[s:s + step]
        if len(seg) < 16000:          # skip a trailing piece shorter than 1 s
            continue
        out = io.BytesIO()
        sf.write(out, seg.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
        yield i, s / 16000, (s + len(seg)) / 16000, out.getvalue()


spark.sql("""CREATE TABLE IF NOT EXISTS speech_whisper_raw
             (file_path STRING, piece_index INT, start_s DOUBLE, end_s DOUBLE, text STRING, transcribed_at TIMESTAMP)""")
done = {r[0] for r in spark.table("speech_whisper_raw").select("file_path").distinct().collect()}
todo = [r for r in spark.read.format("binaryFile").option("pathGlobFilter", "*.wav").load(SRC).collect() if r.path not in done]
print(f"{len(todo)} new file(s), {len(done)} already transcribed")

if todo:
    rows = [(r.path, i, st, en, wav) for r in todo for i, st, en, wav in pieces(bytes(r.content))]
    spark.createDataFrame(rows, "file_path STRING, piece_index INT, start_s DOUBLE, end_s DOUBLE, content BINARY") \
         .createOrReplaceTempView("_pieces")
    spark.sql(f"""INSERT INTO speech_whisper_raw
                  SELECT file_path, piece_index, start_s, end_s,
                         ai_query('{WHISPER_ENDPOINT}', named_struct('audio', content), returnType => 'STRING'), current_timestamp()
                  FROM _pieces""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT m.title, count(*) AS pieces, round(max(w.end_s)) AS seconds, sum(size(split(w.text, ' '))) AS words
# MAGIC FROM speech_whisper_raw w JOIN speech_manifest m ON regexp_extract(w.file_path, '[^/]+$', 0) = m.file
# MAGIC GROUP BY ALL ORDER BY m.title

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - Chunks: one 30 s piece = one chunk
# MAGIC The recording title is prepended to `chunk_to_embed`, and `start_s` / `end_s` let a search hit jump to that moment.
# MAGIC Whisper on this endpoint returns text only, so there are no speaker labels here (`04_audio_speech/nearest_by_beta` gets them from `ai_transcribe`).

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TEMP VIEW _speech_chunks_ga AS
# MAGIC SELECT sha2(concat(w.file_path, '#', w.piece_index), 256)  AS chunk_id,
# MAGIC        concat('[Recording: ', m.title, '] ', w.text)      AS chunk_to_embed,
# MAGIC        w.text                                             AS chunk_to_retrieve,
# MAGIC        w.file_path                                        AS source_path,
# MAGIC        w.piece_index                                      AS chunk_index,
# MAGIC        map('recording', m.title, 'language', m.language, 'license', m.license,
# MAGIC            'start_s', CAST(w.start_s AS STRING), 'end_s', CAST(round(w.end_s, 1) AS STRING)) AS metadata
# MAGIC FROM speech_whisper_raw w
# MAGIC JOIN speech_manifest m ON regexp_extract(w.file_path, '[^/]+$', 0) = m.file
# MAGIC WHERE length(trim(w.text)) > 0

# COMMAND ----------

write_table("speech_chunks_ga", "_speech_chunks_ga")   # in place: keeps the table id its Databricks AI Search index follows

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT metadata['recording'] AS recording, count(*) AS chunks FROM speech_chunks_ga GROUP BY ALL ORDER BY recording

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Index + search

# COMMAND ----------

INDEX = f"{FQ}.speech_chunks_ga_index"
ensure_delta_sync_index(INDEX, f"{FQ}.speech_chunks_ga", primary_key="chunk_id",
                        columns_to_sync=["chunk_to_retrieve", "source_path", "chunk_index"],
                        embedding_source_column="chunk_to_embed")
wait_for_index(INDEX, spark.table("speech_chunks_ga").count())

# COMMAND ----------

for q in ["Who invented the television?",
          "When did the Wright brothers first fly?",
          "What are they designing in the meeting?",
          "¿Por qué la zorra no comió las uvas?"]:
    hits = vs_search(INDEX, ["source_path", "chunk_to_retrieve"], query_text=q, k=3)
    print(f"\nQ: {q}")
    display(pd.DataFrame([{"score": round(h["score"], 4), "file": h["source_path"].rsplit("/", 1)[-1],
                           "chunk": h["chunk_to_retrieve"][:200]} for h in hits]))
