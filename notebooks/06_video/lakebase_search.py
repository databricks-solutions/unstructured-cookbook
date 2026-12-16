# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Video (Lakebase Search)
# MAGIC
# MAGIC MP4 -> keyframes (OpenCV) -> **CLIP** image embeddings -> **scene detection** from embedding similarity ->
# MAGIC **one cheap caption per scene** (not per frame) -> **Lakebase Search** (`lakebase_ann` on the 768-dim CLIP vectors,
# MAGIC `lakebase_bm25` on the captions) -> text-to-frame search with timestamps. Steps 1-4 are identical to the `ai_search`
# MAGIC notebook and share its tables.
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | Keyframes every `FRAME_INTERVAL` frames (once) | volume `video_frames`, table `video_clips` |
# MAGIC | CLIP image embeddings (incremental) | `video_frame_embeddings` |
# MAGIC | Scene cut when consecutive-frame similarity < `SCENE_SIM` | view `video_scenes` |
# MAGIC | Caption the middle frame of each scene (incremental) | `video_scene_captions` |
# MAGIC | Chunks (1 frame = 1 chunk, scene caption as text) | `video_chunks_lakebase` |
# MAGIC | Load into Postgres, then index | Postgres `unstructured_cookbook.video_chunks` |
# MAGIC | Search: vector, BM25, hybrid | |
# MAGIC
# MAGIC **Prerequisite:** a Lakebase project (`lakebase_project` widget) with **Settings > Lakebase Search** enabled.
# MAGIC Enabling it restarts the project's computes and cannot be undone. GA features only.
# MAGIC Run after the `ai_search` notebook, not at the same time (shared tables).
# MAGIC
# MAGIC **Cost:** on the sample video, 21 scenes means 21 caption calls instead of 82 (one per frame), and the
# MAGIC caption model is `databricks-gemini-3-1-flash-lite`. CLIP runs on our own `GPU_SMALL` endpoint
# MAGIC (`model_setup/clip_model.py`), which also embeds the search text, so no local torch is needed at query time.
# MAGIC
# MAGIC Data: "Breakfast Pals" (1939), Prelinger Archives, public domain. See `DATA_SOURCES.md`.

# COMMAND ----------

# MAGIC %pip install opencv-python-headless "psycopg[binary]" --quiet

# COMMAND ----------

# MAGIC %run ../_config

# COMMAND ----------

import os, base64
import cv2
from pyspark.sql import functions as F

SRC = f"{VOL}/video_clips_sample"
FRAMES = f"{VOL}/video_frames"
FRAME_INTERVAL = 30     # keep every 30th frame (~1 per second at 30 fps)
SCENE_SIM = 0.85        # cosine below this between consecutive keyframes = new scene
spark.sql(f"CREATE VOLUME IF NOT EXISTS {FQ}.video_frames")
videos = [os.path.join(SRC, f) for f in os.listdir(SRC) if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))]
meta = []
for v in videos:
    cap = cv2.VideoCapture(v)
    meta.append((os.path.basename(v).rsplit(".", 1)[0], v, float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
    cap.release()
spark.createDataFrame(meta, "video_id STRING, video_path STRING, fps DOUBLE, n_frames INT").createOrReplaceTempView("video_meta")
display(spark.table("video_meta"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Keyframes (once)
# MAGIC Driver-side OpenCV is fine for a few videos; for hundreds, move `extract()` into `mapInPandas`.

# COMMAND ----------

def extract(path):
    vid = os.path.basename(path).rsplit(".", 1)[0]
    out = os.path.join(FRAMES, vid); os.makedirs(out, exist_ok=True)
    cap, i, n = cv2.VideoCapture(path), 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % FRAME_INTERVAL == 0:
            cv2.imwrite(os.path.join(out, f"frame_{i:06d}.jpg"), frame); n += 1
        i += 1
    cap.release()
    return n


if not spark.catalog.tableExists("video_clips"):
    for v in videos:
        print(os.path.basename(v), extract(v), "frames")
    b64 = F.udf(lambda b: base64.b64encode(b).decode(), "string")
    (spark.read.format("binaryFile").option("pathGlobFilter", "*.jpg").option("recursiveFileLookup", "true").load(FRAMES)
     .withColumn("video_id", F.regexp_extract("path", r"/([^/]+)/frame_\d+\.jpg$", 1))
     .withColumn("frame_num", F.regexp_extract("path", r"frame_(\d+)\.jpg$", 1).cast("int"))
     .withColumn("frame_id", F.concat_ws("::", "video_id", F.col("frame_num").cast("string")))
     .select("path", "video_id", "frame_num", F.col("path").alias("frame_path"),
             b64("content").alias("model_input"), "frame_id")
     .write.saveAsTable("video_clips"))
spark.sql("SELECT video_id, count(*) AS keyframes FROM video_clips GROUP BY ALL").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - CLIP image embeddings (new frames only)

# COMMAND ----------

spark.sql("""CREATE TABLE IF NOT EXISTS video_frame_embeddings
             (frame_id STRING, video_id STRING, frame_num INT, embedding ARRAY<FLOAT>)""")
spark.sql(f"""
INSERT INTO video_frame_embeddings
SELECT c.frame_id, c.video_id, c.frame_num,
       CAST(ai_query('{CLIP_ENDPOINT}', named_struct('model_input', c.model_input), returnType => 'ARRAY<DOUBLE>') AS ARRAY<FLOAT>)
FROM video_clips c LEFT ANTI JOIN video_frame_embeddings e USING (frame_id)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Scene detection from the embeddings we already have
# MAGIC Consecutive keyframes of the same shot are near-duplicates in CLIP space (cosine well above `SCENE_SIM` = 0.85); a cut drops it sharply.
# MAGIC A running sum of "is new scene" flags gives `scene_id`, at zero extra model cost.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TEMP VIEW video_scenes AS
WITH s AS (
  SELECT *, vector_cosine_similarity(embedding, lag(embedding) OVER (PARTITION BY video_id ORDER BY frame_num)) AS sim_prev
  FROM video_frame_embeddings
)
SELECT *, sum(CASE WHEN sim_prev IS NULL OR sim_prev < {SCENE_SIM} THEN 1 ELSE 0 END)
            OVER (PARTITION BY video_id ORDER BY frame_num) AS scene_id
FROM s
""")
spark.sql("""SELECT video_id, count(DISTINCT scene_id) AS scenes, count(*) AS keyframes
             FROM video_scenes GROUP BY ALL""").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Caption one frame per scene (new frames only)
# MAGIC The middle keyframe of each scene goes to the cheapest image-capable model through `ai_query(..., files => ...)`.

# COMMAND ----------

spark.sql("CREATE TABLE IF NOT EXISTS video_scene_captions (frame_id STRING, caption STRING, model STRING, captioned_at TIMESTAMP)")
spark.sql(f"""
INSERT INTO video_scene_captions
WITH rep AS (
  SELECT video_id, scene_id, element_at(array_sort(collect_list(frame_num)), CAST(ceil(count(*) / 2.0) AS INT)) AS frame_num
  FROM video_scenes GROUP BY ALL
)
SELECT c.frame_id,
       ai_query('{CAPTION_ENDPOINT}',
                'Describe this video frame in 2 sentences for search indexing: main subjects, action, setting, notable objects.',
                files => unbase64(c.model_input)),
       '{CAPTION_ENDPOINT}', current_timestamp()
FROM rep JOIN video_clips c USING (video_id, frame_num)
LEFT ANTI JOIN video_scene_captions sc ON sc.frame_id = c.frame_id
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4b - Embed each scene caption with CLIP (text mode, new captions only)
# MAGIC Same CLIP endpoint and the same 768-dim space as the frames, so a caption array can be added to its frames'
# MAGIC image arrays (Step 5). CLIP reads up to 77 tokens; our captions are about 55.

# COMMAND ----------

spark.sql("CREATE TABLE IF NOT EXISTS video_caption_embeddings (frame_id STRING, embedding ARRAY<FLOAT>, embedded_at TIMESTAMP)")
spark.sql(f"""
INSERT INTO video_caption_embeddings
SELECT sc.frame_id,
       CAST(ai_query('{CLIP_ENDPOINT}', named_struct('text', sc.caption), returnType => 'ARRAY<DOUBLE>') AS ARRAY<FLOAT>),
       current_timestamp()
FROM video_scene_captions sc LEFT ANTI JOIN video_caption_embeddings ce USING (frame_id)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Chunks: one keyframe = one chunk
# MAGIC Each frame's array = its CLIP image array + its scene caption's CLIP text array, re-normalized to length 1,
# MAGIC so a search matches what the frame shows and what the caption says. The caption is also the text shown.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE video_chunks_lakebase AS
WITH cap AS (
  SELECT s.video_id, s.scene_id, max(sc.caption) AS caption, max_by(ce.embedding, sc.frame_id) AS cap_emb
  FROM video_scenes s JOIN video_scene_captions sc USING (frame_id)
  LEFT JOIN video_caption_embeddings ce USING (frame_id) GROUP BY ALL
),
combined AS (   -- image array + caption array (both CLIP); frames without a caption keep the image array
  SELECT s.frame_id, CASE WHEN cap.cap_emb IS NULL THEN s.embedding
                          ELSE zip_with(s.embedding, cap.cap_emb, (a, b) -> a + b) END AS v
  FROM video_scenes s LEFT JOIN cap ON cap.video_id = s.video_id AND cap.scene_id = s.scene_id
)
SELECT sha2(s.frame_id, 256)                                    AS chunk_id,
       c.frame_path                                             AS chunk_to_embed,
       concat('[', s.video_id, ' @ ', format_number(s.frame_num / m.fps, 1), ' s, scene ', s.scene_id, '] ', cap.caption)
                                                                AS chunk_to_retrieve,
       m.video_path                                             AS source_path,
       s.frame_num                                              AS chunk_index,
       map('modality', 'image', 'video_id', s.video_id, 'scene_id', CAST(s.scene_id AS STRING),
           'timestamp_s', CAST(round(s.frame_num / m.fps, 2) AS STRING), 'frame_path', c.frame_path) AS metadata,
       CAST(transform(cb.v, x -> x / sqrt(aggregate(cb.v, 0D, (acc, y) -> acc + y * y))) AS ARRAY<FLOAT>) AS embedding
FROM video_scenes s
JOIN combined cb USING (frame_id)
JOIN video_clips c USING (frame_id)
JOIN video_meta m ON m.video_id = s.video_id
LEFT JOIN cap ON cap.video_id = s.video_id AND cap.scene_id = s.scene_id
""")
spark.sql("SELECT chunk_index AS frame, chunk_to_retrieve FROM video_chunks_lakebase ORDER BY chunk_index LIMIT 8").display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - Load into Postgres, then index
# MAGIC Plain Postgres DDL: a `VECTOR(768)` column for `lakebase_ann`, and a generated `tsvector` column on `chunk_to_retrieve` for
# MAGIC `lakebase_bm25` (it stays in step with every write). Load first, index second: BM25 computes its corpus statistics
# MAGIC when the index is built. The table is rebuilt on every run.

# COMMAND ----------

LB = lb_connect()
TABLE = "video_chunks"
pg(f"DROP TABLE IF EXISTS {TABLE}")
pg(f"""
CREATE TABLE {TABLE} (
  chunk_id          TEXT PRIMARY KEY,
  chunk_to_embed    TEXT,
  chunk_to_retrieve TEXT,
  source_path       TEXT,
  chunk_index       INT,
  metadata          JSONB,
  embedding         VECTOR({CLIP_DIM}),
  chunk_tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('{TS_CONFIG}', chunk_to_retrieve)) STORED
)""")
copy_to_lakebase(TABLE, spark.table("video_chunks_lakebase"))

# COMMAND ----------

pg(f"CREATE INDEX {TABLE}_ann ON {TABLE} USING lakebase_ann (embedding vector_cosine_ops)")
pg(f"CREATE INDEX {TABLE}_bm25 ON {TABLE} USING lakebase_bm25 (chunk_tsv)")
pg(f"ANALYZE {TABLE}")
display(pg("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s", (LB_SCHEMA, TABLE)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7 - Search: vector, BM25 and hybrid
# MAGIC `lb_search` in `_config` runs one Postgres query per mode:
# MAGIC - **vector**: `ORDER BY embedding <=> query_vector` (cosine distance, lower = closer)
# MAGIC - **bm25**: `chunk_tsv <@> to_bm25query(...)` (BM25, lower = more relevant)
# MAGIC - **hybrid**: Reciprocal Rank Fusion of both (higher = better). The per-leg limit, the RRF constant and any
# MAGIC   per-leg weights are plain SQL you can change.

# COMMAND ----------

for q in ["a cartoon box of cereal", "a chef lifting a giant salt shaker", "title card"]:
    qv = embed_with(CLIP_ENDPOINT, "text", q)   # same CLIP model as the frames, text mode
    hits = pd.concat([lb_search(TABLE, q, qv, mode=m) for m in ("vector", "bm25", "hybrid")])
    print(f"\nQ: {q}")
    display(hits.assign(frame=hits.chunk_index, result=hits.chunk_to_retrieve.str[:200])
                [["mode", "rank", "score", "frame", "result"]])

# COMMAND ----------

from PIL import Image
q = "a chef lifting a giant salt shaker"
top = lb_search(TABLE, q, embed_with(CLIP_ENDPOINT, "text", q), mode="hybrid", k=1)
display(Image.open(top.chunk_to_embed[0].replace("dbfs:", "")))

# COMMAND ----------

LB.close()
