# Databricks notebook source
# MAGIC %md
# MAGIC # Shared config + search helpers (run via `%run ../_config`)
# MAGIC
# MAGIC Every recipe has its own folder (e.g. `01_pdf_w2/`) with two notebooks:
# MAGIC | Notebook | Uses |
# MAGIC |---|---|
# MAGIC | **`ga`** | GA features only: `ai_parse_document`, custom chunking, Whisper / CLIP / CLAP serving endpoints, **Databricks AI Search** |
# MAGIC | **`beta`** | swaps in Beta features: `ai_prep_search`, `ai_transcribe`, **vector optimization on UC managed tables** (`CREATE VECTOR INDEX` + `APPROX NEAREST`) |
# MAGIC
# MAGIC All chunk tables share one schema: `chunk_id, chunk_to_embed, chunk_to_retrieve, source_path, chunk_index, metadata MAP<STRING,STRING>`
# MAGIC (plus `embedding ARRAY<FLOAT>` when the vectors are computed by us rather than by Databricks AI Search).
# MAGIC Tables from `ga` end in `_ga`, from `beta` in `_beta`, so both notebooks can live in one schema.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "unstructured_data")
# Shared Databricks AI Search endpoint (`ga` notebooks). Any existing endpoint works; created if missing.
dbutils.widgets.text("vs_endpoint", "unstructured-cookbook")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VS_ENDPOINT = dbutils.widgets.get("vs_endpoint")
FQ = f"{CATALOG}.{SCHEMA}"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}"

# Models / endpoints
TEXT_EMBED_ENDPOINT = "databricks-qwen3-embedding-0-6b"   # 1024-dim, long context (gte-large-en truncates at 512 tokens)
TEXT_EMBED_DIM = 1024
CAPTION_ENDPOINT = "databricks-gemini-3-1-flash-lite"      # cheapest image-capable model; only used for video scene captions
WHISPER_ENDPOINT = "whisper_large_v3"                      # GA speech: model_setup/whisper_model.py (audio bytes -> text)
CLIP_ENDPOINT = "clip_embedding_endpoint"                  # model_setup/clip_model.py (image | text -> 768-dim)
CLAP_ENDPOINT = "clap_embedding_endpoint"                  # model_setup/clap_model.py (audio | text -> 512-dim)

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Using {FQ} | VS endpoint: {VS_ENDPOINT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## GA search helpers - Databricks AI Search (Delta Sync indexes)

# COMMAND ----------

import time
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceDoesNotExist

w = WorkspaceClient()
# Databricks AI Search via its REST API (/api/2.0/vector-search/...): stable across SDK versions on serverless.
_api = w.api_client.do


def ensure_vs_endpoint(name=None):
    name = name or VS_ENDPOINT
    try:
        _api("GET", f"/api/2.0/vector-search/endpoints/{name}")
    except (NotFound, ResourceDoesNotExist):
        print(f"Creating Databricks AI Search endpoint {name} (~5-10 min)...")
        _api("POST", "/api/2.0/vector-search/endpoints", body={"name": name, "endpoint_type": "STANDARD"})
        while _api("GET", f"/api/2.0/vector-search/endpoints/{name}")["endpoint_status"]["state"] != "ONLINE":
            time.sleep(30)
    return name


def ensure_delta_sync_index(index_name, source_table, primary_key, columns_to_sync,
                            embedding_source_column=None, embedding_vector_column=None, embedding_dimension=None):
    """Create a TRIGGERED Delta Sync index (managed or self-managed embeddings) or re-sync it if it exists."""
    ensure_vs_endpoint()
    props = {r["key"]: r["value"] for r in spark.sql(f"SHOW TBLPROPERTIES {source_table}").collect()}
    if props.get("delta.enableChangeDataFeed") != "true":   # only when needed: every ALTER is a new table commit
        spark.sql(f"ALTER TABLE {source_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    try:
        _api("GET", f"/api/2.0/vector-search/indexes/{index_name}")
        print(f"Index {index_name} exists - triggering sync")
        _api("POST", f"/api/2.0/vector-search/indexes/{index_name}/sync")
    except (NotFound, ResourceDoesNotExist):
        spec = {"source_table": source_table, "pipeline_type": "TRIGGERED", "columns_to_sync": columns_to_sync}
        if embedding_source_column:   # managed: Databricks AI Search embeds the text for us
            spec["embedding_source_columns"] = [{"name": embedding_source_column,
                                                 "embedding_model_endpoint_name": TEXT_EMBED_ENDPOINT}]
        if embedding_vector_column:   # self-managed: we computed the vectors (CLIP / CLAP)
            spec["embedding_vector_columns"] = [{"name": embedding_vector_column,
                                                 "embedding_dimension": embedding_dimension}]
        print(f"Creating index {index_name} on {VS_ENDPOINT}")
        _api("POST", "/api/2.0/vector-search/indexes",
             body={"name": index_name, "endpoint_name": VS_ENDPOINT, "primary_key": primary_key,
                   "index_type": "DELTA_SYNC", "delta_sync_index_spec": spec})


def wait_for_index(index_name, expected_rows, timeout_s=1800):
    """Block until the index has synced the source table's LATEST commit (not just its row count), fail on a failed sync."""
    src = _api("GET", f"/api/2.0/vector-search/indexes/{index_name}")["delta_sync_index_spec"]["source_table"]
    # latest commit that changed DATA: the index never reports settings-only commits (SET TBLPROPERTIES, OPTIMIZE, ...)
    target = spark.sql(f"""SELECT max(version) AS v FROM (DESCRIBE HISTORY {src})
                           WHERE operation NOT RLIKE '^(SET TBLPROPERTIES|UNSET TBLPROPERTIES|OPTIMIZE|VACUUM|ANALYZE)'""").first()["v"]
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = _api("GET", f"/api/2.0/vector-search/indexes/{index_name}").get("status", {})
        n, state = st.get("indexed_row_count") or 0, st.get("detailed_state", "")
        done = (st.get("triggered_update_status") or st.get("failed_status") or {}).get("last_processed_commit_version")
        if st.get("ready") and n >= expected_rows and done is not None and done >= target and state != "ONLINE_PIPELINE_FAILED":
            print(f"{index_name}: synced commit {done}, {n} rows ({time.time()-t0:.0f}s)")
            return
        if state == "ONLINE_PIPELINE_FAILED" and time.time() - t0 > 180:   # give a just-triggered sync time to start
            raise RuntimeError(f"{index_name}: sync failed at commit {done} (table is at {target}): {st.get('message')}")
        time.sleep(20)
    raise TimeoutError(f"{index_name} not synced to commit {target} after {timeout_s}s: {st.get('message')}")


def vs_search(index_name, columns, query_text=None, query_vector=None, k=5, query_type="HYBRID"):
    """Query a Databricks AI Search index; returns a list of dicts (columns + score)."""
    body = {"columns": columns, "num_results": k, "query_type": query_type}
    if query_text is not None:
        body["query_text"] = query_text
    if query_vector is not None:
        body["query_vector"] = list(query_vector)
    r = _api("POST", f"/api/2.0/vector-search/indexes/{index_name}/query", body=body)
    names = [c["name"] for c in r["manifest"]["columns"]]
    return [dict(zip(names, row)) for row in (r.get("result", {}).get("data_array") or [])]


def embed_with(endpoint, field, value):
    """Embed one query through a custom endpoint (CLIP/CLAP text mode) with ai_query -> list[float]."""
    return spark.sql(
        f"SELECT ai_query('{endpoint}', named_struct('{field}', :v), returnType => 'ARRAY<DOUBLE>') AS e",
        args={"v": value}).first()["e"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Beta search helpers - vector index on UC managed tables
# MAGIC Requirements: `ARRAY<FLOAT>` column with fixed length, row tracking on the table, table non-empty at creation.
# MAGIC For the optimized path the **query table must also have row tracking**, so the `beta` notebooks keep their
# MAGIC queries in a small `*_queries_beta` table (inline CTE queries also work, but fall back to brute force).

# COMMAND ----------

def drop_vector_index(index_name):
    spark.sql(f"DROP INDEX IF EXISTS {FQ}.{index_name}")


def create_vector_index(index_name, table, column="embedding", metric="cosine_similarity"):
    """(Re)create the index. Call drop_vector_index() before rewriting the table (indexed columns cannot change)."""
    drop_vector_index(index_name)
    spark.sql(f"CREATE VECTOR INDEX {FQ}.{index_name} ON {FQ}.{table} ({column}) "
              f"OPTIONS (scoring_metric = '{metric}')")
    display(spark.sql(f"DESCRIBE INDEX {FQ}.{index_name}"))


def write_table(table, view):
    """Write a view into a table IN PLACE. CREATE OR REPLACE would give the table a new Delta table id, and a
    Databricks AI Search Delta Sync index on it then fails every sync (DIFFERENT_DELTA_TABLE_READ_BY_STREAMING_SOURCE).
    Same columns in the same order; to change the schema, drop the table and its index first."""
    if spark.catalog.tableExists(table):
        spark.sql(f"INSERT OVERWRITE {table} SELECT * FROM {view}")
    else:
        spark.sql(f"CREATE TABLE {table} AS SELECT * FROM {view}")


def write_queries_table(table, queries, embed_sql):
    """Store demo queries + their embeddings in a row-tracked table. embed_sql uses `query_text`."""
    df = spark.createDataFrame([(i, q) for i, q in enumerate(queries)], "qid INT, query_text STRING")
    df.createOrReplaceTempView("_q")
    spark.sql(f"""CREATE OR REPLACE TABLE {FQ}.{table} TBLPROPERTIES ('delta.enableRowTracking' = 'true') AS
                  SELECT qid, query_text, CAST({embed_sql} AS ARRAY<FLOAT>) AS embedding FROM _q""")
