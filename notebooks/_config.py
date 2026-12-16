# Databricks notebook source
# MAGIC %md
# MAGIC # Shared config + search helpers (run via `%run ../_config`)
# MAGIC
# MAGIC Every recipe has its own folder (e.g. `01_pdf_w2/`) with one notebook per search layer. Each runs end to end from the files:
# MAGIC | Notebook | Uses |
# MAGIC |---|---|
# MAGIC | **`ai_search`** | GA features only: `ai_parse_document`, custom chunking, Whisper / CLIP / CLAP serving endpoints, **Databricks AI Search** |
# MAGIC | **`nearest_by_beta`** | swaps in Beta features: `ai_prep_search`, `ai_transcribe`, **vector optimization on UC managed tables** (`CREATE VECTOR INDEX` + `APPROX NEAREST`) |
# MAGIC | **`lakebase_search`** | GA features only: the same parsing and chunking as `ai_search`, embeddings with `ai_query`, **Lakebase Search** (`lakebase_ann` + `lakebase_bm25` in Postgres) |
# MAGIC
# MAGIC All chunk tables share one schema: `chunk_id, chunk_to_embed, chunk_to_retrieve, source_path, chunk_index, metadata MAP<STRING,STRING>`
# MAGIC (plus `embedding ARRAY<FLOAT>` when the vectors are computed by us rather than by Databricks AI Search).
# MAGIC Tables from `ai_search` end in `_ga`, from `nearest_by_beta` in `_beta`, from `lakebase_search` in `_lakebase`,
# MAGIC so all three notebooks can live in one schema.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "unstructured_data")
# Shared Databricks AI Search endpoint (`ai_search` notebooks). Any existing endpoint works; created if missing.
dbutils.widgets.text("vs_endpoint", "unstructured-cookbook")
# Lakebase project with Lakebase Search enabled (`lakebase_search` notebooks). See the Lakebase helpers below.
dbutils.widgets.text("lakebase_project", "unstructured-cookbook")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VS_ENDPOINT = dbutils.widgets.get("vs_endpoint")
LAKEBASE_PROJECT = dbutils.widgets.get("lakebase_project")
FQ = f"{CATALOG}.{SCHEMA}"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}"

# Models / endpoints
TEXT_EMBED_ENDPOINT = "databricks-qwen3-embedding-0-6b"   # 1024-dim, long context (gte-large-en truncates at 512 tokens)
TEXT_EMBED_DIM = 1024
CAPTION_ENDPOINT = "databricks-gemini-3-1-flash-lite"      # cheapest image-capable model; only used for video scene captions
WHISPER_ENDPOINT = "whisper_large_v3"                      # GA speech: model_setup/whisper_model.py (audio bytes -> text)
CLIP_ENDPOINT = "clip_embedding_endpoint"                  # model_setup/clip_model.py (image | text -> 768-dim)
CLAP_ENDPOINT = "clap_embedding_endpoint"                  # model_setup/clap_model.py (audio | text -> 512-dim)
CLIP_DIM, CLAP_DIM = 768, 512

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
    """Embed one query with ai_query -> list[float]. field=None for a Foundation Model embedding endpoint (plain text);
    a field name for our custom endpoints (CLIP / CLAP text mode)."""
    if field is None:
        return spark.sql(f"SELECT ai_query('{endpoint}', :v) AS e", args={"v": value}).first()["e"]
    return spark.sql(
        f"SELECT ai_query('{endpoint}', named_struct('{field}', :v), returnType => 'ARRAY<DOUBLE>') AS e",
        args={"v": value}).first()["e"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Beta search helpers - vector index on UC managed tables
# MAGIC Requirements: `ARRAY<FLOAT>` column with fixed length, row tracking on the table, table non-empty at creation.
# MAGIC For the optimized path the **query table must also have row tracking**, so the `nearest_by_beta` notebooks keep their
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## Lakebase Search helpers - Postgres with `lakebase_ann` (vector) + `lakebase_bm25` (keyword)
# MAGIC Prerequisite with no API: in the Lakebase project, **Settings > Lakebase Search > Enable**. It restarts the project's
# MAGIC computes and cannot be undone. Until then `CREATE EXTENSION lakebase_vector` fails with
# MAGIC *must be loaded via shared_preload_libraries*. Needs `psycopg` (`%pip install "psycopg[binary]"` in the notebook).
# MAGIC Auth: a short-lived OAuth credential from the Lakebase credentials API is the Postgres password; nothing is stored.
# MAGIC Postgres tables go in schema `unstructured_cookbook` of the `databricks_postgres` database.

# COMMAND ----------

import json
import pandas as pd

LB_DATABASE = "databricks_postgres"
LB_SCHEMA = "unstructured_cookbook"
TS_CONFIG = "english"   # text search config for tsvector / BM25; must be the same at index and query time


def lb_connect(project=None):
    """Connect to the project's default branch read-write endpoint and install the Lakebase Search extensions."""
    import psycopg
    project = project or LAKEBASE_PROJECT
    branch = next((b["name"] for b in _api("GET", f"/api/2.0/postgres/projects/{project}/branches").get("branches", [])
                   if b.get("status", {}).get("default")), None)
    if branch is None:
        raise ValueError(f"Lakebase project '{project}' not found or has no default branch (lakebase_project widget)")
    ep = next((e for e in _api("GET", f"/api/2.0/postgres/{branch}/endpoints").get("endpoints", [])
               if e.get("status", {}).get("endpoint_type") == "ENDPOINT_TYPE_READ_WRITE"), None)
    if ep is None:
        raise ValueError(f"No read-write endpoint on {branch}")
    token = _api("POST", "/api/2.0/postgres/credentials", body={"endpoint": ep["name"]})["token"]
    conn = psycopg.connect(host=ep["status"]["hosts"]["host"], dbname=LB_DATABASE, user=w.current_user.me().user_name,
                           password=token, sslmode="require", autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS lakebase_vector CASCADE")   # CASCADE installs pgvector (VECTOR type)
    conn.execute("CREATE EXTENSION IF NOT EXISTS lakebase_text")
    conn.execute(f"CREATE SCHEMA IF NOT EXISTS {LB_SCHEMA}")
    conn.execute(f"SET search_path = {LB_SCHEMA}, public")
    print(f"Lakebase: {ep['name']} / {LB_DATABASE}.{LB_SCHEMA}")
    return conn


def pg(sql, params=None):
    """Run one Postgres statement on LB (the notebook's connection); rows come back as a pandas DataFrame."""
    with LB.cursor() as cur:
        cur.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description]) if cur.description else None


def copy_to_lakebase(table, df):
    """Bulk-load a (small) Spark DataFrame into an existing Postgres table with COPY; columns are matched by name.
    Arrays become pgvector literals '[f1,...]', maps become JSON. For large tables, use a Lakebase synced table instead."""
    rows = df.collect()
    with LB.cursor() as cur, cur.copy(f"COPY {table} ({', '.join(df.columns)}) FROM STDIN") as cp:
        for r in rows:
            cp.write_row(["[" + ",".join(map(str, v)) + "]" if isinstance(v, list)
                          else json.dumps(v) if isinstance(v, dict) else v for v in r])
    print(f"{table}: {len(rows)} rows loaded")


def lb_search(table, query_text, query_vector, mode="hybrid", k=3, per_leg=40, rrf_k=60):
    """Search a chunk table: 'vector' (cosine distance, lakebase_ann), 'bm25' (lakebase_bm25, lower = better) or
    'hybrid' (Reciprocal Rank Fusion of both legs: top `per_leg` from each, score = sum of 1 / (rrf_k + rank)).
    Expects columns chunk_id, embedding, chunk_tsv and a BM25 index named <table>_bm25."""
    cols = "chunk_id, source_path, chunk_index, chunk_to_embed, chunk_to_retrieve"
    vec = "embedding <=> %(v)s::vector"
    kw = f"chunk_tsv <@> to_bm25query(to_tsvector('{TS_CONFIG}', %(q)s), '{table}_bm25')"
    sql = {
        "vector": f"SELECT {cols}, {vec} AS score FROM {table} ORDER BY score LIMIT %(k)s",
        "bm25":   f"SELECT {cols}, {kw} AS score FROM {table} ORDER BY score LIMIT %(k)s",
        "hybrid": f"""
            WITH v AS (SELECT chunk_id, RANK() OVER (ORDER BY d) AS r
                       FROM (SELECT chunk_id, {vec} AS d FROM {table} ORDER BY d LIMIT %(n)s) x),
                 b AS (SELECT chunk_id, RANK() OVER (ORDER BY s) AS r
                       FROM (SELECT chunk_id, {kw} AS s FROM {table} ORDER BY s LIMIT %(n)s) y)
            SELECT {cols}, COALESCE(1.0 / (%(c)s + v.r), 0) + COALESCE(1.0 / (%(c)s + b.r), 0) AS score
            FROM v FULL JOIN b USING (chunk_id) JOIN {table} t USING (chunk_id)   -- only the fused candidates
            ORDER BY score DESC, chunk_id LIMIT %(k)s""",
    }[mode]
    df = pg(sql, {"v": "[" + ",".join(map(str, query_vector)) + "]", "q": query_text, "k": k, "n": per_leg, "c": rrf_k})
    df.insert(0, "mode", mode)
    df.insert(1, "rank", range(1, len(df) + 1))
    df["score"] = df["score"].astype(float).round(4)
    return df
