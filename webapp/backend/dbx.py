"""Thin REST helpers. App auth: the app's service principal via databricks-sdk Config()."""
import os
import time

import requests
from databricks.sdk.core import Config

cfg = Config()
HOST = cfg.host.rstrip("/") if cfg.host.startswith("http") else f"https://{cfg.host}"
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
_session = requests.Session()


class DbxError(RuntimeError):
    pass


def _headers(extra=None):
    h = dict(cfg.authenticate())
    h.update(extra or {})
    return h


def api(method, path, body=None, timeout=300, raw=None, headers=None, stream=False):
    r = _session.request(method, HOST + path, headers=_headers(headers), json=body, data=raw,
                         timeout=timeout, stream=stream)
    if stream:
        return r
    if not r.ok:
        raise DbxError(f"{method} {path} -> {r.status_code}: {r.text[:400]}")
    return r.json() if r.content else {}


def sql(statement, params=None, timeout=300):
    """SQL Statement Execution API. Returns (columns, rows)."""
    t0 = time.time()
    r = api("POST", "/api/2.0/sql/statements", {
        "statement": statement, "warehouse_id": WAREHOUSE_ID, "wait_timeout": "50s",
        "on_wait_timeout": "CONTINUE", "format": "JSON_ARRAY", "disposition": "INLINE",
        "parameters": [{"name": k, "value": str(v)} for k, v in (params or {}).items()],
    })
    while r["status"]["state"] in ("PENDING", "RUNNING"):
        if time.time() - t0 > timeout:
            api("POST", f"/api/2.0/sql/statements/{r['statement_id']}/cancel")
            raise DbxError("SQL statement timed out")
        time.sleep(1.5)
        r = api("GET", f"/api/2.0/sql/statements/{r['statement_id']}")
    if r["status"]["state"] != "SUCCEEDED":
        raise DbxError(r["status"].get("error", {}).get("message", r["status"]["state"])[:500])
    cols = [c["name"] for c in r.get("manifest", {}).get("schema", {}).get("columns", [])]
    return cols, r.get("result", {}).get("data_array") or []


def sql_dicts(statement, params=None):
    cols, rows = sql(statement, params)
    return [dict(zip(cols, row)) for row in rows]


def vs_query(index, columns, query_text=None, query_vector=None, k=5, query_type="HYBRID"):
    body = {"columns": columns, "num_results": k, "query_type": query_type}
    if query_text is not None:
        body["query_text"] = query_text
    if query_vector is not None:
        body["query_vector"] = query_vector
    r = api("POST", f"/api/2.0/vector-search/indexes/{index}/query", body)
    names = [c["name"] for c in r["manifest"]["columns"]]
    return [dict(zip(names, row)) for row in (r.get("result", {}).get("data_array") or [])]


def embed_text(endpoint, text):
    """CLIP / CLAP endpoints in text mode -> one vector."""
    return api("POST", f"/serving-endpoints/{endpoint}/invocations",
               {"dataframe_records": [{"text": text}]}, timeout=600)["predictions"][0]


def endpoint_state(name):
    try:
        return api("GET", f"/api/2.0/serving-endpoints/{name}", timeout=20).get("state", {}).get("ready", "UNKNOWN")
    except DbxError:
        return "NOT_FOUND"


def file_stream(path, range_header=None):
    """Stream a volume file through the Files API (forwards Range so audio/video can seek)."""
    extra = {"Range": range_header} if range_header else None
    return api("GET", f"/api/2.0/fs/files{path}", stream=True, headers=extra, timeout=120)


def file_put(path, data):
    r = _session.put(HOST + f"/api/2.0/fs/files{path}?overwrite=true",
                     headers=_headers({"Content-Type": "application/octet-stream"}), data=data, timeout=300)
    if not r.ok:
        raise DbxError(f"upload failed {r.status_code}: {r.text[:300]}")


def list_dir(path):
    r = api("GET", f"/api/2.0/fs/directories{path}")
    return r.get("contents", [])
