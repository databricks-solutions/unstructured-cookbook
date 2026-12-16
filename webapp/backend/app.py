"""Unstructured Cookbook - FastAPI backend serving the React build and a small JSON API."""
import base64
import json
import mimetypes
import posixpath
import re
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import dbx
from recipes import BY_ID, CATALOG, CLAP, CLIP, FQ, GITHUB_NOTEBOOKS, RECIPES, SCHEMA, TEXT_EMBED, VOL, WHISPER

app = FastAPI(title="Unstructured Cookbook")
STATIC = Path(__file__).parent / "static"


@app.exception_handler(dbx.DbxError)
async def dbx_error(_, exc):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


# ---------- tiny TTL cache ----------
_cache: dict = {}


def cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def recipe_or_404(rid):
    if rid not in BY_ID:
        raise HTTPException(404, f"unknown recipe {rid}")
    return BY_ID[rid]


def clean(text, limit=900):
    """Chunks from parsed tables are HTML; show them as readable text."""
    t = re.sub(r"</t[dh]>", " | ", text or "")
    t = re.sub(r"</tr>|<br\s*/?>", "\n", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return t[:limit] + ("…" if len(t) > limit else "")


def file_name(p):
    return (p or "").rsplit("/", 1)[-1]


# ---------- overview ----------
@app.get("/api/config")
def config():
    return {"catalog": CATALOG, "schema": SCHEMA, "host": dbx.HOST.replace("https://", "")}


def _counts():
    parts = []
    for r in RECIPES:
        for track in ("ga", "beta"):
            t = r[track]["table"]
            parts.append(f"SELECT '{r['id']}' AS rid, '{track}' AS track, count(*) AS n, "
                         f"count(DISTINCT source_path) AS files FROM {FQ}.{t}")
    out = {}
    for row in dbx.sql_dicts(" UNION ALL ".join(parts)):
        out.setdefault(row["rid"], {})[row["track"]] = {"chunks": int(row["n"]), "files": int(row["files"])}
    return out


@app.get("/api/recipes")
def list_recipes():
    counts = cached("counts", 300, _counts)
    return [{k: r[k] for k in ("id", "num", "label", "title", "blurb", "search", "ga", "beta", "preview", "stages")}
            | {"counts": counts.get(r["id"], {})} for r in RECIPES]


# deploy.sh copies notebooks/ next to the app (as .txt); locally fall back to the repo copy
NB_DIRS = [Path(__file__).parent / "notebooks", Path(__file__).parents[2] / "notebooks"]


def notebook_dir(num):
    """Repo folder of a recipe's notebooks (ai_search, nearest_by_beta, lakebase_search), e.g. 02_pdf_research_paper."""
    for d in NB_DIRS:
        hits = sorted(x for x in d.glob(f"{num}_*") if x.is_dir()) if d.exists() else []
        if hits:
            return hits[0].name
    return None


@app.get("/api/recipes/{rid}")
def get_recipe(rid: str):
    r = recipe_or_404(rid)
    nb = notebook_dir(r["num"])
    return r | {"volume_path": f"{VOL}/{r['volume']}",
                "notebook_url": GITHUB_NOTEBOOKS + nb if GITHUB_NOTEBOOKS and nb else None}


@app.get("/api/notebooks/{num}")
def notebook_link(num: str):
    """GitHub link for a page that is not a recipe (07 REST API); same folder URL as the recipe pages."""
    nb = notebook_dir(num)
    return {"url": GITHUB_NOTEBOOKS + nb if GITHUB_NOTEBOOKS and nb else None}


@app.get("/api/status")
def status():
    def _status():
        eps = {n: dbx.endpoint_state(n) for n in (CLIP, CLAP, WHISPER, TEXT_EMBED)}
        idx = {}
        for r in RECIPES:
            name = f"{FQ}.{r['ga']['index']}"
            try:
                st = dbx.api("GET", f"/api/2.0/vector-search/indexes/{name}", timeout=20).get("status", {})
                idx[r["id"]] = {"ready": st.get("ready", False), "rows": st.get("indexed_row_count", 0)}
            except dbx.DbxError:
                idx[r["id"]] = {"ready": False, "rows": 0}
        return {"endpoints": eps, "indexes": idx}
    return cached("status", 60, _status)


# ---------- recipe data ----------
@app.get("/api/recipes/{rid}/files")
def files(rid: str):
    r = recipe_or_404(rid)
    base = f"{VOL}/{r['volume']}"
    items = [{"name": c["name"], "path": c["path"], "size": c.get("file_size", 0)}
             for c in dbx.list_dir(base) if not c.get("is_directory") and not c["name"].startswith("_")]
    return sorted(items, key=lambda x: x["name"])


@app.get("/api/recipes/{rid}/chunks")
def chunks(rid: str, track: str = "ga", limit: int = 25):
    r = recipe_or_404(rid)
    table = f"{FQ}.{r['beta' if track == 'beta' else 'ga']['table']}"
    rows = dbx.sql_dicts(f"""SELECT chunk_index, source_path, chunk_to_retrieve, to_json(metadata) AS metadata
                             FROM {table} ORDER BY source_path, chunk_index LIMIT {min(int(limit), 100)}""")
    return [{"chunk_index": x["chunk_index"], "file": file_name(x["source_path"]),
             "text": clean(x["chunk_to_retrieve"], 400), "metadata": json.loads(x["metadata"] or "{}")} for x in rows]


@app.get("/api/recipes/{rid}/extras")
def extras(rid: str):
    """Recipe-specific preview data (slides, sound labels, video scenes)."""
    recipe_or_404(rid)
    if rid == "pptx":
        return cached("x-pptx", 3600, lambda: dbx.sql_dicts(f"""
            SELECT p.value:id::INT + 1 AS slide, p.value:image_uri::STRING AS image, c.slide_title AS title
            FROM {FQ}.pptx_parsed_raw r, LATERAL variant_explode(r.parsed:document.pages) p
            LEFT JOIN {FQ}.pptx_chunks c ON c.slide_id = p.value:id::INT ORDER BY slide"""))
    if rid == "sound":
        return cached("x-sound", 600, lambda: dbx.sql_dicts(f"""
            SELECT regexp_extract(source_path, '[^/]+$', 0) AS file, source_path AS path,
                   metadata['ground_truth'] AS truth, metadata['top3'] AS top3, metadata['license'] AS license,
                   metadata['uploader'] AS uploader, metadata['freesound_url'] AS url
            FROM {FQ}.sound_chunks_ga ORDER BY truth"""))
    if rid == "video":
        return cached("x-video", 600, lambda: dbx.sql_dicts(f"""
            SELECT CAST(metadata['scene_id'] AS INT) AS scene, min(chunk_index) AS frame,
                   min(CAST(metadata['timestamp_s'] AS DOUBLE)) AS at_s,
                   min_by(metadata['frame_path'], chunk_index) AS image,
                   regexp_replace(first(chunk_to_retrieve), '^\\\\[.*?\\\\] ', '') AS caption
            FROM {FQ}.video_chunks_ga GROUP BY 1 ORDER BY 1"""))
    if rid == "speech":
        return cached("x-speech", 600, lambda: dbx.sql_dicts(f"""
            WITH s AS (SELECT t.file_path, t.transcript:response.duration_seconds::DOUBLE AS dur,
                              seg.value:start::DOUBLE AS st, seg.value:end::DOUBLE AS en
                       FROM {FQ}.speech_transcribe_raw t, LATERAL variant_explode(t.transcript:response.segments) seg)
            SELECT regexp_extract(file_path, '[^/]+$', 0) AS file, round(max(dur), 1) AS duration_s,
                   round(sum(en - st) / max(dur), 2) AS coverage FROM s GROUP BY 1 ORDER BY 1"""))
    return []


# ---------- parsed output (right-hand panel) ----------
# (raw table, elements table, text expression); W-2s were parsed without figure descriptions
DOC_TABLES = {"w2": ("w2_parsed_raw", "w2_parsed", "content"),
              "research": ("research_parsed_raw", "research_parsed", "coalesce(content, description)"),
              "pptx": ("pptx_parsed_raw", "pptx_parsed", "coalesce(content, description)")}


def _doc(rid, path):
    raw, parsed, text = DOC_TABLES[rid]
    pages = dbx.sql_dicts(f"""
        SELECT p.value:id::INT AS id, p.value:image_uri::STRING AS image
        FROM {FQ}.{raw} r, LATERAL variant_explode(r.parsed:document.pages) p
        WHERE replace(r.file_path, 'dbfs:', '') = :f ORDER BY id""", {"f": path})
    els = dbx.sql_dicts(f"""
        SELECT element_id, element_type, {text} AS text, bbox::STRING AS bbox
        FROM {FQ}.{parsed} WHERE replace(file_path, 'dbfs:', '') = :f ORDER BY element_id""", {"f": path})
    return pages, els


@app.get("/api/recipes/{rid}/parsed")
def parsed_page(rid: str, path: str, page: int = 0):
    """One page of ai_parse_document output: the page image it saved + element boxes, coloured by type."""
    if rid not in DOC_TABLES:
        raise HTTPException(404, "parsed pages exist for document recipes only")
    path = path.replace("dbfs:", "")
    pages, els = cached(f"doc-{rid}-{path}", 900, lambda: _doc(rid, path))
    out, counts = [], {}
    for e in els:
        boxes = [b["coord"] for b in json.loads(e["bbox"] or "[]") if int(b.get("page_id", -1)) == page]
        if boxes:
            out.append({"id": int(e["element_id"]), "type": e["element_type"], "text": clean(e["text"], 500), "boxes": boxes})
            counts[e["element_type"]] = counts.get(e["element_type"], 0) + 1
    img = next((p["image"] for p in pages if int(p["id"]) == page), None)
    return {"pages": len(pages), "page": page, "image": img, "elements": out, "counts": counts}


@app.get("/api/recipes/speech/transcript")
def transcript(path: str, track: str = "ga"):
    """Beta: ai_transcribe segments (with speaker ids). GA: Whisper text per 30 s piece."""
    path = path.replace("dbfs:", "")
    if track == "beta":
        rows = dbx.sql_dicts(f"""
            SELECT s.value:start::DOUBLE AS start, s.value:end::DOUBLE AS `end`, s.value:speaker_id::STRING AS speaker,
                   s.value:text::STRING AS text, t.transcript:response.duration_seconds::DOUBLE AS duration
            FROM {FQ}.speech_transcribe_raw t, LATERAL variant_explode(t.transcript:response.segments) s
            WHERE replace(t.file_path, 'dbfs:', '') = :f ORDER BY start""", {"f": path})
        dur = float(rows[0]["duration"]) if rows else 0
        covered = sum(float(r["end"]) - float(r["start"]) for r in rows)
        return {"kind": "segments", "duration_s": dur, "coverage": round(covered / dur, 2) if dur else None,
                "speakers": len({r["speaker"] for r in rows if r["speaker"]}),
                "items": [{"start": float(r["start"]), "end": float(r["end"]), "speaker": r["speaker"], "text": r["text"]}
                          for r in rows]}
    rows = dbx.sql_dicts(f"""
        SELECT start_s, end_s, text FROM {FQ}.speech_whisper_raw
        WHERE replace(file_path, 'dbfs:', '') = :f ORDER BY piece_index""", {"f": path})
    return {"kind": "pieces", "items": [{"start": float(r["start_s"]), "end": float(r["end_s"]), "speaker": None,
                                         "text": r["text"]} for r in rows]}


@app.get("/api/recipes/sound/labels")
def sound_labels(path: str):
    path = path.replace("dbfs:", "")
    top = dbx.sql_dicts(f"""
        SELECT v.label, round(vector_cosine_similarity(e.embedding, v.embedding), 3) AS sim
        FROM {FQ}.sound_embeddings e CROSS JOIN {FQ}.sound_label_vocab v
        WHERE replace(e.source_path, 'dbfs:', '') = :f ORDER BY sim DESC LIMIT 5""", {"f": path})
    info = dbx.sql_dicts(f"""SELECT to_json(metadata) AS m FROM {FQ}.sound_chunks_ga
                             WHERE replace(source_path, 'dbfs:', '') = :f""", {"f": path})
    return {"top": [{"label": t["label"], "sim": float(t["sim"])} for t in top],
            "info": json.loads(info[0]["m"]) if info else {}}


# ---------- search ----------
class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    track: str = "ga"
    k: int = Field(default=5, ge=1, le=20)


@app.post("/api/recipes/{rid}/search")
def search(rid: str, body: SearchIn):
    r = recipe_or_404(rid)
    q, k = body.query.strip(), max(1, min(body.k, 10))
    if not q:
        raise HTTPException(400, "empty query")
    t0 = time.time()
    if body.track == "beta":
        table = f"{FQ}.{r['beta']['table']}"
        embed = {"text": f"ai_query('{TEXT_EMBED}', :q)",
                 "clap": f"ai_query('{CLAP}', named_struct('text', :q), returnType => 'ARRAY<DOUBLE>')",
                 "clip": f"ai_query('{CLIP}', named_struct('text', :q), returnType => 'ARRAY<DOUBLE>')"}[r["search"]]
        rows = dbx.sql_dicts(f"""
            WITH q AS (SELECT CAST({embed} AS ARRAY<FLOAT>) AS e)
            SELECT c.chunk_id, c.source_path, c.chunk_index, c.chunk_to_retrieve, to_json(c.metadata) AS metadata,
                   vector_cosine_similarity(q.e, c.embedding) AS score
            FROM q INNER JOIN {table} c APPROX NEAREST {k} BY SIMILARITY vector_cosine_similarity(q.e, c.embedding)
            ORDER BY score DESC""", {"q": q})
        api_used = "SQL: APPROX NEAREST on a vector index (Beta)"
    else:
        index = f"{FQ}.{r['ga']['index']}"
        cols = ["chunk_id", "source_path", "chunk_to_retrieve"]   # columns every GA index syncs
        if r["search"] == "text":
            hits = dbx.vs_query(index, cols, query_text=q, k=k, query_type="HYBRID")
        else:
            vec = dbx.embed_text(CLAP if r["search"] == "clap" else CLIP, q)
            hits = dbx.vs_query(index, cols, query_text=q if r["search"] == "clip" else None, query_vector=vec,
                                k=k, query_type="HYBRID" if r["search"] == "clip" else "ANN")
        meta = {}
        ids = [h["chunk_id"] for h in hits if re.fullmatch(r"[0-9a-f]{64}", str(h["chunk_id"]))]
        if ids:
            id_list = ",".join(f"'{i}'" for i in ids)
            meta = {m["chunk_id"]: m for m in dbx.sql_dicts(
                f"SELECT chunk_id, chunk_index, to_json(metadata) AS metadata FROM {FQ}.{r['ga']['table']} "
                f"WHERE chunk_id IN ({id_list})")}
        rows = [h | {"chunk_index": meta.get(h["chunk_id"], {}).get("chunk_index"),
                     "metadata": meta.get(h["chunk_id"], {}).get("metadata")} for h in hits]
        api_used = "Databricks AI Search " + ("hybrid" if r["search"] in ("text", "clip") else "ANN")
    results = [{"chunk_id": x["chunk_id"], "score": round(float(x["score"]), 4), "path": x["source_path"],
                "file": file_name(x["source_path"]), "chunk_index": x["chunk_index"],
                "text": clean(x["chunk_to_retrieve"]), "metadata": json.loads(x["metadata"] or "{}")} for x in rows]
    return {"results": results, "seconds": round(time.time() - t0, 2), "api": api_used}


_warming: dict = {}


@app.post("/api/recipes/{rid}/warmup")
def warmup(rid: str):
    """If a GPU endpoint is scaled to zero it takes ~2-3 min to wake. Fire one tiny request in the background."""
    import threading
    r = recipe_or_404(rid)
    if r["search"] not in ("clip", "clap"):
        return {"warming": False}
    ep = CLIP if r["search"] == "clip" else CLAP
    if time.time() - _warming.get(ep, 0) > 300:
        _warming[ep] = time.time()
        threading.Thread(target=lambda: dbx.embed_text(ep, "warm up"), daemon=True).start()
    return {"warming": True, "endpoint": ep}


# ---------- files (stream from volumes, Range-aware) ----------
# RMS targets: speech at -26 dBFS; sound effects 4 dB lower so applause / noise does not feel louder than speech.
SPEECH_DBFS, SOUND_DBFS, PEAK_CAP = -26.0, -30.0, 0.89   # keep peaks below -1 dBFS
_leveled: dict = {}


def _level_wav(data: bytes, target_dbfs: float) -> bytes:
    """Scale a 16-bit PCM WAV to target_dbfs RMS (peak-capped) so clips play at a uniform loudness."""
    import io, wave
    import numpy as np
    with wave.open(io.BytesIO(data)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    if params.sampwidth != 2:
        return data
    a = np.frombuffer(frames, dtype=np.int16).astype(np.float64) / 32768.0
    rms, peak = float(np.sqrt((a ** 2).mean()) or 1e-9), float(np.abs(a).max() or 1e-9)
    gain = min(10 ** (target_dbfs / 20) / rms, PEAK_CAP / peak)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes((np.clip(a * gain, -1, 1) * 32767).astype(np.int16).tobytes())
    return out.getvalue()


# Volumes the pages may show: each recipe's source files + the images ai_parse_document / OpenCV saved
PUBLIC_VOLUMES = sorted({r["volume"] for r in RECIPES} | {"w2_images", "research_papers_images", "pptx_images", "video_frames"})


def volume_path(path, volumes):
    """Normalise a /Volumes path and allow it only inside the given volumes. Decodes until stable first, so
    encoded dots (%2e%2e, %252e) cannot sneak past the check and be decoded later by the Files API."""
    p = path.replace("dbfs:", "")
    for _ in range(3):
        p = unquote(p)
    p = posixpath.normpath(p)
    if "%" in p or "\\" in p or not any(p.startswith(f"{VOL}/{v}/") for v in volumes):
        raise HTTPException(403, "path outside the cookbook volumes")
    return p


@app.get("/api/file")
def get_file(path: str, request: Request):
    path = volume_path(path, PUBLIC_VOLUMES)
    if path.endswith(".wav") and (path.startswith(f"{VOL}/sound_effects/") or path.startswith(f"{VOL}/speech_samples/")):
        if path not in _leveled:                      # clips are < 10 MB; level once, keep in memory
            target = SOUND_DBFS if path.startswith(f"{VOL}/sound_effects/") else SPEECH_DBFS
            _leveled[path] = _level_wav(dbx.file_stream(path).content, target)
        data, n = _leveled[path], len(_leveled[path])
        hdr = {"Cache-Control": "private, max-age=3600", "Accept-Ranges": "bytes"}
        m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
        if m and (m.group(1) or m.group(2)):          # honour Range so the player can seek
            start = int(m.group(1)) if m.group(1) else n - int(m.group(2))
            end = int(m.group(2)) if m.group(1) and m.group(2) else n - 1
            end = min(end, n - 1)
            return Response(data[start:end + 1], status_code=206, media_type="audio/wav",
                            headers=hdr | {"Content-Range": f"bytes {start}-{end}/{n}"})
        return Response(data, media_type="audio/wav", headers=hdr)
    up = dbx.file_stream(path, request.headers.get("range"))
    if up.status_code not in (200, 206):
        raise HTTPException(up.status_code, up.text[:200])
    headers = {k: up.headers[k] for k in ("Content-Length", "Content-Range", "Accept-Ranges") if k in up.headers}
    headers["Accept-Ranges"] = "bytes"
    headers["Cache-Control"] = "private, max-age=3600"
    media = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return StreamingResponse(up.iter_content(256 * 1024), status_code=up.status_code, media_type=media, headers=headers)


# ---------- AI Functions REST API (the four AI Functions with a REST endpoint, minus vector search) ----------
_parsed: "OrderedDict[str, dict]" = OrderedDict()
MAX_UPLOAD = 25 * 1024 * 1024
AIF = "/api/2.0/ai-functions"


def _parsed_or_404(pid):
    parsed = _parsed.get(pid)
    if parsed is None:
        raise HTTPException(404, "parse result expired, parse the file again")
    return parsed


def _parse(content, how):
    t0 = time.time()
    parsed = dbx.api("POST", f"{AIF}/ai-parse-document", {"content": content, "options": {"version": "2.0"}}, timeout=600)
    seconds = round(time.time() - t0, 2)
    pid = uuid.uuid4().hex
    _parsed[pid] = parsed
    while len(_parsed) > 20:
        _parsed.popitem(last=False)
    doc = parsed.get("document") or {}
    els = [{"id": e.get("id"), "type": e.get("type"),
            "text": clean(e.get("content") or e.get("description") or "", 300)} for e in doc.get("elements", [])]
    return {"parse_id": pid, "seconds": seconds, "pages": len(doc.get("pages", [])), "elements": els,
            "errors": parsed.get("error_status"), "api": f"POST {AIF}/ai-parse-document ({how})"}


class SampleIn(BaseModel):
    path: str


@app.post("/api/rest/parse-sample")
def rest_parse_sample(body: SampleIn):
    """Parse one of the W-2 samples straight from the volume: `content` takes a volume path, nothing is uploaded."""
    return _parse(volume_path(body.path, [BY_ID["w2"]["volume"]]), "volume path")


@app.post("/api/rest/parse")
def rest_parse(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "max 25 MB in this demo")
    mime = file.content_type or mimetypes.guess_type(file.filename or "")[0] or "application/pdf"
    return _parse(f"data:{mime};base64,{base64.b64encode(data).decode()}", "inline base64")


class ExtractIn(BaseModel):
    parse_id: str = Field(max_length=64)
    fields: list[str] = Field(max_length=30)


@app.post("/api/rest/extract")
def rest_extract(body: ExtractIn):
    parsed = _parsed_or_404(body.parse_id)
    fields = [f.strip()[:100] for f in body.fields if f.strip()]
    t0 = time.time()
    out = dbx.api("POST", f"{AIF}/ai-extract",
                  {"content": parsed, "schema": fields,
                   "options": {"version": "2.1", "enable_confidence_scores": True}}, timeout=600)
    return {"seconds": round(time.time() - t0, 2), "response": out.get("response"), "api": f"POST {AIF}/ai-extract"}


class ClassifyIn(BaseModel):
    parse_id: str = Field(max_length=64)
    labels: list[str] = Field(max_length=50)


@app.post("/api/rest/classify")
def rest_classify(body: ClassifyIn):
    parsed = _parsed_or_404(body.parse_id)
    labels = [l.strip()[:100] for l in body.labels if l.strip()]
    if len(labels) < 2:
        raise HTTPException(400, "give at least 2 labels")
    t0 = time.time()
    out = dbx.api("POST", f"{AIF}/ai-classify",
                  {"content": parsed, "labels": labels,
                   "options": {"version": "2.1", "enable_confidence_scores": True}}, timeout=300)
    return {"seconds": round(time.time() - t0, 2), "response": out.get("response"), "api": f"POST {AIF}/ai-classify"}


# ai_decide: one question of each type, general enough for any document (shown on the page, sent by the server)
DECIDE_QUESTIONS = {
    "personal_data": {"type": "noul", "instructions": "Does the document contain personal data (names, IDs, addresses)?"},
    "next_step": {"type": "choice", "instructions": "What should happen next with this document?",
                  "criteria": {"file_it": "complete and clear: file it",
                               "needs_review": "unclear or incomplete: a person should check it",
                               "reject": "wrong document or unusable"}},
    "readability": {"type": "score", "instructions": "How readable is the document?",
                    "criteria": ["Hard to read", "Partly readable", "Clearly readable"]},
}


class DecideIn(BaseModel):
    parse_id: str = Field(max_length=64)


@app.get("/api/rest/decide-questions")
def decide_questions():
    return DECIDE_QUESTIONS


@app.post("/api/rest/decide")
def rest_decide(body: DecideIn):
    parsed = _parsed_or_404(body.parse_id)
    # option version 1.0 takes plain text (2.0, with typed state blocks, is not enabled in this workspace yet).
    # Text + questions must fit in 32 KiB of UTF-8, so cut by bytes, not characters.
    text = "\n".join(e.get("content") or e.get("description") or "" for e in (parsed.get("document") or {}).get("elements", []))
    t0 = time.time()
    out = dbx.api("POST", f"{AIF}/ai-decide",
                  {"state": text.encode()[:24000].decode(errors="ignore"), "questions": DECIDE_QUESTIONS, "options": {"version": "1.0"}}, timeout=300)
    return {"seconds": round(time.time() - t0, 2), "answers": (out.get("response") or {}).get("answers"),
            "api": f"POST {AIF}/ai-decide"}


# ---------- React build ----------
if (STATIC / "assets").exists():
    app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")


@app.get("/{full_path:path}")
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404)
    f = (STATIC / full_path).resolve()
    if full_path and f.is_file() and f.is_relative_to(STATIC.resolve()):   # never serve files outside static/
        return FileResponse(f)
    index = STATIC / "index.html"
    return FileResponse(index) if index.exists() else JSONResponse({"detail": "frontend not built"}, 404)
