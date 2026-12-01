# Unstructured Cookbook

A recipe book for turning any unstructured file in a Unity Catalog volume into search-ready chunks on Databricks, for RAG, agents and analytics.

Each recipe covers one file type end to end: **raw file -> parse / transcribe / embed -> chunks -> index -> search**.
Every recipe has its own folder under `notebooks/` (e.g. `notebooks/01_pdf_w2/`) with two notebooks:

| Notebook | Uses |
|---|---|
| **`ga`** | GA features only: `ai_parse_document`, custom chunking, Whisper / CLIP / CLAP serving endpoints, **Databricks AI Search** |
| **`beta`** | Swaps in Beta features: `ai_prep_search`, `ai_transcribe`, **vector optimization on UC managed tables** (`CREATE VECTOR INDEX` + `APPROX NEAREST`), async AI Functions API |

The FILE data type (Beta) is deliberately not used yet (a rename of FILE MANAGED was reported in Nov 2026).

---

## Universal output schema

Every recipe writes `<recipe>_chunks_ga` and `<recipe>_chunks_beta` with the same columns:

| Column | Description |
|---|---|
| `chunk_id` | Unique id (sha2 of source + position) |
| `chunk_to_embed` | Text sent to the embedding model; for audio / images, the file path of what CLAP / CLIP embedded |
| `chunk_to_retrieve` | Human-readable text returned in search results |
| `source_path` | Volume path of the source file |
| `chunk_index` | Position in the source (element, slide, time window, frame number) |
| `metadata` | `MAP<STRING,STRING>`: speaker, timestamps, slide number, section, labels, license... |
| `embedding` | `ARRAY<FLOAT>` when we compute the vectors (all Beta tables; GA audio / video) |

---

## Recipes

| # | File type | `ga` notebook | `beta` notebook | Search query in the notebook |
|---|---|---|---|---|
| 01 | PDF - W-2 forms | `ai_parse_document` -> 1 element = 1 chunk | `ai_prep_search` | "box 1 wages on the W-2 issued by Hall Ltd Group" |
| 02 | PDF - research papers | `ai_parse_document` (figure descriptions) -> section-aware chunks | `ai_prep_search` | "How many tokens was LLaMA-65B trained on?" |
| 03 | PowerPoint | `ai_parse_document` -> 1 slide = 1 chunk | `ai_prep_search` | "How big is the Hubble mirror?" |
| 04 | Audio - speech | 30 s pieces -> Whisper Large v3 endpoint (timestamped chunks) | `ai_transcribe` (timestamps, speakers) -> 45 s windows + coverage check | "What are they designing in the meeting?" |
| 05 | Audio - sounds | CLAP embeddings + zero-shot labels (200 FSD50K classes) | same, in-table index | "glass breaking" |
| 06 | Video (MP4) | keyframes -> CLIP -> scene detection -> 1 cheap caption per scene; each frame's vector = CLIP(image) + CLIP(caption) | same, in-table index | "a chef lifting a giant salt shaker" |
| 07 | Real-time API | sync REST `ai-parse-document` / `ai-extract` / `ai-classify`, Databricks AI Search query, serving endpoints | async batches API; `ai_transcribe` / `ai_prep_search` / `APPROX NEAREST` through the SQL Statements API | n/a |

Search layer: GA = one shared Databricks AI Search endpoint (`vs_endpoint` widget), Delta Sync indexes
(managed `databricks-qwen3-embedding-0-6b` embeddings for text; self-managed vectors for CLAP / CLIP).
Beta = vector optimization: `CREATE VECTOR INDEX` on the chunk table, queried with `APPROX NEAREST k BY SIMILARITY` in SQL.
GA chunk tables are rewritten in place (`write_table` in `_config.py`): `CREATE OR REPLACE` would change the Delta table id
and break the Delta Sync index.

No recipe sends raw audio or video to an LLM. The only generative calls are figure descriptions inside
`ai_parse_document`, one `databricks-gemini-3-1-flash-lite` caption per video **scene** (21 for the sample, not 82
frames), and the optional RAG answer in 07.


---

## Repo structure

```
notebooks/
  _config.py          # widgets (catalog, schema, vs_endpoint), model names, search helpers (%run by every recipe)
  01_pdf_w2/            # one folder per recipe, 01..07
    ga.py             #   GA features only
    beta.py           #   with Beta features
  02_pdf_research_paper/  03_pptx/  04_audio_speech/  05_audio_sounds/  06_video/  07_realtime_api/
model_setup/
  clip_model.py       # openai/clip-vit-large-patch14 -> UC (weights bundled) -> GPU_SMALL endpoint (image | text)
  clap_model.py       # laion/clap-htsat-unfused     -> UC (weights bundled) -> GPU_SMALL endpoint (audio | text)
  whisper_model.py    # openai/whisper-large-v3      -> UC (weights bundled) -> GPU_SMALL endpoint (audio -> text)
webapp/
  backend/            # FastAPI (app.py routes, dbx.py REST helpers, recipes.py config) + built UI in static/
  frontend/           # React + TypeScript (Vite), Databricks-style UI; `npm run dev` proxies /api to :8765
  deploy.sh           # build UI -> upload backend/ -> databricks apps deploy
data/                 # per-volume manifests (file list, license, attribution) to copy into the volumes
DATA_SOURCES.md       # where every input file came from + license
```

---

## Setup

1. Workspace with Unity Catalog and serverless compute. For the `beta` notebooks, enable the previews
   *AI Prep Search*, *AI Transcribe* and *AI Functions Asynchronous API* (Settings -> Previews).
2. Run `model_setup/clip_model.py` and `model_setup/clap_model.py` (serverless notebook), and `model_setup/whisper_model.py`
   (GA speech, recipe 04; not `system.ai.whisper_large_v3`, which ran on CPU when deployed in Nov 2026). All three use `GPU_SMALL`, always on (no cold start); set the `scale_to_zero` widget to `true` to save cost when idle.
3. Load the sample data into the volumes listed in `DATA_SOURCES.md`, and copy the manifests in `data/<volume>/` into the
   matching volumes (recipe 05 reads `sound_effects/_manifest_fsd50k.json`).
4. Run any recipe's `ga` or `beta` notebook, e.g. `notebooks/01_pdf_w2/ga` (set the `catalog`, `schema`, `vs_endpoint` widgets).
   A recipe's two notebooks share their parse / embedding tables, so for 05 and 06 run `ga` before `beta`, not at the same time.

## App

React + TypeScript UI served by FastAPI on Databricks Apps (app auth: the app's service principal).
Layout: a left catalog of recipes grouped by file type. Each recipe page has:
- a **stage map** (Source -> Parse -> Chunk -> Embed -> Index -> Search): every stage lists the products that can do it,
  with the API linked to its docs and Beta features tagged; `+` boxes are add-ons attached to every chunk;
- **Source** (file dropdown + large preview) with **Search** below it (always the `ga` notebook's Databricks AI Search index);
- **Parsed output** on the right: for documents, the page image `ai_parse_document` saved with element boxes coloured by
  type; for speech the transcript; for sounds the CLAP labels; for video the scene captions;
- a **Notebook example on GitHub** button that opens the recipe's notebook folder, linked once `COOKBOOK_GITHUB_NOTEBOOKS` is set in `webapp/backend/app.yaml`.

**Real-time API** page: upload a document to parse + extract, upload audio to transcribe.
`/recipes/<id>?q=...` runs a search on load (shareable links).

| Need | How the backend does it |
|---|---|
| Counts, chunks | SQL Statement Execution API on the warehouse |
| Search | Databricks AI Search REST query (+ CLIP / CLAP query embedding for sound and video) |
| Files (PDF, slides, audio, video) | Files API, streamed with `Range` so audio / video can seek |
| Real-time | `ai-parse-document` / `ai-extract` REST, `ai_transcribe` via SQL (Beta) or Whisper endpoint (GA) |

Deploy: `PROFILE=<your-cli-profile> webapp/deploy.sh` (builds the UI locally, uploads only `backend/`, so the platform only runs `pip install`).
The app's service principal needs: `CAN_USE` on the warehouse, `CAN_QUERY` on the CLIP / CLAP / Whisper /
qwen3-embedding endpoints (app resources), and `USE SCHEMA, SELECT, READ VOLUME, WRITE VOLUME, EXECUTE` on the schema.

---

## License

&copy; 2026 Databricks, Inc. All rights reserved. The source in this repository is provided subject to the
Databricks License [https://databricks.com/db-license-source]. All included or referenced third party libraries,
models and sample data are subject to the licenses set forth below and in `NOTICE.md`. Sample data is not included in this repository;
see `DATA_SOURCES.md` for where each file comes from, its license and the attribution it requires.

| library | description | license | source |
|---|---|---|---|
| fastapi | Web app backend | MIT | https://pypi.org/project/fastapi/ |
| uvicorn | ASGI server for the web app | BSD-3-Clause | https://pypi.org/project/uvicorn/ |
| python-multipart | File uploads on the Real-time API page | Apache 2.0 | https://pypi.org/project/python-multipart/ |
| pydantic | Request models in the web app backend | MIT | https://pypi.org/project/pydantic/ |
| databricks-sdk | Workspace, SQL and serving API calls | Apache 2.0 | https://pypi.org/project/databricks-sdk/ |
| requests | REST calls in the real-time notebooks and app | Apache 2.0 | https://pypi.org/project/requests/ |
| numpy | Vector math (embeddings) | BSD-3-Clause | https://pypi.org/project/numpy/ |
| pandas | Notebook data handling and pyfunc models | BSD-3-Clause | https://pypi.org/project/pandas/ |
| mlflow | Log and register the CLIP / CLAP / Whisper models | Apache 2.0 | https://pypi.org/project/mlflow/ |
| setuptools | Build pin for the CLIP serving environment | MIT | https://pypi.org/project/setuptools/ |
| torch, torchvision | Model inference in the serving endpoints | BSD-3-Clause | https://pypi.org/project/torch/ |
| transformers | Load CLIP, CLAP and Whisper | Apache 2.0 | https://pypi.org/project/transformers/ |
| pillow | Image handling (CLIP, video frames) | MIT-CMU (HPND) | https://pypi.org/project/pillow/ |
| librosa | Audio resampling (CLAP) | ISC | https://pypi.org/project/librosa/ |
| soundfile | Read and write WAV audio | BSD-3-Clause | https://pypi.org/project/soundfile/ |
| opencv-python-headless | Video keyframe extraction | MIT (packaging), Apache 2.0 (OpenCV) | https://pypi.org/project/opencv-python-headless/ |
| react, react-dom | Web app UI | MIT | https://www.npmjs.com/package/react |
| react-router-dom | Web app routing | MIT | https://www.npmjs.com/package/react-router-dom |
| vite, @vitejs/plugin-react | UI build tooling (dev only) | MIT | https://www.npmjs.com/package/vite |
| typescript | UI type checking (dev only) | Apache 2.0 | https://www.npmjs.com/package/typescript |
| @types/react, @types/react-dom | UI type definitions (dev only) | MIT | https://www.npmjs.com/package/@types/react |
| DM Sans, DM Mono | UI fonts, loaded from Google Fonts | SIL OFL 1.1 | https://fonts.google.com/specimen/DM+Sans |

| model | description | license | source |
|---|---|---|---|
| openai/clip-vit-large-patch14 | Image and text embeddings (video recipe) | MIT | https://huggingface.co/openai/clip-vit-large-patch14 |
| laion/clap-htsat-unfused | Audio and text embeddings (sound recipe) | Apache 2.0 | https://huggingface.co/laion/clap-htsat-unfused |
| openai/whisper-large-v3 | Speech to text (speech recipe) | Apache 2.0 | https://huggingface.co/openai/whisper-large-v3 |
