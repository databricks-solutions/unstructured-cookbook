"""Static description of each recipe: where its data lives and how to search it (GA vs Beta)."""
import os

CATALOG = os.getenv("COOKBOOK_CATALOG", "main")
SCHEMA = os.getenv("COOKBOOK_SCHEMA", "unstructured_data")
FQ = f"{CATALOG}.{SCHEMA}"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}"

TEXT_EMBED = "databricks-qwen3-embedding-0-6b"
CLIP = "clip_embedding_endpoint"
CLAP = "clap_embedding_endpoint"
WHISPER = "whisper_large_v3"

# search kind: "text" = managed text embeddings (GA) / qwen3 via ai_query (Beta)
#              "clap" / "clip" = query text embedded by our own endpoint in text mode
RECIPES = [
    {
        "id": "w2", "num": "01", "label": "PDF · Forms", "title": "W-2 tax forms",
        "blurb": "Ten synthetic W-2s. Each parsed layout element becomes one chunk, so every box stays intact.",
        "volume": "w2_sample", "preview": "pdf", "search": "text",
        "ga": {"steps": ["Volume", "ai_parse_document", "1 element = 1 chunk", "Databricks AI Search"],
               "table": "w2_chunks_ga", "index": "w2_chunks_ga_index"},
        "beta": {"steps": ["Volume", "ai_parse_document", "ai_prep_search (Beta)", "Vector optimization (Beta)"],
                 "table": "w2_chunks_beta"},
        "queries": ["What were the box 1 wages on the W-2 issued by Hall Ltd Group?",
                    "Which W-2 shows state income tax for Ohio?"],
        "source": {"links": [["Kaggle · Fake W-2 (US Tax Form) Dataset", "https://www.kaggle.com/datasets/mcvishnu1/fake-w2-us-tax-form-dataset"]], "license": "CC0 · synthetic, no real PII"},
    },
    {
        "id": "research", "num": "02", "label": "PDF · Papers", "title": "Research papers",
        "blurb": "LLaMA and Chain-of-Thought Prompting. Text is grouped by section; tables and figures stay whole.",
        "volume": "research_papers", "preview": "pdf", "search": "text",
        "ga": {"steps": ["Volume", "ai_parse_document", "Section-aware chunks", "Databricks AI Search"],
               "table": "research_chunks_ga", "index": "research_chunks_ga_index"},
        "beta": {"steps": ["Volume", "ai_parse_document", "ai_prep_search (Beta)", "Vector optimization (Beta)"],
                 "table": "research_chunks_beta"},
        "queries": ["How many tokens was LLaMA-65B trained on?",
                    "What is chain-of-thought prompting?",
                    "Which table shows results on the GSM8K benchmark?"],
        "source": {"links": [["arXiv 2302.13971 (LLaMA)", "https://arxiv.org/abs/2302.13971"], ["arXiv 2201.11903 (Chain-of-Thought)", "https://arxiv.org/abs/2201.11903"]], "license": "CC BY 4.0"},
    },
    {
        "id": "pptx", "num": "03", "label": "PowerPoint", "title": "Slide decks",
        "blurb": "A 28-slide NASA deck. One slide is one chunk, with the slide title in front.",
        "volume": "pptx", "preview": "slides", "search": "text",
        "ga": {"steps": ["Volume", "ai_parse_document", "1 slide = 1 chunk", "Databricks AI Search"],
               "table": "pptx_chunks_ga", "index": "pptx_chunks_ga_index"},
        "beta": {"steps": ["Volume", "ai_parse_document", "ai_prep_search (Beta)", "Vector optimization (Beta)"],
                 "table": "pptx_chunks_beta"},
        "queries": ["How big is the Hubble Space Telescope mirror?",
                    "How many Earths would it take to equal the weight of the Sun?",
                    "What analogy compares the size of a planet to a star?"],
        "source": {"links": [["NASA Science · Interactive PowerPoint slides", "https://science.nasa.gov/resource/collection-of-interactive-powerpoint-slides-to-be-used-in-public-engagement/"]], "license": "Courtesy NASA/JPL-Caltech · JPL Image Use Policy (any use, credit, no endorsement)"},
    },
    {
        "id": "speech", "num": "04", "label": "Audio · Speech", "title": "Speech recordings",
        "blurb": "Two meetings, two narrated stories and a Spanish fable. Speech becomes text in timed windows you can jump to.",
        "volume": "speech_samples", "preview": "audio", "search": "text",
        "ga": {"steps": ["Volume", "30 s pieces", "Whisper endpoint", "Databricks AI Search"],
               "table": "speech_chunks_ga", "index": "speech_chunks_ga_index"},
        "beta": {"steps": ["Volume", "ai_transcribe (Beta)", "45 s windows + coverage check", "Vector optimization (Beta)"],
                 "table": "speech_chunks_beta"},
        "queries": ["Who invented the television?", "When did the Wright brothers first fly?",
                    "What are they designing in the meeting?", "¿Por qué la zorra no comió las uvas?"],
        "source": {"links": [["AMI Meeting Corpus", "https://groups.inf.ed.ac.uk/ami/corpus/"],
                             ["VOA Learning English", "https://learningenglish.voanews.com/"],
                             ["LibriVox", "https://archive.org/details/fabulas_esopo_01_librivox"]],
                   "license": "AMI CC BY 4.0 · VOA and LibriVox public domain"},
    },
    {
        "id": "sound", "num": "05", "label": "Audio · Sounds", "title": "Sound effects",
        "blurb": "Twenty clips, no speech. CLAP hears the audio, labels it zero-shot and finds it from a text description.",
        "volume": "sound_effects", "preview": "sounds", "search": "clap",
        "ga": {"steps": ["Volume", "CLAP embeddings", "Zero-shot labels", "Databricks AI Search"],
               "table": "sound_chunks_ga", "index": "sound_chunks_ga_index"},
        "beta": {"steps": ["Volume", "CLAP embeddings", "Zero-shot labels", "Vector optimization (Beta)"],
                 "table": "sound_chunks_beta"},
        "queries": ["glass breaking", "a dog barking angrily", "rain falling on a roof", "a crowd of people clapping"],
        "source": {"links": [["FSD50K (Zenodo 4060432)", "https://zenodo.org/records/4060432"]], "license": "14 CC0 · 6 CC-BY 3.0 (attribution per clip)"},
    },
    {
        "id": "video", "num": "06", "label": "Video", "title": "Video",
        "blurb": "A 1939 cartoon. Keyframes are cut into scenes and each scene gets one short caption; CLIP embeds both the frame and its caption.",
        "volume": "video_clips_sample", "preview": "video", "search": "clip",
        "ga": {"steps": ["Volume", "Keyframes + CLIP", "1 caption per scene", "Databricks AI Search (hybrid)"],
               "table": "video_chunks_ga", "index": "video_chunks_ga_index"},
        "beta": {"steps": ["Volume", "Keyframes + CLIP", "1 caption per scene", "Vector optimization (Beta)"],
                 "table": "video_chunks_beta"},
        "queries": ["a chef lifting a giant salt shaker", "a cartoon box of cereal", "title card"],
        "source": {"links": [["Internet Archive · Breakfast Pals (1939)", "https://archive.org/details/Breakfas1939"]], "license": "Public domain"},
    },
]
BY_ID = {r["id"]: r for r in RECIPES}

# ---------- stage map shown at the top of each recipe page ----------
# Each stage lists the ways the cookbook does it. A box is a product (or, for our own custom steps, a short hint)
# plus the API it uses, linked to its doc page. Beta = the docs mark it Beta.
D = "https://docs.databricks.com/aws/en/"
_FN = lambda f: D + "sql/language-manual/functions/" + f
_FM = D + "machine-learning/foundation-model-apis/supported-models"
_CUSTOM = D + "machine-learning/model-serving/custom-models"
_CTAS = D + "sql/language-manual/sql-ref-syntax-ddl-create-table-using"


def _box(product, api, href, beta=False, model=None):
    return {"product": product, "api": api, "href": href, "beta": beta, "model": model}


_QWEN = {"name": "Qwen3", "href": _FM + "#alibaba-cloud-qwen3-embedding-06b"}
_SOURCE = {"name": "Source", "boxes": [_box("Unity Catalog", "Volumes", D + "volumes/")]}
_PARSE = {"name": "Parse", "boxes": [_box("AI Functions", "ai_parse_document", _FN("ai_parse_document"))]}
_PREP = _box("AI Functions", "ai_prep_search", _FN("ai_prep_search"), beta=True)
_EMBED_TEXT = {"name": "Embed", "boxes": [
    _box("Databricks AI Search", "Delta Sync", D + "vector-search/create-vector-search", model=_QWEN),
    _box("AI Functions", "ai_query", _FN("ai_query"), model=_QWEN)]}
_INDEX = {"name": "Index", "boxes": [
    _box("Databricks AI Search", "Delta Sync index", D + "vector-search/create-vector-search"),
    _box("Lakebase Search", "lakebase_ann · bm25", D + "oltp/projects/lakebase-search"),
    _box("Vector optimization", "VECTOR INDEX", D + "optimizations/vector-optimization", beta=True)]}
_SEARCH = {"name": "Search", "boxes": [
    _box("Databricks AI Search", "similarity_search", D + "vector-search/query-vector-search"),
    _box("Lakebase Search", "<=> · <@>", D + "oltp/projects/lakebase-search"),
    _box("Vector optimization", "NEAREST BY", D + "sql/language-manual/sql-ref-syntax-qry-select-nearest-by", beta=True)]}


def _embed_custom(model, name="Embed"):   # our own CLAP / CLIP endpoint, called with ai_query
    return {"name": name, "boxes": [_box("AI Functions", "ai_query", _FN("ai_query"), model={"name": model, "href": _CUSTOM})]}


STAGES = {
    "w2": [_SOURCE, _PARSE,
           {"name": "Chunk", "boxes": [_box("1 element = 1 chunk", "variant_explode", _FN("variant_explode")), _PREP]},
           _EMBED_TEXT, _INDEX, _SEARCH],
    "research": [_SOURCE, _PARSE,
                 {"name": "Chunk", "boxes": [_box("Section-aware chunks", "applyInPandas", D + "pandas/pandas-function-apis"), _PREP]},
                 _EMBED_TEXT, _INDEX, _SEARCH],
    "pptx": [_SOURCE, _PARSE,
             {"name": "Chunk", "boxes": [_box("1 slide = 1 chunk", "GROUP BY", D + "sql/language-manual/sql-ref-syntax-qry-select-groupby"), _PREP]},
             _EMBED_TEXT, _INDEX, _SEARCH],
    "speech": [_SOURCE,
               {"name": "Parse", "boxes": [   # transcription is the "parse" for audio
                   _box("AI Functions", "ai_query", _FN("ai_query"), model={"name": "Whisper", "href": _CUSTOM}),
                   _box("AI Functions", "ai_transcribe", _FN("ai_transcribe"), beta=True)]},
               {"name": "Chunk", "boxes": [
                   _box("1 piece = 1 chunk", "CREATE TABLE AS", _CTAS),
                   _box("45 s windows", "window functions", D + "sql/language-manual/sql-ref-window-functions")]},
               _EMBED_TEXT, _INDEX, _SEARCH],
    # sound and video: "+" boxes are add-ons attached to every chunk, not alternatives
    "sound": [_SOURCE,
              {"name": "Parse", "boxes": [_box("Read audio", "read_files", _FN("read_files"))]},
              {"name": "Chunk", "boxes": [_box("1 clip = 1 chunk", "CREATE TABLE AS", _CTAS),
                                          _box("+ Zero-shot labels", "vector_cosine_similarity", _FN("vector_cosine_similarity"))]},
              _embed_custom("CLAP"), _INDEX, _SEARCH],
    "video": [_SOURCE,
              {"name": "Parse", "boxes": [_box("Keyframes", "OpenCV", "https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html")]},
              {"name": "Chunk", "boxes": [_box("1 keyframe = 1 chunk", "CREATE TABLE AS", _CTAS),
                                          _box("+ Scene caption", "ai_query", _FN("ai_query"),
                                               model={"name": "Gemini", "href": _FM + "#gemini-3-1-flash-lite"})]},
              {"name": "Embed", "boxes": [
                  _box("AI Functions", "ai_query", _FN("ai_query"), model={"name": "CLIP", "href": _CUSTOM}),
                  _box("+ Caption", "ai_query", _FN("ai_query"), model={"name": "CLIP", "href": _CUSTOM})]},
              _INDEX, _SEARCH],
}
for _r in RECIPES:
    _r["stages"] = STAGES[_r["id"]]

# "Notebook example on GitHub" button: base URL of the repo's notebooks folder (the button opens the recipe's folder), e.g.
# https://github.com/<org>/<repo>/tree/main/notebooks/ . Empty = button hidden.
GITHUB_NOTEBOOKS = os.getenv("COOKBOOK_GITHUB_NOTEBOOKS", "")

