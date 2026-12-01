# Databricks notebook source
# MAGIC %md
# MAGIC # CLAP (laion/clap-htsat-unfused) - register to Unity Catalog and serve on GPU
# MAGIC
# MAGIC CLAP embeds **audio and text into one 512-dim space**, so a single model gives:
# MAGIC - **zero-shot sound classification**: cosine(audio, text label) over a label list (e.g. AudioSet names)
# MAGIC - **text-to-audio search**: embed the query text, nearest-neighbour over audio embeddings
# MAGIC
# MAGIC Model: https://huggingface.co/laion/clap-htsat-unfused (Apache-2.0). Weights are bundled as MLflow
# MAGIC artifacts. No Databricks-hosted audio classifier exists (checked 2026-11-26).
# MAGIC
# MAGIC | input column | meaning |
# MAGIC |---|---|
# MAGIC | `audio_b64` | base64 audio file (WAV/FLAC/OGG/MP3); decoded, mixed to mono, resampled to 48 kHz |
# MAGIC | `text` | label or query string |
# MAGIC
# MAGIC Send exactly one per row. Output: `ARRAY<DOUBLE>` (512), L2-normalized.
# MAGIC The unfused HTSAT model looks at a ~10 s window; longer clips are truncated by the processor.

# COMMAND ----------

# MAGIC %pip install torch transformers==4.41.2 librosa soundfile mlflow==3.12.0 "numpy<2" --quiet
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "unstructured_data")
dbutils.widgets.text("endpoint_name", "clap_embedding_endpoint")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
# Off by default: the app and the recipes call these endpoints, and a cold start takes minutes. "true" saves cost when idle.
dbutils.widgets.dropdown("scale_to_zero", "false", ["false", "true"])
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero") == "true"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.clap_htsat_unfused"
HF_MODEL = "laion/clap-htsat-unfused"

# COMMAND ----------

import os
from transformers import ClapModel, ClapProcessor

LOCAL_DIR = "/tmp/clap-htsat-unfused"
ClapModel.from_pretrained(HF_MODEL).save_pretrained(LOCAL_DIR)
ClapProcessor.from_pretrained(HF_MODEL).save_pretrained(LOCAL_DIR)
print(sorted(os.listdir(LOCAL_DIR)))

# COMMAND ----------

import base64, io
import mlflow
import pandas as pd


class CLAPEmbedding(mlflow.pyfunc.PythonModel):
    SR = 48_000

    def load_context(self, context):
        import torch
        from transformers import ClapModel, ClapProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        path = context.artifacts["clap"]
        self.model = ClapModel.from_pretrained(path).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(path)

    def _decode(self, b64):
        import librosa, soundfile as sf
        raw = base64.b64decode(b64)
        try:
            y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
        except Exception:  # e.g. MP3 -> librosa/audioread fallback
            y, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
        if sr != self.SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.SR)
        return y

    def _norm(self, t):
        return (t / t.norm(dim=-1, keepdim=True)).cpu().tolist()

    def predict(self, context, df):
        torch = self.torch
        out = [None] * len(df)
        a_col = df["audio_b64"] if "audio_b64" in df else pd.Series([None] * len(df))
        t_col = df["text"] if "text" in df else pd.Series([None] * len(df))
        a_idx = [i for i, v in enumerate(a_col) if isinstance(v, str) and v]
        t_idx = [i for i, v in enumerate(t_col) if isinstance(v, str) and v and i not in a_idx]
        with torch.no_grad():
            if a_idx:
                waves = [self._decode(a_col.iloc[i]) for i in a_idx]
                feats = self.processor(audios=waves, sampling_rate=self.SR, return_tensors="pt").to(self.device)
                for i, e in zip(a_idx, self._norm(self.model.get_audio_features(**feats))):
                    out[i] = e
            if t_idx:
                tok = self.processor(text=[t_col.iloc[i] for i in t_idx], return_tensors="pt", padding=True).to(self.device)
                for i, e in zip(t_idx, self._norm(self.model.get_text_features(**tok))):
                    out[i] = e
        # plain list of vectors -> {"predictions": [[...], ...]} so ai_query(..., returnType => 'ARRAY<DOUBLE>') works
        return out

# COMMAND ----------

import numpy as np, soundfile as sf
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, ColSpec, TensorSpec

# 1 s 440 Hz tone as a synthetic test clip
sr = 48_000
tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype("float32")
buf = io.BytesIO(); sf.write(buf, tone, sr, format="WAV")
test_b64 = base64.b64encode(buf.getvalue()).decode()
example = pd.DataFrame({"audio_b64": [test_b64, None], "text": [None, "a dog barking"]})


class _Ctx:
    artifacts = {"clap": LOCAL_DIR}


m = CLAPEmbedding(); m.load_context(_Ctx())
res = m.predict(None, example)
print("dims:", [len(x) for x in res]); assert all(len(x) == 512 for x in res)

# sanity: the tone should be closer to "a pure sine tone" than to "a dog barking"
labels = ["a pure sine tone beep", "a dog barking", "people talking", "rain"]
lab = m.predict(None, pd.DataFrame({"text": labels}))
sims = [float(np.dot(res[0], e)) for e in lab]
print(dict(zip(labels, [round(s, 3) for s in sims])))

signature = ModelSignature(
    inputs=Schema([ColSpec("string", "audio_b64", required=False), ColSpec("string", "text", required=False)]),
    outputs=Schema([TensorSpec(np.dtype("float64"), (-1,))]),
)

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
pip_requirements = [
    "--extra-index-url https://download.pytorch.org/whl/cu121",
    "mlflow==3.12.0", "torch==2.3.1+cu121", "transformers==4.41.2",
    "librosa", "soundfile", "pandas", "numpy<2", "setuptools<70.0.0",
]
with mlflow.start_run(run_name="clap_htsat_unfused_registration"):
    info = mlflow.pyfunc.log_model(
        name="clap_embedding",
        python_model=CLAPEmbedding(),
        artifacts={"clap": LOCAL_DIR},
        signature=signature,
        input_example=example,
        pip_requirements=pip_requirements,
        registered_model_name=MODEL_NAME,
    )
version = info.registered_model_version
print(f"Registered {MODEL_NAME} v{version}")

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput, EndpointTag

w = WorkspaceClient()
entity = ServedEntityInput(entity_name=MODEL_NAME, entity_version=str(version),
                           workload_type="GPU_SMALL", workload_size="Small", scale_to_zero_enabled=SCALE_TO_ZERO)
if ENDPOINT_NAME in {e.name for e in w.serving_endpoints.list()}:
    w.serving_endpoints.update_config(name=ENDPOINT_NAME, served_entities=[entity])
else:
    w.serving_endpoints.create(name=ENDPOINT_NAME, config=EndpointCoreConfigInput(served_entities=[entity]),
                               tags=[EndpointTag(key="project", value="unstructured-cookbook")])
print(f"Endpoint {ENDPOINT_NAME} provisioning.")
