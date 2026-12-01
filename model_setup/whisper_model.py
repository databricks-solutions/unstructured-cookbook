# Databricks notebook source
# MAGIC %md
# MAGIC # Whisper Large v3 - register to Unity Catalog and serve on GPU
# MAGIC
# MAGIC Downloads `openai/whisper-large-v3` (Apache-2.0 license) from Hugging Face, **bundles the weights (fp16) as MLflow
# MAGIC artifacts**, registers a custom pyfunc to Unity Catalog, and deploys an always-on `GPU_SMALL` endpoint (widget `scale_to_zero` to change).
# MAGIC
# MAGIC **Why not `system.ai.whisper_large_v3`:** endpoints created from it after the Nov 2026 serving rollout ran on CPU
# MAGIC with no error (GPU 0%, ~80 s for a 34 s clip vs ~6 s on GPU; same result in two workspaces and with either endpoint config). This wrapper:
# MAGIC - moves the model to CUDA explicitly (fp16), like the CLIP / CLAP models in this folder
# MAGIC - **refuses to start on CPU** (`require_gpu=True`), so a missing GPU fails the deployment instead of running 13x slower
# MAGIC - prints the torch / CUDA / device line at load, visible in the endpoint's service logs
# MAGIC
# MAGIC | input column | type | meaning |
# MAGIC |---|---|---|
# MAGIC | `audio` | binary (base64 in JSON) | WAV / FLAC / OGG bytes, any sample rate, mono or stereo |
# MAGIC
# MAGIC Output: one transcript string per row. Audio longer than 30 s is cut into 30 s windows and the texts are joined.

# COMMAND ----------

# MAGIC %pip install torch==2.7.1 transformers==4.46.3 soundfile mlflow==3.12.0 "numpy<2" --quiet
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "unstructured_data")
dbutils.widgets.text("endpoint_name", "whisper_large_v3")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
# Off by default: the app and the recipes call these endpoints, and a cold start takes minutes. "true" saves cost when idle.
dbutils.widgets.dropdown("scale_to_zero", "false", ["false", "true"])
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero") == "true"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.whisper_large_v3"
HF_MODEL = "openai/whisper-large-v3"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Download the weights once (fp16, ~3 GB) and save them locally (become MLflow artifacts)

# COMMAND ----------

import os
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

LOCAL_DIR = "/tmp/whisper-large-v3"
WhisperForConditionalGeneration.from_pretrained(HF_MODEL, torch_dtype=torch.float16).save_pretrained(LOCAL_DIR)
WhisperProcessor.from_pretrained(HF_MODEL).save_pretrained(LOCAL_DIR)
print(sorted(os.listdir(LOCAL_DIR)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - pyfunc wrapper (explicit CUDA, fail loudly without a GPU)

# COMMAND ----------

import base64, io
import mlflow
import numpy as np
import pandas as pd

SR = 16000
WINDOW_S = 30          # Whisper's native window


class WhisperTranscriber(mlflow.pyfunc.PythonModel):
    def __init__(self, require_gpu=True, batch_size=8):
        self.require_gpu = require_gpu
        self.batch_size = batch_size

    def load_context(self, context):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        cuda = torch.cuda.is_available()
        print(f"[whisper] torch={torch.__version__} cuda_build={torch.version.cuda} cuda_available={cuda} "
              f"device={torch.cuda.get_device_name(0) if cuda else 'cpu'}", flush=True)
        if self.require_gpu and not cuda:
            raise RuntimeError("Whisper endpoint needs a GPU but torch.cuda.is_available() is False. "
                               "Refusing to run on CPU (it would be ~13x slower).")
        self.torch = torch
        self.device = "cuda" if cuda else "cpu"
        self.dtype = torch.float16 if cuda else torch.float32
        path = context.artifacts["whisper"]
        self.processor = WhisperProcessor.from_pretrained(path)
        self.model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=self.dtype).to(self.device).eval()

    @staticmethod
    def _decode(v):
        """bytes (or base64 str) -> 16 kHz mono float32."""
        import soundfile as sf
        b = base64.b64decode(v) if isinstance(v, str) else bytes(v)
        y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * SR / sr)), np.arange(len(y)), y).astype(np.float32)
        return y

    def predict(self, context, df):
        torch = self.torch
        col = df["audio"] if "audio" in df else df.iloc[:, 0]
        windows, owner = [], []                       # (row, window) pairs, so long rows are split and re-joined
        for row, v in enumerate(col):
            y = self._decode(v)
            step = WINDOW_S * SR
            for s in range(0, max(len(y), 1), step):
                seg = y[s:s + step]
                if len(seg) >= SR // 2 or s == 0:     # drop a trailing window shorter than 0.5 s
                    windows.append(seg); owner.append(row)
        texts = [""] * len(windows)
        with torch.no_grad():
            for i in range(0, len(windows), self.batch_size):
                feats = self.processor(windows[i:i + self.batch_size], sampling_rate=SR,
                                       return_tensors="pt").input_features.to(self.device, self.dtype)
                ids = self.model.generate(feats, task="transcribe", max_new_tokens=440)
                for j, t in enumerate(self.processor.batch_decode(ids, skip_special_tokens=True)):
                    texts[i + j] = t.strip()
        out = [[] for _ in range(len(col))]
        for row, t in zip(owner, texts):
            out[row].append(t)
        # plain list of strings -> {"predictions": ["...", ...]}, works with ai_query(..., returnType => 'STRING')
        return [" ".join(p).strip() for p in out]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Local test on CPU (first 12 s of a cookbook clip) + signature

# COMMAND ----------

import soundfile as sf
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, ColSpec

clip = f"/Volumes/{CATALOG}/{SCHEMA}/speech_samples/voa_american_inventions_television.wav"
y, sr = sf.read(clip, dtype="float32", always_2d=True)
buf = io.BytesIO(); sf.write(buf, y[: 12 * sr], sr, format="WAV", subtype="PCM_16")
sample = buf.getvalue()


class _Ctx:  # minimal stand-in for PythonModelContext
    artifacts = {"whisper": LOCAL_DIR}


m = WhisperTranscriber(require_gpu=False); m.load_context(_Ctx())
res = m.predict(None, pd.DataFrame({"audio": [sample]}))
print(res)
assert len(res) == 1 and len(res[0]) > 20
del m

signature = ModelSignature(inputs=Schema([ColSpec("binary", "audio")]), outputs=Schema([ColSpec("string")]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Log with bundled weights and register to UC

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
# Pin the torch / torchvision pair the serving image ships (cu118). A plain torch==2.7.1 pulls the cu126 build, then
# the image adds torchvision+cu118 and transformers fails to import ("operator torchvision::nms does not exist").
pip_requirements = ["--extra-index-url https://download.pytorch.org/whl/cu118",
                    "mlflow==3.12.0", "torch==2.7.1+cu118", "torchvision==0.22.1+cu118",
                    "transformers==4.46.3", "soundfile", "pandas", "numpy<2"]
with mlflow.start_run(run_name="whisper_large_v3_registration"):
    info = mlflow.pyfunc.log_model(
        name="whisper",
        python_model=WhisperTranscriber(require_gpu=True),
        artifacts={"whisper": LOCAL_DIR},
        signature=signature,
        pip_requirements=pip_requirements,
        registered_model_name=MODEL_NAME,
    )
version = info.registered_model_version
print(f"Registered {MODEL_NAME} v{version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Create or update the GPU endpoint (always on by default, 0-4 concurrency)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput, EndpointTag

w = WorkspaceClient()
entity = ServedEntityInput(entity_name=MODEL_NAME, entity_version=str(version),
                           workload_type="GPU_SMALL", workload_size="Small", scale_to_zero_enabled=SCALE_TO_ZERO)
existing = {e.name for e in w.serving_endpoints.list()}
if ENDPOINT_NAME in existing:
    w.serving_endpoints.update_config(name=ENDPOINT_NAME, served_entities=[entity])
else:
    w.serving_endpoints.create(name=ENDPOINT_NAME, config=EndpointCoreConfigInput(served_entities=[entity]),
                               tags=[EndpointTag(key="project", value="unstructured-cookbook")])
print(f"Endpoint {ENDPOINT_NAME} provisioning (GPU endpoints take ~10-30 min).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 - Wait for READY, then check it really runs on the GPU

# COMMAND ----------

import time, requests

t0 = time.time()
while True:
    st = w.api_client.do("GET", f"/api/2.0/serving-endpoints/{ENDPOINT_NAME}")["state"]
    if st["config_update"] != "IN_PROGRESS":
        break
    if time.time() - t0 > 3600:
        raise TimeoutError("endpoint not ready after 60 min")
    time.sleep(30)
assert st["ready"] == "READY", st
print(f"READY after {time.time() - t0:.0f}s")

url = f"{w.config.host}/serving-endpoints/{ENDPOINT_NAME}/invocations"
body = {"dataframe_records": [{"audio": base64.b64encode(sample).decode()}]}
for i in range(3):
    t = time.time()
    r = requests.post(url, headers=w.config.authenticate(), json=body, timeout=900)
    r.raise_for_status()
    print(f"call {i}: {time.time() - t:.1f}s  {r.json()['predictions'][0][:100]}")

se = w.api_client.do("GET", f"/api/2.0/serving-endpoints/{ENDPOINT_NAME}")["config"]["served_entities"][0]["name"]
logs = w.api_client.do("GET", f"/api/2.0/serving-endpoints/{ENDPOINT_NAME}/served-models/{se}/logs").get("logs", "")
print([l for l in logs.splitlines() if "[whisper]" in l][-1:])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Using it from SQL (once READY)
# MAGIC ```sql
# MAGIC SELECT ai_query('whisper_large_v3', named_struct('audio', content), returnType => 'STRING')
# MAGIC FROM read_files('/Volumes/.../speech_samples', format => 'binaryFile')
# MAGIC ```
