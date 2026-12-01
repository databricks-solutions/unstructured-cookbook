# Databricks notebook source
# MAGIC %md
# MAGIC # CLIP ViT-L/14 - register to Unity Catalog and serve on GPU
# MAGIC
# MAGIC Downloads `openai/clip-vit-large-patch14` (MIT license) from Hugging Face, **bundles the weights
# MAGIC as MLflow artifacts** (so the endpoint does not download from HF at startup), registers the model
# MAGIC to Unity Catalog, and deploys an always-on `GPU_SMALL` endpoint (widget `scale_to_zero` to change).
# MAGIC
# MAGIC One endpoint, two modes (both land in the same 768-dim CLIP space):
# MAGIC | input column | meaning | used for |
# MAGIC |---|---|---|
# MAGIC | `model_input` | base64 JPEG/PNG | index time: embed video frames |
# MAGIC | `text` | query string | query time: embed the search text |
# MAGIC
# MAGIC Send exactly one of the two per row. Output: `ARRAY<DOUBLE>` (768), L2-normalized.

# COMMAND ----------

# MAGIC %pip install torch torchvision transformers==4.41.2 pillow mlflow==3.12.0 "numpy<2" --quiet
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "unstructured_data")
dbutils.widgets.text("endpoint_name", "clip_embedding_endpoint")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name")
# Off by default: the app and the recipes call these endpoints, and a cold start takes minutes. "true" saves cost when idle.
dbutils.widgets.dropdown("scale_to_zero", "false", ["false", "true"])
SCALE_TO_ZERO = dbutils.widgets.get("scale_to_zero") == "true"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.clip_vit_large_patch14"
HF_MODEL = "openai/clip-vit-large-patch14"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 - Download the weights once and save them locally (become MLflow artifacts)

# COMMAND ----------

import os
from transformers import CLIPModel, CLIPProcessor

LOCAL_DIR = "/tmp/clip-vit-large-patch14"
CLIPModel.from_pretrained(HF_MODEL).save_pretrained(LOCAL_DIR)
CLIPProcessor.from_pretrained(HF_MODEL).save_pretrained(LOCAL_DIR)
print(sorted(os.listdir(LOCAL_DIR)))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 - pyfunc wrapper (moves the model to CUDA when a GPU is present)

# COMMAND ----------

import base64, io
import mlflow
import pandas as pd


class CLIPEmbedding(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        path = context.artifacts["clip"]
        self.model = CLIPModel.from_pretrained(path).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(path)

    def _norm(self, t):
        return (t / t.norm(dim=-1, keepdim=True)).cpu().tolist()

    def predict(self, context, df):
        from PIL import Image
        torch = self.torch
        out = [None] * len(df)
        img_col = df["model_input"] if "model_input" in df else pd.Series([None] * len(df))
        txt_col = df["text"] if "text" in df else pd.Series([None] * len(df))
        img_idx = [i for i, v in enumerate(img_col) if isinstance(v, str) and v]
        txt_idx = [i for i, v in enumerate(txt_col) if isinstance(v, str) and v and i not in img_idx]
        with torch.no_grad():
            if img_idx:
                imgs = [Image.open(io.BytesIO(base64.b64decode(img_col.iloc[i]))).convert("RGB") for i in img_idx]
                px = self.processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
                for i, e in zip(img_idx, self._norm(self.model.get_image_features(pixel_values=px))):
                    out[i] = e
            if txt_idx:
                tok = self.processor(text=[txt_col.iloc[i] for i in txt_idx], return_tensors="pt",
                                     padding=True, truncation=True).to(self.device)
                for i, e in zip(txt_idx, self._norm(self.model.get_text_features(**tok))):
                    out[i] = e
        # plain list of vectors -> {"predictions": [[...], ...]} so ai_query(..., returnType => 'ARRAY<DOUBLE>') works
        return out

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 - Local test + signature (both columns optional)

# COMMAND ----------

from PIL import Image
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, ColSpec, TensorSpec
import numpy as np

buf = io.BytesIO()
Image.new("RGB", (224, 224), color=(255, 255, 255)).save(buf, format="PNG")
test_b64 = base64.b64encode(buf.getvalue()).decode()
example = pd.DataFrame({"model_input": [test_b64, None], "text": [None, "a cartoon of breakfast cereal"]})


class _Ctx:  # minimal stand-in for PythonModelContext
    artifacts = {"clip": LOCAL_DIR}


m = CLIPEmbedding(); m.load_context(_Ctx())
res = m.predict(None, example)
print("dims:", [len(x) for x in res])
assert all(len(x) == 768 for x in res)

signature = ModelSignature(
    inputs=Schema([ColSpec("string", "model_input", required=False), ColSpec("string", "text", required=False)]),
    outputs=Schema([TensorSpec(np.dtype("float64"), (-1,))]),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 - Log with bundled weights and register to UC

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
pip_requirements = [
    "--extra-index-url https://download.pytorch.org/whl/cu121",
    "mlflow==3.12.0", "torch==2.3.1+cu121", "torchvision==0.18.1+cu121",
    "transformers==4.41.2", "pillow", "pandas", "numpy<2", "setuptools<70.0.0",
]
with mlflow.start_run(run_name="clip_vit_large_patch14_registration"):
    info = mlflow.pyfunc.log_model(
        name="clip_embedding",
        python_model=CLIPEmbedding(),
        artifacts={"clip": LOCAL_DIR},
        signature=signature,
        input_example=example,
        pip_requirements=pip_requirements,
        registered_model_name=MODEL_NAME,
    )
version = info.registered_model_version
print(f"Registered {MODEL_NAME} v{version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 - Create or update the GPU endpoint (always on by default)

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
print(f"Endpoint {ENDPOINT_NAME} provisioning (GPU endpoints take ~10-20 min).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Using it from SQL (once READY)
# MAGIC ```sql
# MAGIC -- image (index time)
# MAGIC SELECT ai_query('clip_embedding_endpoint', named_struct('model_input', b64), returnType => 'ARRAY<DOUBLE>')
# MAGIC -- text (query time)
# MAGIC SELECT ai_query('clip_embedding_endpoint', named_struct('text', 'a dog running'), returnType => 'ARRAY<DOUBLE>')
# MAGIC ```
