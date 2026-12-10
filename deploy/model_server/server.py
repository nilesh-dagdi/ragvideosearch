"""SceneSeek remote embedding model server (SigLIP 2 + BGE-M3).

Runs on the GPU host (vaultstackai) and is reached over an SSH local-forward.
Loads both models once, keeps them on GPU, and serves L2-normalized vectors.

Endpoints
    GET  /health
    POST /embed/visual-images   {"images": [<base64 jpeg/png>, ...]}
    POST /embed/visual-text     {"texts": [str, ...]}
    POST /embed/text            {"texts": [str, ...]}
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

LOG = logging.getLogger("sceneseek.model_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SIGLIP_ID = os.environ.get("SIGLIP_MODEL", "google/siglip2-base-patch16-224")
BGE_ID = os.environ.get("BGE_MODEL", "BAAI/bge-m3")
DEVICE = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
GPU_CONCURRENCY = int(os.environ.get("GPU_CONCURRENCY", "1"))
DTYPE = torch.float16 if DEVICE.startswith("cuda") else torch.float32

_state: dict[str, Any] = {
    "siglip": None,
    "processor": None,
    "bge": None,
    "siglip_dim": None,
    "bge_dim": None,
    "error": None,
}
_lock = threading.Lock()
_gpu_sem = asyncio.Semaphore(GPU_CONCURRENCY)


def _ensure_loaded() -> None:
    if _state["siglip"] is not None and _state["bge"] is not None:
        return
    with _lock:
        if _state["siglip"] is not None and _state["bge"] is not None:
            return
        try:
            LOG.info("loading SigLIP model %s on %s", SIGLIP_ID, DEVICE)
            # AutoModel handles both the `siglip` (v1) and `siglip2` architectures;
            # the google/siglip2-base-patch16-224 checkpoint declares `model_type:
            # siglip`, so hard-coding Siglip2Model causes a patch-embedding mismatch.
            from transformers import AutoModel, AutoProcessor

            processor = AutoProcessor.from_pretrained(SIGLIP_ID)
            siglip = (
                AutoModel.from_pretrained(SIGLIP_ID, torch_dtype=DTYPE).to(DEVICE).eval()
            )
            siglip_dim = int(getattr(siglip.config, "projection_dim", 0) or 768)

            LOG.info("loading BGE-M3 model %s on %s", BGE_ID, DEVICE)
            from sentence_transformers import SentenceTransformer

            bge = SentenceTransformer(BGE_ID, device=DEVICE)
            if DEVICE.startswith("cuda"):
                bge = bge.half()
            bge_dim = int(bge.get_sentence_embedding_dimension())

            _state.update(
                siglip=siglip,
                processor=processor,
                bge=bge,
                siglip_dim=siglip_dim,
                bge_dim=bge_dim,
                error=None,
            )
            LOG.info("models ready (siglip_dim=%s, bge_dim=%s)", siglip_dim, bge_dim)
        except Exception as exc:  # noqa: BLE001 - surface any load failure via /health
            _state["error"] = f"{type(exc).__name__}: {exc}"
            LOG.exception("model load failed")
            raise


def _require_loaded() -> None:
    _ensure_loaded()
    if _state["error"]:
        raise HTTPException(status_code=503, detail=_state["error"])


def _decode_image(data: str) -> Image.Image:
    if "," in data and data.strip().lower().startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}") from exc


def _to_features(output: Any) -> torch.Tensor:
    # transformers >=5 returns a model output object from get_*_features.
    features = getattr(output, "pooler_output", None)
    if features is None:
        features = getattr(output, "last_hidden_state", output)
    return features


def _embed_images(images: list[Image.Image]) -> np.ndarray:
    processor = _state["processor"]
    model = _state["siglip"]
    inputs = processor(images=images, return_tensors="pt")
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
    with torch.inference_mode():
        features = _to_features(model.get_image_features(**inputs))
    features = F.normalize(features.float(), dim=-1)
    return features.cpu().numpy().astype(np.float32)


def _embed_visual_text(texts: list[str]) -> np.ndarray:
    processor = _state["processor"]
    model = _state["siglip"]
    inputs = processor(text=texts, return_tensors="pt", padding="max_length", truncation=True)
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
    with torch.inference_mode():
        features = _to_features(model.get_text_features(**inputs))
    features = F.normalize(features.float(), dim=-1)
    return features.cpu().numpy().astype(np.float32)


def _embed_text(texts: list[str], batch_size: int) -> np.ndarray:
    bge = _state["bge"]
    vectors = bge.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


class ImagesRequest(BaseModel):
    images: list[str] = Field(min_length=1)
    batch_size: int | None = None


class TextsRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    batch_size: int | None = None


def _batched(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


async def _run_images(images: list[str], batch_size: int) -> np.ndarray:
    decoded = [_decode_image(item) for item in images]
    chunks = _batched(decoded, batch_size)
    async with _gpu_sem:
        outputs = [await asyncio.to_thread(_embed_images, chunk) for chunk in chunks]
    return np.vstack(outputs)


async def _run_visual_text(texts: list[str], batch_size: int) -> np.ndarray:
    chunks = _batched(texts, batch_size)
    async with _gpu_sem:
        outputs = [await asyncio.to_thread(_embed_visual_text, chunk) for chunk in chunks]
    return np.vstack(outputs)


async def _run_text(texts: list[str], batch_size: int) -> np.ndarray:
    chunks = _batched(texts, batch_size)
    async with _gpu_sem:
        outputs = [await asyncio.to_thread(_embed_text, chunk, batch_size) for chunk in chunks]
    return np.vstack(outputs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_safe_load, daemon=True).start()
    yield


def _safe_load() -> None:
    try:
        _ensure_loaded()
    except Exception:  # noqa: BLE001 - error recorded in state
        pass


app = FastAPI(title="SceneSeek model server", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if _state["error"] is None else "error",
        "device": DEVICE,
        "cuda": torch.cuda.is_available(),
        "models": {
            "siglip": {
                "id": SIGLIP_ID,
                "loaded": _state["siglip"] is not None,
                "dim": _state["siglip_dim"],
            },
            "bge": {
                "id": BGE_ID,
                "loaded": _state["bge"] is not None,
                "dim": _state["bge_dim"],
            },
        },
        "error": _state["error"],
    }


@app.post("/embed/visual-images")
async def embed_visual_images(request: ImagesRequest) -> dict[str, Any]:
    _require_loaded()
    size = request.batch_size or BATCH_SIZE
    vectors = await _run_images(request.images, size)
    return {"dim": int(vectors.shape[1]), "vectors": vectors.tolist()}


@app.post("/embed/visual-text")
async def embed_visual_text(request: TextsRequest) -> dict[str, Any]:
    _require_loaded()
    size = request.batch_size or BATCH_SIZE
    vectors = await _run_visual_text(request.texts, size)
    return {"dim": int(vectors.shape[1]), "vectors": vectors.tolist()}


@app.post("/embed/text")
async def embed_text(request: TextsRequest) -> dict[str, Any]:
    _require_loaded()
    size = request.batch_size or BATCH_SIZE
    vectors = await _run_text(request.texts, size)
    return {"dim": int(vectors.shape[1]), "vectors": vectors.tolist()}
