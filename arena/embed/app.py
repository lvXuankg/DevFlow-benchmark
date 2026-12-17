"""Local OpenAI-compatible CPU embedding service for DevFlow Benchmark Arena.

Uses fastembed (ONNX Runtime) with BAAI/bge-small-en-v1.5 (384-dim native) and
adapts vectors cleanly to requested OpenAI `dimensions` (e.g. 64 for Matryoshka-
style compressed search or 1536 zero-padded for pgvector vector(1536) parity),
always preserving exact unit L2 norm.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("arena-embed")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-en-v1.5")
CACHE_PATH = os.getenv("FASTEMBED_CACHE_PATH", "/app/cache")
ALIAS_MODELS = ("text-embedding-3-small",)
MODEL_CREATED_TS = 1700000000


class _EmbeddingState:
    def __init__(self) -> None:
        self.model: TextEmbedding | None = None
        self.model_name: str = MODEL_NAME
        self.native_dim: int = 384
        self.ready: bool = False
        self.lock = threading.Lock()


state = _EmbeddingState()


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return vec / norm
    return vec


def adapt_vector(vec: np.ndarray, dimensions: int | None) -> np.ndarray:
    """Adapt an embedding vector to the requested dimension while preserving unit L2 norm.

    - Always L2-normalizes the native vector first.
    - If dimensions < native_dim: truncates to [:dimensions] and L2-renormalizes.
    - If dimensions > native_dim: zero-pads to length `dimensions`, preserving exact
      unit L2 norm and exact cosine similarity with the native embedding.
    """
    arr = _l2_normalize(np.asarray(vec, dtype=np.float32).reshape(-1))
    if dimensions is None or dimensions == arr.shape[0]:
        return arr

    native_dim = arr.shape[0]
    if dimensions < native_dim:
        return _l2_normalize(arr[:dimensions].copy())

    padded = np.zeros(dimensions, dtype=np.float32)
    padded[:native_dim] = arr
    return padded


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(CACHE_PATH, exist_ok=True)
    t0 = time.perf_counter()
    logger.info("Loading fastembed model=%s cache_dir=%s", MODEL_NAME, CACHE_PATH)
    model = TextEmbedding(model_name=MODEL_NAME, cache_dir=CACHE_PATH)
    warmup = next(iter(model.embed(["arena embedding service warmup"])))
    native_dim = int(np.asarray(warmup).reshape(-1).shape[0])
    state.model = model
    state.model_name = MODEL_NAME
    state.native_dim = native_dim
    state.ready = True
    logger.info(
        "Model ready: %s (native_dim=%d) in %.2fs",
        MODEL_NAME,
        native_dim,
        time.perf_counter() - t0,
    )
    yield
    state.ready = False
    state.model = None


app = FastAPI(
    title="DevFlow Arena Local Embedding Service",
    version="1.0.0",
    lifespan=lifespan,
)


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input: str | list[str]
    model: str = Field(default=MODEL_NAME)
    dimensions: int | None = Field(default=None, ge=1, le=8192)
    encoding_format: Literal["float", "base64"] = Field(default="float")


@app.get("/health")
def health() -> dict[str, Any]:
    if not state.ready or state.model is None:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "loading",
                "model": state.model_name,
                "native_dim": state.native_dim,
                "ready": False,
            },
        )
    return {
        "status": "ok",
        "model": state.model_name,
        "native_dim": state.native_dim,
        "ready": True,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    models = [
        {
            "id": state.model_name,
            "object": "model",
            "created": MODEL_CREATED_TS,
            "owned_by": "arena-embed",
            "native_dim": state.native_dim,
        }
    ]
    for alias in ALIAS_MODELS:
        if alias != state.model_name:
            models.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": MODEL_CREATED_TS,
                    "owned_by": "arena-embed",
                    "alias_for": state.model_name,
                    "native_dim": state.native_dim,
                }
            )
    return {"object": "list", "data": models}


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest) -> dict[str, Any]:
    if not state.ready or state.model is None:
        raise HTTPException(status_code=503, detail="Embedding model is not ready yet")

    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    response_model = req.model or state.model_name

    if not texts:
        return {
            "object": "list",
            "data": [],
            "model": response_model,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    # Replace completely empty strings with a single space for ONNX tokenizer stability,
    # while keeping token count accurate for the original input.
    safe_texts = [t if t != "" else " " for t in texts]

    with state.lock:
        raw_vectors = list(state.model.embed(safe_texts))

    data: list[dict[str, Any]] = []
    for idx, raw_vec in enumerate(raw_vectors):
        adapted = adapt_vector(raw_vec, req.dimensions)
        if req.encoding_format == "base64":
            encoded: list[float] | str = base64.b64encode(
                np.asarray(adapted, dtype="<f4").tobytes()
            ).decode("ascii")
        else:
            encoded = [float(x) for x in adapted.tolist()]
        data.append(
            {
                "object": "embedding",
                "index": idx,
                "embedding": encoded,
            }
        )

    prompt_tokens = sum(_estimate_tokens(t) for t in texts)
    return {
        "object": "list",
        "data": data,
        "model": response_model,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens,
        },
    }
