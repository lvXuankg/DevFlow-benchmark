"""OpenAI-compatible embedding client supporting local arena-embed and OpenAI endpoints.

Features:
- Tries OpenAI / 9router `/v1/embeddings` ONLY when `provider == "openai"` (or probes once
  in `provider == "auto"` mode when explicit OpenAI credentials are provided, caching
  permanent fallback to `local_url` upon HTTP 400/401/403/404 or connection failure).
- Clean batching (default `batch_size=64`) preserving exact input ordering.
- Exact output dimension adaptation (truncate or zero-pad) and strict unit L2 normalization
  so cosine similarities in `pgvector` `vector(1536)` and `vector(64)` are mathematically exact.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
import numpy as np

DEFAULT_LOCAL_EMBED_URL = "http://localhost:8101/v1"
DOCKER_LOCAL_EMBED_URL = "http://arena-embed:8001/v1"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "9router", "arena-embed", "arena-api", "host.docker.internal"}
)


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _is_running_in_docker() -> bool:
    if Path("/.dockerenv").exists():
        return True
    flag = os.getenv("RUNNING_IN_DOCKER", "").strip().lower()
    return flag in {"1", "true", "yes"}


def resolve_embedding_url(
    local_url: str | None = None,
    *,
    env_embed_url: str | None = None,
    in_docker: bool | None = None,
) -> str:
    """Resolve local embedding gateway URL with automatic Docker host rewriting."""
    env_url = (
        env_embed_url
        if env_embed_url is not None
        else os.getenv("EMBEDDING_GATEWAY_URL", "")
    ).strip()
    docker_active = _is_running_in_docker() if in_docker is None else in_docker

    default_url = DOCKER_LOCAL_EMBED_URL if docker_active else DEFAULT_LOCAL_EMBED_URL
    raw = (local_url or env_url or default_url).strip()

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    port = parsed.port

    if host in {"localhost", "127.0.0.1"} and port == 8101:
        if docker_active or "arena-embed" in env_url.lower():
            if env_url and "arena-embed" in env_url.lower():
                return env_url.rstrip("/")
            path = parsed.path if parsed.path and parsed.path != "/" else "/v1"
            return urlunparse((parsed.scheme or "http", "arena-embed:8001", path, "", "", "")).rstrip("/")

    return raw.rstrip("/")


def _embeddings_endpoint(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/embeddings"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/embeddings"
    return f"{cleaned}/v1/embeddings"


def _adapt_and_l2_normalize(vector: list[float], dimensions: int) -> list[float]:
    """Adapt vector length to exact `dimensions` and enforce unit L2 norm."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        arr = np.zeros(dimensions, dtype=np.float64)
        arr[0] = 1.0
        return arr.tolist()

    if arr.size > dimensions:
        arr = arr[:dimensions]
    elif arr.size < dimensions:
        padded = np.zeros(dimensions, dtype=np.float64)
        padded[: arr.size] = arr
        arr = padded

    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        arr = np.zeros(dimensions, dtype=np.float64)
        arr[0] = 1.0
    else:
        arr = arr / norm

    return [float(x) for x in arr.tolist()]


class EmbeddingClient:
    """Batching embedding client with OpenAI-to-local fallback and exact L2 unit vectors."""

    def __init__(
        self,
        openai_url: str | None = None,
        openai_api_key: str | None = None,
        local_url: str | None = None,
        model: str | None = None,
        dimensions: int = 1536,
        timeout: float = 30.0,
        *,
        provider: str = "auto",
        batch_size: int = 64,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.openai_url = (openai_url or "").strip().rstrip("/") or None
        self._openai_api_key = (
            openai_api_key
            if openai_api_key is not None
            else os.getenv("OPENAI_API_KEY", "").strip()
        )
        self.local_url = resolve_embedding_url(local_url)
        self.model = (
            (model or "").strip()
            or os.getenv("EMBEDDING_MODEL", "").strip()
            or DEFAULT_EMBED_MODEL
        )
        self.dimensions = int(dimensions)
        self.timeout = float(timeout)
        self.provider = (provider or "auto").strip().lower()
        self.batch_size = max(1, int(batch_size))

        self._owns_client = http_client is None
        if http_client is not None:
            self._local_client = http_client
            self._remote_client = http_client
        else:
            timeout_cfg = httpx.Timeout(self.timeout, connect=10.0)
            limits_cfg = httpx.Limits(max_connections=32, max_keepalive_connections=16)
            self._local_client = httpx.Client(
                timeout=timeout_cfg,
                limits=limits_cfg,
                trust_env=not _is_local_url(self.local_url),
            )
            self._remote_client = httpx.Client(
                timeout=timeout_cfg,
                limits=limits_cfg,
                trust_env=not (self.openai_url is not None and _is_local_url(self.openai_url)),
            )

        # Fallback state cached across calls (thread-safe)
        self._state_lock = threading.Lock()
        self._openai_available: bool | None = None
        if self.provider == "local":
            self._openai_available = False
        elif self.provider == "auto" and (not self.openai_url or not self._openai_api_key):
            # Avoid unnecessary probe when no explicit OpenAI endpoint/key is configured
            self._openai_available = False

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._local_client.close()
            if self._remote_client is not self._local_client:
                self._remote_client.close()

    @property
    def using_local_fallback(self) -> bool:
        return self._openai_available is False

    def _should_try_openai(self) -> bool:
        with self._state_lock:
            if self.provider == "local":
                return False
            if self._openai_available is False:
                return False
            if self.provider == "openai":
                return bool(self.openai_url)
            # provider == "auto"
            return bool(self.openai_url and self._openai_api_key)

    def _mark_openai_status(self, available: bool) -> None:
        with self._state_lock:
            self._openai_available = available

    def _request_batch(
        self,
        endpoint: str,
        batch: list[str],
        *,
        dimensions: int,
        api_key: str | None = None,
        model_override: str | None = None,
    ) -> list[list[float]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "input": batch,
            "model": model_override or self.model,
            "dimensions": dimensions,
        }
        client = self._local_client if _is_local_url(endpoint) else self._remote_client
        response = client.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        body = response.json()
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(batch):
            raise ValueError(
                f"Embedding endpoint {endpoint} returned {len(data) if isinstance(data, list) else 'invalid'} "
                f"vectors for batch of {len(batch)} texts"
            )

        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        return [
            _adapt_and_l2_normalize(item["embedding"], dimensions)
            for item in ordered
        ]

    def _embed_batch(self, batch: list[str], dimensions: int) -> list[list[float]]:
        if self._should_try_openai() and self.openai_url:
            openai_ep = _embeddings_endpoint(self.openai_url)
            try:
                vecs = self._request_batch(
                    openai_ep,
                    batch,
                    dimensions=dimensions,
                    api_key=self._openai_api_key,
                )
                self._mark_openai_status(True)
                return vecs
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {400, 401, 403, 404, 405, 501, 502, 503}:
                    self._mark_openai_status(False)
                else:
                    raise
            except (httpx.TransportError, httpx.TimeoutException):
                self._mark_openai_status(False)

        local_ep = _embeddings_endpoint(self.local_url)
        return self._request_batch(
            local_ep,
            batch,
            dimensions=dimensions,
            api_key=None,
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], float]:
        """Embed texts in batches and return `(unit_l2_vectors, elapsed_ms)`."""
        if not texts:
            return [], 0.0

        target_dim = int(dimensions) if dimensions is not None else self.dimensions
        if target_dim <= 0:
            raise ValueError(f"dimensions must be positive, got {target_dim}")

        t0 = time.perf_counter()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [str(t) for t in texts[start : start + self.batch_size]]
            vectors.extend(self._embed_batch(batch, target_dim))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return vectors, elapsed_ms

    def embed_text(
        self,
        text: str,
        *,
        dimensions: int | None = None,
    ) -> tuple[list[float], float]:
        """Convenience wrapper for embedding a single string."""
        vectors, elapsed_ms = self.embed_texts([text], dimensions=dimensions)
        return vectors[0], elapsed_ms
