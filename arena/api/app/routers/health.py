"""Health check and category catalog endpoints."""

from __future__ import annotations

from typing import Any

from urllib.parse import urlparse

import httpx
from fastapi import APIRouter

from app.config import get_settings
from app.constants import CATEGORIES
from app.db import check_db_health
from app.services.runner import inspect_sealed_vault

router = APIRouter(prefix="/api", tags=["system"])

_LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "9router", "arena-embed", "arena-api", "host.docker.internal"}
)


def _is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in _LOCAL_HOSTS


def _check_nine_router(gateway_url: str, api_key: str, default_model: str) -> dict[str, Any]:
    """Non-blocking probe to verify 9router gateway reachability, auth, and default model."""
    base = gateway_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    models_url = f"{base}/models"
    trust_env = not _is_local_url(base)
    try:
        with httpx.Client(timeout=2.5, trust_env=trust_env) as client:
            resp = client.get(models_url, headers=headers)
            model_count: int | None = None
            default_available = False
            if resp.status_code == 200:
                try:
                    payload = resp.json()
                    items = payload.get("data") or []
                    model_ids = [str(item.get("id")) for item in items if isinstance(item, dict) and item.get("id")]
                    model_count = len(model_ids)
                    default_available = default_model in model_ids
                except ValueError:
                    pass
            return {
                "url": base,
                "reachable": True,
                "authenticated": resp.status_code == 200,
                "status_code": resp.status_code,
                "default_model": default_model,
                "default_model_available": default_available,
                "model_count": model_count,
            }
    except httpx.HTTPError:
        pass

    fallback_root = base.replace("/v1", "") or base
    try:
        with httpx.Client(timeout=1.5, trust_env=trust_env) as client:
            resp = client.get(fallback_root)
            return {
                "url": base,
                "reachable": True,
                "authenticated": False,
                "status_code": resp.status_code,
                "default_model": default_model,
                "default_model_available": False,
                "model_count": None,
            }
    except httpx.HTTPError:
        return {
            "url": base,
            "reachable": False,
            "authenticated": False,
            "status_code": None,
            "default_model": default_model,
            "default_model_available": False,
            "model_count": None,
        }


def _check_embedding_gateway(embed_url: str, default_model: str) -> dict[str, Any]:
    """Non-blocking probe to verify local arena-embed service health & model readiness."""
    base = embed_url.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    health_url = f"{root}/health"
    models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    trust_env = not _is_local_url(base)

    try:
        with httpx.Client(timeout=2.5, trust_env=trust_env) as client:
            resp = client.get(health_url)
            if resp.status_code == 200:
                payload: dict[str, Any] = {}
                try:
                    raw = resp.json()
                    if isinstance(raw, dict):
                        payload = raw
                except ValueError:
                    pass
                return {
                    "url": base,
                    "reachable": True,
                    "ready": bool(payload.get("ready", payload.get("status") == "ok")),
                    "status_code": resp.status_code,
                    "model": str(payload.get("model") or default_model),
                    "native_dim": payload.get("native_dim"),
                }
    except httpx.HTTPError:
        pass

    try:
        with httpx.Client(timeout=2.0, trust_env=trust_env) as client:
            resp = client.get(models_url)
            model_ids: list[str] = []
            if resp.status_code == 200:
                try:
                    raw = resp.json()
                    items = raw.get("data") or [] if isinstance(raw, dict) else []
                    model_ids = [
                        str(item.get("id"))
                        for item in items
                        if isinstance(item, dict) and item.get("id")
                    ]
                except ValueError:
                    pass
            return {
                "url": base,
                "reachable": True,
                "ready": resp.status_code == 200,
                "status_code": resp.status_code,
                "model": default_model if (not model_ids or default_model in model_ids) else model_ids[0],
                "native_dim": None,
            }
    except httpx.HTTPError:
        return {
            "url": base,
            "reachable": False,
            "ready": False,
            "status_code": None,
            "model": default_model,
            "native_dim": None,
        }


@router.get("/health")
def get_health() -> dict[str, Any]:
    """Return live status of arena-db, pgvector, 9router, arena-embed, and Sealed Eval Vault."""
    settings = get_settings()
    db_status = check_db_health()
    nine_router = _check_nine_router(
        settings.LLM_GATEWAY_URL,
        settings.LLM_GATEWAY_API_KEY,
        settings.LLM_DEFAULT_MODEL,
    )
    embedding_gateway = _check_embedding_gateway(
        settings.EMBEDDING_GATEWAY_URL,
        settings.EMBEDDING_MODEL,
    )
    vault = inspect_sealed_vault(settings.SEALED_EVAL_DIR)

    overall_status = "ok" if db_status["database"] == "connected" else "degraded"
    return {
        "status": overall_status,
        "database": db_status["database"],
        "pgvector": db_status["pgvector"],
        "nine_router": nine_router,
        "embedding_gateway": embedding_gateway,
        "sealed_eval_vault": vault,
    }


@router.get("/categories")
def get_categories() -> list[dict[str, Any]]:
    """Return metadata for all 5 DevFlow benchmark categories."""
    return CATEGORIES
