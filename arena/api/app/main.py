"""FastAPI entrypoint for DevFlow Agent Benchmark Arena (arena-api)."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import close_pool, init_pool
from app.routers import compare, evolution, health, leaderboard, runs, submissions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage PostgreSQL + pgvector connection pool lifecycle."""
    if os.getenv("ARENA_SKIP_DB_INIT") != "1":
        try:
            init_pool()
        except Exception as exc:
            logger.warning("Deferred DB pool initialization during startup: %s", exc)
    yield
    close_pool()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="DevFlow Agent Benchmark Arena API",
        version="1.0.0",
        description=(
            "Immutable agent submission registry, Sealed Eval Vault benchmark runner, "
            "Pareto Frontier leaderboard, Evolution Tree DAG, and DevFlow parity validators."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(submissions.router)
    app.include_router(runs.router)
    app.include_router(leaderboard.router)
    app.include_router(compare.router)
    app.include_router(evolution.router)

    return app


app = create_app()
