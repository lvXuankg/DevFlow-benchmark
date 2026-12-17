"""PostgreSQL connection pool and pgvector adapter registration."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from app.config import get_settings

logger = logging.getLogger(__name__)

try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
except ImportError:  # pragma: no cover - allows offline unit testing without psycopg
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]
    ConnectionPool = None  # type: ignore[assignment]

try:
    from pgvector.psycopg import register_vector
except ImportError:  # pragma: no cover
    register_vector = None  # type: ignore[assignment]


_pool: Any | None = None


def _configure_connection(conn: Any) -> None:
    """Register pgvector codecs on each newly opened connection."""
    if register_vector is not None:
        try:
            register_vector(conn)
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to register pgvector adapter on connection: %s", exc)


def init_pool() -> Any:
    """Initialize global psycopg_pool.ConnectionPool."""
    global _pool
    if _pool is not None:
        return _pool
    if ConnectionPool is None or psycopg is None:
        raise RuntimeError(
            "psycopg and psycopg_pool are required for database connectivity. "
            "Install requirements.txt to connect to arena-db."
        )
    settings = get_settings()
    _pool = ConnectionPool(
        conninfo=settings.DATABASE_URL,
        min_size=settings.DB_POOL_MIN_SIZE,
        max_size=settings.DB_POOL_MAX_SIZE,
        kwargs={"row_factory": dict_row},
        configure=_configure_connection,
        open=True,
    )
    logger.info("Initialized PostgreSQL connection pool (min=%d, max=%d)", settings.DB_POOL_MIN_SIZE, settings.DB_POOL_MAX_SIZE)
    return _pool


def close_pool() -> None:
    """Close global connection pool cleanly on shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
        logger.info("Closed PostgreSQL connection pool")


def get_pool() -> Any:
    """Return active connection pool, initializing lazily if needed."""
    global _pool
    if _pool is None:
        return init_pool()
    return _pool


@contextmanager
def get_conn() -> Iterator[Any]:
    """Context manager yielding a pooled PostgreSQL connection."""
    pool = get_pool()
    with pool.connection() as conn:
        yield conn


def get_db() -> Iterator[Any]:
    """FastAPI dependency yielding a database connection."""
    with get_conn() as conn:
        yield conn


def check_db_health() -> dict[str, Any]:
    """Check PostgreSQL connectivity and pgvector extension availability."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                cur.fetchone()
                cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                row = cur.fetchone()
                if row:
                    version = row["extversion"] if isinstance(row, dict) else row[0]
                    return {
                        "database": "connected",
                        "pgvector": {"installed": True, "version": str(version)},
                    }
                return {
                    "database": "connected",
                    "pgvector": {"installed": False, "version": None},
                }
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return {
            "database": f"error: {type(exc).__name__}",
            "pgvector": {"installed": False, "version": None},
        }
