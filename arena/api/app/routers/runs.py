"""Benchmark run trigger and aggregate status endpoints."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import get_settings
from app.db import get_db
from app.schemas import RunCreateRequest
from app.services.repository import serialize_run, serialize_submission_base
from app.services.runner import execute_benchmark_run

router = APIRouter(prefix="/api/runs", tags=["runs"])


@router.post("", status_code=status.HTTP_201_CREATED)
def trigger_run(
    payload: RunCreateRequest,
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Trigger a benchmark run on dev or sealed eval split (returns aggregate metrics only)."""
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM submissions WHERE id = %s", (str(payload.submission_id),))
        sub_row = cur.fetchone()
    if sub_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission '{payload.submission_id}' not found",
        )

    submission = serialize_submission_base(sub_row)
    try:
        return execute_benchmark_run(
            conn,
            submission,
            split=payload.split,
            trials=payload.trials,
            seed=payload.seed,
            mode=payload.mode,
            tier=payload.tier,
            max_workers=payload.max_workers,
            use_judge=payload.use_judge,
            settings=get_settings(),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/{run_id}")
def get_run(
    run_id: UUID,
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Return aggregate benchmark run metadata & metrics (strictly zero raw eval items)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.*,
                   COALESCE(e.err_cnt, 0) AS dev_error_count
            FROM benchmark_runs r
            LEFT JOIN (
                SELECT run_id, COUNT(*) AS err_cnt
                FROM dev_error_samples
                WHERE split = 'dev'
                GROUP BY run_id
            ) e ON e.run_id = r.id
            WHERE r.id = %s
            """,
            (str(run_id),),
        )
        row = cur.fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found",
        )

    return serialize_run(row, dev_error_count=int(row.get("dev_error_count") or 0)) or {}
