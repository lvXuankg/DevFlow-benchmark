"""Side-by-side comparison endpoint for any two immutable submissions."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import get_settings
from app.constants import get_metric_meta
from app.db import get_db
from app.services.graph_diff import (
    compute_architecture_diff,
    compute_architecture_json_diff,
    compute_config_diff,
    compute_pipeline_diff,
    compute_prompt_diff,
)
from app.services.repository import build_submission_detail, extract_metric_mean_std

router = APIRouter(prefix="/api", tags=["compare"])


def _safe_delta(val_a: float | None, val_b: float | None, decimals: int = 2) -> float | None:
    if val_a is None or val_b is None:
        return None
    return round(float(val_b) - float(val_a), decimals)


@router.get("/compare")
def compare_submissions(
    a: str = Query(..., description="Baseline / left submission UUID or slug"),
    b: str = Query(..., description="Candidate / right submission UUID or slug"),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Compare architecture graph, code, model config, prompts, and Dev/Eval metrics of two submissions."""
    settings = get_settings()
    sub_a = build_submission_detail(conn, a, settings)
    if sub_a is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission a='{a}' not found",
        )
    sub_b = build_submission_detail(conn, b, settings)
    if sub_b is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission b='{b}' not found",
        )

    arch_diff = compute_architecture_diff(
        sub_a.get("architecture_graph"),
        sub_b.get("architecture_graph"),
    )
    config_diff = compute_config_diff(
        sub_a.get("model_config"),
        sub_b.get("model_config"),
    )
    prompt_diff = compute_prompt_diff(
        sub_a.get("prompts"),
        sub_b.get("prompts"),
    )
    pipeline_diff = compute_pipeline_diff(sub_a, sub_b)
    architecture_json_diff = compute_architecture_json_diff(sub_a, sub_b)

    a_eval = sub_a.get("latest_eval_run")
    b_eval = sub_b.get("latest_eval_run")
    a_dev = sub_a.get("latest_dev_run")
    b_dev = sub_b.get("latest_dev_run")

    a_eval_metrics = (a_eval.get("metrics") if a_eval else {}) or {}
    b_eval_metrics = (b_eval.get("metrics") if b_eval else {}) or {}
    a_dev_metrics = (a_dev.get("metrics") if a_dev else {}) or {}
    b_dev_metrics = (b_dev.get("metrics") if b_dev else {}) or {}

    metric_keys: list[str] = []
    for src in (b_eval_metrics, a_eval_metrics, b_dev_metrics, a_dev_metrics):
        if isinstance(src, dict):
            for k in src.keys():
                if k not in metric_keys:
                    metric_keys.append(k)

    metrics_diff: list[dict[str, Any]] = []
    for key in metric_keys:
        raw_sample = (
            b_eval_metrics.get(key)
            or a_eval_metrics.get(key)
            or b_dev_metrics.get(key)
            or a_dev_metrics.get(key)
        )
        meta = get_metric_meta(key, raw_sample if isinstance(raw_sample, dict) else None)
        a_ev_m, a_ev_s = extract_metric_mean_std(a_eval_metrics.get(key))
        b_ev_m, b_ev_s = extract_metric_mean_std(b_eval_metrics.get(key))
        a_dv_m, a_dv_s = extract_metric_mean_std(a_dev_metrics.get(key))
        b_dv_m, b_dv_s = extract_metric_mean_std(b_dev_metrics.get(key))

        metrics_diff.append(
            {
                "metric_key": key,
                "label": meta["label"],
                "unit": meta["unit"],
                "higher_is_better": meta["higher_is_better"],
                "a_eval_mean": a_ev_m,
                "a_eval_std": a_ev_s,
                "b_eval_mean": b_ev_m,
                "b_eval_std": b_ev_s,
                "eval_delta": _safe_delta(a_ev_m, b_ev_m, decimals=4),
                "a_dev_mean": a_dv_m,
                "a_dev_std": a_dv_s,
                "b_dev_mean": b_dv_m,
                "b_dev_std": b_dv_s,
                "dev_delta": _safe_delta(a_dv_m, b_dv_m, decimals=4),
            }
        )

    a_ref = a_eval or a_dev
    b_ref = b_eval or b_dev

    summary_deltas = {
        "eval_score_delta": _safe_delta(
            a_eval.get("ranking_score_mean") if a_eval else None,
            b_eval.get("ranking_score_mean") if b_eval else None,
            decimals=2,
        ),
        "dev_score_delta": _safe_delta(
            a_dev.get("ranking_score_mean") if a_dev else None,
            b_dev.get("ranking_score_mean") if b_dev else None,
            decimals=2,
        ),
        "overfit_gap_delta": _safe_delta(
            sub_a.get("overfit_gap"),
            sub_b.get("overfit_gap"),
            decimals=2,
        ),
        "p95_latency_ms_delta": _safe_delta(
            a_ref.get("p95_latency_ms") if a_ref else None,
            b_ref.get("p95_latency_ms") if b_ref else None,
            decimals=2,
        ),
        "cost_per_1k_usd_delta": _safe_delta(
            a_ref.get("cost_per_1k_usd") if a_ref else None,
            b_ref.get("cost_per_1k_usd") if b_ref else None,
            decimals=4,
        ),
    }

    return {
        "submission_a": sub_a,
        "submission_b": sub_b,
        "same_category": sub_a["category"] == sub_b["category"],
        "architecture_diff": arch_diff,
        "config_diff": config_diff,
        "prompt_diff": prompt_diff,
        "pipeline_diff": pipeline_diff,
        "architecture_json_diff": architecture_json_diff,
        "metrics_diff": metrics_diff,
        "summary_deltas": summary_deltas,
    }
