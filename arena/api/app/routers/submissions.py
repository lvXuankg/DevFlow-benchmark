"""Immutable submissions & dev-only error analysis endpoints.

NOTE: Submissions are strictly immutable — NO PUT, PATCH, or DELETE endpoints exist.
NOTE: dev-errors strictly queries split = 'dev' ONLY and NEVER exposes sealed eval items.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status

from app.config import get_settings
from app.constants import CATEGORIES_BY_ID
from app.db import get_db
from app.schemas import PromoteRequest, SubmissionCreate
from app.services.repository import (
    build_submission_detail,
    compute_category_rank,
    fetch_latest_runs_map,
    generate_slug,
    resolve_parent_submission_id,
    resolve_submission_row,
    serialize_submission_base,
)
from app.services.runner import execute_benchmark_run

router = APIRouter(prefix="/api/submissions", tags=["submissions"])


@router.post("", status_code=status.HTTP_201_CREATED)
def create_submission(
    payload: SubmissionCreate,
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Create a new immutable agent submission (NO UPDATE/DELETE allowed)."""
    # Resolve parent_id from UUID, slug, or 'v0' (category baseline) if specified
    resolved_parent_id: str | None = None
    if payload.parent_id is not None:
        resolved_parent_id = resolve_parent_submission_id(
            conn, payload.parent_id, payload.category
        )
        if resolved_parent_id is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Parent submission '{payload.parent_id}' not found "
                    f"for category '{payload.category}'"
                ),
            )

    slug = (
        payload.slug.strip()
        if payload.slug and payload.slug.strip()
        else generate_slug(conn, payload.agent_name, payload.category, payload.version_tag)
    )

    model_cfg_dict = payload.llm_config.model_dump(mode="json")
    prompts_dict = payload.prompts.model_dump(mode="json")
    arch_graph_dict = payload.architecture_graph.model_dump(mode="json")

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO submissions (
                    slug, agent_name, version_tag, category, parent_id,
                    is_baseline, is_mock_seed, description, changelog, git_commit,
                    code_snapshot, model_config, prompts, output_schema, architecture_graph
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb
                )
                RETURNING id
                """,
                (
                    slug,
                    payload.agent_name.strip(),
                    payload.version_tag.strip(),
                    payload.category,
                    resolved_parent_id,
                    payload.is_baseline,
                    payload.is_mock_seed,
                    payload.description,
                    payload.changelog,
                    payload.git_commit,
                    json.dumps(payload.code_snapshot),
                    json.dumps(model_cfg_dict),
                    json.dumps(prompts_dict),
                    json.dumps(payload.output_schema) if payload.output_schema is not None else None,
                    json.dumps(arch_graph_dict),
                ),
            )
            created_id = str(cur.fetchone()["id"])
        conn.commit()
    except Exception as exc:
        conn.rollback()
        sqlstate = getattr(exc, "sqlstate", None)
        if sqlstate == "23505" or "unique" in str(exc).lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Duplicate submission for (agent_name='{payload.agent_name}', "
                    f"category='{payload.category}', version_tag='{payload.version_tag}') "
                    f"or slug '{slug}'."
                ),
            ) from exc
        raise

    detail = build_submission_detail(conn, created_id, get_settings())
    if detail is None:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Failed to load newly created submission")
    return detail


@router.get("")
def list_submissions(
    category: str | None = Query(default=None),
    agent_name: str | None = Query(default=None),
    is_baseline: bool | None = Query(default=None),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """List immutable submissions with optional filters."""
    if category is not None and category not in CATEGORIES_BY_ID:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid category '{category}'. Expected one of: {sorted(CATEGORIES_BY_ID.keys())}",
        )

    clauses: list[str] = []
    params: list[Any] = []
    if category is not None:
        clauses.append("category = %s")
        params.append(category)
    if agent_name is not None:
        clauses.append("agent_name ILIKE %s")
        params.append(agent_name)
    if is_baseline is not None:
        clauses.append("is_baseline = %s")
        params.append(is_baseline)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    with conn.cursor() as cur:
        cur.execute(
            f"SELECT * FROM submissions {where_sql} ORDER BY created_at DESC",
            params,
        )
        rows = cur.fetchall()

    latest_runs = fetch_latest_runs_map(conn, [str(r["id"]) for r in rows])
    items: list[dict[str, Any]] = []
    for row in rows:
        base = serialize_submission_base(row)
        sid = base["id"]
        eval_run = latest_runs.get((sid, "eval"))
        dev_run = latest_runs.get((sid, "dev"))
        model_cfg = base["model_config"]
        items.append(
            {
                **base,
                "model": model_cfg.get("model", ""),
                "provider": model_cfg.get("provider", ""),
                "reasoning_effort": model_cfg.get("reasoning_effort"),
                "eval_score_mean": round(float(eval_run["ranking_score_mean"]), 2)
                if eval_run and eval_run.get("status") == "completed"
                else None,
                "dev_score_mean": round(float(dev_run["ranking_score_mean"]), 2)
                if dev_run and dev_run.get("status") == "completed"
                else None,
            }
        )

    return {"items": items, "total": len(items)}


@router.get("/{submission_id}")
def get_submission(
    submission_id: str,
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Return full detail, architecture diff vs parent, runs, and Dev vs Eval comparison (UUID or slug)."""
    detail = build_submission_detail(conn, submission_id, get_settings())
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission '{submission_id}' not found",
        )
    return detail


@router.post("/{submission_id}/promote")
def promote_submission(
    submission_id: str,
    payload: PromoteRequest | None = Body(default=None),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Promote an immutable submission to the Sealed Eval Vault (strictly zero eval leakage)."""
    req = payload or PromoteRequest()
    sub_row = resolve_submission_row(conn, submission_id)
    if sub_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission '{submission_id}' not found",
        )

    submission = serialize_submission_base(sub_row)
    category = submission["category"]
    resolved_mode = (
        ("pgvector" if category == "ci_clustering" else "gateway")
        if req.mode == "auto"
        else req.mode
    )
    settings = get_settings()

    try:
        run = execute_benchmark_run(
            conn,
            submission,
            split="eval",
            trials=req.trials,
            seed=req.seed,
            mode=resolved_mode,
            tier=req.tier,
            max_workers=req.max_workers,
            use_judge=req.use_judge,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # Belt-and-suspenders Sealed Eval Vault response sanitization
    safe_run = {k: v for k, v in run.items() if k != "dev_error_samples"}
    safe_run["dev_error_count"] = 0
    safe_run["sealed_eval_protected"] = True

    detail = build_submission_detail(conn, submission["id"], settings)
    rank = compute_category_rank(conn, category, submission["id"])

    latest_eval = detail.get("latest_eval_run") if detail else None
    latest_dev = detail.get("latest_dev_run") if detail else None

    if safe_run.get("status") == "completed":
        eval_score_mean = safe_run.get("ranking_score_mean")
        eval_score_std = safe_run.get("ranking_score_std")
    elif latest_eval and latest_eval.get("status") == "completed":
        eval_score_mean = latest_eval.get("ranking_score_mean")
        eval_score_std = latest_eval.get("ranking_score_std")
    else:
        eval_score_mean = None
        eval_score_std = None

    if latest_dev and latest_dev.get("status") == "completed":
        dev_score_mean = latest_dev.get("ranking_score_mean")
        dev_score_std = latest_dev.get("ranking_score_std")
    else:
        dev_score_mean = None
        dev_score_std = None

    return {
        "submission_id": submission["id"],
        "slug": submission["slug"],
        "category": category,
        "run": safe_run,
        "eval_score_mean": eval_score_mean,
        "eval_score_std": eval_score_std,
        "dev_score_mean": dev_score_mean,
        "dev_score_std": dev_score_std,
        "delta_vs_baseline": detail.get("delta_vs_baseline") if detail else None,
        "delta_vs_parent": detail.get("eval_delta_vs_parent") if detail else None,
        "overfit_gap": detail.get("overfit_gap") if detail else None,
        "overfit_warning": bool(detail.get("overfit_warning")) if detail else False,
        "overfit_severity": detail.get("overfit_severity", "none") if detail else "none",
        "rank": rank,
        "sealed_eval_protected": True,
    }


@router.get("/{submission_id}/dev-errors")
def get_submission_dev_errors(
    submission_id: str,
    error_type: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Return categorized DEV-ONLY failure samples for diagnostics (UUID or slug).

    STRICT SEALED EVAL GUARD: Queries dev_error_samples WHERE split = 'dev' ONLY.
    NEVER returns any sealed eval item, question, log, or answer.
    """
    sub = resolve_submission_row(conn, submission_id)
    if sub is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Submission '{submission_id}' not found",
        )
    sid_str = str(sub["id"])
    with conn.cursor() as cur:

        # Find latest DEV run with error samples (or latest dev run overall)
        cur.execute(
            """
            SELECT id
            FROM benchmark_runs
            WHERE submission_id = %s AND split = 'dev'
            ORDER BY (status = 'completed') DESC, created_at DESC
            LIMIT 1
            """,
            (sid_str,),
        )
        dev_run = cur.fetchone()
        latest_dev_run_id = str(dev_run["id"]) if dev_run else None

        if latest_dev_run_id is None:
            return {
                "submission_id": sid_str,
                "category": str(sub["category"]),
                "split": "dev",
                "latest_dev_run_id": None,
                "total_errors": 0,
                "by_error_type": [],
                "by_severity": [],
                "validator_rule_failures": [],
                "samples": [],
            }

        # Fetch ALL errors for this latest dev run (strictly split = 'dev')
        cur.execute(
            """
            SELECT id, sample_id, dataset_name, error_type, severity,
                   input_preview, expected_output, actual_output,
                   validator_errors, metrics_snapshot, diagnosis_note, created_at
            FROM dev_error_samples
            WHERE submission_id = %s AND run_id = %s AND split = 'dev'
            ORDER BY created_at DESC, id ASC
            """,
            (sid_str, latest_dev_run_id),
        )
        all_rows = cur.fetchall()

        # Fallback: if latest dev run had 0 samples (e.g. a brand-new failed gateway run),
        # check if an earlier dev run for this submission has dev_error_samples.
        if not all_rows:
            cur.execute(
                """
                SELECT run_id
                FROM dev_error_samples
                WHERE submission_id = %s AND split = 'dev'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (sid_str,),
            )
            fallback_run = cur.fetchone()
            if fallback_run:
                latest_dev_run_id = str(fallback_run["run_id"])
                cur.execute(
                    """
                    SELECT id, sample_id, dataset_name, error_type, severity,
                           input_preview, expected_output, actual_output,
                           validator_errors, metrics_snapshot, diagnosis_note, created_at
                    FROM dev_error_samples
                    WHERE submission_id = %s AND run_id = %s AND split = 'dev'
                    ORDER BY created_at DESC, id ASC
                    """,
                    (sid_str, latest_dev_run_id),
                )
                all_rows = cur.fetchall()

    total_errors = len(all_rows)
    type_counts: Counter[str] = Counter()
    sev_counts: Counter[str] = Counter()
    rule_counts: Counter[str] = Counter()

    for r in all_rows:
        type_counts[str(r["error_type"])] += 1
        sev_counts[str(r["severity"])] += 1
        v_errs = r.get("validator_errors") if isinstance(r.get("validator_errors"), list) else []
        for err_msg in v_errs:
            rule_name = str(err_msg).split(":")[0].strip() or str(err_msg)
            rule_counts[rule_name] += 1

    by_error_type = [
        {
            "error_type": et,
            "count": cnt,
            "percentage": round((cnt / total_errors) * 100.0, 1) if total_errors else 0.0,
        }
        for et, cnt in type_counts.most_common()
    ]
    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    by_severity = [
        {"severity": sv, "count": cnt}
        for sv, cnt in sorted(sev_counts.items(), key=lambda x: (sev_order.get(x[0], 99), -x[1]))
    ]
    validator_rule_failures = [
        {"rule": rule, "count": cnt} for rule, cnt in rule_counts.most_common()
    ]

    filtered_samples = []
    for r in all_rows:
        if error_type and str(r["error_type"]) != error_type:
            continue
        if severity and str(r["severity"]) != severity:
            continue
        v_errs = r.get("validator_errors") if isinstance(r.get("validator_errors"), list) else []
        filtered_samples.append(
            {
                "id": str(r["id"]),
                "sample_id": str(r["sample_id"]),
                "dataset_name": str(r["dataset_name"]),
                "error_type": str(r["error_type"]),
                "severity": str(r["severity"]),
                "input_preview": str(r["input_preview"]),
                "expected_output": r.get("expected_output"),
                "actual_output": r.get("actual_output"),
                "validator_errors": [str(e) for e in v_errs],
                "metrics_snapshot": r.get("metrics_snapshot")
                if isinstance(r.get("metrics_snapshot"), dict)
                else {},
                "diagnosis_note": str(r.get("diagnosis_note") or ""),
                "created_at": r["created_at"].isoformat()
                if hasattr(r.get("created_at"), "isoformat")
                else str(r.get("created_at")),
            }
        )

    return {
        "submission_id": sid_str,
        "category": str(sub["category"]),
        "split": "dev",
        "latest_dev_run_id": latest_dev_run_id,
        "total_errors": total_errors,
        "by_error_type": by_error_type,
        "by_severity": by_severity,
        "validator_rule_failures": validator_rule_failures,
        "samples": filtered_samples,
    }
