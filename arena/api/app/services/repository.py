"""Shared database query, metric aggregation, and response-shaping helpers."""

from __future__ import annotations

import math
import re
import secrets
from datetime import datetime
from typing import Any
from uuid import UUID

from app.config import Settings, get_settings
from app.constants import CATEGORY_IDS, get_metric_meta
from app.services.graph_diff import compute_diff_vs_parent, resolve_pipeline_source


def _iso(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _uuid_str(val: Any) -> str | None:
    if val is None:
        return None
    return str(val)


def compute_overfit_flags(
    dev_score: float | None,
    eval_score: float | None,
    settings: Settings | None = None,
) -> tuple[float | None, bool, str]:
    """Compute (overfit_gap, overfit_warning, overfit_severity) consistently."""
    cfg = settings or get_settings()
    if dev_score is None or eval_score is None:
        return None, False, "none"
    gap = round(float(dev_score) - float(eval_score), 2)
    warning = gap > cfg.OVERFIT_WARNING_THRESHOLD
    if gap > cfg.OVERFIT_HIGH_THRESHOLD:
        severity = "high"
    elif warning:
        severity = "warn"
    else:
        severity = "none"
    return gap, warning, severity


def extract_metric_mean_std(raw_entry: Any) -> tuple[float | None, float | None]:
    """Extract (mean, std) safely from a metrics JSONB entry."""
    if raw_entry is None:
        return None, None
    if isinstance(raw_entry, (int, float)):
        return round(float(raw_entry), 4), 0.0
    if isinstance(raw_entry, dict):
        mean_val = raw_entry.get("mean")
        std_val = raw_entry.get("std")
        m = round(float(mean_val), 4) if mean_val is not None else None
        s = round(float(std_val), 4) if std_val is not None else (0.0 if m is not None else None)
        return m, s
    return None, None


def extract_key_metrics_map(run: dict[str, Any] | None) -> dict[str, float]:
    """Flatten a run's metrics JSONB to {metric_key: mean} for compact leaderboard views."""
    if not run or not isinstance(run.get("metrics"), dict):
        return {}
    out: dict[str, float] = {}
    for key, val in run["metrics"].items():
        mean_val, _ = extract_metric_mean_std(val)
        if mean_val is not None:
            out[key] = mean_val
    return out


def serialize_run(row: dict[str, Any] | None, *, dev_error_count: int = 0) -> dict[str, Any] | None:
    """Serialize a benchmark_runs DB row (strictly aggregate; zero raw eval samples)."""
    if row is None:
        return None
    split = str(row["split"])
    return {
        "id": str(row["id"]),
        "submission_id": str(row["submission_id"]),
        "split": split,
        "category": str(row["category"]),
        "status": str(row["status"]),
        "execution_mode": str(row["execution_mode"]),
        "trials": int(row["trials"]),
        "seed": int(row["seed"]),
        "sample_count": int(row["sample_count"]),
        "ranking_score_mean": round(float(row["ranking_score_mean"]), 2)
        if row.get("ranking_score_mean") is not None
        else None,
        "ranking_score_std": round(float(row["ranking_score_std"]), 2)
        if row.get("ranking_score_std") is not None
        else None,
        "metrics": row.get("metrics") if isinstance(row.get("metrics"), dict) else {},
        "p95_latency_ms": round(float(row["p95_latency_ms"]), 2)
        if row.get("p95_latency_ms") is not None
        else None,
        "cost_per_1k_usd": round(float(row["cost_per_1k_usd"]), 4)
        if row.get("cost_per_1k_usd") is not None
        else None,
        "total_prompt_tokens": int(row.get("total_prompt_tokens") or 0),
        "total_completion_tokens": int(row.get("total_completion_tokens") or 0),
        "wasted_token_rate": round(float(row.get("wasted_token_rate") or 0.0), 4),
        "error_message": row.get("error_message"),
        "dev_error_count": int(dev_error_count) if split == "dev" else 0,
        "sealed_eval_protected": True,
        "started_at": _iso(row.get("started_at")),
        "created_at": _iso(row.get("created_at")),
        "completed_at": _iso(row.get("completed_at")),
    }


def serialize_submission_base(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize core columns of a submissions DB row."""
    return {
        "id": str(row["id"]),
        "slug": str(row["slug"]),
        "agent_name": str(row["agent_name"]),
        "version_tag": str(row["version_tag"]),
        "category": str(row["category"]),
        "parent_id": _uuid_str(row.get("parent_id")),
        "is_baseline": bool(row.get("is_baseline")),
        "is_mock_seed": bool(row.get("is_mock_seed")),
        "description": str(row.get("description") or ""),
        "changelog": str(row.get("changelog") or ""),
        "git_commit": row.get("git_commit"),
        "code_snapshot": row.get("code_snapshot") if isinstance(row.get("code_snapshot"), dict) else {},
        "model_config": row.get("model_config") if isinstance(row.get("model_config"), dict) else {},
        "prompts": row.get("prompts") if isinstance(row.get("prompts"), dict) else {},
        "output_schema": row.get("output_schema"),
        "architecture_graph": row.get("architecture_graph")
        if isinstance(row.get("architecture_graph"), dict)
        else {"nodes": [], "edges": []},
        "created_at": _iso(row.get("created_at")),
    }


def _parse_uuid_safe(value: str | UUID | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return str(value)
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return str(UUID(raw))
    except (ValueError, TypeError, AttributeError):
        return None


def resolve_submission_row(conn: Any, id_or_slug: str | UUID) -> dict[str, Any] | None:
    """Resolve a submission DB row by either UUID or exact slug."""
    raw = str(id_or_slug).strip() if id_or_slug is not None else ""
    if not raw:
        return None
    parsed_uuid = _parse_uuid_safe(raw)
    with conn.cursor() as cur:
        if parsed_uuid is not None:
            cur.execute("SELECT * FROM submissions WHERE id = %s", (parsed_uuid,))
            row = cur.fetchone()
            if row is not None:
                return row
        cur.execute("SELECT * FROM submissions WHERE slug = %s", (raw,))
        return cur.fetchone()


def resolve_parent_submission_id(
    conn: Any,
    parent_ref: str | UUID | None,
    category: str,
) -> str | None:
    """Resolve parent_id from a UUID, exact slug, or 'v0' (category baseline)."""
    if parent_ref is None:
        return None
    raw = str(parent_ref).strip()
    if not raw:
        return None
    if raw.lower() == "v0":
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id
                FROM submissions
                WHERE category = %s AND (is_baseline = TRUE OR LOWER(version_tag) = 'v0')
                ORDER BY is_baseline DESC, created_at ASC
                LIMIT 1
                """,
                (category,),
            )
            row = cur.fetchone()
        return str(row["id"]) if row is not None else None
    row = resolve_submission_row(conn, raw)
    return str(row["id"]) if row is not None else None


def leaderboard_sort_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Canonical leaderboard ordering: promoted (eval DESC), then dev-only (dev DESC), tiebreak cost/latency."""
    has_eval = entry.get("eval_score_mean") is not None
    has_dev = entry.get("dev_score_mean") is not None
    if has_eval:
        group = 0
        primary = -float(entry["eval_score_mean"])
    elif has_dev:
        group = 1
        primary = -float(entry["dev_score_mean"])
    else:
        group = 2
        primary = 0.0
    return (
        group,
        primary,
        entry["cost_per_1k_usd"] if entry.get("cost_per_1k_usd") is not None else 1e9,
        entry["p95_latency_ms"] if entry.get("p95_latency_ms") is not None else 1e9,
        str(entry.get("agent_name") or ""),
        str(entry.get("version_tag") or ""),
    )


def compute_category_rank(conn: Any, category: str, submission_id: str | UUID) -> int | None:
    """Compute a submission's 1-based rank within its category leaderboard."""
    target_id = str(submission_id)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, agent_name, version_tag FROM submissions WHERE category = %s ORDER BY created_at ASC",
            (category,),
        )
        rows = cur.fetchall()
    if not rows:
        return None

    latest_runs = fetch_latest_runs_map(conn, [str(r["id"]) for r in rows])
    sortable: list[dict[str, Any]] = []
    for row in rows:
        sid = str(row["id"])
        ev = latest_runs.get((sid, "eval"))
        dv = latest_runs.get((sid, "dev"))
        ev_ok = ev if ev and ev.get("status") == "completed" else None
        dv_ok = dv if dv and dv.get("status") == "completed" else None
        ref = ev_ok or dv_ok
        sortable.append(
            {
                "submission_id": sid,
                "agent_name": str(row.get("agent_name") or ""),
                "version_tag": str(row.get("version_tag") or ""),
                "eval_score_mean": round(float(ev_ok["ranking_score_mean"]), 2)
                if ev_ok and ev_ok.get("ranking_score_mean") is not None
                else None,
                "dev_score_mean": round(float(dv_ok["ranking_score_mean"]), 2)
                if dv_ok and dv_ok.get("ranking_score_mean") is not None
                else None,
                "cost_per_1k_usd": round(float(ref["cost_per_1k_usd"]), 4)
                if ref and ref.get("cost_per_1k_usd") is not None
                else None,
                "p95_latency_ms": round(float(ref["p95_latency_ms"]), 2)
                if ref and ref.get("p95_latency_ms") is not None
                else None,
            }
        )

    sortable.sort(key=leaderboard_sort_key)
    for idx, entry in enumerate(sortable, start=1):
        if entry["submission_id"] == target_id:
            return idx
    return None


def generate_slug(conn: Any, agent_name: str, category: str, version_tag: str) -> str:
    """Create a clean unique URL-safe slug for a new submission."""
    raw = f"{agent_name}-{category}-{version_tag}".lower()
    base = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")[:120] or "submission"
    candidate = base
    with conn.cursor() as cur:
        for _ in range(10):
            cur.execute("SELECT 1 FROM submissions WHERE slug = %s", (candidate,))
            if cur.fetchone() is None:
                return candidate
            candidate = f"{base}-{secrets.token_hex(3)}"
    return f"{base}-{secrets.token_hex(6)}"


def fetch_latest_runs_map(
    conn: Any,
    submission_ids: list[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fetch latest run per (submission_id, split), preferring completed runs."""
    with conn.cursor() as cur:
        if submission_ids is not None:
            if not submission_ids:
                return {}
            cur.execute(
                """
                SELECT DISTINCT ON (submission_id, split) *
                FROM benchmark_runs
                WHERE submission_id = ANY(%s::uuid[])
                ORDER BY submission_id, split, (status = 'completed') DESC, created_at DESC
                """,
                (submission_ids,),
            )
        else:
            cur.execute(
                """
                SELECT DISTINCT ON (submission_id, split) *
                FROM benchmark_runs
                ORDER BY submission_id, split, (status = 'completed') DESC, created_at DESC
                """
            )
        rows = cur.fetchall()

    result: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        result[(str(row["submission_id"]), str(row["split"]))] = row
    return result


def fetch_category_baselines(
    conn: Any,
    latest_runs: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch baseline submission & its latest eval run per category."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (category) *
            FROM submissions
            WHERE is_baseline = TRUE
            ORDER BY category, created_at ASC
            """
        )
        rows = cur.fetchall()

    runs_map = latest_runs if latest_runs is not None else fetch_latest_runs_map(
        conn, [str(r["id"]) for r in rows]
    )
    baselines: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid = str(row["id"])
        eval_run = runs_map.get((sid, "eval"))
        eval_score = (
            round(float(eval_run["ranking_score_mean"]), 2)
            if eval_run
            and eval_run.get("status") == "completed"
            and eval_run.get("ranking_score_mean") is not None
            else None
        )
        dev_run = runs_map.get((sid, "dev"))
        dev_score = (
            round(float(dev_run["ranking_score_mean"]), 2)
            if dev_run
            and dev_run.get("status") == "completed"
            and dev_run.get("ranking_score_mean") is not None
            else None
        )
        baselines[str(row["category"])] = {
            "submission": row,
            "eval_run": eval_run,
            "eval_score": eval_score,
            "dev_run": dev_run,
            "dev_score": dev_score,
        }
    return baselines


def build_dev_vs_eval_comparison(
    dev_run: dict[str, Any] | None,
    eval_run: dict[str, Any] | None,
    baseline_eval_run: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build per-metric Dev vs Eval comparison table with gap & delta vs baseline v0."""
    dev_metrics = (dev_run.get("metrics") if dev_run else {}) or {}
    eval_metrics = (eval_run.get("metrics") if eval_run else {}) or {}
    base_metrics = (baseline_eval_run.get("metrics") if baseline_eval_run else {}) or {}

    ordered_keys: list[str] = []
    for src in (eval_metrics, dev_metrics):
        if isinstance(src, dict):
            for k in src.keys():
                if k not in ordered_keys:
                    ordered_keys.append(k)

    rows: list[dict[str, Any]] = []
    for key in ordered_keys:
        raw_eval = eval_metrics.get(key) if isinstance(eval_metrics, dict) else None
        raw_dev = dev_metrics.get(key) if isinstance(dev_metrics, dict) else None
        raw_base = base_metrics.get(key) if isinstance(base_metrics, dict) else None

        meta = get_metric_meta(key, raw_eval if isinstance(raw_eval, dict) else raw_dev)
        dev_mean, dev_std = extract_metric_mean_std(raw_dev)
        eval_mean, eval_std = extract_metric_mean_std(raw_eval)
        base_mean, _ = extract_metric_mean_std(raw_base)

        gap = (
            round(dev_mean - eval_mean, 4)
            if dev_mean is not None and eval_mean is not None
            else None
        )
        delta_base = (
            round(eval_mean - base_mean, 4)
            if eval_mean is not None and base_mean is not None
            else None
        )
        rows.append(
            {
                "metric_key": key,
                "label": meta["label"],
                "unit": meta["unit"],
                "higher_is_better": meta["higher_is_better"],
                "dev_mean": dev_mean,
                "dev_std": dev_std,
                "eval_mean": eval_mean,
                "eval_std": eval_std,
                "gap_dev_minus_eval": gap,
                "delta_vs_baseline": delta_base,
            }
        )
    return rows


def build_submission_detail(
    conn: Any,
    submission_id: str | UUID,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Load and assemble the full SubmissionDetail payload for GET /api/submissions/{id_or_slug}."""
    cfg = settings or get_settings()
    sub_row = resolve_submission_row(conn, submission_id)
    if sub_row is None:
        return None
    sid_str = str(sub_row["id"])

    with conn.cursor() as cur:
        parent_row = None
        if sub_row.get("parent_id"):
            cur.execute("SELECT * FROM submissions WHERE id = %s", (str(sub_row["parent_id"]),))
            parent_row = cur.fetchone()

        cur.execute(
            """
            SELECT id, slug, agent_name, version_tag, category
            FROM submissions
            WHERE parent_id = %s
            ORDER BY created_at ASC
            """,
            (sid_str,),
        )
        children_rows = cur.fetchall()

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
            WHERE r.submission_id = %s
            ORDER BY r.created_at DESC
            """,
            (sid_str,),
        )
        run_rows = cur.fetchall()

    base = serialize_submission_base(sub_row)
    # Enrich code_snapshot with readable pipeline_source (including baseline_v0 plugin.py fallback)
    code_snapshot = dict(base.get("code_snapshot") or {})
    resolved_path, resolved_source = resolve_pipeline_source(base)
    if resolved_source and not code_snapshot.get("pipeline_source"):
        code_snapshot["pipeline_source"] = resolved_source
    if resolved_path and not code_snapshot.get("pipeline_path"):
        code_snapshot["pipeline_path"] = resolved_path
    base["code_snapshot"] = code_snapshot

    parent_serialized = serialize_submission_base(parent_row) if parent_row else None

    parent_info = (
        {
            "id": str(parent_row["id"]),
            "slug": str(parent_row["slug"]),
            "agent_name": str(parent_row["agent_name"]),
            "version_tag": str(parent_row["version_tag"]),
            "category": str(parent_row["category"]),
        }
        if parent_row
        else None
    )
    children = [
        {
            "id": str(c["id"]),
            "slug": str(c["slug"]),
            "agent_name": str(c["agent_name"]),
            "version_tag": str(c["version_tag"]),
            "category": str(c["category"]),
        }
        for c in children_rows
    ]

    runs = [
        serialize_run(r, dev_error_count=int(r.get("dev_error_count") or 0))
        for r in run_rows
    ]

    def _pick_latest(split_name: str) -> dict[str, Any] | None:
        split_runs = [r for r in runs if r and r["split"] == split_name]
        completed = [r for r in split_runs if r["status"] == "completed"]
        if completed:
            return completed[0]
        return split_runs[0] if split_runs else None

    latest_eval_run = _pick_latest("eval")
    latest_dev_run = _pick_latest("dev")

    baselines = fetch_category_baselines(conn)
    cat_base = baselines.get(base["category"])
    baseline_eval_run = (
        serialize_run(cat_base["eval_run"])
        if cat_base and cat_base.get("eval_run")
        else None
    )
    baseline_score = cat_base["eval_score"] if cat_base else None
    baseline_dev_score = cat_base.get("dev_score") if cat_base else None

    eval_score = (
        latest_eval_run["ranking_score_mean"]
        if latest_eval_run and latest_eval_run["status"] == "completed"
        else None
    )
    dev_score = (
        latest_dev_run["ranking_score_mean"]
        if latest_dev_run and latest_dev_run["status"] == "completed"
        else None
    )

    delta_vs_baseline = (
        round(eval_score - baseline_score, 2)
        if eval_score is not None and baseline_score is not None
        else None
    )
    delta_vs_baseline_dev = (
        round(dev_score - baseline_dev_score, 2)
        if dev_score is not None and baseline_dev_score is not None
        else None
    )

    dev_delta_vs_parent: float | None = None
    eval_delta_vs_parent: float | None = None
    if parent_row is not None:
        parent_id_str = str(parent_row["id"])
        parent_runs = fetch_latest_runs_map(conn, [parent_id_str])
        p_dev = parent_runs.get((parent_id_str, "dev"))
        p_eval = parent_runs.get((parent_id_str, "eval"))
        p_dev_score = (
            round(float(p_dev["ranking_score_mean"]), 2)
            if p_dev and p_dev.get("status") == "completed" and p_dev.get("ranking_score_mean") is not None
            else None
        )
        p_eval_score = (
            round(float(p_eval["ranking_score_mean"]), 2)
            if p_eval and p_eval.get("status") == "completed" and p_eval.get("ranking_score_mean") is not None
            else None
        )
        if dev_score is not None and p_dev_score is not None:
            dev_delta_vs_parent = round(dev_score - p_dev_score, 2)
        if eval_score is not None and p_eval_score is not None:
            eval_delta_vs_parent = round(eval_score - p_eval_score, 2)

    overfit_gap, overfit_warning, overfit_severity = compute_overfit_flags(
        dev_score, eval_score, cfg
    )

    arch_diff_vs_parent = compute_diff_vs_parent(parent_serialized, base)
    dev_vs_eval = build_dev_vs_eval_comparison(
        latest_dev_run, latest_eval_run, baseline_eval_run
    )

    return {
        **base,
        "parent_info": parent_info,
        "children": children,
        "architecture_diff_vs_parent": arch_diff_vs_parent,
        "latest_eval_run": latest_eval_run,
        "latest_dev_run": latest_dev_run,
        "runs": runs,
        "dev_vs_eval_comparison": dev_vs_eval,
        "delta_vs_baseline": delta_vs_baseline,
        "delta_vs_baseline_dev": delta_vs_baseline_dev,
        "dev_delta_vs_parent": dev_delta_vs_parent,
        "eval_delta_vs_parent": eval_delta_vs_parent,
        "delta_vs_parent": {
            "dev_delta_vs_parent": dev_delta_vs_parent,
            "eval_delta_vs_parent": eval_delta_vs_parent,
        },
        "overfit_gap": overfit_gap,
        "overfit_warning": overfit_warning,
        "overfit_severity": overfit_severity,
    }


def pool_stds(stds: list[float]) -> float:
    """Compute RMS pooled standard deviation across categories cleanly."""
    if not stds:
        return 0.0
    return round(math.sqrt(sum(s * s for s in stds) / len(stds)), 2)


def canonical_category_order_index(category: str) -> int:
    try:
        return CATEGORY_IDS.index(category)
    except ValueError:
        return 999
