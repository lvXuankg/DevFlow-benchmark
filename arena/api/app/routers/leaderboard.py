"""Leaderboard ranking & Pareto Frontier endpoints (Overall + 5 Categories)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import get_settings
from app.constants import (
    CATEGORIES_BY_ID,
    OVERALL_CATEGORY_ID,
    OVERALL_CATEGORY_LABEL,
    resolve_category_alias,
)
from app.db import get_db
from app.services.pareto import annotate_pareto
from app.services.repository import (
    canonical_category_order_index,
    compute_overfit_flags,
    extract_key_metrics_map,
    fetch_category_baselines,
    fetch_latest_runs_map,
    leaderboard_sort_key,
    pool_stds,
    serialize_submission_base,
)

router = APIRouter(prefix="/api", tags=["leaderboard"])


def _completed_run(run: dict[str, Any] | None) -> dict[str, Any] | None:
    if run and run.get("status") == "completed":
        return run
    return None


@router.get("/leaderboard")
def get_leaderboard(
    category: str = Query(default=OVERALL_CATEGORY_ID),
    agent: str | None = Query(default=None, description="Optional case-insensitive exact agent_name filter"),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Rank submissions by sealed Eval score DESC (then dev-only DESC) with Pareto Frontier."""
    settings = get_settings()
    category = resolve_category_alias(category)
    if category != OVERALL_CATEGORY_ID and category not in CATEGORIES_BY_ID:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid category '{category}'. Expected 'overall' or one of: "
                f"{sorted(CATEGORIES_BY_ID.keys())}"
            ),
        )

    with conn.cursor() as cur:
        if category == OVERALL_CATEGORY_ID:
            cur.execute("SELECT * FROM submissions ORDER BY created_at ASC")
        else:
            cur.execute(
                "SELECT * FROM submissions WHERE category = %s ORDER BY created_at ASC",
                (category,),
            )
        sub_rows = cur.fetchall()

    # Compute available_agents BEFORE applying any ?agent= filter so UI dropdowns remain complete
    available_agents = sorted(
        {str(r["agent_name"]) for r in sub_rows if r.get("agent_name")}
    )

    latest_runs = fetch_latest_runs_map(conn)
    baselines = fetch_category_baselines(conn, latest_runs)

    entries: list[dict[str, Any]] = []

    if category != OVERALL_CATEGORY_ID:
        cat_meta = CATEGORIES_BY_ID[category]
        baseline_score = baselines.get(category, {}).get("eval_score")
        baseline_dev_score = baselines.get(category, {}).get("dev_score")

        for row in sub_rows:
            base = serialize_submission_base(row)
            sid = base["id"]
            eval_run = _completed_run(latest_runs.get((sid, "eval")))
            dev_run = _completed_run(latest_runs.get((sid, "dev")))
            ref_run = eval_run or dev_run

            eval_mean = (
                round(float(eval_run["ranking_score_mean"]), 2)
                if eval_run and eval_run.get("ranking_score_mean") is not None
                else None
            )
            eval_std = (
                round(float(eval_run["ranking_score_std"]), 2)
                if eval_run and eval_run.get("ranking_score_std") is not None
                else None
            )
            dev_mean = (
                round(float(dev_run["ranking_score_mean"]), 2)
                if dev_run and dev_run.get("ranking_score_mean") is not None
                else None
            )
            dev_std = (
                round(float(dev_run["ranking_score_std"]), 2)
                if dev_run and dev_run.get("ranking_score_std") is not None
                else None
            )

            delta_base = (
                round(eval_mean - baseline_score, 2)
                if eval_mean is not None and baseline_score is not None
                else None
            )
            delta_base_dev = (
                round(dev_mean - baseline_dev_score, 2)
                if dev_mean is not None and baseline_dev_score is not None
                else None
            )
            overfit_gap, overfit_warning, overfit_severity = compute_overfit_flags(
                dev_mean, eval_mean, settings
            )
            model_cfg = base["model_config"]

            entries.append(
                {
                    "rank": 0,
                    "global_rank": 0,
                    "submission_id": sid,
                    "slug": base["slug"],
                    "agent_name": base["agent_name"],
                    "version_tag": base["version_tag"],
                    "category": category,
                    "parent_id": base["parent_id"],
                    "is_baseline": base["is_baseline"],
                    "is_mock_seed": base["is_mock_seed"],
                    "is_promoted": eval_mean is not None,
                    "model": str(model_cfg.get("model") or ""),
                    "provider": str(model_cfg.get("provider") or ""),
                    "reasoning_effort": model_cfg.get("reasoning_effort"),
                    "temperature": model_cfg.get("temperature"),
                    "eval_score_mean": eval_mean,
                    "eval_score_std": eval_std,
                    "dev_score_mean": dev_mean,
                    "dev_score_std": dev_std,
                    "delta_vs_baseline": delta_base,
                    "delta_vs_baseline_dev": delta_base_dev,
                    "overfit_gap": overfit_gap,
                    "overfit_warning": overfit_warning,
                    "overfit_severity": overfit_severity,
                    "p95_latency_ms": round(float(ref_run["p95_latency_ms"]), 2)
                    if ref_run and ref_run.get("p95_latency_ms") is not None
                    else None,
                    "cost_per_1k_usd": round(float(ref_run["cost_per_1k_usd"]), 4)
                    if ref_run and ref_run.get("cost_per_1k_usd") is not None
                    else None,
                    "is_pareto_optimal": False,
                    "categories_covered": [category],
                    "category_scores": {category: eval_mean},
                    "key_metrics": extract_key_metrics_map(eval_run or dev_run),
                    "latest_eval_run_id": str(eval_run["id"]) if eval_run else None,
                    "latest_dev_run_id": str(dev_run["id"]) if dev_run else None,
                    "created_at": base["created_at"],
                }
            )

        category_label = cat_meta["label"]
    else:
        # Overall composite view grouped by (agent_name, version_tag) across covered categories
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in sub_rows:
            base = serialize_submission_base(row)
            grouped[(base["agent_name"], base["version_tag"])].append(base)

        all_base_scores = [
            b["eval_score"]
            for b in baselines.values()
            if b.get("eval_score") is not None
        ]
        baseline_score = (
            round(sum(all_base_scores) / len(all_base_scores), 2)
            if all_base_scores
            else None
        )
        all_base_dev_scores = [
            b["dev_score"]
            for b in baselines.values()
            if b.get("dev_score") is not None
        ]
        baseline_dev_score = (
            round(sum(all_base_dev_scores) / len(all_base_dev_scores), 2)
            if all_base_dev_scores
            else None
        )

        for (agent_name, version_tag), members in grouped.items():
            members.sort(key=lambda m: canonical_category_order_index(m["category"]))
            rep = members[0]

            eval_scores: list[float] = []
            eval_stds: list[float] = []
            dev_scores: list[float] = []
            dev_stds: list[float] = []
            latencies: list[float] = []
            costs: list[float] = []
            matched_base_scores: list[float] = []
            matched_base_dev_scores: list[float] = []
            category_scores: dict[str, float | None] = {}
            categories_covered: list[str] = []

            rep_eval_run_id: str | None = None
            rep_dev_run_id: str | None = None

            for m in members:
                sid = m["id"]
                cat = m["category"]
                categories_covered.append(cat)
                ev = _completed_run(latest_runs.get((sid, "eval")))
                dv = _completed_run(latest_runs.get((sid, "dev")))
                ref = ev or dv

                ev_score = (
                    round(float(ev["ranking_score_mean"]), 2)
                    if ev and ev.get("ranking_score_mean") is not None
                    else None
                )
                category_scores[cat] = ev_score

                if ev_score is not None:
                    eval_scores.append(ev_score)
                    if ev.get("ranking_score_std") is not None:
                        eval_stds.append(float(ev["ranking_score_std"]))
                    cat_base = baselines.get(cat, {}).get("eval_score")
                    if cat_base is not None:
                        matched_base_scores.append(cat_base)

                if dv and dv.get("ranking_score_mean") is not None:
                    dev_scores.append(float(dv["ranking_score_mean"]))
                    if dv.get("ranking_score_std") is not None:
                        dev_stds.append(float(dv["ranking_score_std"]))
                    cat_base_dev = baselines.get(cat, {}).get("dev_score")
                    if cat_base_dev is not None:
                        matched_base_dev_scores.append(cat_base_dev)

                if ref:
                    if ref.get("p95_latency_ms") is not None:
                        latencies.append(float(ref["p95_latency_ms"]))
                    if ref.get("cost_per_1k_usd") is not None:
                        costs.append(float(ref["cost_per_1k_usd"]))

                if sid == rep["id"]:
                    rep_eval_run_id = str(ev["id"]) if ev else None
                    rep_dev_run_id = str(dv["id"]) if dv else None

            eval_mean = round(sum(eval_scores) / len(eval_scores), 2) if eval_scores else None
            eval_std = pool_stds(eval_stds) if eval_scores else None
            dev_mean = round(sum(dev_scores) / len(dev_scores), 2) if dev_scores else None
            dev_std = pool_stds(dev_stds) if dev_scores else None
            avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
            avg_cost = round(sum(costs) / len(costs), 4) if costs else None

            ref_baseline = (
                round(sum(matched_base_scores) / len(matched_base_scores), 2)
                if matched_base_scores
                else baseline_score
            )
            delta_base = (
                round(eval_mean - ref_baseline, 2)
                if eval_mean is not None and ref_baseline is not None
                else None
            )
            ref_baseline_dev = (
                round(sum(matched_base_dev_scores) / len(matched_base_dev_scores), 2)
                if matched_base_dev_scores
                else baseline_dev_score
            )
            delta_base_dev = (
                round(dev_mean - ref_baseline_dev, 2)
                if dev_mean is not None and ref_baseline_dev is not None
                else None
            )
            overfit_gap, overfit_warning, overfit_severity = compute_overfit_flags(
                dev_mean, eval_mean, settings
            )
            model_cfg = rep["model_config"]

            entries.append(
                {
                    "rank": 0,
                    "global_rank": 0,
                    "submission_id": rep["id"],
                    "slug": rep["slug"],
                    "agent_name": agent_name,
                    "version_tag": version_tag,
                    "category": rep["category"] if len(categories_covered) == 1 else OVERALL_CATEGORY_ID,
                    "parent_id": rep["parent_id"],
                    "is_baseline": any(m["is_baseline"] for m in members),
                    "is_mock_seed": all(m["is_mock_seed"] for m in members),
                    "is_promoted": eval_mean is not None,
                    "model": str(model_cfg.get("model") or ""),
                    "provider": str(model_cfg.get("provider") or ""),
                    "reasoning_effort": model_cfg.get("reasoning_effort"),
                    "temperature": model_cfg.get("temperature"),
                    "eval_score_mean": eval_mean,
                    "eval_score_std": eval_std,
                    "dev_score_mean": dev_mean,
                    "dev_score_std": dev_std,
                    "delta_vs_baseline": delta_base,
                    "delta_vs_baseline_dev": delta_base_dev,
                    "overfit_gap": overfit_gap,
                    "overfit_warning": overfit_warning,
                    "overfit_severity": overfit_severity,
                    "p95_latency_ms": avg_lat,
                    "cost_per_1k_usd": avg_cost,
                    "is_pareto_optimal": False,
                    "categories_covered": categories_covered,
                    "category_scores": category_scores,
                    "key_metrics": {k: v for k, v in category_scores.items() if v is not None},
                    "latest_eval_run_id": rep_eval_run_id,
                    "latest_dev_run_id": rep_dev_run_id,
                    "created_at": rep["created_at"],
                }
            )

        category_label = OVERALL_CATEGORY_LABEL

    # Sort promoted entries by eval_score_mean DESC, then unpromoted dev-only entries by dev_score_mean DESC
    entries.sort(key=leaderboard_sort_key)
    for idx, entry in enumerate(entries, start=1):
        entry["global_rank"] = idx

    # Optional case-insensitive exact agent filter (preserving global_rank, renumbering displayed rank)
    agent_filter = (agent or "").strip()
    if agent_filter and agent_filter.lower() != "all":
        target_lower = agent_filter.lower()
        entries = [e for e in entries if e["agent_name"].strip().lower() == target_lower]

    for idx, entry in enumerate(entries, start=1):
        entry["rank"] = idx

    pareto_cost, pareto_latency = annotate_pareto(entries, id_key="submission_id")

    return {
        "category": category,
        "category_label": category_label,
        "baseline_score": baseline_score,
        "overfit_warning_threshold": settings.OVERFIT_WARNING_THRESHOLD,
        "available_agents": available_agents,
        "entries": entries,
        "pareto_frontier_cost": pareto_cost,
        "pareto_frontier_latency": pareto_latency,
    }
