"""Evolution Tree DAG endpoint tracking v0 -> v1 -> v2 lineage across agents."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import get_settings
from app.constants import CATEGORIES_BY_ID, OVERALL_CATEGORY_ID, resolve_category_alias
from app.db import get_db
from app.services.repository import (
    compute_overfit_flags,
    fetch_category_baselines,
    fetch_latest_runs_map,
    serialize_submission_base,
)

router = APIRouter(prefix="/api", tags=["evolution"])


@router.get("/evolution-tree")
def get_evolution_tree(
    category: str = Query(default=OVERALL_CATEGORY_ID),
    agent: str | None = Query(default=None, description="Optional case-insensitive exact agent_name filter"),
    conn: Any = Depends(get_db),
) -> dict[str, Any]:
    """Return submission lineage nodes & parent->child delta edges."""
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
            cur.execute("SELECT * FROM submissions ORDER BY category ASC, created_at ASC")
        else:
            cur.execute(
                "SELECT * FROM submissions WHERE category = %s ORDER BY created_at ASC",
                (category,),
            )
        rows = cur.fetchall()

    latest_runs = fetch_latest_runs_map(conn)
    baselines = fetch_category_baselines(conn, latest_runs)

    # First pass: compute eval/dev scores by submission ID & available_agents before filtering
    eval_by_id: dict[str, float | None] = {}
    dev_by_id: dict[str, float | None] = {}
    serialized_list = [serialize_submission_base(r) for r in rows]
    available_agents = sorted(
        {s["agent_name"] for s in serialized_list if s.get("agent_name")}
    )

    for sub in serialized_list:
        sid = sub["id"]
        ev = latest_runs.get((sid, "eval"))
        dv = latest_runs.get((sid, "dev"))
        eval_by_id[sid] = (
            round(float(ev["ranking_score_mean"]), 2)
            if ev and ev.get("status") == "completed" and ev.get("ranking_score_mean") is not None
            else None
        )
        dev_by_id[sid] = (
            round(float(dv["ranking_score_mean"]), 2)
            if dv and dv.get("status") == "completed" and dv.get("ranking_score_mean") is not None
            else None
        )

    # Optional agent filter: include matching agent's nodes PLUS direct ancestors (e.g. v0 root)
    agent_filter = (agent or "").strip()
    if agent_filter and agent_filter.lower() != "all":
        target_lower = agent_filter.lower()
        by_id = {s["id"]: s for s in serialized_list}
        keep_ids: set[str] = {
            s["id"]
            for s in serialized_list
            if s["agent_name"].strip().lower() == target_lower
        }
        ancestor_ids: set[str] = set()
        for sid in list(keep_ids):
            cur_pid = by_id[sid].get("parent_id")
            visited: set[str] = {sid}
            while cur_pid and cur_pid in by_id and cur_pid not in visited:
                visited.add(cur_pid)
                ancestor_ids.add(cur_pid)
                cur_pid = by_id[cur_pid].get("parent_id")
        keep_ids |= ancestor_ids
        serialized_list = [s for s in serialized_list if s["id"] in keep_ids]

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    node_ids = {s["id"] for s in serialized_list}

    for sub in serialized_list:
        sid = sub["id"]
        pid = sub["parent_id"]
        ev = latest_runs.get((sid, "eval"))
        dv = latest_runs.get((sid, "dev"))
        ev_ok = ev if ev and ev.get("status") == "completed" else None
        dv_ok = dv if dv and dv.get("status") == "completed" else None
        ref = ev_ok or dv_ok

        eval_mean = eval_by_id[sid]
        eval_std = (
            round(float(ev_ok["ranking_score_std"]), 2)
            if ev_ok and ev_ok.get("ranking_score_std") is not None
            else None
        )
        dev_mean = dev_by_id[sid]
        dev_std = (
            round(float(dv_ok["ranking_score_std"]), 2)
            if dv_ok and dv_ok.get("ranking_score_std") is not None
            else None
        )

        cat_base = baselines.get(sub["category"], {})
        base_score = cat_base.get("eval_score")
        base_dev_score = cat_base.get("dev_score")
        delta_base = (
            round(eval_mean - base_score, 2)
            if eval_mean is not None and base_score is not None
            else None
        )
        delta_base_dev = (
            round(dev_mean - base_dev_score, 2)
            if dev_mean is not None and base_dev_score is not None
            else None
        )
        parent_eval = eval_by_id.get(pid) if pid else None
        parent_dev = dev_by_id.get(pid) if pid else None
        delta_parent = (
            round(eval_mean - parent_eval, 2)
            if eval_mean is not None and parent_eval is not None
            else None
        )
        delta_dev_parent = (
            round(dev_mean - parent_dev, 2)
            if dev_mean is not None and parent_dev is not None
            else None
        )

        overfit_gap, overfit_warning, overfit_severity = compute_overfit_flags(
            dev_mean, eval_mean, settings
        )
        model_cfg = sub["model_config"]

        nodes.append(
            {
                "id": sid,
                "slug": sub["slug"],
                "agent_name": sub["agent_name"],
                "version_tag": sub["version_tag"],
                "category": sub["category"],
                "parent_id": pid,
                "is_baseline": sub["is_baseline"],
                "is_mock_seed": sub["is_mock_seed"],
                "is_promoted": eval_mean is not None,
                "model": str(model_cfg.get("model") or ""),
                "reasoning_effort": model_cfg.get("reasoning_effort"),
                "eval_score_mean": eval_mean,
                "eval_score_std": eval_std,
                "dev_score_mean": dev_mean,
                "dev_score_std": dev_std,
                "delta_vs_baseline": delta_base,
                "delta_vs_baseline_dev": delta_base_dev,
                "delta_vs_parent": delta_parent,
                "delta_dev_vs_parent": delta_dev_parent,
                "overfit_gap": overfit_gap,
                "overfit_warning": overfit_warning,
                "overfit_severity": overfit_severity,
                "p95_latency_ms": round(float(ref["p95_latency_ms"]), 2)
                if ref and ref.get("p95_latency_ms") is not None
                else None,
                "cost_per_1k_usd": round(float(ref["cost_per_1k_usd"]), 4)
                if ref and ref.get("cost_per_1k_usd") is not None
                else None,
                "changelog": sub["changelog"],
                "created_at": sub["created_at"],
            }
        )

        if pid and pid in node_ids:
            edges.append(
                {
                    "source": pid,
                    "target": sid,
                    "delta_eval": delta_parent,
                    "delta_dev": delta_dev_parent,
                }
            )

    return {
        "category": category,
        "available_agents": available_agents,
        "nodes": nodes,
        "edges": edges,
    }
