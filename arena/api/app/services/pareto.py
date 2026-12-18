"""Exact Pareto Frontier computation for Eval Score vs Cost and Latency."""

from __future__ import annotations

from typing import Any, Sequence


def compute_2d_pareto_frontier(
    entries: Sequence[dict[str, Any]],
    *,
    x_key: str,
    y_key: str = "eval_score_mean",
    id_key: str = "submission_id",
) -> list[str]:
    """Return non-dominated IDs maximizing y_key and minimizing x_key, sorted by x ASC.

    Point A strictly dominates point B iff:
      A.y >= B.y AND A.x <= B.x AND (A.y > B.y OR A.x < B.x).
    """
    valid: list[tuple[str, float, float]] = []
    for entry in entries:
        x_val = entry.get(x_key)
        y_val = entry.get(y_key)
        item_id = entry.get(id_key)
        if item_id is None or x_val is None or y_val is None:
            continue
        valid.append((str(item_id), float(x_val), float(y_val)))

    if not valid:
        return []

    frontier: list[tuple[str, float, float]] = []
    for idx_b, (id_b, x_b, y_b) in enumerate(valid):
        dominated = False
        for idx_a, (_, x_a, y_a) in enumerate(valid):
            if idx_a == idx_b:
                continue
            if y_a >= y_b and x_a <= x_b and (y_a > y_b or x_a < x_b):
                dominated = True
                break
        if not dominated:
            frontier.append((id_b, x_b, y_b))

    # Sort left-to-right by x ASC, then y DESC for clean Recharts frontier lines
    frontier.sort(key=lambda item: (item[1], -item[2], item[0]))
    return [item[0] for item in frontier]


def annotate_pareto(
    entries: list[dict[str, Any]],
    *,
    id_key: str = "submission_id",
) -> tuple[list[str], list[str]]:
    """Compute cost & latency Pareto frontiers and mark `is_pareto_optimal` on each entry."""
    pareto_cost = compute_2d_pareto_frontier(
        entries,
        x_key="cost_per_1k_usd",
        y_key="eval_score_mean",
        id_key=id_key,
    )
    pareto_latency = compute_2d_pareto_frontier(
        entries,
        x_key="p95_latency_ms",
        y_key="eval_score_mean",
        id_key=id_key,
    )
    optimal_set = set(pareto_cost) | set(pareto_latency)
    for entry in entries:
        entry_id = str(entry.get(id_key, ""))
        entry["is_pareto_optimal"] = entry_id in optimal_set

    return pareto_cost, pareto_latency
