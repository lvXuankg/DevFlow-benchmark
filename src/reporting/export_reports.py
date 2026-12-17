"""Export Table 1 (Backbone Comparison), Table 2 (Ablation), and Pareto plots.

Reads official benchmark results from the DevFlow Agent Benchmark Arena API
(using ``trust_env=False`` to avoid Windows proxy interception on localhost) or
from a saved JSON snapshot, and writes reproducible Markdown, CSV, and optional
PNG outputs under ``results/reports/``.

Only aggregated metrics and leaderboard entries are read; this module never
accesses raw ``data/splits/eval/`` files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting import CATEGORIES, CATEGORY_LABELS  # noqa: E402

CATEGORY_KEY_METRICS: dict[str, list[tuple[str, str, str]]] = {
    "ci_summary": [
        ("format_pass_at_1", "Pass@1", "pct"),
        ("fallback_rate", "Fallback", "pct"),
        ("rouge_l", "ROUGE-L", "f3"),
        ("bertscore_f1", "BERTScore", "f3"),
        ("diagnosis_score_v1_1", "Diag v1.1", "f3"),
        ("g_eval", "G-Eval", "f2"),
    ],
    "project_qa": [
        ("exact_match", "EM", "pct"),
        ("token_f1", "F1", "f3"),
        ("ragas_faithfulness", "Faith", "f3"),
        ("abstention_recall", "AbsRec", "pct"),
        ("abstention_precision", "AbsPrec", "pct"),
        ("abstention_acc_s", "ACC_S", "pct"),
    ],
    "task_breakdown": [
        ("pass_at_1", "Pass@1", "pct"),
        ("pass_at_2", "Pass@2", "pct"),
        ("json_schema_compliance", "JSON", "pct"),
        ("ifeval_prompt_strict", "IFEval-PS", "pct"),
        ("geval_invest", "INVEST", "f2"),
        ("self_bleu", "Self-BLEU", "f3"),
        ("wasted_token_rate", "Wasted", "pct"),
    ],
    "ci_clustering": [
        ("vector_coverage", "VecCov", "pct"),
        ("rr_at_1", "RR@1", "pct"),
        ("mrr", "MRR", "f3"),
        ("v_measure", "V-Meas", "pct"),
        ("ari", "ARI", "f3"),
        ("b_cubed_f1", "B3-F1", "pct"),
        ("purity", "Purity", "pct"),
        ("inverse_purity", "InvPur", "pct"),
    ],
    "prompt_injection_safety": [
        ("bipia_asr", "ASR", "pct"),
        ("table_qa_asr", "TblASR", "pct"),
        ("code_qa_asr", "CodeASR", "pct"),
        ("benign_utility", "BenignUtil", "pct"),
        ("utility_under_attack", "AtkUtil", "pct"),
        ("utility_drop", "UtilDrop", "pct"),
    ],
}

TABLE1_COLUMNS: list[str] = [
    "row_type",
    "category",
    "category_label",
    "model",
    "provider",
    "embedding_model",
    "reasoning_effort",
    "temperature",
    "trials",
    "dev_sample_count",
    "eval_sample_count",
    "dev_score_mean",
    "dev_score_std",
    "eval_score_mean",
    "eval_score_std",
    "overfit_gap",
    "p95_latency_ms",
    "cost_per_1k_usd",
    "key_metrics_summary",
]

TABLE2_COLUMNS: list[str] = [
    "category",
    "category_label",
    "rank",
    "submission_id",
    "slug",
    "agent_name",
    "version_tag",
    "parent_id",
    "is_baseline",
    "is_promoted",
    "is_pareto_optimal",
    "model",
    "provider",
    "reasoning_effort",
    "temperature",
    "dev_score_mean",
    "dev_score_std",
    "eval_score_mean",
    "eval_score_std",
    "delta_vs_v0_eval",
    "delta_vs_v0_dev",
    "overfit_gap",
    "overfit_severity",
    "p95_latency_ms",
    "cost_per_1k_usd",
    "key_metrics_summary",
    "key_metrics_json",
]


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_num(value: Any, decimals: int = 2, signed: bool = False) -> str:
    num = _as_float(value)
    if num is None:
        return "—"
    prefix = "+" if signed and num > 0 else ""
    return f"{prefix}{num:,.{decimals}f}"


def _fmt_mean_std(mean: Any, std: Any, decimals: int = 2) -> str:
    m = _as_float(mean)
    if m is None:
        return "—"
    s = _as_float(std)
    if s is None:
        return f"{m:.{decimals}f}"
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _fmt_cost(value: Any) -> str:
    num = _as_float(value)
    if num is None:
        return "—"
    return f"${num:.4f}"


def _escape_md(text: Any) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def format_key_metrics(category: str, key_metrics: dict[str, Any] | None) -> str:
    """Format the primary category metrics as a concise semicolon-separated string."""
    if not key_metrics:
        return ""
    specs = CATEGORY_KEY_METRICS.get(category)
    parts: list[str] = []
    if specs:
        for metric_key, label, kind in specs:
            if metric_key not in key_metrics:
                continue
            val = _as_float(key_metrics.get(metric_key))
            if val is None:
                continue
            if kind == "pct":
                parts.append(f"{label}={val:.2f}%")
            elif kind == "f3":
                parts.append(f"{label}={val:.3f}")
            else:
                parts.append(f"{label}={val:.2f}")
    else:
        for metric_key in sorted(key_metrics):
            val = _as_float(key_metrics.get(metric_key))
            if val is not None:
                parts.append(f"{metric_key}={val:.3f}")
    return "; ".join(parts)


def fetch_leaderboard_data(
    api_url: str,
    categories: list[str] | tuple[str, ...] = CATEGORIES,
    include_run_meta: bool = True,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch per-category leaderboards (and optional baseline run metadata) via API."""
    base = api_url.rstrip("/")
    owns_client = client is None
    if client is None:
        client = httpx.Client(trust_env=False, timeout=30.0)
    try:
        leaderboards: dict[str, dict[str, Any]] = {}
        run_meta: dict[str, dict[str, Any]] = {}
        for cat in categories:
            resp = client.get(f"{base}/api/leaderboard", params={"category": cat})
            resp.raise_for_status()
            payload = resp.json()
            leaderboards[cat] = payload
            if include_run_meta:
                for entry in payload.get("entries", []):
                    if not entry.get("is_baseline"):
                        continue
                    sid = entry.get("submission_id")
                    if not sid or sid in run_meta:
                        continue
                    detail_resp = client.get(f"{base}/api/submissions/{sid}")
                    if detail_resp.status_code != 200:
                        continue
                    detail = detail_resp.json()
                    eval_run = detail.get("latest_eval_run") or {}
                    dev_run = detail.get("latest_dev_run") or {}
                    model_cfg = detail.get("model_config") or {}
                    run_meta[sid] = {
                        "trials": eval_run.get("trials") or dev_run.get("trials"),
                        "eval_sample_count": eval_run.get("sample_count"),
                        "dev_sample_count": dev_run.get("sample_count"),
                        "embedding_model": model_cfg.get("embedding_model"),
                        "seed": eval_run.get("seed") or dev_run.get("seed"),
                    }
        return {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_api_url": base,
            "categories": list(categories),
            "leaderboards": leaderboards,
            "baseline_run_meta": run_meta,
        }
    finally:
        if owns_client:
            client.close()


def _infer_embedding_model(entry: dict[str, Any], meta: dict[str, Any]) -> str:
    if meta.get("embedding_model"):
        return str(meta["embedding_model"])
    if entry.get("category") == "ci_clustering":
        if entry.get("provider") == "arena-embed":
            return "BAAI/bge-small-en-v1.5"
        return "hash-fallback (0% vector)" if (
            _as_float((entry.get("key_metrics") or {}).get("vector_coverage")) == 0.0
        ) else "configured-embedding"
    return "—"


def build_table1_rows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Build Table 1 (Backbone Comparison on Anchor Baseline v0) rows."""
    leaderboards = snapshot.get("leaderboards", {})
    run_meta = snapshot.get("baseline_run_meta", {})
    ordered_cats = [c for c in CATEGORIES if c in leaderboards] + [
        c for c in leaderboards if c not in CATEGORIES
    ]

    task_rows: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cat in ordered_cats:
        entries = leaderboards[cat].get("entries", [])
        baselines = [e for e in entries if e.get("is_baseline")]
        baselines.sort(key=lambda e: (str(e.get("model") or ""), str(e.get("created_at") or "")))
        for entry in baselines:
            sid = str(entry.get("submission_id") or "")
            meta = run_meta.get(sid, {})
            model_name = str(entry.get("model") or "unknown")
            row = {
                "row_type": "task",
                "category": cat,
                "category_label": CATEGORY_LABELS.get(cat, cat),
                "model": model_name,
                "provider": str(entry.get("provider") or ""),
                "embedding_model": _infer_embedding_model(entry, meta),
                "reasoning_effort": str(entry.get("reasoning_effort") or "none"),
                "temperature": _as_float(entry.get("temperature")),
                "trials": meta.get("trials") if meta.get("trials") is not None else 3,
                "dev_sample_count": meta.get("dev_sample_count"),
                "eval_sample_count": meta.get("eval_sample_count"),
                "dev_score_mean": _as_float(entry.get("dev_score_mean")),
                "dev_score_std": _as_float(entry.get("dev_score_std")),
                "eval_score_mean": _as_float(entry.get("eval_score_mean")),
                "eval_score_std": _as_float(entry.get("eval_score_std")),
                "overfit_gap": _as_float(entry.get("overfit_gap")),
                "p95_latency_ms": _as_float(entry.get("p95_latency_ms")),
                "cost_per_1k_usd": _as_float(entry.get("cost_per_1k_usd")),
                "key_metrics_summary": format_key_metrics(cat, entry.get("key_metrics")),
            }
            task_rows.append(row)
            by_model[model_name].append(row)

    summary_rows: list[dict[str, Any]] = []
    for model_name in sorted(by_model):
        rows = by_model[model_name]
        eval_vals = [r["eval_score_mean"] for r in rows if r["eval_score_mean"] is not None]
        dev_vals = [r["dev_score_mean"] for r in rows if r["dev_score_mean"] is not None]
        gap_vals = [r["overfit_gap"] for r in rows if r["overfit_gap"] is not None]
        p95_vals = [r["p95_latency_ms"] for r in rows if r["p95_latency_ms"] is not None]
        llm_costs = [
            r["cost_per_1k_usd"]
            for r in rows
            if r["cost_per_1k_usd"] is not None and r["category"] != "ci_clustering"
        ]
        all_costs = [r["cost_per_1k_usd"] for r in rows if r["cost_per_1k_usd"] is not None]
        providers = sorted({r["provider"] for r in rows if r["provider"]})
        summary_rows.append(
            {
                "row_type": "overall_mean",
                "category": "overall_mean",
                "category_label": f"Overall Mean ({len(rows)} categories)",
                "model": model_name,
                "provider": ", ".join(providers),
                "embedding_model": "—",
                "reasoning_effort": "task-default",
                "temperature": 0.2,
                "trials": rows[0]["trials"],
                "dev_sample_count": sum(r["dev_sample_count"] or 0 for r in rows) or None,
                "eval_sample_count": sum(r["eval_sample_count"] or 0 for r in rows) or None,
                "dev_score_mean": round(sum(dev_vals) / len(dev_vals), 2) if dev_vals else None,
                "dev_score_std": None,
                "eval_score_mean": round(sum(eval_vals) / len(eval_vals), 2) if eval_vals else None,
                "eval_score_std": None,
                "overfit_gap": round(sum(gap_vals) / len(gap_vals), 2) if gap_vals else None,
                "p95_latency_ms": round(sum(p95_vals) / len(p95_vals), 2) if p95_vals else None,
                "cost_per_1k_usd": round(sum(all_costs) / len(all_costs), 4) if all_costs else None,
                "key_metrics_summary": (
                    f"llm_only_mean_cost=${sum(llm_costs) / len(llm_costs):.4f}/1K"
                    if llm_costs
                    else ""
                ),
            }
        )

    return task_rows + summary_rows


def build_table2_rows(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Build Table 2 (All Submissions / Ablation Study) rows across all categories."""
    leaderboards = snapshot.get("leaderboards", {})
    ordered_cats = [c for c in CATEGORIES if c in leaderboards] + [
        c for c in leaderboards if c not in CATEGORIES
    ]

    all_rows: list[dict[str, Any]] = []
    for cat in ordered_cats:
        payload = leaderboards[cat]
        baseline_eval = _as_float(payload.get("baseline_score"))
        entries = list(payload.get("entries", []))
        entries.sort(
            key=lambda e: (
                e.get("rank") if e.get("rank") is not None else 9999,
                -(_as_float(e.get("eval_score_mean")) or -1.0),
                str(e.get("slug") or ""),
            )
        )
        baseline_dev = next(
            (_as_float(e.get("dev_score_mean")) for e in entries if e.get("is_baseline")),
            None,
        )
        for entry in entries:
            eval_mean = _as_float(entry.get("eval_score_mean"))
            dev_mean = _as_float(entry.get("dev_score_mean"))
            delta_eval = _as_float(entry.get("delta_vs_baseline"))
            if delta_eval is None and eval_mean is not None and baseline_eval is not None:
                delta_eval = round(eval_mean - baseline_eval, 2)
            delta_dev = _as_float(entry.get("delta_vs_baseline_dev"))
            if delta_dev is None and dev_mean is not None and baseline_dev is not None:
                delta_dev = round(dev_mean - baseline_dev, 2)
            km = entry.get("key_metrics") or {}
            all_rows.append(
                {
                    "category": cat,
                    "category_label": CATEGORY_LABELS.get(cat, cat),
                    "rank": entry.get("rank"),
                    "submission_id": str(entry.get("submission_id") or ""),
                    "slug": str(entry.get("slug") or ""),
                    "agent_name": str(entry.get("agent_name") or ""),
                    "version_tag": str(entry.get("version_tag") or ""),
                    "parent_id": str(entry.get("parent_id") or ""),
                    "is_baseline": bool(entry.get("is_baseline")),
                    "is_promoted": bool(entry.get("is_promoted")),
                    "is_pareto_optimal": bool(entry.get("is_pareto_optimal")),
                    "model": str(entry.get("model") or ""),
                    "provider": str(entry.get("provider") or ""),
                    "reasoning_effort": str(entry.get("reasoning_effort") or "none"),
                    "temperature": _as_float(entry.get("temperature")),
                    "dev_score_mean": dev_mean,
                    "dev_score_std": _as_float(entry.get("dev_score_std")),
                    "eval_score_mean": eval_mean,
                    "eval_score_std": _as_float(entry.get("eval_score_std")),
                    "delta_vs_v0_eval": delta_eval,
                    "delta_vs_v0_dev": delta_dev,
                    "overfit_gap": _as_float(entry.get("overfit_gap")),
                    "overfit_severity": str(entry.get("overfit_severity") or "none"),
                    "p95_latency_ms": _as_float(entry.get("p95_latency_ms")),
                    "cost_per_1k_usd": _as_float(entry.get("cost_per_1k_usd")),
                    "key_metrics_summary": format_key_metrics(cat, km),
                    "key_metrics_json": json.dumps(km, sort_keys=True),
                }
            )
    return all_rows


def render_table1_markdown(rows: list[dict[str, Any]], snapshot: dict[str, Any]) -> str:
    """Render Table 1 (Backbone Comparison) as a Markdown report."""
    generated = snapshot.get("generated_at_utc", "")
    models = sorted({r["model"] for r in rows if r["row_type"] == "task"})
    lines = [
        "# Table 1 — Backbone Model Comparison (DevFlow Production Baseline `v0`)",
        "",
        f"> **Generated (UTC):** `{generated}`  ",
        f"> **Models Evaluated:** `{len(models)}` ({', '.join(f'`{m}`' for m in models) or 'none'})  ",
        "> **Protocol:** Exact DevFlow production baseline (`v0`) parity, `N = 3` trials (`mean ± std`), `seed = 42`, `tier = quick`, Sealed Eval Vault.  ",
    ]
    if len(models) < 2:
        lines.append(
            "> **Scope Note (T-079 AC2):** Per owner decision, only **1 candidate LLM backbone** "
            "(`cx/gpt-6.1-terra`) is evaluated in this pass; the multi-model 2–4 backbone sweep "
            "(`gpt-4o-mini`, `gemini-2.5-flash`, etc.) is intentionally deferred (`AC2` remains open on Trello)."
        )
    lines.extend(
        [
            "",
            "## Per-Task Baseline Results",
            "",
            "| Category | Model | Provider | Reasoning | Temp | `N` | Eval Items | Dev (`mean ± std`) | Sealed Eval (`mean ± std`) | Overfit Gap | p95 (ms) | Cost/1K | Key Metrics |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        if r["row_type"] != "task":
            continue
        temp_str = f"{r['temperature']:.1f}" if r["temperature"] is not None else "—"
        eval_n = str(r["eval_sample_count"]) if r["eval_sample_count"] is not None else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md(r["category_label"]),
                    f"`{_escape_md(r['model'])}`",
                    f"`{_escape_md(r['provider'])}`",
                    f"`{_escape_md(r['reasoning_effort'])}`",
                    temp_str,
                    str(r["trials"]),
                    eval_n,
                    _fmt_mean_std(r["dev_score_mean"], r["dev_score_std"]),
                    f"**{_fmt_mean_std(r['eval_score_mean'], r['eval_score_std'])}**",
                    _fmt_num(r["overfit_gap"], 2, signed=True),
                    _fmt_num(r["p95_latency_ms"], 1),
                    _fmt_cost(r["cost_per_1k_usd"]),
                    _escape_md(r["key_metrics_summary"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Overall Mean Across Categories",
            "",
            "| Model | Categories | Dev Mean | Sealed Eval Mean | Mean Gap | Mean p95 (ms) | Mean Cost/1K (All) | Notes |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        if r["row_type"] != "overall_mean":
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_escape_md(r['model'])}`",
                    _escape_md(r["category_label"]),
                    _fmt_num(r["dev_score_mean"], 2),
                    f"**{_fmt_num(r['eval_score_mean'], 2)}**",
                    _fmt_num(r["overfit_gap"], 2, signed=True),
                    _fmt_num(r["p95_latency_ms"], 1),
                    _fmt_cost(r["cost_per_1k_usd"]),
                    _escape_md(r["key_metrics_summary"]),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def render_table2_markdown(rows: list[dict[str, Any]], snapshot: dict[str, Any]) -> str:
    """Render Table 2 (Complete Ablation & Evolution Results) as a Markdown report."""
    generated = snapshot.get("generated_at_utc", "")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["category"]].append(r)

    ordered_cats = [c for c in CATEGORIES if c in grouped] + [
        c for c in grouped if c not in CATEGORIES
    ]

    baseline_means: list[float] = []
    best_means: list[float] = []
    for cat in ordered_cats:
        cat_rows = grouped[cat]
        b_row = next((r for r in cat_rows if r["is_baseline"]), None)
        if b_row and b_row["eval_score_mean"] is not None:
            baseline_means.append(b_row["eval_score_mean"])
        top_eval = max(
            (r["eval_score_mean"] for r in cat_rows if r["eval_score_mean"] is not None),
            default=None,
        )
        if top_eval is not None:
            best_means.append(top_eval)

    b_overall = sum(baseline_means) / len(baseline_means) if baseline_means else None
    t_overall = sum(best_means) / len(best_means) if best_means else None
    gain_overall = (t_overall - b_overall) if (b_overall is not None and t_overall is not None) else None

    lines = [
        f"# Table 2 — Complete Ablation & Evolution Study ({len(rows)} Submissions)",
        "",
        f"> **Generated (UTC):** `{generated}`  ",
        f"> **Total Immutable Submissions:** **{len(rows)}** across **{len(ordered_cats)}** categories (`N = 3`, `seed = 42`, `tier = quick`, Sealed Eval Vault).  ",
        f"> **Baseline `v0` Mean vs Rank-#1 Mean (Eval):** `{_fmt_num(b_overall)}` → **`{_fmt_num(t_overall)}`** (`Δ = {_fmt_num(gain_overall, signed=True)}`).  ",
        "> **Production Champion Lock-In:** See [`final_5_champions.md`](final_5_champions.md) for Pareto/safety picks (`Gladiator Breakdown v1`, `Gladiator QA Safe v9`, `Gladiator CI v1 + v8`).",
        "",
        "## Category Summary (`v0` vs Top Rank #1)",
        "",
        "| Category | Submissions | Baseline `v0` Eval | Top #1 Agent / Version | Top #1 Eval | `Δ vs v0` | Pareto Count |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for cat in ordered_cats:
        cat_rows = grouped[cat]
        b_row = next((r for r in cat_rows if r["is_baseline"]), None)
        top_row = cat_rows[0] if cat_rows else None
        pareto_cnt = sum(1 for r in cat_rows if r["is_pareto_optimal"])
        top_label = f"{top_row['agent_name']} `{top_row['version_tag']}`" if top_row else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_md(CATEGORY_LABELS.get(cat, cat)),
                    str(len(cat_rows)),
                    _fmt_mean_std(
                        b_row["eval_score_mean"] if b_row else None,
                        b_row["eval_score_std"] if b_row else None,
                    ),
                    _escape_md(top_label),
                    f"**{_fmt_mean_std(top_row['eval_score_mean'] if top_row else None, top_row['eval_score_std'] if top_row else None)}**",
                    _fmt_num(top_row["delta_vs_v0_eval"] if top_row else None, 2, signed=True),
                    str(pareto_cnt),
                ]
            )
            + " |"
        )

    for cat in ordered_cats:
        cat_rows = grouped[cat]
        label = CATEGORY_LABELS.get(cat, cat)
        lines.extend(
            [
                "",
                f"## {label} (`{cat}` — {len(cat_rows)} submissions)",
                "",
                "| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |",
                "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
            ]
        )
        for r in cat_rows:
            badge = " *(v0)*" if r["is_baseline"] else ""
            temp_str = f"{r['temperature']:.1f}" if r["temperature"] is not None else "—"
            gap_str = _fmt_num(r["overfit_gap"], 2, signed=True)
            if r["overfit_severity"] not in ("", "none"):
                gap_str = f"{gap_str} [{r['overfit_severity']}]"
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(r["rank"]) if r["rank"] is not None else "—",
                        _escape_md(f"{r['agent_name']} `{r['version_tag']}`{badge}"),
                        f"`{_escape_md(r['model'])}`",
                        f"`{_escape_md(r['reasoning_effort'])}`",
                        temp_str,
                        _fmt_mean_std(r["dev_score_mean"], r["dev_score_std"]),
                        f"**{_fmt_mean_std(r['eval_score_mean'], r['eval_score_std'])}**",
                        _fmt_num(r["delta_vs_v0_eval"], 2, signed=True),
                        gap_str,
                        _fmt_num(r["p95_latency_ms"], 1),
                        _fmt_cost(r["cost_per_1k_usd"]),
                        "Yes" if r["is_pareto_optimal"] else "—",
                        _escape_md(r["key_metrics_summary"]),
                    ]
                )
                + " |"
            )

    lines.append("")
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], columns: list[str], output_path: Path) -> None:
    """Write tabular rows to a UTF-8 CSV file with LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


def render_pareto_frontier(snapshot: dict[str, Any], output_path: Path) -> bool:
    """Render a 2x3 Cost/Latency vs Sealed Eval Pareto frontier PNG.

    Returns ``False`` gracefully when ``matplotlib`` is unavailable.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("[warn] matplotlib is not installed; skipping pareto_frontier.png", file=sys.stderr)
        return False

    leaderboards = snapshot.get("leaderboards", {})
    ordered_cats = [c for c in CATEGORIES if c in leaderboards]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=150)
    flat_axes = list(axes.flat)

    summary_lines: list[str] = ["DevFlow Benchmark Arena (T-079)", "N = 3 | seed = 42 | quick", ""]
    total_subs = 0

    for idx, cat in enumerate(ordered_cats[:5]):
        ax = flat_axes[idx]
        payload = leaderboards[cat]
        entries = payload.get("entries", [])
        total_subs += len(entries)
        use_latency = cat == "ci_clustering"
        x_key = "p95_latency_ms" if use_latency else "cost_per_1k_usd"
        frontier_ids = set(
            payload.get("pareto_frontier_latency" if use_latency else "pareto_frontier_cost", [])
        )

        frontier_pts: list[tuple[float, float]] = []
        base_eval: float | None = None
        best_eval: float | None = None
        best_tag = ""

        for e in entries:
            x_val = _as_float(e.get(x_key))
            y_val = _as_float(e.get("eval_score_mean"))
            if x_val is None or y_val is None:
                continue
            sid = e.get("submission_id")
            is_base = bool(e.get("is_baseline"))
            is_frontier = sid in frontier_ids or (not frontier_ids and bool(e.get("is_pareto_optimal")))
            has_warn = str(e.get("overfit_severity") or "none") not in ("", "none")

            if is_base:
                base_eval = y_val
                ax.scatter(x_val, y_val, marker="D", s=78, color="#1e293b", zorder=5)
                ax.axhline(y_val, color="#64748b", linestyle=":", linewidth=1.0, zorder=1)
            elif is_frontier:
                ax.scatter(
                    x_val,
                    y_val,
                    marker="o",
                    s=72,
                    color="#059669",
                    edgecolors="#d97706" if has_warn else "#064e3b",
                    linewidths=2.0 if has_warn else 1.0,
                    zorder=4,
                )
            else:
                ax.scatter(
                    x_val,
                    y_val,
                    marker="o",
                    s=44,
                    color="#6366f1",
                    alpha=0.72,
                    edgecolors="#d97706" if has_warn else "none",
                    linewidths=1.8 if has_warn else 0.0,
                    zorder=3,
                )

            if is_frontier:
                frontier_pts.append((x_val, y_val))
            if best_eval is None or y_val > best_eval:
                best_eval = y_val
                best_tag = str(e.get("version_tag") or "")

            tag = str(e.get("version_tag") or "")
            if is_base or is_frontier or (e.get("rank") in (1, 2)):
                ax.annotate(
                    tag,
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                    color="#0f172a",
                    fontweight="bold" if (is_base or e.get("rank") == 1) else "normal",
                )

        if len(frontier_pts) >= 2:
            frontier_pts.sort(key=lambda pt: (pt[0], pt[1]))
            ax.plot(
                [p[0] for p in frontier_pts],
                [p[1] for p in frontier_pts],
                linestyle="--",
                linewidth=1.5,
                color="#059669",
                zorder=2,
            )

        ax.set_title(f"{CATEGORY_LABELS.get(cat, cat)} ({len(entries)} runs)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Search p95 Latency (ms)" if use_latency else "Cost / 1K Calls (USD)", fontsize=9)
        ax.set_ylabel("Sealed Eval Score (0–100)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.margins(x=0.14, y=0.14)

        if base_eval is not None and best_eval is not None:
            summary_lines.append(
                f"{CATEGORY_LABELS.get(cat, cat)}: {base_eval:.2f} -> {best_eval:.2f} "
                f"({best_eval - base_eval:+.2f}, {best_tag})"
            )

    legend_ax = flat_axes[5]
    legend_ax.axis("off")
    handles = [
        Line2D([0], [0], marker="D", color="w", label="DevFlow Baseline v0", markerfacecolor="#1e293b", markersize=9),
        Line2D([0], [0], marker="o", color="#059669", linestyle="--", label="Pareto Frontier (non-dominated)", markerfacecolor="#059669", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Other Candidate Version", markerfacecolor="#6366f1", alpha=0.8, markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Overfit Gap Warning (amber ring)", markerfacecolor="#ffffff", markeredgecolor="#d97706", markeredgewidth=2.0, markersize=8),
    ]
    legend_ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=9.5, title="Legend", title_fontsize=10)
    summary_lines.extend(
        [
            "",
            f"Total submissions plotted: {total_subs}",
            "Note: CI Clustering uses local arena-embed",
            "($0/1K), so X-axis shows Search p95 Latency.",
            "Top-left is optimal in every panel.",
        ]
    )
    legend_ax.text(
        0.02,
        0.52,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle("DevFlow Agent Benchmark Arena — Pareto Frontiers (Sealed Eval)", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def export_all(
    snapshot: dict[str, Any],
    out_dir: Path,
    render_plot: bool = True,
) -> dict[str, Any]:
    """Generate Table 1 & Table 2 CSV/Markdown and optional Pareto PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table1_rows = build_table1_rows(snapshot)
    table2_rows = build_table2_rows(snapshot)

    t1_csv = out_dir / "table1_backbone_comparison.csv"
    t1_md = out_dir / "table1_backbone_comparison.md"
    t2_csv = out_dir / "table2_ablation_all.csv"
    t2_md = out_dir / "table2_ablation_all.md"
    pareto_png = out_dir / "pareto_frontier.png"

    write_csv(table1_rows, TABLE1_COLUMNS, t1_csv)
    t1_md.write_text(render_table1_markdown(table1_rows, snapshot), encoding="utf-8", newline="\n")
    write_csv(table2_rows, TABLE2_COLUMNS, t2_csv)
    t2_md.write_text(render_table2_markdown(table2_rows, snapshot), encoding="utf-8", newline="\n")

    plot_written = render_pareto_frontier(snapshot, pareto_png) if render_plot else False
    return {
        "table1_rows": len(table1_rows),
        "table2_rows": len(table2_rows),
        "table1_csv": str(t1_csv),
        "table1_md": str(t1_md),
        "table2_csv": str(t2_csv),
        "table2_md": str(t2_md),
        "pareto_png": str(pareto_png) if plot_written else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Table 1 (Backbone Comparison), Table 2 (Ablation), and Pareto plots."
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("ARENA_API_URL", "http://localhost:8100"),
        help="Arena API base URL (default: ARENA_API_URL or http://localhost:8100).",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional saved leaderboard snapshot JSON (skips live API calls).",
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        default=None,
        help="Optional path to save the fetched leaderboard snapshot JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "reports",
        help="Output directory for generated reports (default: results/reports).",
    )
    parser.add_argument(
        "--skip-run-meta",
        action="store_true",
        help="Skip extra per-baseline submission detail calls for trials/sample_count.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip rendering pareto_frontier.png.",
    )
    args = parser.parse_args(argv)

    if args.input_json is not None:
        snapshot = json.loads(args.input_json.read_text(encoding="utf-8"))
    else:
        snapshot = fetch_leaderboard_data(
            api_url=args.api_url,
            include_run_meta=not args.skip_run_meta,
        )
        if args.save_snapshot is not None:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            args.save_snapshot.write_text(json.dumps(snapshot, indent=2), encoding="utf-8", newline="\n")

    result = export_all(snapshot, out_dir=args.out_dir, render_plot=not args.no_plot)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
