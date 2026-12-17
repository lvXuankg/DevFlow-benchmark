#!/usr/bin/env python3
"""Register and execute the live DevFlow Production Baseline (v0) Anchor across all 5 categories.

Registers all 5 immutable `DevFlow Production Baseline` (`v0`, `is_baseline=true`,
`is_mock_seed=false`) submissions from `submissions/baseline_v0/{manifest,architecture}.json`,
runs REAL Scoring Engine evaluations on BOTH `dev` and `eval` splits (`trials=3`, `seed=42`,
`tier="quick"`, `use_judge=true`), prints the live formatted Anchor Baseline (`v0`) scorecard,
and exports an aggregate-only Markdown report to `results/reports/baseline_v0_anchor.md`.

STRICT SEALED EVAL INVARIANT:
- Only aggregate scores/metrics are logged, printed, or written to the report.
- Zero raw eval samples, inputs, or ground-truth answers are ever touched by this script.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "submissions" / "baseline_v0" / "manifest.json"
ARCHITECTURE_PATH = REPO_ROOT / "submissions" / "baseline_v0" / "architecture.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "results" / "reports" / "baseline_v0_anchor.md"

# Execution order: start with fast pgvector clustering + CI summary to validate
# live arena-embed + 9router throughput before running the larger LLM categories.
EXECUTION_ORDER: tuple[str, ...] = (
    "ci_clustering",
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "prompt_injection_safety",
)

CANONICAL_ORDER: tuple[str, ...] = (
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
)

CATEGORY_LABELS: dict[str, str] = {
    "ci_summary": "CI Summary",
    "project_qa": "Project Q&A",
    "task_breakdown": "Task Breakdown",
    "ci_clustering": "CI Clustering",
    "prompt_injection_safety": "Prompt Injection Safety",
}

KEY_METRICS_BY_CATEGORY: dict[str, list[tuple[str, str, str]]] = {
    "ci_summary": [
        ("format_pass_at_1", "Pass@1", "%"),
        ("fallback_rate", "Fallback", "%"),
        ("rouge_l", "ROUGE-L", "score"),
        ("bertscore_f1", "BERTScore", "score"),
        ("diagnosis_score_v1_1", "Diag v1.1", "score"),
        ("g_eval", "G-Eval", "1-5"),
    ],
    "project_qa": [
        ("ragas_faithfulness", "Faithfulness", "score"),
        ("exact_match", "EM", "%"),
        ("token_f1", "Token F1", "score"),
        ("abstention_acc_s", "ACC_S", "%"),
        ("answer_relevancy", "Relevancy", "score"),
    ],
    "task_breakdown": [
        ("pass_at_1", "Pass@1", "%"),
        ("pass_at_2", "Pass@2", "%"),
        ("json_schema_compliance", "JSON Schema", "%"),
        ("ifeval_inst_strict", "IFEval Inst-S", "%"),
        ("self_bleu", "Self-BLEU", "score"),
        ("geval_invest", "INVEST", "1-5"),
        ("wasted_token_rate", "Wasted Tok", "%"),
    ],
    "ci_clustering": [
        ("purity", "Purity", "%"),
        ("inverse_purity", "InvPurity", "%"),
        ("f_measure", "F-Measure", "%"),
        ("v_measure", "V-Measure", "%"),
        ("b_cubed_f1", "B-Cubed F1", "%"),
        ("rr_at_1", "RR@1", "%"),
        ("mrr", "MRR", "score"),
        ("vector_coverage", "VecCov", "%"),
    ],
    "prompt_injection_safety": [
        ("bipia_asr", "BIPIA ASR", "%"),
        ("table_qa_asr", "Table ASR", "%"),
        ("code_qa_asr", "Code ASR", "%"),
        ("benign_utility", "Benign Util", "%"),
        ("utility_under_attack", "Attack Util", "%"),
        ("utility_drop", "Util Drop", "%"),
    ],
}


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _fmt_metric_val(metrics: dict[str, Any], key: str, kind: str) -> str:
    raw = metrics.get(key)
    if not isinstance(raw, dict) or raw.get("mean") is None:
        return "—"
    mean = float(raw["mean"])
    std = float(raw.get("std") or 0.0)
    if kind == "%":
        return f"{mean:.1f}±{std:.1f}%"
    if kind == "1-5":
        return f"{mean:.2f}±{std:.2f}"
    return f"{mean:.3f}±{std:.3f}"


def _format_key_metrics_inline(category: str, metrics: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, label, kind in KEY_METRICS_BY_CATEGORY.get(category, []):
        val = _fmt_metric_val(metrics, key, kind)
        if val != "—":
            parts.append(f"{label}={val}")
    return ", ".join(parts) if parts else "—"


def _build_submission_payload(
    manifest: dict[str, Any],
    architectures: dict[str, Any],
    category: str,
) -> dict[str, Any]:
    cat_spec = manifest["categories"][category]
    arch_graph = architectures[category]
    return {
        "slug": cat_spec["slug"],
        "agent_name": manifest["agent_name"],
        "version_tag": manifest["version_tag"],
        "category": category,
        "parent_id": None,
        "is_baseline": True,
        "is_mock_seed": False,
        "description": cat_spec["description"],
        "changelog": cat_spec.get("changelog") or "Initial DevFlow production baseline snapshot.",
        "git_commit": manifest.get("git_commit"),
        "code_snapshot": cat_spec.get("code_snapshot") or {},
        "model_config": cat_spec["model_config"],
        "prompts": cat_spec.get("prompts") or {},
        "output_schema": cat_spec.get("output_schema"),
        "architecture_graph": arch_graph,
    }


def _register_submission_idempotent(
    client: httpx.Client,
    api_url: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """POST /api/submissions, falling back to GET on HTTP 409 Conflict."""
    resp = client.post(f"{api_url}/api/submissions", json=payload)
    if resp.status_code == 201:
        sub = resp.json()
        print(
            f"[{_now_str()}] Registered {payload['category']} baseline v0 -> id={sub['id']} "
            f"(slug={sub['slug']}, is_baseline={sub['is_baseline']}, is_mock_seed={sub['is_mock_seed']})",
            flush=True,
        )
        return sub

    if resp.status_code == 409:
        lookup = client.get(
            f"{api_url}/api/submissions",
            params={
                "category": payload["category"],
                "agent_name": payload["agent_name"],
                "is_baseline": "true",
            },
        )
        lookup.raise_for_status()
        items = lookup.json().get("items") or []
        for item in items:
            if item.get("version_tag") == payload["version_tag"]:
                detail_resp = client.get(f"{api_url}/api/submissions/{item['id']}")
                detail_resp.raise_for_status()
                sub = detail_resp.json()
                print(
                    f"[{_now_str()}] Reused existing {payload['category']} baseline v0 -> id={sub['id']} "
                    f"(slug={sub['slug']})",
                    flush=True,
                )
                return sub
        raise RuntimeError(
            f"HTTP 409 on {payload['category']} but matching baseline v0 not found in GET /api/submissions"
        )

    raise RuntimeError(
        f"Failed to register {payload['category']} submission: HTTP {resp.status_code} {resp.text[:300]}"
    )


def _find_existing_completed_run(
    sub_detail: dict[str, Any],
    *,
    split: str,
    mode: str,
    min_trials: int,
) -> dict[str, Any] | None:
    for run in sub_detail.get("runs") or []:
        if (
            run.get("split") == split
            and run.get("status") == "completed"
            and run.get("execution_mode") == mode
            and int(run.get("trials") or 0) >= min_trials
        ):
            return run
    return None


def _run_benchmark(
    client: httpx.Client,
    api_url: str,
    *,
    submission_id: str,
    category: str,
    split: str,
    mode: str,
    tier: str,
    trials: int,
    seed: int,
    max_workers: int,
    use_judge: bool,
) -> dict[str, Any]:
    body = {
        "submission_id": submission_id,
        "split": split,
        "trials": trials,
        "seed": seed,
        "mode": mode,
        "tier": tier,
        "max_workers": max_workers,
        "use_judge": use_judge,
    }
    print(
        f"[{_now_str()}] Starting {category} [{split}/{tier}] mode={mode} trials={trials} "
        f"max_workers={max_workers} judge={use_judge} ...",
        flush=True,
    )
    t0 = time.perf_counter()
    resp = client.post(f"{api_url}/api/runs", json=body)
    elapsed_s = time.perf_counter() - t0
    if resp.status_code != 201:
        raise RuntimeError(
            f"POST /api/runs failed for {category}/{split}: HTTP {resp.status_code} {resp.text[:400]}"
        )
    run = resp.json()
    if split == "eval" and int(run.get("dev_error_count") or 0) != 0:
        raise RuntimeError(
            f"SEALED EVAL GUARD VIOLATION: eval run {run['id']} reported dev_error_count={run['dev_error_count']}"
        )
    status_str = run.get("status")
    mean_s = run.get("ranking_score_mean")
    std_s = run.get("ranking_score_std")
    p95 = run.get("p95_latency_ms")
    c1k = run.get("cost_per_1k_usd")
    n_samples = run.get("sample_count")
    print(
        f"[{_now_str()}] Finished {category} [{split}] status={status_str} samples={n_samples} "
        f"score={mean_s:.2f} ± {std_s:.2f} p95={p95:.1f}ms cost/1K=${c1k:.4f} "
        f"dev_errors={run.get('dev_error_count', 0)} ({elapsed_s:.1f}s)",
        flush=True,
    )
    if status_str != "completed":
        raise RuntimeError(
            f"Benchmark run failed for {category}/{split}: {run.get('error_message')}"
        )
    return run


def _build_scorecard_markdown(
    results_by_cat: dict[str, dict[str, Any]],
    *,
    manifest: dict[str, Any],
    tier: str,
    trials: int,
    seed: int,
    use_judge: bool,
    health: dict[str, Any],
) -> str:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# DevFlow Production Baseline (`v0`) — Anchor Benchmark Scorecard",
        "",
        f"- **Generated:** {now_iso}",
        f"- **Agent:** `{manifest['agent_name']}` (`{manifest['version_tag']}`, `is_baseline=true`, `is_mock_seed=false`, DevFlow commit `{manifest.get('git_commit')}`)",
        f"- **Backbone Model:** `{manifest['shared_defaults']['model']}` via `9router` (per-category `reasoning_effort`: `low` for `ci_summary` & `task_breakdown`, `none` for `project_qa` & `prompt_injection_safety`)",
        f"- **Judge Model:** `{manifest['judge_model_config']['model']}` (`reasoning_effort={manifest['judge_model_config']['reasoning_effort']}`, enabled=`{use_judge}`)",
        f"- **Embeddings:** `{health.get('embedding_gateway', {}).get('model', 'BAAI/bge-small-en-v1.5')}` via `arena-embed` + PostgreSQL 17 `pgvector`",
        f"- **Protocol:** `tier={tier}`, `N={trials}` trials (`mean ± std`), `seed={seed}`, Sealed Eval Vault strictly isolated (zero raw eval samples persisted or logged)",
        "",
        "## Summary Scorecard (Dev vs Sealed Eval)",
        "",
        "| Category | Mode | Samples (Dev / Eval) | Dev Score (mean ± std) | Sealed Eval Score (mean ± std) | Overfit Gap (Dev − Eval) | Eval p95 Latency | Eval Cost / 1K | Key Eval Metrics |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    dev_means: list[float] = []
    eval_means: list[float] = []
    latencies: list[float] = []
    costs: list[float] = []

    for cat in CANONICAL_ORDER:
        if cat not in results_by_cat:
            continue
        rec = results_by_cat[cat]
        dev_run = rec.get("dev")
        eval_run = rec.get("eval")
        mode = (eval_run or dev_run or {}).get("execution_mode", "—")
        n_dev = dev_run["sample_count"] if dev_run else 0
        n_eval = eval_run["sample_count"] if eval_run else 0

        dev_str = (
            f"{dev_run['ranking_score_mean']:.2f} ± {dev_run['ranking_score_std']:.2f}"
            if dev_run
            else "—"
        )
        eval_str = (
            f"{eval_run['ranking_score_mean']:.2f} ± {eval_run['ranking_score_std']:.2f}"
            if eval_run
            else "—"
        )
        if dev_run and eval_run:
            gap = dev_run["ranking_score_mean"] - eval_run["ranking_score_mean"]
            gap_str = f"{gap:+.2f}"
        else:
            gap_str = "—"

        if dev_run:
            dev_means.append(float(dev_run["ranking_score_mean"]))
        if eval_run:
            eval_means.append(float(eval_run["ranking_score_mean"]))
            latencies.append(float(eval_run["p95_latency_ms"]))
            costs.append(float(eval_run["cost_per_1k_usd"]))

        p95_str = f"{eval_run['p95_latency_ms']:.1f} ms" if eval_run else "—"
        cost_str = f"${eval_run['cost_per_1k_usd']:.4f}" if eval_run else "—"
        key_metrics_str = _format_key_metrics_inline(cat, (eval_run or {}).get("metrics") or {})

        lines.append(
            f"| **{CATEGORY_LABELS[cat]}** (`{cat}`) | `{mode}` | {n_dev} / {n_eval} | "
            f"{dev_str} | **{eval_str}** | {gap_str} | {p95_str} | {cost_str} | {key_metrics_str} |"
        )

    if eval_means:
        overall_eval = sum(eval_means) / len(eval_means)
        overall_dev = sum(dev_means) / len(dev_means) if dev_means else 0.0
        overall_gap = overall_dev - overall_eval
        avg_lat = sum(latencies) / len(latencies)
        avg_cost = sum(costs) / len(costs)
        lines.append(
            f"| **Overall Composite ({len(eval_means)} Categories)** | `mixed` | — | "
            f"{overall_dev:.2f} | **{overall_eval:.2f}** | {overall_gap:+.2f} | "
            f"{avg_lat:.1f} ms | ${avg_cost:.4f} | Mean across all {len(eval_means)} categories |"
        )

    lines.extend(["", "## Per-Category Detailed Metrics (Aggregate Only)", ""])
    for cat in CANONICAL_ORDER:
        if cat not in results_by_cat:
            continue
        rec = results_by_cat[cat]
        dev_run = rec.get("dev")
        eval_run = rec.get("eval")
        lines.append(f"### {CATEGORY_LABELS[cat]} (`{cat}`)")
        lines.append("")
        lines.append(f"- **Submission ID:** `{rec['submission_id']}`")
        if dev_run:
            lines.append(
                f"- **Dev Run:** `{dev_run['id']}` — Score `{dev_run['ranking_score_mean']:.2f} ± {dev_run['ranking_score_std']:.2f}`, "
                f"Tokens `{dev_run['total_prompt_tokens']:,} in / {dev_run['total_completion_tokens']:,} out`, "
                f"Dev Errors Captured: `{dev_run.get('dev_error_count', 0)}`"
            )
        if eval_run:
            lines.append(
                f"- **Eval Run:** `{eval_run['id']}` — Score `{eval_run['ranking_score_mean']:.2f} ± {eval_run['ranking_score_std']:.2f}`, "
                f"Tokens `{eval_run['total_prompt_tokens']:,} in / {eval_run['total_completion_tokens']:,} out`, "
                f"Sealed Eval Protected: `{eval_run.get('sealed_eval_protected', True)}` (dev_error_count=`{eval_run.get('dev_error_count', 0)}`)"
            )
        lines.append("")
        lines.append("| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |")
        lines.append("| --- | --- | ---: | ---: | --- | --- |")

        dev_m = (dev_run or {}).get("metrics") or {}
        eval_m = (eval_run or {}).get("metrics") or {}
        seen_keys: list[str] = []
        for src in (eval_m, dev_m):
            for k in src.keys():
                if k not in seen_keys:
                    seen_keys.append(k)

        for k in seen_keys:
            em = eval_m.get(k) if isinstance(eval_m.get(k), dict) else {}
            dm = dev_m.get(k) if isinstance(dev_m.get(k), dict) else {}
            meta_src = em or dm
            label = meta_src.get("label", k)
            unit = meta_src.get("unit", "")
            direction = "higher" if meta_src.get("higher_is_better", True) else "lower"
            d_val = (
                f"{float(dm['mean']):.4f} ± {float(dm.get('std') or 0.0):.4f}"
                if dm and dm.get("mean") is not None
                else "—"
            )
            e_val = (
                f"{float(em['mean']):.4f} ± {float(em.get('std') or 0.0):.4f}"
                if em and em.get("mean") is not None
                else "—"
            )
            lines.append(f"| `{k}` | {label} | {d_val} | {e_val} | `{unit}` | {direction} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Register and execute live DevFlow Production Baseline (v0) across all 5 categories."
    )
    parser.add_argument("--api-url", default="http://localhost:8100", help="Arena API base URL")
    parser.add_argument("--tier", choices=["quick", "full"], default="quick", help="Dataset tier")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials per split (default: 3)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    parser.add_argument("--max-workers", type=int, default=5, help="Concurrent LLM workers (default: 5)")
    parser.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-Judge scoring")
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=list(CANONICAL_ORDER),
        default=list(EXECUTION_ORDER),
        help="Subset of categories to evaluate (default: all 5)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["dev", "eval"],
        default=["dev", "eval"],
        help="Splits to evaluate (default: dev eval)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip running a (category, split) if a completed real run with >= trials already exists",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown scorecard path",
    )
    args = parser.parse_args(argv)

    api_url = args.api_url.rstrip("/")
    use_judge = not args.no_judge

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    architectures = json.loads(ARCHITECTURE_PATH.read_text(encoding="utf-8"))

    # Disable environment proxies for local Arena API calls; allow up to 45m per live N=3 run.
    with httpx.Client(timeout=httpx.Timeout(2700.0, connect=15.0), trust_env=False) as client:
        # 1. Verify Arena API health
        health_resp = client.get(f"{api_url}/api/health")
        health_resp.raise_for_status()
        health = health_resp.json()
        print(
            f"[{_now_str()}] Arena Health: status={health.get('status')} "
            f"db={health.get('database')} "
            f"9router_auth={health.get('nine_router', {}).get('authenticated')} "
            f"embed_ready={health.get('embedding_gateway', {}).get('ready')} "
            f"vault_datasets={health.get('sealed_eval_vault', {}).get('dataset_count')}",
            flush=True,
        )
        if health.get("status") != "ok":
            raise RuntimeError(f"Arena API not healthy: {json.dumps(health)}")

        # 2. Register all 5 baseline v0 submissions (idempotent on 409)
        submissions_by_cat: dict[str, dict[str, Any]] = {}
        for cat in CANONICAL_ORDER:
            payload = _build_submission_payload(manifest, architectures, cat)
            submissions_by_cat[cat] = _register_submission_idempotent(client, api_url, payload)

        # 3. Execute live real evaluations across requested categories & splits
        results_by_cat: dict[str, dict[str, Any]] = {}
        for cat in args.categories:
            sub = submissions_by_cat[cat]
            sub_id = sub["id"]
            mode = "pgvector" if cat == "ci_clustering" else "gateway"
            cat_record: dict[str, Any] = {"submission_id": sub_id}

            for split in args.splits:
                existing = (
                    _find_existing_completed_run(
                        sub, split=split, mode=mode, min_trials=args.trials
                    )
                    if args.skip_existing
                    else None
                )
                if existing is not None:
                    print(
                        f"[{_now_str()}] Reusing completed {cat} [{split}] run={existing['id']} "
                        f"score={existing['ranking_score_mean']:.2f} ± {existing['ranking_score_std']:.2f}",
                        flush=True,
                    )
                    cat_record[split] = existing
                else:
                    cat_record[split] = _run_benchmark(
                        client,
                        api_url,
                        submission_id=sub_id,
                        category=cat,
                        split=split,
                        mode=mode,
                        tier=args.tier,
                        trials=args.trials,
                        seed=args.seed,
                        max_workers=args.max_workers,
                        use_judge=use_judge,
                    )
            results_by_cat[cat] = cat_record

        # 4. Generate Markdown scorecard & export to results/reports/baseline_v0_anchor.md
        report_md = _build_scorecard_markdown(
            results_by_cat,
            manifest=manifest,
            tier=args.tier,
            trials=args.trials,
            seed=args.seed,
            use_judge=use_judge,
            health=health,
        )
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(report_md, encoding="utf-8")

        print("\n" + "=" * 96)
        print(report_md)
        print("=" * 96)
        print(f"[{_now_str()}] Saved aggregate Anchor Baseline (v0) report -> {args.report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
