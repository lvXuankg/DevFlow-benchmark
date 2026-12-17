#!/usr/bin/env python3
"""Lightweight Agent CLI for the DevFlow Benchmark Arena.

Zero-bloat CLI (`argparse` + `httpx` + `json`) enabling autonomous competing AI agents
and engineers to inspect leaderboards, diagnose DEV-only failures, validate and submit
immutable versions, promote winners to the Sealed Eval Vault, and compare architectures.

STRICT SEALED EVAL INVARIANT:
- This CLI NEVER requests, prints, or logs raw `eval` split items, logs, or answers.
- Error inspection (`inspect`, `submit --split dev`) operates strictly on `split="dev"`.
- Promotion (`promote`) executes inside `arena-api` and prints only aggregate scores.

Environment:
  ARENA_API_URL  Base URL of the Arena API (default: http://localhost:8100)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from submissions.base import (  # noqa: E402
    CANONICAL_CATEGORIES,
    SubmissionValidationError,
    validate_submission_dir,
)

DEFAULT_API_URL = "http://localhost:8100"
DEFAULT_TIMEOUT_SECONDS = 1200.0
LEADERBOARD_CATEGORIES: tuple[str, ...] = ("overall", *CANONICAL_CATEGORIES)


# =============================================================================
# Formatting Helpers (Zero Third-Party Dependencies)
# =============================================================================


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _is_uuid(value: str | None) -> bool:
    if not value or not isinstance(value, str):
        return False
    try:
        UUID(value.strip())
        return True
    except (ValueError, AttributeError):
        return False


def _fmt_score(mean: Any, std: Any = None, *, decimals: int = 2, suffix: str = "") -> str:
    if mean is None:
        return "—"
    m = float(mean)
    if std is None:
        return f"{m:.{decimals}f}{suffix}"
    return f"{m:.{decimals}f}±{float(std):.{decimals}f}{suffix}"


def _fmt_delta(val: Any, *, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):+.{decimals}f}{suffix}"


def _fmt_table(headers: list[str], rows: list[list[str]], right_align: set[int] | None = None) -> str:
    align_right = right_align or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    def _render_row(cells: list[str]) -> str:
        parts: list[str] = []
        for idx, cell in enumerate(cells):
            w = widths[idx]
            parts.append(cell.rjust(w) if idx in align_right else cell.ljust(w))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_render_row(headers), sep]
    for row in rows:
        lines.append(_render_row(row))
    return "\n".join(lines)


def _format_http_error(resp: httpx.Response) -> str:
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict) and "detail" in body:
            detail = str(body["detail"])
        else:
            detail = json.dumps(body)
    except Exception:
        detail = resp.text[:400].strip()
    return f"HTTP {resp.status_code}: {detail}" if detail else f"HTTP {resp.status_code}"


def _build_http_client(timeout: float = DEFAULT_TIMEOUT_SECONDS) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=15.0),
        trust_env=False,
    )


def _resolve_mode(requested_mode: str, category: str) -> str:
    if requested_mode == "auto":
        return "pgvector" if category == "ci_clustering" else "gateway"
    return requested_mode


def _resolve_parent_id(
    client: httpx.Client,
    api_url: str,
    raw_parent_id: str | None,
    category: str,
) -> str | None:
    """Resolve 'v0' or a parent slug to an exact UUID when possible; fallback to raw value for API v2."""
    if raw_parent_id is None:
        return None
    cleaned = str(raw_parent_id).strip()
    if not cleaned:
        return None
    if _is_uuid(cleaned):
        return cleaned

    try:
        if cleaned.lower() == "v0":
            resp = client.get(
                f"{api_url}/api/submissions",
                params={"category": category, "is_baseline": "true"},
            )
            if resp.status_code == 200:
                items = resp.json().get("items") or []
                for item in items:
                    if item.get("version_tag") == "v0" and item.get("id"):
                        return str(item["id"])
                if items and items[0].get("id"):
                    return str(items[0]["id"])
        else:
            resp = client.get(f"{api_url}/api/submissions/{quote(cleaned, safe='')}")
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("id"):
                    return str(data["id"])
    except httpx.HTTPError:
        pass

    # Pass raw value (e.g. "v0" or slug) so Arena API v2 server-side resolution handles it
    return cleaned


def _extract_dev_deltas(detail: dict[str, Any]) -> tuple[float | None, float | None]:
    """Read dev_delta_vs_parent and delta_vs_baseline_dev cleanly from submission detail."""
    dev_delta_parent = detail.get("dev_delta_vs_parent")
    delta_v0_dev = detail.get("delta_vs_baseline_dev")
    return (
        float(dev_delta_parent) if dev_delta_parent is not None else None,
        float(delta_v0_dev) if delta_v0_dev is not None else None,
    )


def _strip_eval_leakage_keys(obj: Any) -> Any:
    """Defensive guard ensuring CLI JSON outputs never accidentally include raw eval items."""
    if isinstance(obj, dict):
        return {
            k: _strip_eval_leakage_keys(v)
            for k, v in obj.items()
            if k not in {"eval_samples", "raw_eval_items", "eval_error_samples"}
        }
    if isinstance(obj, list):
        return [_strip_eval_leakage_keys(v) for v in obj]
    return obj


# =============================================================================
# Subcommand 1: leaderboard
# =============================================================================


def cmd_leaderboard(args: argparse.Namespace, client: httpx.Client, api_url: str) -> int:
    params: dict[str, str] = {"category": args.category}
    if args.agent:
        params["agent"] = args.agent

    resp = client.get(f"{api_url}/api/leaderboard", params=params)
    if resp.status_code != 200:
        print(f"Error fetching leaderboard: {_format_http_error(resp)}", file=sys.stderr)
        return 1

    data = _strip_eval_leakage_keys(resp.json())
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    cat_label = data.get("category_label") or args.category
    baseline_score = data.get("baseline_score")
    entries = data.get("entries") or []
    agent_note = f" | agent={args.agent}" if args.agent else ""
    base_str = f"{float(baseline_score):.2f}" if baseline_score is not None else "—"
    print(f"DevFlow Arena Leaderboard — {cat_label} ({args.category}{agent_note}) | Baseline v0 Eval: {base_str}")

    if not entries:
        print("No submissions found for this filter.")
        return 0

    headers = [
        "Rank",
        "Agent",
        "Version",
        "Eval (mean±std)",
        "Dev (mean±std)",
        "Δ vs v0",
        "Overfit",
        "p95 ms",
        "Cost/1K",
        "Status",
        "ID",
    ]
    rows: list[list[str]] = []
    for entry in entries:
        eval_mean = entry.get("eval_score_mean")
        eval_std = entry.get("eval_score_std")
        dev_mean = entry.get("dev_score_mean")
        dev_std = entry.get("dev_score_std")

        is_promoted = bool(entry.get("is_promoted")) if "is_promoted" in entry else (eval_mean is not None)
        eval_str = _fmt_score(eval_mean, eval_std) if is_promoted and eval_mean is not None else "Dev-Only"
        dev_str = _fmt_score(dev_mean, dev_std)

        if eval_mean is not None and entry.get("delta_vs_baseline") is not None:
            delta_str = _fmt_delta(entry.get("delta_vs_baseline"))
        elif entry.get("delta_vs_baseline_dev") is not None:
            delta_str = f"{float(entry['delta_vs_baseline_dev']):+.2f} (dev)"
        else:
            delta_str = "—"

        gap = entry.get("overfit_gap")
        if gap is None:
            overfit_str = "—"
        else:
            sev = str(entry.get("overfit_severity") or "none").lower()
            tag = " [HIGH]" if sev == "high" else (" [WARN]" if sev == "warn" else "")
            overfit_str = f"{float(gap):+.2f}{tag}"

        p95 = entry.get("p95_latency_ms")
        p95_str = f"{float(p95):.1f}" if p95 is not None else "—"
        cost = entry.get("cost_per_1k_usd")
        cost_str = f"${float(cost):.4f}" if cost is not None else "—"

        if entry.get("is_baseline"):
            status_str = "Baseline"
        elif is_promoted and eval_mean is not None:
            status_str = "Promoted"
        else:
            status_str = "Dev-Only"
        if entry.get("is_pareto_optimal"):
            status_str += " *"

        identifier = str(entry.get("slug") or entry.get("submission_id") or "")
        rows.append(
            [
                f"#{entry.get('rank', '-')}",
                str(entry.get("agent_name") or ""),
                str(entry.get("version_tag") or ""),
                eval_str,
                dev_str,
                delta_str,
                overfit_str,
                p95_str,
                cost_str,
                status_str,
                identifier,
            ]
        )

    print(_fmt_table(headers, rows, right_align={0, 3, 4, 5, 6, 7, 8}))
    return 0


# =============================================================================
# Subcommand 2: inspect (Architecture + DEV Metrics + DEV-Only Error Diagnostics)
# =============================================================================


def cmd_inspect(args: argparse.Namespace, client: httpx.Client, api_url: str) -> int:
    sub_ref = quote(args.submission.strip(), safe="")
    detail_resp = client.get(f"{api_url}/api/submissions/{sub_ref}")
    if detail_resp.status_code != 200:
        print(f"Error inspecting submission '{args.submission}': {_format_http_error(detail_resp)}", file=sys.stderr)
        return 1
    detail = _strip_eval_leakage_keys(detail_resp.json())

    # STRICT SEALED EVAL GUARD: ONLY query /dev-errors (split = 'dev'); NEVER request raw eval items!
    dev_err_resp = client.get(f"{api_url}/api/submissions/{sub_ref}/dev-errors")
    if dev_err_resp.status_code == 200:
        dev_errors = _strip_eval_leakage_keys(dev_err_resp.json())
        # Belt-and-suspenders guard: discard anything not explicitly split == "dev"
        if str(dev_errors.get("split") or "dev").lower() != "dev":
            dev_errors = {"split": "dev", "total_errors": 0, "by_error_type": [], "samples": []}
    else:
        dev_errors = {"split": "dev", "total_errors": 0, "by_error_type": [], "samples": []}

    if args.json:
        print(json.dumps({"submission": detail, "dev_errors": dev_errors}, indent=2))
        return 0

    graph = detail.get("architecture_graph") if isinstance(detail.get("architecture_graph"), dict) else {}
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    mc = detail.get("model_config") if isinstance(detail.get("model_config"), dict) else {}
    parent_info = detail.get("parent_info") if isinstance(detail.get("parent_info"), dict) else None
    code_snap = detail.get("code_snapshot") if isinstance(detail.get("code_snapshot"), dict) else {}
    changelog_text = str(detail.get("changelog") or code_snap.get("changelog_md") or "").strip()

    parent_str = (
        f"{parent_info.get('agent_name')} {parent_info.get('version_tag')} ({parent_info.get('slug')})"
        if parent_info
        else (str(detail.get("parent_id")) if detail.get("parent_id") else "None (root)")
    )

    print(
        f"Submission: {detail.get('agent_name')} {detail.get('version_tag')} "
        f"[{detail.get('category')}]"
    )
    print(f"  ID / Slug  : {detail.get('id')} | {detail.get('slug')}")
    print(f"  Parent     : {parent_str}")
    print(
        f"  Graph      : {len(nodes)} nodes, {len(edges)} edges"
        + (f" | dir={code_snap['submission_dir']}" if code_snap.get("submission_dir") else "")
    )
    print(
        f"  Model      : {mc.get('model') or '—'} (provider={mc.get('provider') or '—'}, "
        f"reasoning_effort={mc.get('reasoning_effort')}, temperature={mc.get('temperature')}, "
        f"max_tokens={mc.get('max_tokens')})"
    )
    if changelog_text:
        preview_lines = [ln.strip() for ln in changelog_text.splitlines() if ln.strip()][:3]
        print(f"  CHANGELOG  : {' / '.join(preview_lines)[:220]}")

    latest_dev = detail.get("latest_dev_run") if isinstance(detail.get("latest_dev_run"), dict) else None
    latest_eval = detail.get("latest_eval_run") if isinstance(detail.get("latest_eval_run"), dict) else None
    dev_delta_parent, delta_v0_dev = _extract_dev_deltas(detail)
    eval_delta_parent = detail.get("eval_delta_vs_parent")
    delta_v0_eval = detail.get("delta_vs_baseline")

    print("\nScores & Deltas:")
    if latest_dev:
        print(
            f"  Latest DEV : {_fmt_score(latest_dev.get('ranking_score_mean'), latest_dev.get('ranking_score_std'))} "
            f"(n={latest_dev.get('sample_count')}, trials={latest_dev.get('trials')}, mode={latest_dev.get('execution_mode')})"
        )
    else:
        print("  Latest DEV : — (not yet evaluated on dev)")

    if latest_eval:
        print(
            f"  Sealed EVAL: {_fmt_score(latest_eval.get('ranking_score_mean'), latest_eval.get('ranking_score_std'))} "
            f"(aggregate only; sealed_eval_protected=True)"
        )
    else:
        print("  Sealed EVAL: Not yet promoted (Dev-Only)")

    print(
        f"  Δ vs Parent: dev={_fmt_delta(dev_delta_parent)} | eval={_fmt_delta(eval_delta_parent)}"
    )
    print(
        f"  Δ vs v0    : dev={_fmt_delta(delta_v0_dev)} | eval={_fmt_delta(delta_v0_eval)}"
    )
    if detail.get("overfit_gap") is not None:
        print(
            f"  Overfit Gap: {_fmt_delta(detail.get('overfit_gap'))} "
            f"(severity={detail.get('overfit_severity', 'none')})"
        )

    # Latest DEV per-metric breakdown
    dev_metrics = (latest_dev.get("metrics") if latest_dev else None) or {}
    if isinstance(dev_metrics, dict) and dev_metrics:
        print("\nLatest DEV Metrics (mean ± std):")
        m_rows: list[list[str]] = []
        for key, entry in dev_metrics.items():
            if isinstance(entry, dict) and entry.get("mean") is not None:
                unit = str(entry.get("unit") or "")
                dec = 2 if unit in {"%", "ms"} else 4
                m_rows.append(
                    [
                        str(entry.get("label") or key),
                        _fmt_score(entry.get("mean"), entry.get("std"), decimals=dec),
                        unit or "—",
                    ]
                )
        if m_rows:
            print(_fmt_table(["Metric", "Dev (mean±std)", "Unit"], m_rows, right_align={1}))

    # Categorized DEV error groups + up to 5 concise diagnostics
    total_err = int(dev_errors.get("total_errors") or 0)
    by_type = dev_errors.get("by_error_type") or []
    samples = dev_errors.get("samples") or []

    print(f"\nDEV Error Diagnostics (split=dev ONLY, total={total_err}):")
    if by_type:
        t_rows = [
            [
                str(g.get("error_type") or ""),
                str(g.get("count", 0)),
                f"{float(g.get('percentage') or 0.0):.1f}%",
            ]
            for g in by_type[:10]
        ]
        print(_fmt_table(["Error Type", "Count", "Share"], t_rows, right_align={1, 2}))
    else:
        print("  No categorized DEV errors recorded.")

    if samples:
        print(f"\nTop {min(5, len(samples))} DEV Failure Diagnostics:")
        for idx, sample in enumerate(samples[:5], start=1):
            sid = sample.get("sample_id") or "unknown"
            etype = sample.get("error_type") or "error"
            sev = sample.get("severity") or "medium"
            note = str(sample.get("diagnosis_note") or "").strip()
            v_errs = sample.get("validator_errors") or []
            actual_preview = str(sample.get("actual_output") or "").replace("\n", " ")[:140]
            print(f"  {idx}. [{sev.upper()}] {etype} (sample={sid})")
            if note:
                print(f"     Note  : {note[:200]}")
            if v_errs:
                print(f"     Rules : {'; '.join(str(e) for e in v_errs[:3])[:200]}")
            if actual_preview:
                print(f"     Actual: {actual_preview}")

    return 0


# =============================================================================
# Subcommand 3: submit (Local Validate -> POST /api/submissions -> POST /api/runs)
# =============================================================================


def cmd_submit(args: argparse.Namespace, client: httpx.Client, api_url: str) -> int:
    dir_path = Path(args.dir)
    try:
        bundle = validate_submission_dir(dir_path, load_pipeline=True)
    except SubmissionValidationError as exc:
        print(f"Local validation failed for '{dir_path}':", file=sys.stderr)
        for err in exc.errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    category = bundle["category"]
    resolved_mode = _resolve_mode(args.mode, category)
    if resolved_mode == "pgvector" and category != "ci_clustering":
        print(
            f"Error: --mode pgvector is only supported for category 'ci_clustering' (got '{category}').",
            file=sys.stderr,
        )
        return 2

    resolved_parent = _resolve_parent_id(client, api_url, bundle["parent_id"], category)
    slug = f"{bundle['agent_id']}-{category.replace('_', '-')}-{bundle['version_tag']}"

    sub_payload: dict[str, Any] = {
        "slug": slug,
        "agent_name": bundle["agent_name"],
        "version_tag": bundle["version_tag"],
        "category": category,
        "parent_id": resolved_parent,
        "is_baseline": False,
        "is_mock_seed": False,
        "description": bundle["description"],
        "changelog": bundle["changelog_summary"],
        "code_snapshot": bundle["code_snapshot"],
        "model_config": bundle["model_config"],
        "prompts": bundle["prompts"],
        "output_schema": bundle["output_schema"],
        "architecture_graph": bundle["architecture_graph"],
    }

    create_resp = client.post(f"{api_url}/api/submissions", json=sub_payload)
    if create_resp.status_code == 409:
        print(
            f"Conflict (HTTP 409): Immutable version already exists for "
            f"({bundle['agent_name']}, {category}, {bundle['version_tag']}).\n"
            f"Submissions are strictly immutable and cannot be overwritten.\n"
            f"Next step: create a new version directory (e.g. "
            f"submissions/{category}/{bundle['agent_id']}_v<N+1>/) with an incremented "
            f"version_tag and parent_id='{slug}'.",
            file=sys.stderr,
        )
        return 1
    if create_resp.status_code not in {200, 201}:
        print(f"Error creating submission: {_format_http_error(create_resp)}", file=sys.stderr)
        return 1

    created = create_resp.json()
    new_id = str(created["id"])
    new_slug = str(created.get("slug") or slug)

    # Trigger benchmark run on requested split (default: dev)
    run_payload = {
        "submission_id": new_id,
        "split": args.split,
        "trials": args.trials,
        "tier": args.tier,
        "mode": resolved_mode,
        "seed": args.seed,
        "max_workers": args.max_workers,
        "use_judge": not args.no_judge,
    }
    run_resp = client.post(f"{api_url}/api/runs", json=run_payload)
    if run_resp.status_code not in {200, 201}:
        print(
            f"Submission created (id={new_id}, slug={new_slug}) but POST /api/runs failed: "
            f"{_format_http_error(run_resp)}",
            file=sys.stderr,
        )
        return 1
    run_data = _strip_eval_leakage_keys(run_resp.json())

    # Fetch updated submission detail (with computed deltas)
    detail_resp = client.get(f"{api_url}/api/submissions/{quote(new_id, safe='')}")
    detail = _strip_eval_leakage_keys(detail_resp.json()) if detail_resp.status_code == 200 else created

    # Fetch categorized DEV error groups ONLY when split == "dev" (NEVER on eval!)
    dev_errors: dict[str, Any] | None = None
    if args.split == "dev":
        err_resp = client.get(f"{api_url}/api/submissions/{quote(new_id, safe='')}/dev-errors")
        if err_resp.status_code == 200:
            candidate_err = _strip_eval_leakage_keys(err_resp.json())
            if str(candidate_err.get("split") or "dev").lower() == "dev":
                dev_errors = candidate_err

    dev_delta_parent, delta_v0_dev = _extract_dev_deltas(detail)
    score_mean = run_data.get("ranking_score_mean")
    score_std = run_data.get("ranking_score_std")

    if args.json:
        out: dict[str, Any] = {
            "submission_id": new_id,
            "slug": new_slug,
            "agent_name": bundle["agent_name"],
            "version_tag": bundle["version_tag"],
            "category": category,
            "split": args.split,
            "mode": resolved_mode,
            "tier": args.tier,
            "trials": args.trials,
            "run": run_data,
            "dev_score_mean": score_mean if args.split == "dev" else None,
            "dev_score_std": score_std if args.split == "dev" else None,
            "dev_delta_vs_parent": dev_delta_parent,
            "delta_vs_baseline_dev": delta_v0_dev,
            "sealed_eval_protected": True,
        }
        if args.split == "dev" and dev_errors is not None:
            out["dev_errors_summary"] = {
                "total_errors": dev_errors.get("total_errors", 0),
                "by_error_type": dev_errors.get("by_error_type", []),
            }
        print(json.dumps(out, indent=2))
        return 0

    print(f"Created Immutable Submission: {bundle['agent_name']} {bundle['version_tag']} [{category}]")
    print(f"  Submission ID : {new_id}")
    print(f"  Slug          : {new_slug}")
    print(f"  Source Dir    : {bundle['submission_dir']}")
    print(
        f"  Run           : id={run_data.get('id')} | split={args.split} | mode={resolved_mode} "
        f"| tier={args.tier} | trials={args.trials} | status={run_data.get('status')}"
    )
    score_label = "Dev Score" if args.split == "dev" else "Sealed Eval Score"
    print(f"  {score_label:<13} : {_fmt_score(score_mean, score_std)}")
    if args.split == "dev":
        print(f"  Δ vs Parent   : {_fmt_delta(dev_delta_parent)} (dev)")
        print(f"  Δ vs v0       : {_fmt_delta(delta_v0_dev)} (dev)")
    else:
        print(f"  Δ vs v0       : {_fmt_delta(detail.get('delta_vs_baseline'))} (eval)")
    print(
        f"  Efficiency    : p95={_fmt_score(run_data.get('p95_latency_ms'), decimals=1, suffix=' ms')} "
        f"| cost/1K=${float(run_data.get('cost_per_1k_usd') or 0.0):.4f}"
    )

    if args.split == "dev" and dev_errors is not None:
        by_type = dev_errors.get("by_error_type") or []
        total_err = int(dev_errors.get("total_errors") or 0)
        print(f"\nTop Categorized DEV Errors (total={total_err}):")
        if by_type:
            rows = [
                [
                    str(g.get("error_type") or ""),
                    str(g.get("count", 0)),
                    f"{float(g.get('percentage') or 0.0):.1f}%",
                ]
                for g in by_type[:8]
            ]
            print(_fmt_table(["Error Type", "Count", "Share"], rows, right_align={1, 2}))
        else:
            print("  0 DEV errors!")

    return 0


# =============================================================================
# Subcommand 4: promote (Sealed Eval Vault Promotion)
# =============================================================================


def cmd_promote(args: argparse.Namespace, client: httpx.Client, api_url: str) -> int:
    sub_ref = quote(args.submission.strip(), safe="")
    detail_resp = client.get(f"{api_url}/api/submissions/{sub_ref}")
    if detail_resp.status_code != 200:
        print(f"Error loading submission '{args.submission}': {_format_http_error(detail_resp)}", file=sys.stderr)
        return 1
    detail = detail_resp.json()
    sub_id = str(detail["id"])
    category = str(detail["category"])
    latest_dev = detail.get("latest_dev_run") if isinstance(detail.get("latest_dev_run"), dict) else None
    current_dev = (
        float(latest_dev["ranking_score_mean"])
        if latest_dev and latest_dev.get("status") == "completed" and latest_dev.get("ranking_score_mean") is not None
        else None
    )

    # Check leaderboard best dev score before promoting to Sealed Eval
    lb_resp = client.get(f"{api_url}/api/leaderboard", params={"category": category})
    best_dev: float | None = None
    other_promoted_challengers = 0
    if lb_resp.status_code == 200:
        lb_entries = lb_resp.json().get("entries") or []
        for entry in lb_entries:
            if str(entry.get("submission_id")) == sub_id:
                continue
            entry_dev = entry.get("dev_score_mean")
            if entry_dev is not None:
                val = float(entry_dev)
                if best_dev is None or val > best_dev:
                    best_dev = val
            is_promoted = bool(entry.get("is_promoted")) if "is_promoted" in entry else (entry.get("eval_score_mean") is not None)
            if is_promoted and not entry.get("is_baseline"):
                other_promoted_challengers += 1

    if current_dev is None and not args.force:
        print(
            f"Note: Submission '{detail.get('slug') or sub_id}' has no completed DEV run yet. "
            "Run `submit --split dev` first or pass --force to promote directly.",
            file=sys.stderr,
        )
        return 2

    if current_dev is not None and best_dev is not None and current_dev < best_dev:
        note = (
            f"Note: Current DEV score ({current_dev:.2f}) does not yet beat leaderboard best DEV "
            f"({best_dev:.2f}) in '{category}'."
        )
        if other_promoted_challengers > 0 and not args.force:
            print(
                f"{note} Pass --force to promote to the Sealed Eval Vault anyway.",
                file=sys.stderr,
            )
            return 2
        if args.force:
            print(f"{note} Proceeding because --force was specified.", file=sys.stderr)
        else:
            print(
                f"{note} Proceeding because no other promoted challenger exists yet.",
                file=sys.stderr,
            )

    resolved_mode = _resolve_mode(args.mode, category)
    promote_body = {
        "trials": args.trials,
        "seed": args.seed,
        "tier": args.tier,
        "mode": resolved_mode,
        "max_workers": args.max_workers,
        "use_judge": not args.no_judge,
    }
    promote_resp = client.post(
        f"{api_url}/api/submissions/{sub_ref}/promote",
        json=promote_body,
    )
    if promote_resp.status_code not in {200, 201}:
        print(
            f"Error promoting submission '{args.submission}': {_format_http_error(promote_resp)}",
            file=sys.stderr,
        )
        return 1

    result = _strip_eval_leakage_keys(promote_resp.json())
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    gap = result.get("overfit_gap")
    severity = str(result.get("overfit_severity") or "none").upper()
    warn_flag = bool(result.get("overfit_warning"))
    overfit_str = (
        f"{float(gap):+.2f} (severity={severity}{', WARNING' if warn_flag else ''})"
        if gap is not None
        else "—"
    )

    print(f"Promoted to Sealed Eval Vault: {result.get('slug') or sub_id} [{category}]")
    print(
        f"  Sealed Eval Score : {_fmt_score(result.get('eval_score_mean'), result.get('eval_score_std'))}"
    )
    print(
        f"  Dev Score         : {_fmt_score(result.get('dev_score_mean'), result.get('dev_score_std'))}"
    )
    print(f"  Δ vs v0           : {_fmt_delta(result.get('delta_vs_baseline'))}")
    if result.get("delta_vs_parent") is not None:
        print(f"  Δ vs Parent       : {_fmt_delta(result.get('delta_vs_parent'))}")
    print(f"  Overfit (dev−eval): {overfit_str}")
    print(f"  Leaderboard Rank  : #{result.get('rank', '—')}")
    print(f"  Sealed Vault Guard: protected={bool(result.get('sealed_eval_protected', True))}")
    return 0


# =============================================================================
# Subcommand 5: compare
# =============================================================================


def cmd_compare(args: argparse.Namespace, client: httpx.Client, api_url: str) -> int:
    resp = client.get(
        f"{api_url}/api/compare",
        params={"a": args.a.strip(), "b": args.b.strip()},
    )
    if resp.status_code != 200:
        print(f"Error comparing submissions: {_format_http_error(resp)}", file=sys.stderr)
        return 1

    data = _strip_eval_leakage_keys(resp.json())
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    sub_a = data.get("submission_a") or {}
    sub_b = data.get("submission_b") or {}
    deltas = data.get("summary_deltas") or {}
    arch_diff = data.get("architecture_diff") or {}
    cfg_diff = data.get("config_diff") or []
    prompt_diff = data.get("prompt_diff") or {}
    pipe_diff = data.get("pipeline_diff") if isinstance(data.get("pipeline_diff"), dict) else None
    arch_json_diff = (
        data.get("architecture_json_diff")
        if isinstance(data.get("architecture_json_diff"), dict)
        else None
    )

    print(
        f"Compare: A={sub_a.get('agent_name')} {sub_a.get('version_tag')} ({sub_a.get('slug')}) "
        f"vs B={sub_b.get('agent_name')} {sub_b.get('version_tag')} ({sub_b.get('slug')})"
    )
    print("\nSummary Deltas (B − A):")
    print(f"  Eval Score Δ : {_fmt_delta(deltas.get('eval_score_delta'))}")
    print(f"  Dev Score Δ  : {_fmt_delta(deltas.get('dev_score_delta'))}")
    print(f"  Overfit Gap Δ: {_fmt_delta(deltas.get('overfit_gap_delta'))}")
    print(f"  p95 Latency Δ: {_fmt_delta(deltas.get('p95_latency_ms_delta'), suffix=' ms')}")
    print(f"  Cost / 1K Δ  : {_fmt_delta(deltas.get('cost_per_1k_usd_delta'), decimals=4, suffix=' USD')}")

    # Graph / Prompt / Config / Code diff stats
    print("\nArchitecture, Prompt & Pipeline Diff Stats:")
    print(
        f"  Graph Nodes  : +{len(arch_diff.get('added_nodes') or [])} added, "
        f"-{len(arch_diff.get('removed_nodes') or [])} removed, "
        f"~{len(arch_diff.get('modified_nodes') or [])} modified"
    )
    print(
        f"  Graph Edges  : +{len(arch_diff.get('added_edges') or [])} added, "
        f"-{len(arch_diff.get('removed_edges') or [])} removed"
    )
    changed_cfg = [c for c in cfg_diff if isinstance(c, dict) and c.get("changed")]
    print(
        f"  Model Config : {len(changed_cfg)} field(s) changed"
        + (
            " (" + ", ".join(str(c.get("field")) for c in changed_cfg[:6]) + ")"
            if changed_cfg
            else ""
        )
    )
    print(
        f"  Prompts      : system_changed={bool(prompt_diff.get('system_changed'))}, "
        f"user_template_changed={bool(prompt_diff.get('user_template_changed'))}, "
        f"few_shot_changed={bool(prompt_diff.get('few_shot_changed'))}"
    )
    if pipe_diff is not None:
        print(
            f"  pipeline.py  : changed={bool(pipe_diff.get('changed'))} "
            f"(+{int(pipe_diff.get('added_lines') or 0)} / -{int(pipe_diff.get('removed_lines') or 0)} lines)"
        )
    if arch_json_diff is not None:
        print(
            f"  arch.json    : changed={bool(arch_json_diff.get('changed'))} "
            f"(+{int(arch_json_diff.get('added_lines') or 0)} / -{int(arch_json_diff.get('removed_lines') or 0)} lines)"
        )

    metrics_diff = data.get("metrics_diff") or []
    if metrics_diff:
        print("\nPer-Metric Comparison (B − A):")
        m_rows: list[list[str]] = []
        for m in metrics_diff:
            unit = str(m.get("unit") or "")
            dec = 2 if unit in {"%", "ms"} else 4
            m_rows.append(
                [
                    str(m.get("label") or m.get("metric_key") or ""),
                    _fmt_score(m.get("a_dev_mean"), m.get("a_dev_std"), decimals=dec),
                    _fmt_score(m.get("b_dev_mean"), m.get("b_dev_std"), decimals=dec),
                    _fmt_delta(m.get("dev_delta"), decimals=dec),
                    _fmt_score(m.get("a_eval_mean"), m.get("a_eval_std"), decimals=dec),
                    _fmt_score(m.get("b_eval_mean"), m.get("b_eval_std"), decimals=dec),
                    _fmt_delta(m.get("eval_delta"), decimals=dec),
                ]
            )
        print(
            _fmt_table(
                ["Metric", "A Dev", "B Dev", "Δ Dev", "A Eval", "B Eval", "Δ Eval"],
                m_rows,
                right_align={1, 2, 3, 4, 5, 6},
            )
        )

    return 0


# =============================================================================
# CLI Parser & Entrypoint
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    env_url = os.getenv("ARENA_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL
    parser = argparse.ArgumentParser(
        prog="arena_cli.py",
        description="Lightweight CLI for DevFlow Benchmark Arena (leaderboard, inspect, submit, promote, compare).",
    )
    parser.add_argument(
        "--api-url",
        default=env_url,
        help=f"Arena API base URL (default: ARENA_API_URL or {DEFAULT_API_URL})",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. leaderboard
    p_lb = subparsers.add_parser("leaderboard", help="Display ranked category leaderboard")
    p_lb.add_argument(
        "--category",
        choices=list(LEADERBOARD_CATEGORIES),
        default="overall",
        help="Benchmark category (default: overall)",
    )
    p_lb.add_argument("--agent", default=None, help="Filter leaderboard by agent_name")
    p_lb.add_argument("--json", action="store_true", help="Output raw JSON")
    p_lb.add_argument("--api-url", default=argparse.SUPPRESS, help="Override Arena API base URL")
    p_lb.set_defaults(handler=cmd_leaderboard)

    # 2. inspect
    p_in = subparsers.add_parser(
        "inspect",
        help="Inspect submission architecture, DEV metrics, and categorized DEV-only errors",
    )
    p_in.add_argument("--submission", required=True, help="Submission UUID or slug")
    p_in.add_argument("--json", action="store_true", help="Output raw JSON")
    p_in.add_argument("--api-url", default=argparse.SUPPRESS, help="Override Arena API base URL")
    p_in.set_defaults(handler=cmd_inspect)

    # 3. submit
    p_sub = subparsers.add_parser(
        "submit",
        help="Validate a submission directory locally, register immutable version, and run benchmark",
    )
    p_sub.add_argument("--dir", required=True, help="Path to submissions/<category>/<agent_id>_v<N>")
    p_sub.add_argument("--split", choices=["dev", "eval"], default="dev", help="Split to run (default: dev)")
    p_sub.add_argument("--trials", type=int, default=3, help="Number of trials (default: 3)")
    p_sub.add_argument("--tier", choices=["quick", "full"], default="quick", help="Dataset tier (default: quick)")
    p_sub.add_argument(
        "--mode",
        choices=["auto", "gateway", "pgvector", "mock"],
        default="auto",
        help="Execution mode (default: auto -> pgvector for ci_clustering, gateway otherwise)",
    )
    p_sub.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    p_sub.add_argument("--max-workers", type=int, default=5, help="Max concurrent workers (default: 5)")
    p_sub.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-Judge scoring")
    p_sub.add_argument("--json", action="store_true", help="Output raw JSON")
    p_sub.add_argument("--api-url", default=argparse.SUPPRESS, help="Override Arena API base URL")
    p_sub.set_defaults(handler=cmd_submit)

    # 4. promote
    p_pr = subparsers.add_parser(
        "promote",
        help="Promote a submission to the Sealed Eval Vault for official leaderboard scoring",
    )
    p_pr.add_argument("--submission", required=True, help="Submission UUID or slug")
    p_pr.add_argument("--trials", type=int, default=3, help="Number of eval trials (default: 3)")
    p_pr.add_argument("--tier", choices=["quick", "full"], default="quick", help="Dataset tier (default: quick)")
    p_pr.add_argument(
        "--mode",
        choices=["auto", "gateway", "pgvector"],
        default="auto",
        help="Execution mode (default: auto)",
    )
    p_pr.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    p_pr.add_argument("--max-workers", type=int, default=5, help="Max concurrent workers (default: 5)")
    p_pr.add_argument("--no-judge", action="store_true", help="Disable LLM-as-a-Judge scoring")
    p_pr.add_argument(
        "--force",
        action="store_true",
        help="Promote even if DEV score does not beat current leaderboard best DEV",
    )
    p_pr.add_argument("--json", action="store_true", help="Output raw JSON")
    p_pr.add_argument("--api-url", default=argparse.SUPPRESS, help="Override Arena API base URL")
    p_pr.set_defaults(handler=cmd_promote)

    # 5. compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="Compare two submissions (metrics, architecture graph, prompts, and pipeline diffs)",
    )
    p_cmp.add_argument("--a", required=True, help="Left / baseline submission UUID or slug")
    p_cmp.add_argument("--b", required=True, help="Right / candidate submission UUID or slug")
    p_cmp.add_argument("--json", action="store_true", help="Output raw JSON")
    p_cmp.add_argument("--api-url", default=argparse.SUPPRESS, help="Override Arena API base URL")
    p_cmp.set_defaults(handler=cmd_compare)

    return parser


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    api_url = str(args.api_url).rstrip("/")

    owns_client = client is None
    active_client = client if client is not None else _build_http_client(DEFAULT_TIMEOUT_SECONDS)
    try:
        return int(args.handler(args, active_client, api_url))
    except httpx.HTTPError as exc:
        print(f"Network/HTTP error communicating with Arena API ({api_url}): {exc}", file=sys.stderr)
        return 1
    finally:
        if owns_client:
            active_client.close()


if __name__ == "__main__":
    sys.exit(main())
