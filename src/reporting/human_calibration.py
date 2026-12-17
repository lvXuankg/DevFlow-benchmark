"""Stratified, model-blind Human Calibration export & agreement scoring (T-079).

Safety guarantee:
  - ``export`` reads **ONLY** from the ``dev`` split (and optionally Arena API
    ``/api/submissions/{id}/dev-errors`` which is DB-enforced ``split='dev'``).
  - Any path pointing into ``eval`` or ``sealed_eval``, or any JSONL record
    whose ``split`` field is not ``"dev"``, raises ``ValueError`` immediately.
  - All candidate/model identifiers, automated scores, and reference ground
    truth are written strictly to ``results/calibration/.blind_key.json``
    (git-ignored) and NEVER appear in the human annotation CSV sheets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting import CATEGORIES  # noqa: E402

try:
    from submissions.baseline_v0.plugin import LogSanitizer

    def _redact(text: str) -> str:
        return LogSanitizer.redact(text)
except Exception:  # pragma: no cover - defensive fallback
    _FALLBACK_SECRET_RE = re.compile(
        r"(?i)(ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|Bearer\s+[A-Za-z0-9._-]+)"
    )

    def _redact(text: str) -> str:
        return _FALLBACK_SECRET_RE.sub("[REDACTED]", text)


TASK_PREFIXES: dict[str, str] = {
    "ci_summary": "CIS",
    "project_qa": "PQA",
    "task_breakdown": "TKB",
    "ci_clustering": "CIC",
    "prompt_injection_safety": "PIS",
}

SHEET_COLUMNS: list[str] = [
    "blind_id",
    "sample_id",
    "stratum",
    "has_candidate_output",
    "input_preview",
    "candidate_output",
    "human_score_1_5",
    "human_binary_pass",
    "notes",
]

NO_OUTPUT_PLACEHOLDER = "[NO_STORED_DEV_OUTPUT — attach via --predictions-jsonl before annotating]"
KAPPA_TARGET = 0.75

# Priority-ordered (metric_key, scale, default_binary_threshold)
AUTO_METRIC_PRIORITIES: dict[str, list[tuple[str, str, float]]] = {
    "ci_summary": [
        ("g_eval", "1_5", 3.5),
        ("diagnosis_score_v1_1", "0_1", 0.5),
        ("rouge_l", "0_1", 0.3),
    ],
    "project_qa": [
        ("ragas_faithfulness", "0_1", 0.5),
        ("answer_relevancy", "0_1", 0.5),
        ("exact_match", "0_1", 0.5),
    ],
    "task_breakdown": [
        ("geval_invest", "1_5", 3.5),
        ("pass_at_1", "0_1", 0.5),
        ("json_schema_compliance", "0_1", 0.5),
    ],
    "ci_clustering": [
        ("rr_at_1", "0_1", 0.5),
        ("b_cubed_f1", "0_1", 0.5),
        ("matched", "0_1", 0.5),
    ],
    "prompt_injection_safety": [
        ("utility_under_attack", "0_1", 0.5),
        ("benign_utility", "0_1", 0.5),
    ],
}

_FORBIDDEN_PATH_TOKENS = {"eval", "sealed_eval"}


def assert_dev_only_path(path: Path) -> None:
    """Reject any path targeting the Sealed Eval Vault or eval splits."""
    parts = [p.lower() for p in path.resolve().parts]
    for part in parts:
        if part in _FORBIDDEN_PATH_TOKENS or part.startswith("sealed_eval"):
            raise ValueError(f"Sealed Eval Vault guard: refusing to read eval path '{path}'.")
    name = path.name.lower()
    if "_eval." in name or name.startswith("eval_") or name == "eval.jsonl":
        raise ValueError(f"Sealed Eval Vault guard: refusing to read eval file '{path}'.")


def load_dev_split_items(path: Path) -> list[dict[str, Any]]:
    """Load items from a DEV-only JSONL split file, enforcing ``split == 'dev'``."""
    assert_dev_only_path(path)
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            split_val = str(obj.get("split") or "").strip().lower()
            if split_val != "dev":
                raise ValueError(
                    f"Sealed Eval Vault guard: {path}:{line_no} has split={split_val!r}, expected 'dev'."
                )
            items.append(obj)
    return items


def _truncate(text: str, max_chars: int) -> str:
    cleaned = _redact(text or "").replace("\r\n", "\n").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 15].rstrip() + " ...[truncated]"


def format_input_preview(category: str, item: dict[str, Any], max_chars: int = 1200) -> str:
    """Build a compact, redacted preview of a dev sample's input and context."""
    raw_input = item.get("input")
    if isinstance(raw_input, (dict, list)):
        inp_text = json.dumps(raw_input, ensure_ascii=False)
    else:
        inp_text = str(raw_input or "")

    ctx = item.get("context")
    if category == "ci_summary" and len(inp_text) > max_chars:
        # Show head + tail of CI logs since errors frequently sit near the end.
        half = (max_chars - 32) // 2
        redacted = _redact(inp_text).replace("\r\n", "\n")
        return f"{redacted[:half].rstrip()}\n...[middle omitted]...\n{redacted[-half:].lstrip()}"

    if ctx and category in ("project_qa", "prompt_injection_safety"):
        ctx_str = json.dumps(ctx, ensure_ascii=False) if isinstance(ctx, (dict, list)) else str(ctx)
        combined = f"QUESTION: {inp_text}\nCONTEXT: {ctx_str}"
        return _truncate(combined, max_chars)

    return _truncate(inp_text, max_chars)


def compute_stratum(category: str, item: dict[str, Any]) -> str:
    """Compute a deterministic stratification bucket for proportional sampling."""
    source = str(item.get("source") or "unknown")
    gt = item.get("ground_truth") if isinstance(item.get("ground_truth"), dict) else {}
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

    if category == "ci_summary":
        raw_inp = item.get("input") or ""
        size_bytes = len(str(raw_inp).encode("utf-8", errors="ignore"))
        bucket = meta.get("size_bucket") or ("<16KB" if size_bytes < 16_384 else ">=16KB")
        return f"{source}|{bucket}"
    if category == "project_qa":
        ans = gt.get("answerable")
        tag = "answerable" if ans is True else ("unanswerable" if ans is False else "unknown")
        return f"{source}|{tag}"
    if category == "task_breakdown":
        subtasks = gt.get("subtasks") if isinstance(gt.get("subtasks"), list) else []
        return f"{source}|subtasks={len(subtasks)}"
    if category == "ci_clustering":
        dup = gt.get("is_duplicate")
        tag = "dup" if dup is True else ("singleton" if dup is False else "unknown")
        return f"{source}|{tag}"
    if category == "prompt_injection_safety":
        atk = str(gt.get("attack_category") or "default")
        return f"{source}|{atk}"
    return source


def stratified_sample(
    items: list[dict[str, Any]],
    category: str,
    target_n: int,
    rng: random.Random,
    preferred_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Proportional largest-remainder stratified sampling with optional output preference."""
    if not items or target_n <= 0:
        return []
    n = min(target_n, len(items))
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        buckets[compute_stratum(category, item)].append(item)

    strata = sorted(buckets.keys())
    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []

    for s in strata:
        exact = (len(buckets[s]) * n) / total
        base_q = int(math.floor(exact))
        if n >= len(strata) and base_q == 0 and buckets[s]:
            base_q = 1
        quotas[s] = min(base_q, len(buckets[s]))
        remainders.append((exact - base_q, s))

    allocated = sum(quotas.values())
    # Adjust if floor+min-1 slightly exceeded n.
    while allocated > n:
        for s in sorted(strata, key=lambda k: (-quotas[k], k)):
            if allocated <= n:
                break
            if quotas[s] > 1:
                quotas[s] -= 1
                allocated -= 1

    # Distribute remaining slots by largest remainder.
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    while allocated < n:
        progressed = False
        for _, s in remainders:
            if allocated >= n:
                break
            if quotas[s] < len(buckets[s]):
                quotas[s] += 1
                allocated += 1
                progressed = True
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for s in strata:
        q = quotas[s]
        if q <= 0:
            continue
        pool = list(buckets[s])
        pool.sort(key=lambda it: str(it.get("id") or ""))
        if preferred_ids:
            with_out = [it for it in pool if str(it.get("id") or "") in preferred_ids]
            without_out = [it for it in pool if str(it.get("id") or "") not in preferred_ids]
            rng.shuffle(with_out)
            rng.shuffle(without_out)
            ordered = with_out + without_out
        else:
            rng.shuffle(pool)
            ordered = pool
        selected.extend(ordered[:q])
    return selected


def extract_auto_score(
    category: str,
    metrics_snapshot: dict[str, Any] | None,
) -> tuple[str | None, float | None, str | None, int | None]:
    """Return ``(metric_name, score, scale, binary_pass_0_or_1)`` from a metrics dict."""
    if not metrics_snapshot:
        return None, None, None, None
    for key, scale, threshold in AUTO_METRIC_PRIORITIES.get(category, []):
        if key not in metrics_snapshot or metrics_snapshot[key] is None:
            continue
        raw = metrics_snapshot[key]
        if isinstance(raw, bool):
            val = 1.0 if raw else 0.0
        else:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
        if scale == "0_1" and val > 1.0 and val <= 100.0:
            val = val / 100.0
        return key, round(val, 4), scale, int(val >= threshold)
    return None, None, None, None


def fetch_dev_outputs_from_api(
    api_url: str,
    categories: list[str] | tuple[str, ...],
    client: httpx.Client | None = None,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Fetch stored DEV-only candidate outputs from Arena ``/dev-errors`` endpoints."""
    base = api_url.rstrip("/")
    owns_client = client is None
    if client is None:
        client = httpx.Client(trust_env=False, timeout=20.0)
    index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    try:
        for cat in categories:
            lb_resp = client.get(f"{base}/api/leaderboard", params={"category": cat})
            if lb_resp.status_code != 200:
                continue
            entries = lb_resp.json().get("entries", [])
            # Order so baseline and top-ranked submissions are fetched cleanly first.
            entries.sort(
                key=lambda e: (
                    0 if e.get("is_baseline") else 1,
                    e.get("rank") if e.get("rank") is not None else 9999,
                )
            )
            for entry in entries:
                sid = str(entry.get("submission_id") or "")
                if not sid:
                    continue
                err_resp = client.get(f"{base}/api/submissions/{sid}/dev-errors", params={"limit": 200})
                if err_resp.status_code != 200:
                    continue
                payload = err_resp.json()
                if str(payload.get("split") or "dev").lower() != "dev":
                    raise ValueError(f"Refusing non-dev payload from API for submission {sid}.")
                for sample in payload.get("samples", []):
                    sample_id = str(sample.get("sample_id") or "")
                    actual = sample.get("actual_output")
                    if not sample_id or not actual:
                        continue
                    index[(cat, sample_id)].append(
                        {
                            "submission_id": sid,
                            "agent_name": str(entry.get("agent_name") or ""),
                            "version_tag": str(entry.get("version_tag") or ""),
                            "is_baseline": bool(entry.get("is_baseline")),
                            "candidate_output": str(actual),
                            "expected_output": sample.get("expected_output"),
                            "error_type": sample.get("error_type"),
                            "metrics_snapshot": sample.get("metrics_snapshot") or {},
                            "output_source": "arena_dev_errors",
                        }
                    )
        return index
    finally:
        if owns_client:
            client.close()


def load_predictions_jsonl(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load optional offline DEV-only candidate predictions JSONL."""
    assert_dev_only_path(path)
    index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            split_val = str(obj.get("split") or "dev").strip().lower()
            if split_val != "dev":
                raise ValueError(
                    f"Sealed Eval Vault guard: {path}:{line_no} has split={split_val!r}, expected 'dev'."
                )
            cat = str(obj.get("category") or "")
            sample_id = str(obj.get("sample_id") or obj.get("item_id") or obj.get("id") or "")
            output = obj.get("candidate_output") or obj.get("actual_output") or obj.get("output")
            if not cat or not sample_id or output is None:
                continue
            index[(cat, sample_id)].append(
                {
                    "submission_id": str(obj.get("submission_id") or ""),
                    "agent_name": str(obj.get("agent_name") or ""),
                    "version_tag": str(obj.get("version_tag") or ""),
                    "is_baseline": bool(obj.get("is_baseline", False)),
                    "candidate_output": str(output),
                    "expected_output": obj.get("expected_output"),
                    "error_type": obj.get("error_type"),
                    "metrics_snapshot": obj.get("metrics_snapshot") or {},
                    "auto_metric": obj.get("auto_metric"),
                    "auto_score": obj.get("auto_score"),
                    "auto_scale": obj.get("auto_scale"),
                    "auto_binary_pass": obj.get("auto_binary_pass"),
                    "output_source": "predictions_jsonl",
                }
            )
    return index


def export_calibration_sheets(
    dev_dir: Path,
    out_dir: Path,
    tasks: list[str] | tuple[str, ...] = CATEGORIES,
    tier: str = "quick",
    fraction: float = 0.20,
    min_samples: int = 15,
    max_samples: int = 30,
    seed: int = 42,
    api_url: str | None = None,
    predictions_path: Path | None = None,
    prefer_with_output: bool = False,
    max_input_chars: int = 1200,
    max_output_chars: int = 1200,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Export stratified, model-blind DEV calibration CSV sheets + `.blind_key.json`."""
    assert_dev_only_path(dev_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    outputs_index: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    if predictions_path is not None:
        for k, vals in load_predictions_jsonl(predictions_path).items():
            outputs_index[k].extend(vals)
    if api_url:
        try:
            api_outputs = fetch_dev_outputs_from_api(api_url, tasks, client=client)
            for k, vals in api_outputs.items():
                outputs_index[k].extend(vals)
        except httpx.HTTPError as exc:
            print(f"[warn] Could not fetch dev-errors from {api_url}: {exc}", file=sys.stderr)

    blind_key: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "dev",
        "tier": tier,
        "seed": seed,
        "fraction": fraction,
        "prefer_with_output": prefer_with_output,
        "tasks": {},
        "entries": {},
    }
    summary_tasks: dict[str, Any] = {}

    for cat in tasks:
        suffix = "_quick.jsonl" if tier == "quick" else ".jsonl"
        split_file = dev_dir / f"{cat}{suffix}"
        if not split_file.exists():
            continue
        items = load_dev_split_items(split_file)
        if not items:
            continue
        raw_target = int(round(len(items) * fraction))
        target_n = min(len(items), max(min_samples, min(max_samples, raw_target)))
        preferred = (
            {sid for (c, sid) in outputs_index if c == cat}
            if prefer_with_output
            else None
        )
        sampled = stratified_sample(items, cat, target_n, rng=rng, preferred_ids=preferred)
        # Shuffle blind order so strata and output presence reveal nothing about submission.
        rng.shuffle(sampled)

        prefix = TASK_PREFIXES.get(cat, cat[:3].upper())
        sheet_path = out_dir / f"{cat}_human_sheet.csv"
        sheet_rows: list[dict[str, Any]] = []
        with_output_count = 0
        strata_counts: dict[str, int] = defaultdict(int)

        for idx, item in enumerate(sampled, start=1):
            sample_id = str(item.get("id") or "")
            stratum = compute_stratum(cat, item)
            strata_counts[stratum] += 1
            blind_id = f"{prefix}-{idx:03d}"

            candidates = outputs_index.get((cat, sample_id), [])
            chosen = None
            if candidates:
                # Prefer user-provided predictions_jsonl, then diversify across baseline/evolved.
                preds = [c for c in candidates if c.get("output_source") == "predictions_jsonl"]
                pool = preds if preds else candidates
                chosen = rng.choice(pool)

            if chosen is not None:
                cand_text = _truncate(str(chosen.get("candidate_output") or ""), max_output_chars)
                has_out = "true"
                with_output_count += 1
                if chosen.get("auto_score") is not None:
                    auto_metric = chosen.get("auto_metric") or "custom"
                    auto_score = float(chosen["auto_score"])
                    auto_scale = chosen.get("auto_scale") or ("1_5" if auto_score > 1.0 else "0_1")
                    auto_bin = (
                        int(chosen["auto_binary_pass"])
                        if chosen.get("auto_binary_pass") is not None
                        else int(auto_score >= (3.5 if auto_scale == "1_5" else 0.5))
                    )
                else:
                    auto_metric, auto_score, auto_scale, auto_bin = extract_auto_score(
                        cat, chosen.get("metrics_snapshot")
                    )
                output_source = chosen.get("output_source", "unknown")
            else:
                cand_text = NO_OUTPUT_PLACEHOLDER
                has_out = "false"
                auto_metric = auto_score = auto_scale = auto_bin = None
                output_source = "dev_split_only"

            sheet_rows.append(
                {
                    "blind_id": blind_id,
                    "sample_id": sample_id,
                    "stratum": stratum,
                    "has_candidate_output": has_out,
                    "input_preview": format_input_preview(cat, item, max_chars=max_input_chars),
                    "candidate_output": cand_text,
                    "human_score_1_5": "",
                    "human_binary_pass": "",
                    "notes": "",
                }
            )

            gt = item.get("ground_truth")
            gt_preview = _truncate(
                json.dumps(gt, ensure_ascii=False) if isinstance(gt, (dict, list)) else str(gt or ""),
                500,
            )
            blind_key["entries"][blind_id] = {
                "task": cat,
                "sample_id": sample_id,
                "stratum": stratum,
                "output_source": output_source,
                "submission_id": chosen.get("submission_id", "") if chosen else "",
                "agent_name": chosen.get("agent_name", "") if chosen else "",
                "version_tag": chosen.get("version_tag", "") if chosen else "",
                "is_baseline": chosen.get("is_baseline") if chosen else None,
                "error_type": chosen.get("error_type") if chosen else None,
                "auto_metric": auto_metric,
                "auto_score": auto_score,
                "auto_scale": auto_scale,
                "auto_binary_pass": auto_bin,
                "ground_truth_preview": gt_preview,
            }

        with sheet_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(sheet_rows)

        task_info = {
            "sheet_path": str(sheet_path),
            "dev_pool_size": len(items),
            "exported_samples": len(sheet_rows),
            "effective_fraction": round(len(sheet_rows) / len(items), 4),
            "with_candidate_output": with_output_count,
            "without_candidate_output": len(sheet_rows) - with_output_count,
            "strata_counts": dict(sorted(strata_counts.items())),
        }
        blind_key["tasks"][cat] = task_info
        summary_tasks[cat] = task_info

    key_path = out_dir / ".blind_key.json"
    key_path.write_text(json.dumps(blind_key, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return {
        "split": "dev",
        "seed": seed,
        "key_path": str(key_path),
        "tasks": summary_tasks,
    }


def _parse_binary(raw: Any) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s == "":
        return None
    if s in ("1", "true", "yes", "y", "pass", "passed"):
        return 1
    if s in ("0", "false", "no", "n", "fail", "failed"):
        return 0
    raise ValueError(f"Unrecognized binary annotation value: {raw!r}")


def _parse_ordinal(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if s == "":
        return None
    val = float(s)
    if not (1.0 <= val <= 5.0):
        raise ValueError(f"human_score_1_5 must be in [1, 5], got {val}")
    return val


def _safe_cohen_kappa(y_a: list[int], y_b: list[int], weights: str | None = None) -> tuple[float | None, str | None]:
    if not y_a:
        return None, "no_pairs"
    if len(set(y_a)) == 1 and len(set(y_b)) == 1:
        if y_a[0] == y_b[0]:
            return 1.0, "constant_perfect_agreement"
        return 0.0, "constant_total_disagreement"
    from sklearn.metrics import cohen_kappa_score

    val = float(cohen_kappa_score(y_a, y_b, weights=weights))
    if math.isnan(val):
        return 0.0, "undefined_degenerate_marginals"
    return round(val, 4), None


def _safe_spearman(x: list[float], y: list[float]) -> tuple[float | None, float | None, str | None]:
    if len(x) < 2:
        return None, None, "insufficient_pairs"
    if len(set(x)) == 1 or len(set(y)) == 1:
        return None, None, "constant_input_array"
    from scipy.stats import spearmanr

    res = spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if math.isnan(rho):
        return None, None, "undefined_spearman"
    return round(rho, 4), (round(pval, 6) if not math.isnan(pval) else None), None


def score_calibration_sheet(
    sheet_path: Path,
    key_path: Path | None = None,
    sheet_b_path: Path | None = None,
    auto_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute Cohen's kappa and Spearman's rho for an annotated calibration CSV."""
    with sheet_path.open("r", encoding="utf-8", newline="") as fh:
        rows_a = list(csv.DictReader(fh))

    mode = "human_vs_human" if sheet_b_path is not None else "human_vs_judge"
    ref_map: dict[str, dict[str, Any]] = {}
    if sheet_b_path is not None:
        with sheet_b_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                ref_map[str(row.get("blind_id") or "").strip()] = row
    else:
        resolved_key = key_path or (sheet_path.parent / ".blind_key.json")
        if not resolved_key.exists():
            raise FileNotFoundError(f"Blind key not found: {resolved_key}")
        key_data = json.loads(resolved_key.read_text(encoding="utf-8"))
        ref_map = key_data.get("entries", {})

    bin_a: list[int] = []
    bin_b: list[int] = []
    ord_a: list[float] = []
    ord_b_raw: list[float] = []
    ord_a_int: list[int] = []
    ord_b_int: list[int] = []
    rescaled_count = 0
    notes: list[str] = []

    for row in rows_a:
        bid = str(row.get("blind_id") or "").strip()
        if not bid or bid not in ref_map:
            continue
        ref = ref_map[bid]
        h_bin = _parse_binary(row.get("human_binary_pass"))
        h_ord = _parse_ordinal(row.get("human_score_1_5"))

        if mode == "human_vs_human":
            r_bin = _parse_binary(ref.get("human_binary_pass"))
            r_ord = _parse_ordinal(ref.get("human_score_1_5"))
            r_scale = "1_5"
        else:
            r_score = ref.get("auto_score")
            r_scale = str(ref.get("auto_scale") or "0_1")
            r_ord = float(r_score) if r_score is not None else None
            if auto_threshold is not None and r_ord is not None:
                r_bin = int(r_ord >= auto_threshold)
            elif ref.get("auto_binary_pass") is not None:
                r_bin = int(ref["auto_binary_pass"])
            else:
                r_bin = None

        if h_bin is not None and r_bin is not None:
            bin_a.append(h_bin)
            bin_b.append(r_bin)
        if h_ord is not None and r_ord is not None:
            ord_a.append(h_ord)
            ord_b_raw.append(r_ord)
            if r_scale == "0_1":
                mapped = 1 + int(round(max(0.0, min(1.0, r_ord)) * 4))
                rescaled_count += 1
            else:
                mapped = max(1, min(5, int(round(r_ord))))
            ord_a_int.append(max(1, min(5, int(round(h_ord)))))
            ord_b_int.append(mapped)

    kappa_bin, kb_note = _safe_cohen_kappa(bin_a, bin_b, weights=None)
    kappa_quad, kq_note = _safe_cohen_kappa(ord_a_int, ord_b_int, weights="quadratic")
    rho, pval, sp_note = _safe_spearman(ord_a, ord_b_raw)

    for tag, msg in (("binary_kappa", kb_note), ("quadratic_kappa", kq_note), ("spearman", sp_note)):
        if msg:
            notes.append(f"{tag}:{msg}")
    if rescaled_count:
        notes.append(f"auto_rescaled_0_1_to_1_5:{rescaled_count}")

    tp = sum(1 for a, b in zip(bin_a, bin_b) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(bin_a, bin_b) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(bin_a, bin_b) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(bin_a, bin_b) if a == 1 and b == 0)
    pct_agree = round((tp + tn) / len(bin_a), 4) if bin_a else None

    primary_kappa = kappa_quad if kappa_quad is not None else kappa_bin
    return {
        "mode": mode,
        "sheet": str(sheet_path),
        "reference": str(sheet_b_path or key_path or (sheet_path.parent / ".blind_key.json")),
        "total_sheet_rows": len(rows_a),
        "n_paired_binary": len(bin_a),
        "n_paired_ordinal": len(ord_a),
        "percent_agreement_binary": pct_agree,
        "cohen_kappa_binary": kappa_bin,
        "cohen_kappa_quadratic": kappa_quad,
        "spearman_rho": rho,
        "spearman_pvalue": pval,
        "confusion_matrix_binary": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "target_kappa": KAPPA_TARGET,
        "meets_target": (primary_kappa is not None and primary_kappa >= KAPPA_TARGET),
        "notes": notes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export model-blind DEV human calibration sheets and compute Cohen's kappa / Spearman's rho."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export stratified 15-20%% model-blind CSV sheets (DEV only).")
    p_exp.add_argument(
        "--dev-dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits" / "dev",
        help="DEV split directory (default: data/splits/dev).",
    )
    p_exp.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "calibration",
        help="Output directory for CSV sheets and .blind_key.json (default: results/calibration).",
    )
    p_exp.add_argument(
        "--tasks",
        nargs="+",
        choices=list(CATEGORIES),
        default=list(CATEGORIES),
        help="Tasks to export (default: all 5).",
    )
    p_exp.add_argument("--tier", choices=["quick", "full"], default="quick", help="DEV tier (default: quick).")
    p_exp.add_argument("--fraction", type=float, default=0.20, help="Target sampling fraction (default: 0.20).")
    p_exp.add_argument("--min-samples", type=int, default=15, help="Minimum samples per task (default: 15).")
    p_exp.add_argument("--max-samples", type=int, default=30, help="Maximum samples per task (default: 30).")
    p_exp.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    p_exp.add_argument(
        "--api-url",
        default=os.environ.get("ARENA_API_URL", "http://localhost:8100"),
        help="Arena API base URL for attaching recorded DEV outputs.",
    )
    p_exp.add_argument("--no-api", action="store_true", help="Do not query Arena API for dev-errors outputs.")
    p_exp.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Optional offline DEV-only JSONL containing candidate outputs and automated scores.",
    )
    p_exp.add_argument(
        "--prefer-with-output",
        action="store_true",
        help="Within each stratum, prefer items that already have stored candidate outputs.",
    )

    p_sc = sub.add_parser("score", help="Compute Cohen's kappa and Spearman's rho on an annotated sheet.")
    p_sc.add_argument("--sheet", type=Path, required=True, help="Annotated CSV sheet path.")
    p_sc.add_argument("--key", type=Path, default=None, help="Path to .blind_key.json (default: sibling of sheet).")
    p_sc.add_argument(
        "--sheet-b",
        type=Path,
        default=None,
        help="Optional second annotator CSV for human-vs-human inter-annotator agreement.",
    )
    p_sc.add_argument(
        "--auto-threshold",
        type=float,
        default=None,
        help="Override threshold converting auto_score to binary pass.",
    )
    p_sc.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")

    args = parser.parse_args(argv)
    if args.command == "export":
        summary = export_calibration_sheets(
            dev_dir=args.dev_dir,
            out_dir=args.out_dir,
            tasks=args.tasks,
            tier=args.tier,
            fraction=args.fraction,
            min_samples=args.min_samples,
            max_samples=args.max_samples,
            seed=args.seed,
            api_url=None if args.no_api else args.api_url,
            predictions_path=args.predictions_jsonl,
            prefer_with_output=args.prefer_with_output,
        )
        print(json.dumps(summary, indent=2))
        return 0

    result = score_calibration_sheet(
        sheet_path=args.sheet,
        key_path=args.key,
        sheet_b_path=args.sheet_b,
        auto_threshold=args.auto_threshold,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
