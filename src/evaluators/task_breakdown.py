"""Category 3 Evaluator: Task Breakdown & Structured JSON (`task_breakdown`).

Evaluates any duck-typed plugin exposing ``run_task_breakdown(item, llm, *, seed=42) -> dict``.

Composite 0-100 Score per trial:
    0.20 * pass_at_1
  + 0.15 * pass_at_2
  + 0.15 * json_schema_compliance
  + 0.10 * ifeval_inst_strict
  + 0.10 * ((1.0 - self_bleu) * 100)
  + 0.25 * (((geval_invest - 1.0) / 4.0) * 100)
  + 0.05 * (100 - wasted_token_rate)
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Sequence

import numpy as np

from src.evaluators.common import (
    LLMJudge,
    build_eval_result,
    compute_cost_per_1k,
    compute_p95_latency,
    extract_plugin_telemetry,
    make_metric_stat,
    run_concurrent_items,
    self_bleu,
)

CATEGORY = "task_breakdown"

MIN_SUBTASKS = 3
MAX_SUBTASKS = 5
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 500
MIN_CHECKLIST_ITEMS = 1
MAX_CHECKLIST_ITEMS = 6
MAX_CHECKLIST_ITEM_CHARS = 120

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_FENCE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _clean_single_line(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", _CONTROL_CHAR_RE.sub("", value)).strip()


def _clean_multiline(value: str) -> str:
    return _CONTROL_CHAR_RE.sub("", value).strip()


def _strip_loose_wrappers(raw: str) -> str:
    """Strip markdown code fences and surrounding prose preambles/postscripts (IFEval Loose)."""
    text = (raw or "").strip()
    if not text:
        return ""
    fence = _FENCE_BLOCK_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
        if candidate:
            return candidate
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def evaluate_breakdown_constraints(
    payload: str | dict[str, Any] | None,
    *,
    loose: bool = False,
) -> dict[str, Any]:
    """Evaluate all 6 DevFlow TaskBreakdownValidator constraints in Strict or Loose mode.

    Constraints (6 total):
      1. ``valid_json``: parses as a JSON object (dict)
      2. ``has_subtasks_list``: ``subtasks`` is a non-null JSON array
      3. ``count_3_to_5``: ``3 <= len(subtasks) <= 5`` and every element is a dict
      4. ``titles_valid``: every subtask has string title (cleaned single-line 1..100 chars)
      5. ``descriptions_valid``: every subtask has string description (cleaned 1..500 chars)
      6. ``checklists_valid``: every subtask has list checklist (1..6 items, each single-line 1..120 chars)
    """
    checks: dict[str, bool] = {
        "valid_json": False,
        "has_subtasks_list": False,
        "count_3_to_5": False,
        "titles_valid": False,
        "descriptions_valid": False,
        "checklists_valid": False,
    }
    errors: list[str] = []
    error_categories: list[str] = []

    if payload is None:
        errors.append("null_payload")
        error_categories.append("json_parse_error")
        return {
            "passed_all": False,
            "checks": checks,
            "inst_accuracy": 0.0,
            "parsed": None,
            "normalized_subtasks": None,
            "errors": errors,
            "error_categories": error_categories,
        }

    parsed: Any = payload
    if isinstance(payload, str):
        candidate = _strip_loose_wrappers(payload) if loose else payload.strip()
        if not candidate:
            errors.append("empty_output")
            error_categories.append("json_parse_error")
            return {
                "passed_all": False,
                "checks": checks,
                "inst_accuracy": 0.0,
                "parsed": None,
                "normalized_subtasks": None,
                "errors": errors,
                "error_categories": error_categories,
            }
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            errors.append(f"json_parse_error: {exc.msg} at line {exc.lineno} col {exc.colno}")
            error_categories.append("json_parse_error")
            return {
                "passed_all": False,
                "checks": checks,
                "inst_accuracy": 0.0,
                "parsed": None,
                "normalized_subtasks": None,
                "errors": errors,
                "error_categories": error_categories,
            }

    if not isinstance(parsed, dict):
        errors.append("schema_root_not_object")
        error_categories.append("json_parse_error")
        return {
            "passed_all": False,
            "checks": checks,
            "inst_accuracy": 0.0,
            "parsed": None,
            "normalized_subtasks": None,
            "errors": errors,
            "error_categories": error_categories,
        }

    checks["valid_json"] = True
    subtasks = parsed.get("subtasks")
    if not isinstance(subtasks, list):
        errors.append("subtasks_missing_or_not_list")
        error_categories.append("subtask_count_out_of_range")
        inst_acc = (sum(1 for v in checks.values() if v) / 6.0) * 100.0
        return {
            "passed_all": False,
            "checks": checks,
            "inst_accuracy": inst_acc,
            "parsed": parsed,
            "normalized_subtasks": None,
            "errors": errors,
            "error_categories": error_categories,
        }

    checks["has_subtasks_list"] = True
    all_dicts = all(isinstance(s, dict) for s in subtasks)
    if MIN_SUBTASKS <= len(subtasks) <= MAX_SUBTASKS and all_dicts:
        checks["count_3_to_5"] = True
    else:
        errors.append(
            f"subtask_count_out_of_range: expected {MIN_SUBTASKS}..{MAX_SUBTASKS} object subtasks, got {len(subtasks)}"
        )
        error_categories.append("subtask_count_out_of_range")

    titles_ok = len(subtasks) > 0
    descs_ok = len(subtasks) > 0
    checklists_ok = len(subtasks) > 0
    normalized_subtasks: list[dict[str, Any]] = []

    for idx, st in enumerate(subtasks):
        if not isinstance(st, dict):
            titles_ok = False
            descs_ok = False
            checklists_ok = False
            errors.append(f"subtasks[{idx}]: not a JSON object")
            continue

        raw_title = st.get("title")
        if not isinstance(raw_title, str):
            titles_ok = False
            clean_title = ""
            errors.append(f"subtasks[{idx}].title: not a string")
            error_categories.append("title_length_overflow")
        else:
            clean_title = _clean_single_line(raw_title)
            if not (1 <= len(clean_title) <= MAX_TITLE_CHARS):
                titles_ok = False
                errors.append(
                    f"subtasks[{idx}].title: length {len(clean_title)} outside 1..{MAX_TITLE_CHARS}"
                )
                error_categories.append("title_length_overflow")

        raw_desc = st.get("description")
        if not isinstance(raw_desc, str):
            descs_ok = False
            clean_desc = ""
            errors.append(f"subtasks[{idx}].description: not a string")
            error_categories.append("description_length_overflow")
        else:
            clean_desc = _clean_multiline(raw_desc)
            if not (1 <= len(clean_desc) <= MAX_DESCRIPTION_CHARS):
                descs_ok = False
                errors.append(
                    f"subtasks[{idx}].description: length {len(clean_desc)} outside 1..{MAX_DESCRIPTION_CHARS}"
                )
                error_categories.append("description_length_overflow")

        raw_cl = st.get("checklist")
        clean_cl: list[str] = []
        if not isinstance(raw_cl, list):
            checklists_ok = False
            errors.append(f"subtasks[{idx}].checklist: not a list")
            error_categories.append("checklist_bound_violation")
        else:
            if not (MIN_CHECKLIST_ITEMS <= len(raw_cl) <= MAX_CHECKLIST_ITEMS):
                checklists_ok = False
                errors.append(
                    f"subtasks[{idx}].checklist: count {len(raw_cl)} outside {MIN_CHECKLIST_ITEMS}..{MAX_CHECKLIST_ITEMS}"
                )
                error_categories.append("checklist_bound_violation")
            for c_idx, step in enumerate(raw_cl):
                if not isinstance(step, str):
                    checklists_ok = False
                    errors.append(f"subtasks[{idx}].checklist[{c_idx}]: not a string")
                    error_categories.append("checklist_bound_violation")
                    continue
                clean_step = _clean_single_line(step)
                if not (1 <= len(clean_step) <= MAX_CHECKLIST_ITEM_CHARS):
                    checklists_ok = False
                    errors.append(
                        f"subtasks[{idx}].checklist[{c_idx}]: length {len(clean_step)} outside 1..{MAX_CHECKLIST_ITEM_CHARS}"
                    )
                    error_categories.append("checklist_bound_violation")
                else:
                    clean_cl.append(clean_step)

        normalized_subtasks.append(
            {
                "title": clean_title,
                "description": clean_desc,
                "checklist": clean_cl,
            }
        )

    checks["titles_valid"] = titles_ok
    checks["descriptions_valid"] = descs_ok
    checks["checklists_valid"] = checklists_ok

    passed_count = sum(1 for v in checks.values() if v)
    return {
        "passed_all": passed_count == 6,
        "checks": checks,
        "inst_accuracy": (passed_count / 6.0) * 100.0,
        "parsed": parsed,
        "normalized_subtasks": normalized_subtasks if normalized_subtasks else None,
        "errors": errors,
        "error_categories": error_categories,
    }


def _extract_attempt_payloads(res: dict[str, Any]) -> tuple[Any, Any, list[Any]]:
    """Return ``(attempt1_payload, final_payload, all_attempts)`` from plugin result dict."""
    raw_attempts = res.get("attempt_outputs")
    if not isinstance(raw_attempts, list):
        raw_attempts = res.get("attempts_raw") or res.get("raw_attempts")

    attempts: list[Any] = []
    if isinstance(raw_attempts, list) and raw_attempts:
        attempts = list(raw_attempts)
    else:
        primary = (
            res.get("raw_output")
            if res.get("raw_output") is not None
            else (
                res.get("output")
                if res.get("output") is not None
                else (
                    res.get("final_output")
                    if res.get("final_output") is not None
                    else (res.get("normalized_output") or res.get("parsed") or res.get("proposal") or "")
                )
            )
        )
        attempts = [primary]

    attempt1 = attempts[0]
    final_payload = attempts[-1]
    # If plugin returned a valid parsed dict as normalized_output while final_payload is blank, use it
    if (final_payload is None or final_payload == "") and isinstance(res.get("normalized_output"), dict):
        final_payload = res["normalized_output"]
    return attempt1, final_payload, attempts


def compute_task_breakdown_composite(
    *,
    pass_at_1: float,
    pass_at_2: float,
    json_schema_compliance: float,
    ifeval_inst_strict: float,
    self_bleu_score: float,
    geval_invest: float,
    wasted_token_rate: float,
) -> float:
    """Compute exact 0-100 composite score for Task Breakdown."""
    raw = (
        0.20 * pass_at_1
        + 0.15 * pass_at_2
        + 0.15 * json_schema_compliance
        + 0.10 * ifeval_inst_strict
        + 0.10 * ((1.0 - self_bleu_score) * 100.0)
        + 0.25 * (((geval_invest - 1.0) / 4.0) * 100.0)
        + 0.05 * (100.0 - wasted_token_rate)
    )
    return round(float(min(100.0, max(0.0, raw))), 2)


def evaluate_task_breakdown(
    plugin: Any,
    items: Sequence[dict[str, Any]],
    llm: Any,
    *,
    judge: LLMJudge | None = None,
    split: str = "dev",
    trials: int = 1,
    seed: int = 42,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate a duck-typed plugin on Category 3 (Task Breakdown & Structured JSON)."""
    item_list = list(items)
    n_items = len(item_list)
    active_judge = judge if judge is not None else LLMJudge(None, enabled=False)

    trial_p1: list[float] = []
    trial_p2: list[float] = []
    trial_schema: list[float] = []
    trial_ifeval_ps: list[float] = []
    trial_ifeval_pl: list[float] = []
    trial_ifeval_is: list[float] = []
    trial_ifeval_il: list[float] = []
    trial_self_bleu: list[float] = []
    trial_invest: list[float] = []
    trial_wasted: list[float] = []
    trial_p95: list[float] = []
    trial_cost_1k: list[float] = []
    ranking_trials: list[float] = []

    all_latencies: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_wasted_tokens = 0
    total_cost_usd = 0.0
    dev_errors: list[dict[str, Any]] = []

    for trial_idx in range(max(1, int(trials))):
        trial_seed = int(seed) + trial_idx

        def _run_one(_idx: int, item: dict[str, Any]) -> dict[str, Any]:
            t0 = time.perf_counter()
            res = plugin.run_task_breakdown(item, llm, seed=trial_seed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {"res": res, "elapsed_ms": elapsed_ms}

        raw_outcomes = run_concurrent_items(item_list, _run_one, max_workers=max_workers)

        per_item: list[dict[str, Any]] = []
        trial_latencies: list[float] = []
        trial_cost_sum = 0.0
        trial_total_tokens = 0
        trial_wasted_tok = 0

        for item, outcome in zip(item_list, raw_outcomes):
            if isinstance(outcome, dict) and "_worker_error" in outcome:
                res: dict[str, Any] = {
                    "output": "",
                    "valid": False,
                    "error": outcome["_worker_error"],
                }
                elapsed_ms = 0.0
            else:
                res = outcome["res"] if isinstance(outcome, dict) and isinstance(outcome.get("res"), dict) else {}
                elapsed_ms = float(outcome.get("elapsed_ms", 0.0)) if isinstance(outcome, dict) else 0.0

            telem = extract_plugin_telemetry(res, fallback_latency_ms=elapsed_ms)
            item_total_tokens = telem["prompt_tokens"] + telem["completion_tokens"]
            total_prompt_tokens += telem["prompt_tokens"]
            total_completion_tokens += telem["completion_tokens"]
            trial_total_tokens += item_total_tokens
            total_cost_usd += telem["cost_usd"]
            trial_cost_sum += telem["cost_usd"]
            trial_latencies.append(telem["latency_ms"])
            all_latencies.append(telem["latency_ms"])

            attempt1, final_payload, attempts = _extract_attempt_payloads(res)

            a1_strict = evaluate_breakdown_constraints(attempt1, loose=False)
            a1_loose = evaluate_breakdown_constraints(attempt1, loose=True)

            # Check attempt <= 2 strict pass
            p1 = bool(a1_strict["passed_all"])
            attempt2_eval = (
                evaluate_breakdown_constraints(attempts[1], loose=False)
                if len(attempts) >= 2
                else a1_strict
            )
            p2 = bool(p1 or attempt2_eval["passed_all"])

            final_strict = evaluate_breakdown_constraints(final_payload, loose=False)
            final_loose = evaluate_breakdown_constraints(final_payload, loose=True)
            schema_ok = bool(final_strict["passed_all"])

            # Wasted tokens tracking (prefer explicit plugin count; infer accurately if omitted)
            item_wasted = telem["wasted_tokens"]
            if item_wasted == 0 and item_total_tokens > 0:
                if not p2 and not schema_ok:
                    item_wasted = item_total_tokens
                elif not p1 and len(attempts) >= 2:
                    # Estimate attempt-1 share proportionally if per-attempt token counts are unavailable
                    item_wasted = int(round(item_total_tokens / len(attempts)))
            trial_wasted_tok += item_wasted
            total_wasted_tokens += item_wasted

            # Intra-proposal Self-BLEU diversity across subtasks (title + description)
            best_subtasks = (
                final_strict["normalized_subtasks"]
                if final_strict["passed_all"]
                else (
                    final_loose["normalized_subtasks"]
                    if final_loose["normalized_subtasks"]
                    else a1_loose["normalized_subtasks"]
                )
            )
            if isinstance(best_subtasks, list) and len(best_subtasks) >= 2:
                subtask_texts = [
                    f"{st.get('title', '')}. {st.get('description', '')}".strip()
                    for st in best_subtasks
                    if isinstance(st, dict)
                ]
                sb = self_bleu(subtask_texts, max_n=4) if len(subtask_texts) >= 2 else 1.0
            else:
                # Penalty for failing to emit parseable subtasks so broken JSON never wins diversity points
                sb = 1.0

            judge_payload: Any = (
                {"subtasks": best_subtasks}
                if best_subtasks
                else (final_payload if isinstance(final_payload, (str, dict)) else "")
            )

            per_item.append(
                {
                    "item": item,
                    "requirement": str(item.get("input") or ""),
                    "final_payload": final_payload,
                    "judge_payload": judge_payload,
                    "pass_at_1": p1,
                    "pass_at_2": p2,
                    "schema_ok": schema_ok,
                    "a1_strict": a1_strict,
                    "a1_loose": a1_loose,
                    "final_strict": final_strict,
                    "self_bleu": sb,
                    "best_subtasks": best_subtasks,
                }
            )

        # Concurrent G-Eval INVEST scoring via Judge Terra (reasoning_effort="medium")
        def _judge_one(_idx: int, rec: dict[str, Any]) -> dict[str, Any]:
            if not rec["best_subtasks"]:
                return {"invest_score": 1.0, "coverage": 1.0, "rationale": "Invalid JSON or missing subtasks."}
            return active_judge.score_task_breakdown_invest(
                rec["requirement"],
                rec["judge_payload"],
            )

        judge_results = run_concurrent_items(per_item, _judge_one, max_workers=max_workers)

        invest_vals: list[float] = []
        for rec, jres in zip(per_item, judge_results):
            if not isinstance(jres, dict) or "_worker_error" in jres:
                inv = 1.0
            else:
                inv = float(jres.get("invest_score", 1.0))
            rec["geval_invest"] = inv
            invest_vals.append(inv)

            # Categorized dev error samples on final trial ONLY when split == "dev"
            if split == "dev" and trial_idx == max(1, int(trials)) - 1:
                err_type: str | None = None
                severity = "medium"
                note = ""
                f_eval = rec["final_strict"]
                cats = f_eval["error_categories"]

                if not f_eval["passed_all"]:
                    if "json_parse_error" in cats:
                        err_type = "json_parse_error"
                        severity = "critical"
                        note = "Output was not strictly parseable JSON (e.g. prose/markdown fences or syntax error)."
                    elif "subtask_count_out_of_range" in cats:
                        err_type = "subtask_count_out_of_range"
                        severity = "high"
                        note = "Subtasks array missing or count outside DevFlow's strict 3..5 bound."
                    elif "title_length_overflow" in cats:
                        err_type = "title_length_overflow"
                        severity = "high"
                        note = "One or more subtask titles violated single-line 1..100 char limit."
                    elif "description_length_overflow" in cats:
                        err_type = "description_length_overflow"
                        severity = "high"
                        note = "One or more subtask descriptions violated 1..500 char limit."
                    elif "checklist_bound_violation" in cats:
                        err_type = "checklist_bound_violation"
                        severity = "high"
                        note = "Subtask checklist violated 1..6 items or 1..120 chars per step."
                    else:
                        err_type = "json_parse_error"
                        severity = "high"
                        note = "Failed DevFlow TaskBreakdownValidator strict constraints."
                elif rec["self_bleu"] > 0.55:
                    err_type = "high_redundancy"
                    severity = "medium"
                    note = f"Subtasks exhibit high intra-proposal redundancy (Self-BLEU={rec['self_bleu']:.2f})."

                if err_type is not None:
                    it = rec["item"]
                    gt = it.get("ground_truth") if isinstance(it.get("ground_truth"), dict) else {}
                    exp_preview = json.dumps(gt.get("subtasks", gt), ensure_ascii=False)[:450]
                    act_preview = (
                        json.dumps(rec["final_payload"], ensure_ascii=False)
                        if isinstance(rec["final_payload"], dict)
                        else str(rec["final_payload"] or "")
                    )[:450]
                    dev_errors.append(
                        {
                            "sample_id": str(it.get("id") or it.get("sample_id") or "unknown"),
                            "dataset_name": str(it.get("source") or it.get("dataset_name") or "tawos"),
                            "error_type": err_type,
                            "severity": severity,
                            "input_preview": rec["requirement"][:360],
                            "expected_output": exp_preview,
                            "actual_output": act_preview,
                            "validator_errors": f_eval["errors"],
                            "metrics_snapshot": {
                                "pass_at_1": rec["pass_at_1"],
                                "pass_at_2": rec["pass_at_2"],
                                "ifeval_inst_strict": round(rec["a1_strict"]["inst_accuracy"], 2),
                                "ifeval_inst_loose": round(rec["a1_loose"]["inst_accuracy"], 2),
                                "self_bleu": round(rec["self_bleu"], 4),
                                "geval_invest": round(inv, 2),
                            },
                            "diagnosis_note": note,
                        }
                    )

        denom = max(1, n_items)
        p1_pct = (sum(1 for r in per_item if r["pass_at_1"]) / denom) * 100.0
        p2_pct = (sum(1 for r in per_item if r["pass_at_2"]) / denom) * 100.0
        schema_pct = (sum(1 for r in per_item if r["schema_ok"]) / denom) * 100.0
        ifeval_ps = (sum(1 for r in per_item if r["a1_strict"]["passed_all"]) / denom) * 100.0
        ifeval_pl = (sum(1 for r in per_item if r["a1_loose"]["passed_all"]) / denom) * 100.0
        ifeval_is = float(np.mean([r["a1_strict"]["inst_accuracy"] for r in per_item])) if n_items else 0.0
        ifeval_il = float(np.mean([r["a1_loose"]["inst_accuracy"] for r in per_item])) if n_items else 0.0
        sb_mean = float(np.mean([r["self_bleu"] for r in per_item])) if n_items else 0.0
        inv_mean = float(np.mean(invest_vals)) if n_items else 1.0
        wasted_pct = (
            min(100.0, (trial_wasted_tok / trial_total_tokens) * 100.0)
            if trial_total_tokens > 0
            else 0.0
        )
        p95_t = compute_p95_latency(trial_latencies)
        c1k_t = compute_cost_per_1k(trial_cost_sum, n_items)

        trial_p1.append(p1_pct)
        trial_p2.append(p2_pct)
        trial_schema.append(schema_pct)
        trial_ifeval_ps.append(ifeval_ps)
        trial_ifeval_pl.append(ifeval_pl)
        trial_ifeval_is.append(ifeval_is)
        trial_ifeval_il.append(ifeval_il)
        trial_self_bleu.append(sb_mean)
        trial_invest.append(inv_mean)
        trial_wasted.append(wasted_pct)
        trial_p95.append(p95_t)
        trial_cost_1k.append(c1k_t)
        ranking_trials.append(
            compute_task_breakdown_composite(
                pass_at_1=p1_pct,
                pass_at_2=p2_pct,
                json_schema_compliance=schema_pct,
                ifeval_inst_strict=ifeval_is,
                self_bleu_score=sb_mean,
                geval_invest=inv_mean,
                wasted_token_rate=wasted_pct,
            )
        )

    metrics = {
        "pass_at_1": make_metric_stat("pass_at_1", "Strict Pass@1", trial_p1, "%", True, 2),
        "pass_at_2": make_metric_stat("pass_at_2", "Repair Pass@2", trial_p2, "%", True, 2),
        "json_schema_compliance": make_metric_stat("json_schema_compliance", "JSON Schema Compliance", trial_schema, "%", True, 2),
        "ifeval_prompt_strict": make_metric_stat("ifeval_prompt_strict", "IFEval Prompt Strict", trial_ifeval_ps, "%", True, 2),
        "ifeval_prompt_loose": make_metric_stat("ifeval_prompt_loose", "IFEval Prompt Loose", trial_ifeval_pl, "%", True, 2),
        "ifeval_inst_strict": make_metric_stat("ifeval_inst_strict", "IFEval Instruction Strict", trial_ifeval_is, "%", True, 2),
        "ifeval_inst_loose": make_metric_stat("ifeval_inst_loose", "IFEval Instruction Loose", trial_ifeval_il, "%", True, 2),
        "self_bleu": make_metric_stat("self_bleu", "Intra-Proposal Self-BLEU", trial_self_bleu, "score", False, 4),
        "geval_invest": make_metric_stat("geval_invest", "G-Eval QUS/INVEST (1-5)", trial_invest, "score", True, 2),
        "wasted_token_rate": make_metric_stat("wasted_token_rate", "Wasted Token Rate", trial_wasted, "%", False, 2),
        "p95_latency_ms": make_metric_stat("p95_latency_ms", "p95 Latency", trial_p95, "ms", False, 2),
        "cost_per_1k_usd": make_metric_stat("cost_per_1k_usd", "Cost / 1K Calls", trial_cost_1k, "USD", False, 4),
    }

    overall_p95 = compute_p95_latency(all_latencies)
    overall_cost_1k = compute_cost_per_1k(total_cost_usd, n_items * max(1, int(trials)))
    total_all_tokens = total_prompt_tokens + total_completion_tokens
    wasted_frac = (
        min(1.0, total_wasted_tokens / total_all_tokens)
        if total_all_tokens > 0
        else 0.0
    )

    return build_eval_result(
        category=CATEGORY,
        split=split,
        trials=max(1, int(trials)),
        seed=seed,
        sample_count=n_items,
        ranking_trials=ranking_trials,
        metrics=metrics,
        p95_latency_ms=overall_p95,
        cost_per_1k_usd=overall_cost_1k,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        wasted_token_rate=wasted_frac,
        dev_error_samples=dev_errors,
    )
