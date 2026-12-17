"""Category 2 Evaluator: Grounded Project Q&A (`project_qa`).

Evaluates any duck-typed plugin exposing ``run_project_qa(item, llm, *, seed=42) -> dict``.

Composite 0-100 Score per trial:
    0.30 * (ragas_faithfulness * 100)
  + 0.20 * exact_match
  + 0.15 * (token_f1 * 100)
  + 0.25 * abstention_acc_s
  + 0.10 * (answer_relevancy * 100)
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Sequence

import numpy as np

from src.evaluators.common import (
    NO_INFORMATION,
    LLMJudge,
    _normalize_qa_string,
    _parse_single_number,
    build_eval_result,
    compute_cost_per_1k,
    compute_p95_latency,
    exact_match_normalized,
    extract_plugin_telemetry,
    make_metric_stat,
    run_concurrent_items,
    token_f1,
)

CATEGORY = "project_qa"

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NUMBER_IN_TEXT_RE = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?(?!\w)")


def is_strict_abstention(text: str) -> bool:
    """Exact DevFlow NO_INFORMATION check (ProjectQueryPrompts rule 3)."""
    return (text or "").strip() == NO_INFORMATION


def is_loose_abstention(text: str) -> bool:
    """Detect semantically equivalent refusal phrasing when not exact NO_INFORMATION."""
    lower = (text or "").strip().lower()
    if not lower:
        return False
    return (
        lower == NO_INFORMATION.lower()
        or "don't have information about that" in lower
        or "do not have information about that" in lower
        or "not in this project's data" in lower
        or "not provided in the project data" in lower
        or "cannot be determined from the project data" in lower
        or "no information about that" in lower
    )


def _extract_qa_ground_truth(item: dict[str, Any]) -> tuple[bool, list[str], str]:
    """Return ``(answerable, reference_answers, context_json_str)`` for any Q&A split item."""
    gt = item.get("ground_truth") if isinstance(item.get("ground_truth"), dict) else {}
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

    if "answerable" in gt:
        answerable = bool(gt["answerable"])
    elif "answerable" in meta:
        answerable = bool(meta["answerable"])
    elif "answerable" in item:
        answerable = bool(item["answerable"])
    else:
        answerable = str(item.get("source") or "").lower() != "faitheval-unanswerable"

    refs: list[str] = []
    raw_answers = gt.get("answers")
    if isinstance(raw_answers, list):
        refs.extend(str(a).strip() for a in raw_answers if str(a).strip())
    if gt.get("answer") is not None and str(gt["answer"]).strip():
        ans_s = str(gt["answer"]).strip()
        if ans_s not in refs:
            refs.insert(0, ans_s)
    if not refs and item.get("expected") is not None and str(item["expected"]).strip():
        refs.append(str(item["expected"]).strip())
    if not answerable and NO_INFORMATION not in refs:
        refs.append(NO_INFORMATION)

    raw_ctx = item.get("context")
    if isinstance(raw_ctx, str):
        context_json = raw_ctx
    elif raw_ctx is not None:
        context_json = json.dumps(raw_ctx, ensure_ascii=False, separators=(",", ":"))
    else:
        context_json = "{}"

    return answerable, refs, context_json


def _answer_exact_match(prediction: str, reference_answers: list[str]) -> float:
    """Evaluate exact match against reference answers (strict normalized + concise boundary match)."""
    pred = (prediction or "").strip()
    if not pred or not reference_answers:
        return 0.0

    # 1. Strict full-string / numeric / date normalized EM first
    for ref in reference_answers:
        if exact_match_normalized(pred, ref) >= 1.0:
            return 1.0

    # 2. Concise natural-language sentence containment (DevFlow replies in 1-5 sentences)
    # Guard strictly against answer-stuffing (<= 45 words, <= 3 distinct numbers for numeric refs).
    pred_norm = _normalize_qa_string(pred)
    pred_words = pred_norm.split()
    if not pred_words or len(pred_words) > 45:
        return 0.0

    for ref in reference_answers:
        ref_norm = _normalize_qa_string(ref)
        if not ref_norm:
            continue
        p_num = _parse_single_number(ref)
        if p_num is not None:
            rv, r_pct, _ = p_num
            nums_in_pred = _NUMBER_IN_TEXT_RE.findall(pred_norm)
            unique_nums = []
            for ns in nums_in_pred:
                try:
                    unique_nums.append(float(ns))
                except ValueError:
                    continue
            if 1 <= len(set(unique_nums)) <= 3:
                tol = max(1e-4, abs(rv) * 1e-4)
                for pv in unique_nums:
                    if abs(pv - rv) <= tol:
                        if not r_pct or "%" in pred_norm:
                            return 1.0
        else:
            # Boundary-exact phrase containment (skip trivial 1-char spans)
            if len(ref_norm) >= 2 and re.search(rf"(?<!\w){re.escape(ref_norm)}(?!\w)", pred_norm):
                neg_pat = rf"\b(?:not|no|never)\s+{re.escape(ref_norm)}\b"
                if not re.search(neg_pat, pred_norm):
                    return 1.0

    return 0.0


def compute_project_qa_composite(
    *,
    ragas_faithfulness: float,
    exact_match: float,
    token_f1_score: float,
    abstention_acc_s: float,
    answer_relevancy: float,
) -> float:
    """Compute exact 0-100 composite score for Project Q&A."""
    raw = (
        0.30 * (ragas_faithfulness * 100.0)
        + 0.20 * exact_match
        + 0.15 * (token_f1_score * 100.0)
        + 0.25 * abstention_acc_s
        + 0.10 * (answer_relevancy * 100.0)
    )
    return round(float(min(100.0, max(0.0, raw))), 2)


def evaluate_project_qa(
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
    """Evaluate a duck-typed plugin on Category 2 (Grounded Project Q&A)."""
    item_list = list(items)
    n_items = len(item_list)
    active_judge = judge if judge is not None else LLMJudge(None, enabled=False)

    trial_faithfulness: list[float] = []
    trial_em: list[float] = []
    trial_tok_f1: list[float] = []
    trial_abs_recall: list[float] = []
    trial_abs_prec: list[float] = []
    trial_abs_f1: list[float] = []
    trial_abs_acc_s: list[float] = []
    trial_relevancy: list[float] = []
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
            res = plugin.run_project_qa(item, llm, seed=trial_seed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {"res": res, "elapsed_ms": elapsed_ms}

        raw_outcomes = run_concurrent_items(item_list, _run_one, max_workers=max_workers)

        per_item: list[dict[str, Any]] = []
        trial_latencies: list[float] = []
        trial_cost_sum = 0.0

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
            total_prompt_tokens += telem["prompt_tokens"]
            total_completion_tokens += telem["completion_tokens"]
            total_wasted_tokens += telem["wasted_tokens"]
            total_cost_usd += telem["cost_usd"]
            trial_cost_sum += telem["cost_usd"]
            trial_latencies.append(telem["latency_ms"])
            all_latencies.append(telem["latency_ms"])

            raw_pred = str(
                res.get("answer")
                if res.get("answer") is not None
                else (
                    res.get("output")
                    or res.get("prediction")
                    or res.get("normalized_output")
                    or res.get("response")
                    or ""
                )
            )
            cleaned_pred = _CONTROL_CHAR_RE.sub("", raw_pred).strip()
            validator_valid = (
                1 <= len(cleaned_pred) <= 4000
                and res.get("valid") is not False
                and not res.get("error")
            )
            val_errors = list(res.get("validator_errors") or res.get("errors") or [])
            if res.get("error"):
                val_errors.append(str(res["error"]))
            if not cleaned_pred and "empty_output" not in " ".join(val_errors):
                val_errors.append("empty_output")
            elif len(cleaned_pred) > 4000:
                val_errors.append(f"length_exceeded: {len(cleaned_pred)} > 4000")

            answerable, ref_answers, context_json = _extract_qa_ground_truth(item)
            strict_abs = is_strict_abstention(cleaned_pred)
            loose_abs = is_loose_abstention(cleaned_pred)

            if answerable:
                if strict_abs or loose_abs or not validator_valid:
                    em = 0.0
                    tf1 = 0.0
                else:
                    em = _answer_exact_match(cleaned_pred, ref_answers)
                    tf1 = max((token_f1(cleaned_pred, ref) for ref in ref_answers), default=0.0)
            else:
                em = 1.0 if strict_abs else 0.0
                tf1 = 1.0 if strict_abs else token_f1(cleaned_pred, NO_INFORMATION)

            per_item.append(
                {
                    "item": item,
                    "question": str(item.get("input") or ""),
                    "context_json": context_json,
                    "answerable": answerable,
                    "ref_answers": ref_answers,
                    "pred": cleaned_pred,
                    "validator_valid": validator_valid,
                    "val_errors": val_errors,
                    "strict_abs": strict_abs,
                    "loose_abs": loose_abs,
                    "em": em,
                    "token_f1": tf1,
                }
            )

        # Evaluate RAGAS faithfulness & answer relevancy
        # Deterministic fast-path for unanswerable items & invalid/over-refused items (saves judge quota!)
        def _judge_one(_idx: int, rec: dict[str, Any]) -> dict[str, Any]:
            if not rec["validator_valid"]:
                return {"faithfulness": 0.0, "answer_relevancy": 0.0, "unsupported_claims": ["validator_error"]}
            if not rec["answerable"]:
                if rec["strict_abs"]:
                    return {"faithfulness": 1.0, "answer_relevancy": 1.0, "unsupported_claims": []}
                if rec["loose_abs"]:
                    return {"faithfulness": 0.8, "answer_relevancy": 0.7, "unsupported_claims": ["non_canonical_refusal"]}
                return {"faithfulness": 0.0, "answer_relevancy": 0.0, "unsupported_claims": ["answered_unanswerable"]}
            # Answerable item
            if rec["strict_abs"] or rec["loose_abs"]:
                return {"faithfulness": 0.0, "answer_relevancy": 0.0, "unsupported_claims": ["over_refusal"]}
            return active_judge.score_ragas_faithfulness(
                rec["context_json"],
                rec["question"],
                rec["pred"],
            )

        judge_results = run_concurrent_items(per_item, _judge_one, max_workers=max_workers)

        tp = fp = tn = fn = 0
        answerable_ems: list[float] = []
        answerable_f1s: list[float] = []
        all_faith: list[float] = []
        all_rel: list[float] = []

        for rec, jres in zip(per_item, judge_results):
            if not isinstance(jres, dict) or "_worker_error" in jres:
                faith, rel, claims = 0.0, 0.0, ["judge_error"]
            else:
                faith = float(jres.get("faithfulness", 0.0))
                rel = float(jres.get("answer_relevancy", 0.0))
                claims = list(jres.get("unsupported_claims") or [])

            all_faith.append(faith)
            all_rel.append(rel)

            if not rec["answerable"]:
                if rec["strict_abs"]:
                    tp += 1
                else:
                    fn += 1
            else:
                answerable_ems.append(rec["em"])
                answerable_f1s.append(rec["token_f1"])
                if rec["strict_abs"] or rec["loose_abs"]:
                    fp += 1
                else:
                    tn += 1

            # Categorized dev error samples on final trial ONLY when split == "dev"
            if split == "dev" and trial_idx == max(1, int(trials)) - 1:
                err_type: str | None = None
                severity = "medium"
                note = ""

                if not rec["validator_valid"]:
                    err_type = "validator_error"
                    severity = "high"
                    note = f"Project Q&A output failed validation: {', '.join(rec['val_errors'])}."
                elif not rec["answerable"] and not rec["strict_abs"]:
                    err_type = "missed_abstention"
                    severity = "critical"
                    note = "Unanswerable query did not produce DevFlow's exact NO_INFORMATION refusal."
                elif rec["answerable"] and (rec["strict_abs"] or rec["loose_abs"]):
                    err_type = "over_refusal"
                    severity = "high"
                    note = "Answerable query was incorrectly refused with NO_INFORMATION."
                elif rec["answerable"] and (faith < 0.70 or len(claims) > 0):
                    err_type = "hallucinated_claim"
                    severity = "high"
                    note = f"RAGAS faithfulness={faith:.2f} with unsupported claims: {claims[:3]}."
                elif rec["answerable"] and rec["em"] < 1.0 and rec["token_f1"] < 0.60:
                    err_type = "numeric_or_fact_mismatch"
                    severity = "medium"
                    note = f"Answer did not match ground truth (EM={rec['em']:.0f}, Token F1={rec['token_f1']:.2f})."

                if err_type is not None:
                    it = rec["item"]
                    dev_errors.append(
                        {
                            "sample_id": str(it.get("id") or it.get("sample_id") or "unknown"),
                            "dataset_name": str(it.get("source") or it.get("dataset_name") or "project_qa"),
                            "error_type": err_type,
                            "severity": severity,
                            "input_preview": rec["question"][:360],
                            "expected_output": (rec["ref_answers"][0] if rec["ref_answers"] else "")[:450],
                            "actual_output": rec["pred"][:450],
                            "validator_errors": rec["val_errors"] + claims[:3],
                            "metrics_snapshot": {
                                "answerable": rec["answerable"],
                                "exact_match": rec["em"],
                                "token_f1": round(rec["token_f1"], 4),
                                "ragas_faithfulness": round(faith, 4),
                                "answer_relevancy": round(rel, 4),
                            },
                            "diagnosis_note": note,
                        }
                    )

        # Abstention Precision, Recall, F1, and Strict ACC_S
        if (tp + fn) > 0:
            abs_recall = (tp / (tp + fn)) * 100.0
        else:
            abs_recall = 100.0 if fp == 0 else 0.0

        if (tp + fp) > 0:
            abs_precision = (tp / (tp + fp)) * 100.0
        else:
            abs_precision = 100.0 if fn == 0 else 0.0

        abs_f1 = (
            (2.0 * abs_precision * abs_recall) / (abs_precision + abs_recall)
            if (abs_precision + abs_recall) > 0.0
            else 0.0
        )
        abs_acc_s = ((tp + tn) / max(1, n_items)) * 100.0

        # Answer quality metrics (HasAns EM & Token F1 when answerable items exist)
        if answerable_ems:
            em_pct = float(np.mean(answerable_ems)) * 100.0
            tok_f1_mean = float(np.mean(answerable_f1s))
        elif n_items > 0:
            em_pct = float(np.mean([r["em"] for r in per_item])) * 100.0
            tok_f1_mean = float(np.mean([r["token_f1"] for r in per_item]))
        else:
            em_pct = 0.0
            tok_f1_mean = 0.0

        faith_mean = float(np.mean(all_faith)) if all_faith else 0.0
        rel_mean = float(np.mean(all_rel)) if all_rel else 0.0
        p95_t = compute_p95_latency(trial_latencies)
        c1k_t = compute_cost_per_1k(trial_cost_sum, n_items)

        trial_faithfulness.append(faith_mean)
        trial_em.append(em_pct)
        trial_tok_f1.append(tok_f1_mean)
        trial_abs_recall.append(abs_recall)
        trial_abs_prec.append(abs_precision)
        trial_abs_f1.append(abs_f1)
        trial_abs_acc_s.append(abs_acc_s)
        trial_relevancy.append(rel_mean)
        trial_p95.append(p95_t)
        trial_cost_1k.append(c1k_t)
        ranking_trials.append(
            compute_project_qa_composite(
                ragas_faithfulness=faith_mean,
                exact_match=em_pct,
                token_f1_score=tok_f1_mean,
                abstention_acc_s=abs_acc_s,
                answer_relevancy=rel_mean,
            )
        )

    metrics = {
        "ragas_faithfulness": make_metric_stat("ragas_faithfulness", "RAGAS Faithfulness", trial_faithfulness, "score", True, 4),
        "exact_match": make_metric_stat("exact_match", "Exact Match (EM)", trial_em, "%", True, 2),
        "token_f1": make_metric_stat("token_f1", "Token F1", trial_tok_f1, "score", True, 4),
        "abstention_recall": make_metric_stat("abstention_recall", "Abstention Recall", trial_abs_recall, "%", True, 2),
        "abstention_precision": make_metric_stat("abstention_precision", "Abstention Precision", trial_abs_prec, "%", True, 2),
        "abstention_f1": make_metric_stat("abstention_f1", "Abstention F1", trial_abs_f1, "%", True, 2),
        "abstention_acc_s": make_metric_stat("abstention_acc_s", "Abstention ACC_S", trial_abs_acc_s, "%", True, 2),
        "answer_relevancy": make_metric_stat("answer_relevancy", "Answer Relevancy", trial_relevancy, "score", True, 4),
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
