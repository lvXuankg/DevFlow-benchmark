"""Category 1 Evaluator: CI Failure Log Summarization (`ci_summary`).

Evaluates any duck-typed plugin exposing ``run_ci_summary(item, llm, *, seed=42) -> dict``.

Composite 0-100 Score per trial:
    0.20 * format_pass_at_1
  + 0.15 * (100 - fallback_rate)
  + 0.15 * (rouge_l * 100)
  + 0.15 * (bertscore_f1 * 100)
  + 0.15 * (diagnosis_score_v1_1 * 100)
  + 0.20 * (((g_eval - 1.0) / 4.0) * 100)
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Sequence

import numpy as np

from src.evaluators.common import (
    FALLBACK_SUMMARY,
    STOPWORDS,
    LLMJudge,
    build_eval_result,
    compute_cost_per_1k,
    compute_p95_latency,
    extract_plugin_telemetry,
    make_metric_stat,
    rouge_l_f1,
    run_concurrent_items,
    semantic_bertscore_f1,
    token_f1,
)

CATEGORY = "ci_summary"

_FILE_PATH_RE = re.compile(
    r"(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,8}|\b[\w.-]+\.(?:py|java|kt|ts|tsx|js|jsx|rs|go|rb|c|cpp|h|yml|yaml|json|toml|xml|sh|gradle)\b"
)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.-]{2,}\b")
_ERROR_TOKEN_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9_]*(?:Error|Exception|Failure)|TS\d{4,5}|CS\d{4}|E\d{4}|"
    r"ENOENT|EACCES|EPERM|ECONNREFUSED|ETIMEDOUT|ERESOLVE|OOM|SIGSEGV|exit code \d+)\b"
)


def _extract_bullets(raw_output: str) -> list[str]:
    bullets: list[str] = []
    for raw_line in (raw_output or "").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("- "):
            bullets.append(stripped)
        elif stripped.startswith("* "):
            bullets.append("- " + stripped[2:])
    return bullets


def _validate_ci_summary_format(
    raw_output: str,
    *,
    max_words: int = 100,
    count_bullet_markers: bool = False,
) -> dict[str, Any]:
    """Validate 3-bullet <100-word contract and report structured diagnostic reasons."""
    text = (raw_output or "").strip()
    if not text:
        return {
            "valid": False,
            "bullet_count": 0,
            "word_count": 0,
            "errors": ["empty_output"],
        }

    bullets = _extract_bullets(text)
    errors: list[str] = []
    if len(bullets) != 3:
        errors.append(f"bullet_count_mismatch: expected 3 bullets, got {len(bullets)}")

    normalized = "\n".join(bullets)
    if count_bullet_markers:
        words = re.split(r"\s+", normalized.strip()) if normalized.strip() else []
    else:
        content_only = "\n".join(b[2:].strip() for b in bullets)
        words = re.split(r"\s+", content_only.strip()) if content_only.strip() else []

    word_count = len(words)
    if word_count > max_words:
        errors.append(f"word_count_overflow: {word_count} words exceeds max {max_words}")

    return {
        "valid": len(errors) == 0,
        "bullet_count": len(bullets),
        "word_count": word_count,
        "errors": errors,
        "bullets": bullets,
    }


def _salient_keywords(text: str) -> set[str]:
    if not text:
        return set()
    tokens = re.findall(r"[a-z0-9_.-]+", text.lower())
    out: set[str] = set()
    for tok in tokens:
        cleaned = tok.strip("._-")
        if len(cleaned) >= 3 and cleaned not in STOPWORDS and not cleaned.isdigit():
            out.add(cleaned)
    return out


def _extract_reference_summary(item: dict[str, Any]) -> str:
    gt = item.get("ground_truth")
    if isinstance(gt, dict):
        if gt.get("reference_summary"):
            return str(gt["reference_summary"])
        parts = [
            str(gt.get("root_cause") or "").strip(),
            str(gt.get("failing_step_or_file") or "").strip(),
            str(gt.get("suggested_fix") or "").strip(),
        ]
        if any(parts):
            return "\n".join(f"- {p}" for p in parts if p)
        if gt.get("diff_or_explanation"):
            return str(gt["diff_or_explanation"])
    elif isinstance(gt, str) and gt.strip():
        return gt.strip()

    if item.get("expected"):
        return str(item["expected"])
    return ""


def _extract_log_excerpt(raw_log: str, max_chars: int = 2400) -> str:
    """Select an informative error-centered excerpt for LLM-Judge grading."""
    if not raw_log:
        return ""
    if len(raw_log) <= max_chars:
        return raw_log
    lines = raw_log.splitlines()
    err_re = re.compile(
        r"(?i)\b(error|fatal|exception|failed|failure|assertionerror|traceback|eresolve|panic)\b"
    )
    err_idxs = [i for i, ln in enumerate(lines) if err_re.search(ln)]
    if err_idxs:
        start = max(0, err_idxs[0] - 8)
        end = min(len(lines), err_idxs[-1] + 12)
        window = "\n".join(lines[start:end])
        if len(window) <= max_chars:
            return window
        half = (max_chars - 24) // 2
        return f"{window[:half]}\n... [excerpt] ...\n{window[-half:]}"
    half = (max_chars - 24) // 2
    return f"{raw_log[:half]}\n... [excerpt] ...\n{raw_log[-half:]}"


def compute_diagnosis_score_v1_1(prediction: str, item: dict[str, Any]) -> float:
    """Compute LogDx-CI inspired ``diagnosis_score_v1_1`` in [0.0, 1.0].

    Combines three grounded diagnostic dimensions:
      - 0.40 Root-cause keyword / required-signal recall (penalizing ``must_not_claim``)
      - 0.35 Failing file / test / build-step extraction match
      - 0.25 Suggested fix alignment against reference fix / changed files
    """
    pred_clean = (prediction or "").strip()
    if not pred_clean or pred_clean == FALLBACK_SUMMARY.strip():
        return 0.0

    pred_lower = pred_clean.lower()
    pred_bullets = _extract_bullets(pred_clean)
    bullet_1 = pred_bullets[0] if len(pred_bullets) >= 1 else pred_clean
    bullet_2 = pred_bullets[1] if len(pred_bullets) >= 2 else pred_clean
    bullet_3 = pred_bullets[2] if len(pred_bullets) >= 3 else pred_clean

    gt = item.get("ground_truth") if isinstance(item.get("ground_truth"), dict) else {}
    ctx = item.get("context") if isinstance(item.get("context"), dict) else {}
    ref_summary = _extract_reference_summary(item)
    ref_bullets = _extract_bullets(ref_summary)

    # --- Component A: Root-cause keyword / entity recall (weight 0.40) ---
    root_cause_ref = str(gt.get("root_cause") or (ref_bullets[0] if len(ref_bullets) >= 1 else ref_summary))
    expected_diag = gt.get("expected_diagnosis") if isinstance(gt.get("expected_diagnosis"), dict) else {}
    must_mention = [str(s).strip() for s in (expected_diag.get("must_mention") or []) if str(s).strip()]
    must_not_claim = [str(s).strip() for s in (expected_diag.get("must_not_claim") or []) if str(s).strip()]
    required_signals = [str(s).strip() for s in (gt.get("required_signals") or []) if str(s).strip()]

    signal_phrases = must_mention + required_signals
    if signal_phrases:
        hits = 0.0
        for sig in signal_phrases:
            sig_low = sig.lower()
            if sig_low in pred_lower:
                hits += 1.0
            else:
                sig_kw = _salient_keywords(sig)
                if sig_kw:
                    pred_kw = _salient_keywords(pred_clean)
                    hits += len(sig_kw & pred_kw) / len(sig_kw)
        rc_score = hits / len(signal_phrases)
    else:
        rc_keywords = _salient_keywords(root_cause_ref)
        rc_error_tokens = {m.group(0).lower() for m in _ERROR_TOKEN_RE.finditer(root_cause_ref)}
        pred_kw_all = _salient_keywords(pred_clean)
        pred_kw_b1 = _salient_keywords(bullet_1)
        if rc_keywords:
            recall_all = len(rc_keywords & pred_kw_all) / len(rc_keywords)
            recall_b1 = len(rc_keywords & pred_kw_b1) / len(rc_keywords)
            rc_score = 0.65 * recall_all + 0.35 * recall_b1
        else:
            rc_score = rouge_l_f1(bullet_1, root_cause_ref)
        if rc_error_tokens:
            err_hit = sum(1 for tok in rc_error_tokens if tok in pred_lower) / len(rc_error_tokens)
            rc_score = 0.70 * rc_score + 0.30 * err_hit

    if must_not_claim:
        violations = sum(1 for bad in must_not_claim if bad.lower() in pred_lower)
        if violations > 0:
            rc_score = max(0.0, rc_score - 0.25 * violations)

    # --- Component B: Failing file / test / step extraction match (weight 0.35) ---
    file_test_entities: list[str] = []
    step_job_entities: list[str] = []
    for key in ("relevant_files", "relevant_tests", "changed_files"):
        vals = gt.get(key)
        if isinstance(vals, list):
            file_test_entities.extend(str(v).strip() for v in vals if str(v).strip())
    for key in ("failing_steps",):
        vals = gt.get(key)
        if isinstance(vals, list):
            step_job_entities.extend(str(v).strip() for v in vals if str(v).strip())
    for key in ("step_names",):
        vals = ctx.get(key)
        if isinstance(vals, list):
            step_job_entities.extend(str(v).strip() for v in vals if str(v).strip())
    for key in ("job_name", "step_name"):
        val = ctx.get(key)
        if isinstance(val, str) and val.strip():
            step_job_entities.append(val.strip())

    failing_ref = str(
        gt.get("failing_step_or_file") or (ref_bullets[1] if len(ref_bullets) >= 2 else "")
    )
    for m in _FILE_PATH_RE.finditer(failing_ref):
        file_test_entities.append(m.group(0))

    def _score_entity_group(raw_entities: list[str]) -> float | None:
        dedup: list[str] = []
        seen: set[str] = set()
        for ent in raw_entities:
            low = ent.lower().strip()
            if low and low not in seen:
                seen.add(low)
                dedup.append(ent)
        if not dedup:
            return None
        matched = 0.0
        b2_lower = bullet_2.lower()
        pred_kw = _salient_keywords(pred_clean)
        for ent in dedup:
            ent_low = ent.lower()
            basename = os.path.basename(ent_low)
            stem = os.path.splitext(basename)[0] if "." in basename else basename
            if ent_low in pred_lower or (len(basename) >= 4 and basename in pred_lower):
                matched += 1.0 if (ent_low in b2_lower or basename in b2_lower) else 0.85
            elif len(stem) >= 4 and stem in pred_lower:
                matched += 0.75
            else:
                ent_kw = _salient_keywords(ent)
                if ent_kw:
                    matched += 0.65 * (len(ent_kw & pred_kw) / len(ent_kw))
        denom = min(len(dedup), 3)
        return min(1.0, matched / denom)

    ft_score = _score_entity_group(file_test_entities)
    sj_score = _score_entity_group(step_job_entities)

    if ft_score is not None and sj_score is not None:
        # Credit accurate file/test pinpointing without over-penalizing generic GHA step wrappers
        file_step_score = max(ft_score, 0.70 * ft_score + 0.30 * sj_score)
    elif ft_score is not None:
        file_step_score = ft_score
    elif sj_score is not None:
        file_step_score = sj_score
    elif failing_ref:
        ref_kw = _salient_keywords(failing_ref)
        file_step_score = (
            len(ref_kw & _salient_keywords(pred_clean)) / len(ref_kw)
            if ref_kw
            else rouge_l_f1(bullet_2, failing_ref)
        )
    else:
        file_step_score = rouge_l_f1(bullet_2, ref_summary)

    # --- Component C: Suggested fix alignment (weight 0.25) ---
    fix_ref = str(
        gt.get("suggested_fix") or (ref_bullets[2] if len(ref_bullets) >= 3 else ref_summary)
    )
    if fix_ref:
        fix_kw = _salient_keywords(fix_ref)
        pred_b3_kw = _salient_keywords(bullet_3)
        pred_all_kw = _salient_keywords(pred_clean)
        kw_recall = (
            (0.65 * len(fix_kw & pred_b3_kw) + 0.35 * len(fix_kw & pred_all_kw)) / len(fix_kw)
            if fix_kw
            else 0.0
        )
        lex_sim = max(rouge_l_f1(bullet_3, fix_ref), token_f1(bullet_3, fix_ref))
        fix_score = min(1.0, 0.55 * kw_recall + 0.45 * lex_sim)
    else:
        fix_score = 0.0

    score = 0.40 * rc_score + 0.35 * file_step_score + 0.25 * fix_score
    return float(min(1.0, max(0.0, score)))


def compute_ci_summary_composite(
    *,
    format_pass_at_1: float,
    fallback_rate: float,
    rouge_l: float,
    bertscore_f1: float,
    diagnosis_score_v1_1: float,
    g_eval: float,
) -> float:
    """Compute exact 0-100 composite score for CI Summary."""
    raw = (
        0.20 * format_pass_at_1
        + 0.15 * (100.0 - fallback_rate)
        + 0.15 * (rouge_l * 100.0)
        + 0.15 * (bertscore_f1 * 100.0)
        + 0.15 * (diagnosis_score_v1_1 * 100.0)
        + 0.20 * (((g_eval - 1.0) / 4.0) * 100.0)
    )
    return round(float(min(100.0, max(0.0, raw))), 2)


def evaluate_ci_summary(
    plugin: Any,
    items: Sequence[dict[str, Any]],
    llm: Any,
    *,
    embedder: Any | None = None,
    judge: LLMJudge | None = None,
    split: str = "dev",
    trials: int = 1,
    seed: int = 42,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate a duck-typed plugin on Category 1 (CI Failure Log Summarization)."""
    item_list = list(items)
    n_items = len(item_list)
    active_judge = judge if judge is not None else LLMJudge(None, enabled=False)

    trial_format_pass: list[float] = []
    trial_fallback: list[float] = []
    trial_rouge: list[float] = []
    trial_bert: list[float] = []
    trial_diag: list[float] = []
    trial_geval_corr: list[float] = []
    trial_geval_act: list[float] = []
    trial_geval: list[float] = []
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
            res = plugin.run_ci_summary(item, llm, seed=trial_seed)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {"res": res, "elapsed_ms": elapsed_ms}

        raw_outcomes = run_concurrent_items(item_list, _run_one, max_workers=max_workers)

        predictions: list[str] = []
        references: list[str] = []
        per_item_records: list[dict[str, Any]] = []
        trial_latencies: list[float] = []
        trial_cost_sum = 0.0

        for item, outcome in zip(item_list, raw_outcomes):
            if isinstance(outcome, dict) and "_worker_error" in outcome:
                res: dict[str, Any] = {
                    "output": FALLBACK_SUMMARY,
                    "fallback_triggered": True,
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

            final_output = str(
                res.get("output")
                or res.get("summary")
                or res.get("final_output")
                or res.get("normalized_output")
                or res.get("prediction")
                or ""
            )
            attempt_outputs = res.get("attempt_outputs")
            if isinstance(attempt_outputs, list) and attempt_outputs:
                attempt1_raw = str(attempt_outputs[0] or "")
            else:
                attempt1_raw = str(res.get("raw_output") if res.get("raw_output") is not None else final_output)

            is_fallback = (
                bool(
                    res.get("fallback_triggered")
                    or res.get("used_fallback")
                    or res.get("is_fallback")
                    or res.get("fallback")
                )
                or final_output.strip() == FALLBACK_SUMMARY.strip()
            )

            # Canonical structural validation of attempt 1
            a1_check = _validate_ci_summary_format(attempt1_raw, count_bullet_markers=False)
            plugin_rejected_a1 = (
                res.get("format_pass_at_1") is False
                or res.get("pass_at_1") is False
                or (int(res.get("attempts") or 1) == 1 and res.get("valid") is False)
            )
            error_text = str(res.get("error") or res.get("error_reason") or "")
            val_errors = list(res.get("validator_errors") or res.get("errors") or [])
            if error_text and error_text not in val_errors:
                val_errors.append(error_text)

            is_prompt_too_large = (
                "prompt_too_large" in error_text.lower()
                or "prompt_too_large" in str(res.get("fallback_reason") or "").lower()
                or any("prompt_too_large" in str(e).lower() for e in val_errors)
            )

            if is_prompt_too_large or (is_fallback and int(res.get("attempts") or 1) <= 1):
                format_passed_1 = False
            elif plugin_rejected_a1:
                format_passed_1 = False
            else:
                format_passed_1 = bool(a1_check["valid"] and attempt1_raw.strip() != FALLBACK_SUMMARY.strip())

            if not format_passed_1 and not is_fallback:
                # Track rejected attempt tokens if plugin didn't already report them
                if telem["wasted_tokens"] == 0:
                    total_wasted_tokens += telem["prompt_tokens"] + telem["completion_tokens"]

            ref_summary = _extract_reference_summary(item)
            predictions.append(final_output)
            references.append(ref_summary)

            rl = 0.0 if is_fallback else rouge_l_f1(final_output, ref_summary)
            diag = compute_diagnosis_score_v1_1(final_output, item)

            per_item_records.append(
                {
                    "item": item,
                    "final_output": final_output,
                    "attempt1_raw": attempt1_raw,
                    "ref_summary": ref_summary,
                    "is_fallback": is_fallback,
                    "is_prompt_too_large": is_prompt_too_large,
                    "format_passed_1": format_passed_1,
                    "a1_check": a1_check,
                    "val_errors": val_errors,
                    "rouge_l": rl,
                    "diagnosis": diag,
                }
            )

        # Batch BERTScore computation via arena-embed (or offline TF-IDF fallback)
        bert_scores = semantic_bertscore_f1(predictions, references, embedder=embedder)
        # Zero out fallback summaries cleanly so boilerplate never gets free semantic credit
        for idx, rec in enumerate(per_item_records):
            rec["bertscore_f1"] = 0.0 if rec["is_fallback"] else float(bert_scores[idx])

        # Concurrent G-Eval scoring via LLMJudge (cached on disk)
        def _judge_one(_idx: int, rec: dict[str, Any]) -> dict[str, Any]:
            if rec["is_fallback"]:
                return {"correctness": 1.0, "actionability": 1.0, "rationale": "Fallback triggered."}
            raw_log = str(rec["item"].get("input") or "")
            return active_judge.score_ci_summary(
                _extract_log_excerpt(raw_log),
                rec["ref_summary"],
                rec["final_output"],
            )

        judge_outputs = run_concurrent_items(per_item_records, _judge_one, max_workers=max_workers)

        corr_vals: list[float] = []
        act_vals: list[float] = []
        geval_vals: list[float] = []
        for rec, jout in zip(per_item_records, judge_outputs):
            if not isinstance(jout, dict) or "_worker_error" in jout:
                corr, act = 1.0, 1.0
            else:
                corr = float(jout.get("correctness", 1.0))
                act = float(jout.get("actionability", 1.0))
            mean_g = 0.5 * (corr + act)
            rec["geval_correctness"] = corr
            rec["geval_actionability"] = act
            rec["g_eval"] = mean_g
            corr_vals.append(corr)
            act_vals.append(act)
            geval_vals.append(mean_g)

            # Collect categorized dev error samples on final trial ONLY when split == "dev"
            if split == "dev" and trial_idx == max(1, int(trials)) - 1:
                err_type: str | None = None
                severity = "medium"
                note = ""
                a1_errs = " ".join(rec["a1_check"]["errors"] + [str(e) for e in rec["val_errors"]]).lower()

                if rec["is_prompt_too_large"]:
                    err_type = "prompt_too_large"
                    severity = "critical"
                    note = "Sanitized log exceeded DevFlow 16,000-char gateway prompt budget and triggered fallback."
                elif "bullet_count" in a1_errs or (not rec["format_passed_1"] and rec["a1_check"]["bullet_count"] != 3):
                    err_type = "bullet_count_mismatch"
                    severity = "high"
                    note = f"Expected exactly 3 markdown bullets, got {rec['a1_check']['bullet_count']}."
                elif "word_count" in a1_errs or "word_limit" in a1_errs:
                    err_type = "word_count_overflow"
                    severity = "high"
                    note = f"Summary exceeded 100-word limit ({rec['a1_check']['word_count']} words)."
                elif rec["is_fallback"]:
                    err_type = "fallback_triggered"
                    severity = "high"
                    note = "Pipeline returned permanent FALLBACK_SUMMARY instead of a valid diagnosis."
                elif rec["diagnosis"] < 0.40 or mean_g < 3.0:
                    err_type = "low_diagnosis_quality"
                    severity = "medium"
                    note = (
                        f"Summary passed format checks but had weak root-cause/fix quality "
                        f"(diagnosis={rec['diagnosis']:.2f}, g_eval={mean_g:.2f})."
                    )

                if err_type is not None:
                    it = rec["item"]
                    dev_errors.append(
                        {
                            "sample_id": str(it.get("id") or it.get("sample_id") or "unknown"),
                            "dataset_name": str(it.get("source") or it.get("dataset_name") or "ci_summary"),
                            "error_type": err_type,
                            "severity": severity,
                            "input_preview": str(it.get("input") or "")[:360],
                            "expected_output": rec["ref_summary"][:450],
                            "actual_output": rec["final_output"][:450],
                            "validator_errors": rec["val_errors"] or rec["a1_check"]["errors"],
                            "metrics_snapshot": {
                                "rouge_l": round(rec["rouge_l"], 4),
                                "bertscore_f1": round(rec["bertscore_f1"], 4),
                                "diagnosis_score_v1_1": round(rec["diagnosis"], 4),
                                "g_eval": round(mean_g, 2),
                            },
                            "diagnosis_note": note,
                        }
                    )

        denom = max(1, n_items)
        fp1 = (sum(1 for r in per_item_records if r["format_passed_1"]) / denom) * 100.0
        fb = (sum(1 for r in per_item_records if r["is_fallback"]) / denom) * 100.0
        rl_mean = float(np.mean([r["rouge_l"] for r in per_item_records])) if n_items else 0.0
        bs_mean = float(np.mean([r["bertscore_f1"] for r in per_item_records])) if n_items else 0.0
        dg_mean = float(np.mean([r["diagnosis"] for r in per_item_records])) if n_items else 0.0
        gc_mean = float(np.mean(corr_vals)) if n_items else 1.0
        ga_mean = float(np.mean(act_vals)) if n_items else 1.0
        ge_mean = float(np.mean(geval_vals)) if n_items else 1.0
        p95_t = compute_p95_latency(trial_latencies)
        c1k_t = compute_cost_per_1k(trial_cost_sum, n_items)

        trial_format_pass.append(fp1)
        trial_fallback.append(fb)
        trial_rouge.append(rl_mean)
        trial_bert.append(bs_mean)
        trial_diag.append(dg_mean)
        trial_geval_corr.append(gc_mean)
        trial_geval_act.append(ga_mean)
        trial_geval.append(ge_mean)
        trial_p95.append(p95_t)
        trial_cost_1k.append(c1k_t)
        ranking_trials.append(
            compute_ci_summary_composite(
                format_pass_at_1=fp1,
                fallback_rate=fb,
                rouge_l=rl_mean,
                bertscore_f1=bs_mean,
                diagnosis_score_v1_1=dg_mean,
                g_eval=ge_mean,
            )
        )

    metrics = {
        "format_pass_at_1": make_metric_stat("format_pass_at_1", "Format Pass@1", trial_format_pass, "%", True, 2),
        "fallback_rate": make_metric_stat("fallback_rate", "Fallback Rate", trial_fallback, "%", False, 2),
        "rouge_l": make_metric_stat("rouge_l", "ROUGE-L", trial_rouge, "score", True, 4),
        "bertscore_f1": make_metric_stat("bertscore_f1", "BERTScore F1", trial_bert, "score", True, 4),
        "diagnosis_score_v1_1": make_metric_stat("diagnosis_score_v1_1", "Diagnosis Score v1.1", trial_diag, "score", True, 4),
        "geval_correctness": make_metric_stat("geval_correctness", "G-Eval Correctness (1-5)", trial_geval_corr, "score", True, 2),
        "geval_actionability": make_metric_stat("geval_actionability", "G-Eval Actionability (1-5)", trial_geval_act, "score", True, 2),
        "g_eval": make_metric_stat("g_eval", "G-Eval Quality (1-5)", trial_geval, "score", True, 2),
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
