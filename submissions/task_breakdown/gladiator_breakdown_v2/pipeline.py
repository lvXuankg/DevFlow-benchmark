"""Gladiator Breakdown v2 — Validator-Feedback Self-Refine Retry (Self-Refine / CRITIC).

Implements Track C v2 (`T-081`, Madaan et al. Self-Refine NeurIPS '23, Gou et al. CRITIC ICLR '24):
- Keeps v1's defense-in-depth Native Structured Outputs (`response_format: json_schema` strict)
  with `reasoning_effort="medium"` and `temperature=0.1` for initial draft generation.
- Replaces blind retry with a 2-tier **Validator-Feedback Self-Refine Retry**:
  1. **Hard Contract Diagnostics (`TaskBreakdownValidator`)**: computes exact JSON paths,
     actual lengths/counts, and exact delta needed (`trim >= N chars`, `add/remove K subtasks`,
     `remove markdown fences`, etc.).
  2. **Deterministic QUS/INVEST & Redundancy Critic**: verifies 4-gram intra-proposal Self-BLEU
     (`< 0.20`), duplicate/near-duplicate checklist steps across sibling subtasks, DevFlow's
     prompt-only `1..3 sentences` constraint, description depth/acceptability, verification step
     presence, and waterfall phase-only anti-patterns.
- Executes targeted surgical repair via `cx/gpt-6.1-terra` (`reasoning_effort="low"`) passing
  the previous draft + exact itemized violations, with guaranteed safe fallback to any already
  hard-valid attempt-1 draft so Pass@1/Pass@2/JSON Schema Compliance never regress.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from typing import Any

from submissions.base import TaskBreakdownPipeline
from submissions.baseline_v0.plugin import (
    PromptTooLargeError,
    TaskBreakdownValidator,
    check_gateway_prompt_budget,
)

DEFAULT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "minItems": 3,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1, "maxLength": 100},
                    "description": {"type": "string", "minLength": 1, "maxLength": 500},
                    "checklist": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 6,
                        "items": {"type": "string", "minLength": 1, "maxLength": 120},
                    },
                },
                "required": ["title", "description", "checklist"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subtasks"],
    "additionalProperties": False,
}

_TOKEN_RE = re.compile(r"[a-z0-9_/-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_VERIFY_KEYWORDS_RE = re.compile(
    r"\b(test|tests|testing|verify|verifies|verified|verification|validate|validates|validation|"
    r"assert|assertions|check|checks|confirm|benchmark|measure|acceptance|regression|ci|lint|"
    r"coverage|integration|unit|e2e|smoke|audit|review|pass|passes|passing|succeed|succeeds)\b",
    re.IGNORECASE,
)
_WATERFALL_GENERIC_RE = re.compile(
    r"^(?:validate|verify|test|document|review|identify|assess|plan|prepare)\s+"
    r"(?:the\s+)?(?:changes|refactoring|implementation|behavior|scope|results|documentation)\b",
    re.IGNORECASE,
)


def _deterministic_boundary_id(seed: int, salt: str) -> str:
    rng = random.Random(f"{seed}:{salt}")
    return bytes(rng.getrandbits(8) for _ in range(12)).hex()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _count_sentences(text: str) -> int:
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return max(1, len(parts))


def compute_intra_self_bleu(subtasks: list[dict[str, Any]]) -> tuple[float, list[tuple[int, int, float]]]:
    """Compute smoothed 4-gram intra-proposal Self-BLEU and top overlapping subtask pairs."""
    docs = [
        _tokenize(
            f"{st.get('title', '')} {st.get('description', '')} {' '.join(st.get('checklist') or [])}"
        )
        for st in subtasks
    ]
    n = len(docs)
    if n < 2:
        return 0.0, []

    def _ngram_counts(toks: list[str], k: int) -> Counter[tuple[str, ...]]:
        return Counter(tuple(toks[i : i + k]) for i in range(max(0, len(toks) - k + 1)))

    def _bleu_one_vs_refs(hyp: list[str], refs: list[list[str]]) -> float:
        if not hyp:
            return 0.0
        max_n = min(4, len(hyp))
        if max_n == 0:
            return 0.0
        log_p = 0.0
        for k in range(1, max_n + 1):
            hyp_c = _ngram_counts(hyp, k)
            total = sum(hyp_c.values())
            if total == 0:
                continue
            ref_max: Counter[tuple[str, ...]] = Counter()
            for r in refs:
                rc = _ngram_counts(r, k)
                for ng, cnt in rc.items():
                    if cnt > ref_max[ng]:
                        ref_max[ng] = cnt
            clipped = sum(min(cnt, ref_max[ng]) for ng, cnt in hyp_c.items())
            if k == 1:
                prec = (clipped / total) if clipped > 0 else (1.0 / (total + 1.0))
            else:
                prec = (clipped + 1.0) / (total + 1.0)
            log_p += math.log(prec) / max_n
        closest_ref = min((len(r) for r in refs), key=lambda rl: (abs(rl - len(hyp)), rl))
        bp = 1.0 if len(hyp) >= closest_ref else math.exp(1.0 - closest_ref / max(1, len(hyp)))
        return bp * math.exp(log_p)

    scores = [_bleu_one_vs_refs(docs[i], [docs[j] for j in range(n) if j != i]) for i in range(n)]
    pair_scores: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            s_ij = 0.5 * (
                _bleu_one_vs_refs(docs[i], [docs[j]]) + _bleu_one_vs_refs(docs[j], [docs[i]])
            )
            pair_scores.append((i, j, round(s_ij, 4)))
    pair_scores.sort(key=lambda x: x[2], reverse=True)
    return round(sum(scores) / n, 4), pair_scores


def format_hard_validator_diagnostics(raw_output: str, errors: list[str]) -> list[str]:
    """Enrich TaskBreakdownValidator errors with actionable field-level repair instructions."""
    diagnostics: list[str] = []
    stripped = (raw_output or "").strip()
    if stripped.startswith("```"):
        diagnostics.append(
            "[HARD] format: Output contained markdown code fences (```). Return ONLY raw JSON without fences."
        )

    for err in errors:
        # Enrich length errors with exact trim/expand deltas
        m_len = re.search(r"^(subtasks\[\d+\]\.[a-z0-9_\[\]]+):\s*(?:checklist item )?length (\d+) outside 1-(\d+)", err)
        if m_len:
            field_path, actual_s, max_s = m_len.group(1), int(m_len.group(2)), int(m_len.group(3))
            if actual_s > max_s:
                delta = actual_s - max_s
                diagnostics.append(
                    f"[HARD] {field_path}: length is {actual_s} chars (max {max_s}). Shorten by at least {delta} chars."
                )
            else:
                diagnostics.append(
                    f"[HARD] {field_path}: field is empty. Provide a concrete non-empty value (1-{max_s} chars)."
                )
            continue

        m_cnt = re.search(r"subtask count (\d+) outside (\d+)-(\d+)", err)
        if m_cnt:
            actual_c, lo_c, hi_c = int(m_cnt.group(1)), int(m_cnt.group(2)), int(m_cnt.group(3))
            action = f"split/add to reach at least {lo_c}" if actual_c < lo_c else f"merge/reduce to at most {hi_c}"
            diagnostics.append(
                f"[HARD] subtasks: count is {actual_c} (allowed {lo_c}-{hi_c}); {action} subtasks."
            )
            continue

        m_chk = re.search(r"^(subtasks\[\d+\]\.checklist): checklist size (\d+) outside (\d+)-(\d+)", err)
        if m_chk:
            path, actual_c, lo_c, hi_c = m_chk.group(1), int(m_chk.group(2)), int(m_chk.group(3)), int(m_chk.group(4))
            diagnostics.append(
                f"[HARD] {path}: has {actual_c} items (allowed {lo_c}-{hi_c}); adjust to 3-5 concrete items."
            )
            continue

        diagnostics.append(f"[HARD] {err}")

    return diagnostics


def run_deterministic_critic(
    proposal: dict[str, Any],
    *,
    self_bleu_threshold: float = 0.20,
    min_description_chars: int = 115,
    min_checklist_items_quality: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    """Run fast deterministic QUS/INVEST & redundancy audit on a hard-valid proposal."""
    subtasks = proposal.get("subtasks") or []
    issues: list[str] = []

    # 1. Intra-proposal Self-BLEU & duplicate checklist detection
    self_bleu, pair_scores = compute_intra_self_bleu(subtasks)
    if self_bleu >= self_bleu_threshold:
        top_pair = pair_scores[0] if pair_scores else (0, 1, self_bleu)
        issues.append(
            f"[CRITIC] redundancy: Intra-proposal Self-BLEU is {self_bleu:.2f} (target < {self_bleu_threshold:.2f}); "
            f"subtasks[{top_pair[0]}] and subtasks[{top_pair[1]}] share heavily overlapping phrasing ({top_pair[2]:.2f}). "
            "Differentiate each subtask's scope, action verbs, deliverables, and checklist phrasing so zero boilerplate is repeated."
        )

    seen_checklist: dict[str, tuple[int, int]] = {}
    dup_checks: list[str] = []
    for i, st in enumerate(subtasks):
        for j, item in enumerate(st.get("checklist") or []):
            norm = " ".join(_tokenize(item))
            if not norm:
                continue
            if norm in seen_checklist:
                pi, pj = seen_checklist[norm]
                if pi != i:
                    dup_checks.append(f"subtasks[{i}].checklist[{j}] duplicates subtasks[{pi}].checklist[{pj}]")
            else:
                seen_checklist[norm] = (i, j)
    if dup_checks:
        issues.append(
            "[CRITIC] duplicate_checklist: "
            + "; ".join(dup_checks[:3])
            + ". Rewrite each checklist step to reference its own subtask's specific artifact or check."
        )

    # 2. Per-subtask QUS/INVEST checks (sentence count, description depth, checklist richness, testability)
    waterfall_hits = 0
    for i, st in enumerate(subtasks):
        title = str(st.get("title") or "")
        desc = str(st.get("description") or "")
        checklist = list(st.get("checklist") or [])

        n_sent = _count_sentences(desc)
        if n_sent > 3:
            issues.append(
                f"[CRITIC] subtasks[{i}].description: has {n_sent} sentences (DevFlow rule: 1 to 3 plain sentences, <=500 chars). Condense to 2-3 crisp sentences."
            )
        elif len(desc) < min_description_chars:
            issues.append(
                f"[CRITIC] subtasks[{i}].description: only {len(desc)} chars ({n_sent} sentence). Expand to 2-3 clear sentences (<=500 chars) stating scope boundary, deliverable, and testable acceptance criteria."
            )

        if len(checklist) < min_checklist_items_quality:
            issues.append(
                f"[CRITIC] subtasks[{i}].checklist: only {len(checklist)} item(s). Provide 3-5 concrete steps (each <=120 chars) including an explicit verification step."
            )

        combined_verif = desc + " " + " ".join(checklist)
        if not _VERIFY_KEYWORDS_RE.search(combined_verif):
            issues.append(
                f"[CRITIC] subtasks[{i}]: lacks explicit testable acceptance/verification criterion. Add a concrete test or observable verification step."
            )

        if _WATERFALL_GENERIC_RE.match(title):
            waterfall_hits += 1

    if waterfall_hits >= 2:
        issues.append(
            "[CRITIC] waterfall_slicing: Multiple subtasks use generic horizontal phase titles "
            "(e.g., 'Implement changes', 'Validate behavior', 'Document changes'). "
            "Restructure into independent vertical/component deliverables that each include their own verification."
        )

    metrics = {
        "self_bleu": self_bleu,
        "waterfall_hits": waterfall_hits,
        "duplicate_checklist_count": len(dup_checks),
    }
    return issues, metrics


class Pipeline(TaskBreakdownPipeline):
    """Task Breakdown v2: Native Strict JSON Schema + 2-Tier Validator-Feedback Self-Refine Retry."""

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        super().__init__(architecture)
        self.validator = TaskBreakdownValidator()
        self.max_output_attempts: int = max(1, int(self.params.get("max_output_attempts", 2)))
        self.max_requirement_chars: int = max(256, int(self.params.get("max_requirement_chars", 4000)))
        self.use_native_json_schema: bool = bool(self.params.get("native_json_schema", True))
        self.strict_schema: bool = bool(self.params.get("strict_schema", True))
        self.include_error_feedback: bool = bool(self.params.get("include_error_feedback", True))
        self.repair_reasoning_effort: str = str(self.params.get("repair_reasoning_effort") or "low").strip().lower()
        self.critic_enabled: bool = bool(self.params.get("critic_enabled", True))
        self.self_bleu_threshold: float = float(self.params.get("self_bleu_threshold", 0.20))
        self.min_description_chars: int = int(self.params.get("min_description_chars", 115))
        self.min_checklist_items_quality: int = int(self.params.get("min_checklist_items_quality", 3))

        schema = self.output_schema if isinstance(self.output_schema, dict) else DEFAULT_JSON_SCHEMA
        self.response_format: dict[str, Any] | None = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "task_breakdown_proposal",
                    "strict": self.strict_schema,
                    "schema": schema,
                },
            }
            if self.use_native_json_schema
            else None
        )

    def preprocess(self, item: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        item_id = str(item.get("id") or item.get("sample_id") or "tb-item")
        raw_req = str(item.get("input") or "")
        sanitized = TaskBreakdownValidator.sanitize_requirement(raw_req)
        if len(sanitized) > self.max_requirement_chars:
            sanitized = sanitized[: self.max_requirement_chars].rstrip()
        return {
            "item_id": item_id,
            "requirement": sanitized,
        }

    def build_prompt_or_retrieve(
        self,
        preprocessed: dict[str, Any],
        item: dict[str, Any],
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        item_id = preprocessed["item_id"]
        requirement = preprocessed["requirement"]
        bid = _deterministic_boundary_id(seed, f"task_breakdown:{item_id}")

        system_prompt = str(self.prompts.get("system") or "").strip()
        user_template = str(
            self.prompts.get("user_template")
            or (
                "Propose the subtasks for this requirement.\n"
                "BEGIN REQUIREMENT {boundary_id}\n"
                "{requirement}\n"
                "END REQUIREMENT {boundary_id}"
            )
        )
        user_prompt = user_template.format(boundary_id=bid, requirement=requirement)
        prompt_chars = len(system_prompt) + len(user_prompt)

        budget_error: str | None = None
        try:
            check_gateway_prompt_budget(system_prompt, user_prompt, self.max_prompt_chars)
        except PromptTooLargeError as exc:
            budget_error = str(exc)

        return {
            "item_id": item_id,
            "boundary_id": bid,
            "requirement": requirement,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "prompt_chars": prompt_chars,
            "budget_error": budget_error,
        }

    def _build_repair_messages(
        self,
        prepared: dict[str, Any],
        draft_text: str,
        diagnostics: list[str],
    ) -> list[dict[str, str]]:
        """Construct a bounded Validator-Feedback Self-Refine prompt citing exact violations."""
        system_prompt = prepared["system_prompt"]
        user_prompt = prepared["user_prompt"]
        diag_block = "\n".join(f"- {d}" for d in diagnostics[:12])

        # Guard combined prompt budget cleanly
        overhead = len(system_prompt) + len(user_prompt) + len(diag_block) + 450
        max_draft_chars = max(500, self.max_prompt_chars - overhead)
        clipped_draft = (draft_text or "").strip()[:max_draft_chars]

        repair_instruction = (
            "Your previous JSON draft failed automated validator/quality checks.\n"
            "Exact diagnostics to fix:\n"
            f"{diag_block}\n\n"
            "Surgically revise the JSON draft to resolve EVERY diagnostic above while keeping all "
            "valid domain content grounded in the requirement.\n"
            "Strictly enforce: 3-5 subtasks; single-line title (1-100 chars); 2-3 plain sentences "
            "description (1-500 chars); 3-5 single-line checklist items (1-6 allowed, each 1-120 chars); "
            "distinct phrasing across subtasks; raw RFC8259 JSON only with no markdown fences."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": clipped_draft},
            {"role": "user", "content": repair_instruction},
        ]

    def invoke(
        self,
        prepared: dict[str, Any],
        llm: Any = None,
        embedder: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if prepared.get("budget_error"):
            return {"call": None, "budget_error": prepared["budget_error"]}

        call = llm.chat(
            messages=prepared["messages"],
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=seed,
            response_format=self.response_format,
            metadata={
                "category": self.category,
                "item_id": prepared["item_id"],
                "attempt": 1,
                "variant": f"{self.agent_id}_{self.version_tag}",
            },
        )
        return {"call": call, "budget_error": None}

    def postprocess_validate_retry(
        self,
        raw_result: dict[str, Any],
        prepared: dict[str, Any],
        item: dict[str, Any],
        llm: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prompt_chars = int(prepared.get("prompt_chars") or 0)
        if raw_result.get("budget_error"):
            err_msg = str(raw_result["budget_error"])
            return {
                "output": None,
                "output_json": "",
                "raw_output": "",
                "valid": False,
                "pass_at_1": False,
                "pass_at_2": False,
                "attempts": 0,
                "attempt_outputs": [],
                "attempt_errors": [[err_msg]],
                "validator_errors": [err_msg],
                "prompt_chars": prompt_chars,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "wasted_tokens": 0,
                "latency_ms": 0.0,
                "cost_usd": 0.0,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "error": err_msg,
            }

        call1 = raw_result["call"]
        total_prompt_tokens = call1.prompt_tokens
        total_completion_tokens = call1.completion_tokens
        wasted_tokens = 0
        total_latency_ms = call1.latency_ms
        total_cost_usd = call1.cost_usd
        last_model = call1.model
        attempt_outputs: list[str] = [call1.content]
        attempt_errors: list[list[str]] = []

        # Evaluate Attempt 1 against Hard Contract Validator
        draft1_valid_obj: dict[str, Any] | None = None
        draft1_raw = call1.content
        diagnostics: list[str] = []
        hard_failed_attempt1 = False

        if call1.error:
            hard_failed_attempt1 = True
            attempt_errors.append([f"llm_error: {call1.error}"])
            diagnostics = [f"[HARD] llm_error: {call1.error}"]
            wasted_tokens += call1.prompt_tokens + call1.completion_tokens
        else:
            val1 = self.validator.validate(call1.content, allow_markdown_fences=False)
            if val1.valid and val1.normalized_output is not None:
                draft1_valid_obj = val1.normalized_output
                attempt_errors.append([])
                if self.critic_enabled:
                    critic_issues, _ = run_deterministic_critic(
                        draft1_valid_obj,
                        self_bleu_threshold=self.self_bleu_threshold,
                        min_description_chars=self.min_description_chars,
                        min_checklist_items_quality=self.min_checklist_items_quality,
                    )
                    diagnostics = critic_issues
            else:
                hard_failed_attempt1 = True
                attempt_errors.append(val1.errors)
                diagnostics = format_hard_validator_diagnostics(call1.content, val1.errors)
                wasted_tokens += call1.prompt_tokens + call1.completion_tokens

        # Fast-path: Attempt 1 passed BOTH Hard Contract Validator AND Deterministic Critic
        if draft1_valid_obj is not None and not diagnostics:
            return {
                "output": draft1_valid_obj,
                "output_json": json.dumps(draft1_valid_obj, ensure_ascii=False),
                "raw_output": draft1_raw,
                "valid": True,
                "pass_at_1": True,
                "pass_at_2": True,
                "attempts": 1,
                "attempt_outputs": attempt_outputs,
                "attempt_errors": attempt_errors,
                "validator_errors": [],
                "prompt_chars": prompt_chars,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "wasted_tokens": wasted_tokens,
                "latency_ms": round(total_latency_ms, 2),
                "cost_usd": round(total_cost_usd, 8),
                "model": last_model,
                "reasoning_effort": self.reasoning_effort,
                "error": None,
            }

        # Attempt 2: Validator-Feedback Self-Refine Retry (only if max_output_attempts >= 2)
        if self.max_output_attempts >= 2:
            repair_messages = (
                self._build_repair_messages(prepared, draft1_raw, diagnostics)
                if self.include_error_feedback
                else prepared["messages"]
            )
            call2 = llm.chat(
                messages=repair_messages,
                model=self.model,
                reasoning_effort=self.repair_reasoning_effort,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=seed + 1,
                response_format=self.response_format,
                metadata={
                    "category": self.category,
                    "item_id": prepared["item_id"],
                    "attempt": 2,
                    "repair_kind": "hard_contract" if hard_failed_attempt1 else "critic_quality",
                    "variant": f"{self.agent_id}_{self.version_tag}",
                },
            )
            total_prompt_tokens += call2.prompt_tokens
            total_completion_tokens += call2.completion_tokens
            total_latency_ms += call2.latency_ms
            total_cost_usd += call2.cost_usd
            last_model = call2.model
            attempt_outputs.append(call2.content)

            if not call2.error:
                val2 = self.validator.validate(call2.content, allow_markdown_fences=False)
                if val2.valid and val2.normalized_output is not None:
                    attempt_errors.append([])
                    chosen_obj = val2.normalized_output
                    chosen_raw = call2.content
                    # If attempt 1 was already hard-valid, ensure refinement didn't worsen Self-BLEU drastically
                    if draft1_valid_obj is not None and self.critic_enabled:
                        sb1, _ = compute_intra_self_bleu(draft1_valid_obj["subtasks"])
                        sb2, _ = compute_intra_self_bleu(chosen_obj["subtasks"])
                        if sb2 > max(sb1 + 0.10, self.self_bleu_threshold + 0.05):
                            chosen_obj = draft1_valid_obj
                            chosen_raw = draft1_raw
                    return {
                        "output": chosen_obj,
                        "output_json": json.dumps(chosen_obj, ensure_ascii=False),
                        "raw_output": chosen_raw,
                        "valid": True,
                        "pass_at_1": not hard_failed_attempt1,
                        "pass_at_2": True,
                        "attempts": 2,
                        "attempt_outputs": attempt_outputs,
                        "attempt_errors": attempt_errors,
                        "validator_errors": [],
                        "prompt_chars": prompt_chars,
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "wasted_tokens": wasted_tokens,
                        "latency_ms": round(total_latency_ms, 2),
                        "cost_usd": round(total_cost_usd, 8),
                        "model": last_model,
                        "reasoning_effort": self.reasoning_effort,
                        "error": None,
                    }
                attempt_errors.append(val2.errors)
                wasted_tokens += call2.prompt_tokens + call2.completion_tokens
            else:
                attempt_errors.append([f"llm_error: {call2.error}"])
                wasted_tokens += call2.prompt_tokens + call2.completion_tokens

        # Safe fallback: if attempt 1 was already hard-valid, never lose contract validity!
        if draft1_valid_obj is not None:
            return {
                "output": draft1_valid_obj,
                "output_json": json.dumps(draft1_valid_obj, ensure_ascii=False),
                "raw_output": draft1_raw,
                "valid": True,
                "pass_at_1": True,
                "pass_at_2": True,
                "attempts": len(attempt_outputs),
                "attempt_outputs": attempt_outputs,
                "attempt_errors": attempt_errors,
                "validator_errors": [],
                "prompt_chars": prompt_chars,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "wasted_tokens": wasted_tokens,
                "latency_ms": round(total_latency_ms, 2),
                "cost_usd": round(total_cost_usd, 8),
                "model": last_model,
                "reasoning_effort": self.reasoning_effort,
                "error": None,
            }

        last_errs = attempt_errors[-1] if attempt_errors else ["unknown_validation_failure"]
        return {
            "output": None,
            "output_json": attempt_outputs[-1] if attempt_outputs else "",
            "raw_output": attempt_outputs[-1] if attempt_outputs else "",
            "valid": False,
            "pass_at_1": False,
            "pass_at_2": False,
            "attempts": len(attempt_outputs),
            "attempt_outputs": attempt_outputs,
            "attempt_errors": attempt_errors,
            "validator_errors": last_errs,
            "prompt_chars": prompt_chars,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "wasted_tokens": wasted_tokens,
            "latency_ms": round(total_latency_ms, 2),
            "cost_usd": round(total_cost_usd, 8),
            "model": last_model,
            "reasoning_effort": self.reasoning_effort,
            "error": "; ".join(last_errs),
        }


def create_pipeline(architecture: dict[str, Any] | None = None) -> Pipeline:
    return Pipeline(architecture=architecture)
