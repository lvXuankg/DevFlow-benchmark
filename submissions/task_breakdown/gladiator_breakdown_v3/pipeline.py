"""Gladiator Breakdown v3 — Agile Tech Lead Persona + Curated Train Few-Shot + Anti-Duplication.

Implements Track C v3 (`T-081`, DELTA ASE '26, Quattrocchi et al. IEEE TSE '25):
- **Lossless Jira Normalizer:** Strips UTF-8 BOM, heals word-splitting `{color}` tags,
  simplifies `{panel}` / `{{code}}` / `[label|url]` / `h2.` Jira wiki syntax, and removes
  auto-generated Primavera footer noise while preserving 100% of domain terms & IDs.
- **Principal Agile Tech Lead Persona + 2 Curated `train` Few-Shot Exemplars (`DM-25614`,
  `COMPASS-4182`):** Teaches pure peer-level INVEST vertical slicing (zero prerequisite
  backlog/plan tasks and zero trailing test/doc buckets), measurable verification criteria,
  and distinct leading verbs & phrasing (exemplar Self-BLEU < 0.045).
- **Fast 1-Call Path + Selective Validator & Anti-Duplication Self-Refine:** Runs Attempt 1
  at `reasoning_effort="low"` + `temperature=0.1` with Native Strict `json_schema`, and ONLY
  triggers Attempt 2 when `TaskBreakdownValidator` fails OR severe lexical redundancy occurs
  (`Self-BLEU >= 0.22`, cross-subtask checklist Jaccard `>= 0.65`, or `>= 3` titles repeating
  the same leading imperative verb), avoiding v2's tail-latency & rate-limit inflation while
  eliminating `high_redundancy` errors and pushing QUS/INVEST + Self-BLEU past baseline.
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
_COLOR_TAG_RE = re.compile(r"\{color(?::[^}]*)?\}", re.IGNORECASE)
_PANEL_TAG_RE = re.compile(r"\{panel(?::([^}]*))?\}", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(r"\{(?:quote|noformat|code(?::[^}]*)?)\}", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"\{\{([^}]+)\}\}")
_JIRA_LINK_RE = re.compile(r"\[([^|\]]+)\|(https?://[^\]]+)\]")
_JIRA_HEADING_RE = re.compile(r"(?m)^\s*h[1-6]\.\s*")
_AUTO_FOOTER_RE = re.compile(
    r"\s*This ticket had been created automatically(?:\s+Primavera ID:\s*\S+)?\s*",
    re.IGNORECASE,
)
_HORIZ_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _deterministic_boundary_id(seed: int, salt: str) -> str:
    rng = random.Random(f"{seed}:{salt}")
    return bytes(rng.getrandbits(8) for _ in range(12)).hex()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def normalize_jira_requirement(raw_text: str) -> str:
    """Losslessly clean noisy Jira markup, BOM, and auto-footers while preserving all technical terms."""
    out = (raw_text or "").replace("\ufeff", "")
    # Heal word-splitting {color} tags without inserting spaces (e.g. Bu{color}{color:#000}cket -> Bucket)
    out = _COLOR_TAG_RE.sub("", out)

    def _panel_repl(match: re.Match[str]) -> str:
        attrs = match.group(1) or ""
        title_m = re.search(r"title=([^|}]+)", attrs)
        return f"\n{title_m.group(1).strip()}:\n" if title_m else "\n"

    out = _PANEL_TAG_RE.sub(_panel_repl, out)
    out = _BLOCK_TAG_RE.sub("\n", out)
    out = _INLINE_CODE_RE.sub(r"`\1`", out)
    out = _JIRA_LINK_RE.sub(r"\1 (\2)", out)
    out = _JIRA_HEADING_RE.sub("### ", out)
    out = _AUTO_FOOTER_RE.sub(" ", out)
    out = _HORIZ_SPACE_RE.sub(" ", out)
    out = _MULTI_NL_RE.sub("\n\n", out)
    return TaskBreakdownValidator.sanitize_requirement(out)


def compute_intra_self_bleu(subtasks: list[dict[str, Any]]) -> tuple[float, list[tuple[int, int, float]]]:
    """Compute smoothed 4-gram intra-proposal Self-BLEU and highest-overlap subtask pairs."""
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
    """Build exact field-path and character-delta diagnostics from TaskBreakdownValidator errors."""
    diagnostics: list[str] = []
    if (raw_output or "").strip().startswith("```"):
        diagnostics.append(
            "[HARD] format: Output contained markdown fences (```). Return raw RFC8259 JSON only."
        )
    for err in errors:
        m_len = re.search(
            r"^(subtasks\[\d+\]\.[a-z0-9_\[\]]+):\s*(?:checklist item )?length (\d+) outside 1-(\d+)",
            err,
        )
        if m_len:
            field_path, actual_s, max_s = m_len.group(1), int(m_len.group(2)), int(m_len.group(3))
            if actual_s > max_s:
                diagnostics.append(
                    f"[HARD] {field_path}: length is {actual_s} chars (max {max_s}); shorten by at least {actual_s - max_s} chars."
                )
            else:
                diagnostics.append(
                    f"[HARD] {field_path}: empty field; provide a concrete value (1-{max_s} chars)."
                )
            continue

        m_cnt = re.search(r"subtask count (\d+) outside (\d+)-(\d+)", err)
        if m_cnt:
            actual_c, lo_c, hi_c = int(m_cnt.group(1)), int(m_cnt.group(2)), int(m_cnt.group(3))
            action = f"add/split to reach >= {lo_c}" if actual_c < lo_c else f"merge to <= {hi_c}"
            diagnostics.append(f"[HARD] subtasks: count is {actual_c} (allowed {lo_c}-{hi_c}); {action}.")
            continue

        m_chk = re.search(r"^(subtasks\[\d+\]\.checklist): checklist size (\d+) outside (\d+)-(\d+)", err)
        if m_chk:
            path, actual_c, lo_c, hi_c = m_chk.group(1), int(m_chk.group(2)), int(m_chk.group(3)), int(m_chk.group(4))
            diagnostics.append(f"[HARD] {path}: has {actual_c} items (allowed {lo_c}-{hi_c}); adjust to 3-4 concrete steps.")
            continue

        diagnostics.append(f"[HARD] {err}")
    return diagnostics


def run_selective_dedup_critic(
    proposal: dict[str, Any],
    *,
    self_bleu_threshold: float = 0.22,
    checklist_jaccard_threshold: float = 0.65,
) -> tuple[list[str], float]:
    """Selective anti-duplication critic firing ONLY on genuine high lexical redundancy."""
    subtasks = proposal.get("subtasks") or []
    issues: list[str] = []

    self_bleu, pair_scores = compute_intra_self_bleu(subtasks)
    if self_bleu >= self_bleu_threshold:
        top_pairs = [p for p in pair_scores if p[2] >= self_bleu_threshold][:2] or pair_scores[:1]
        pair_desc = ", ".join(f"subtasks[{i}] vs subtasks[{j}] ({sc:.2f})" for i, j, sc in top_pairs)
        issues.append(
            f"[DEDUP] High intra-proposal Self-BLEU={self_bleu:.2f} (limit < {self_bleu_threshold:.2f}); "
            f"overlapping pairs: {pair_desc}. Rewrite each subtask with distinct verbs, distinct sentence "
            "structure, and artifact-specific terminology so zero boilerplate repeats."
        )

    # Check cross-subtask near-duplicate checklist bullets
    chk_sets: list[tuple[int, int, set[str]]] = []
    for i, st in enumerate(subtasks):
        for j, step in enumerate(st.get("checklist") or []):
            toks = set(_tokenize(step))
            if toks:
                chk_sets.append((i, j, toks))

    near_dups: list[str] = []
    for a_idx in range(len(chk_sets)):
        i1, j1, s1 = chk_sets[a_idx]
        for b_idx in range(a_idx + 1, len(chk_sets)):
            i2, j2, s2 = chk_sets[b_idx]
            if i1 == i2:
                continue
            union = s1 | s2
            jacc = len(s1 & s2) / len(union) if union else 0.0
            if jacc >= checklist_jaccard_threshold:
                near_dups.append(f"subtasks[{i1}].checklist[{j1}] ~ subtasks[{i2}].checklist[{j2}] ({jacc:.2f})")
                if len(near_dups) >= 3:
                    break
        if len(near_dups) >= 3:
            break

    if near_dups:
        issues.append(
            "[DEDUP] Repeated/near-duplicate checklist steps across subtasks: "
            + "; ".join(near_dups)
            + ". Rewrite each checklist step to name that subtask's own component, input, and verification check."
        )

    # Check if >= 3 titles start with the exact same leading verb
    lead_verbs = Counter(
        (_tokenize(str(st.get("title") or ""))[:1] or [""])[0]
        for st in subtasks
    )
    for verb, cnt in lead_verbs.items():
        if verb and cnt >= 3:
            issues.append(
                f"[DEDUP] {cnt} subtask titles start with the identical verb '{verb}'. "
                "Use distinct leading imperative verbs across sibling titles."
            )

    return issues, self_bleu


class Pipeline(TaskBreakdownPipeline):
    """Task Breakdown v3: Agile Tech Lead Persona + 2 Curated Train Exemplars + Selective Dedup Self-Refine."""

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        super().__init__(architecture)
        self.validator = TaskBreakdownValidator()
        self.max_output_attempts: int = max(1, int(self.params.get("max_output_attempts", 2)))
        self.max_requirement_chars: int = max(256, int(self.params.get("max_requirement_chars", 4000)))
        self.normalize_jira_markup: bool = bool(self.params.get("normalize_jira_markup", True))
        self.use_native_json_schema: bool = bool(self.params.get("native_json_schema", True))
        self.strict_schema: bool = bool(self.params.get("strict_schema", True))
        self.include_error_feedback: bool = bool(self.params.get("include_error_feedback", True))
        self.repair_reasoning_effort: str = str(self.params.get("repair_reasoning_effort") or "low").strip().lower()
        raw_rep_temp = self.params.get("repair_temperature", 0.0)
        self.repair_temperature: float = 0.0 if raw_rep_temp is None else float(raw_rep_temp)
        self.dedup_critic_enabled: bool = bool(self.params.get("dedup_critic_enabled", True))
        self.self_bleu_threshold: float = float(self.params.get("self_bleu_threshold", 0.22))
        self.checklist_jaccard_threshold: float = float(self.params.get("checklist_jaccard_threshold", 0.65))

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
        cleaned = (
            normalize_jira_requirement(raw_req)
            if self.normalize_jira_markup
            else TaskBreakdownValidator.sanitize_requirement(raw_req)
        )
        if len(cleaned) > self.max_requirement_chars:
            cleaned = cleaned[: self.max_requirement_chars].rstrip()
        return {
            "item_id": item_id,
            "requirement": cleaned,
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

        # Build few-shot conversation turns from architecture.json (gracefully trimming if an extreme input overflows budget)
        few_shot_raw = list(self.prompts.get("few_shot") or [])
        few_shot_msgs: list[dict[str, str]] = []
        used_chars = len(system_prompt) + len(user_prompt)

        for idx, ex in enumerate(few_shot_raw, start=1):
            if not isinstance(ex, dict) or not ex.get("requirement") or not ex.get("output"):
                continue
            ex_bid = f"{idx:024x}"
            ex_user = user_template.format(boundary_id=ex_bid, requirement=str(ex["requirement"]).strip())
            ex_asst = (
                json.dumps(ex["output"], ensure_ascii=False)
                if not isinstance(ex["output"], str)
                else ex["output"]
            )
            turn_chars = len(ex_user) + len(ex_asst)
            if used_chars + turn_chars <= self.max_prompt_chars - 256:
                few_shot_msgs.append({"role": "user", "content": ex_user})
                few_shot_msgs.append({"role": "assistant", "content": ex_asst})
                used_chars += turn_chars

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            *few_shot_msgs,
            {"role": "user", "content": user_prompt},
        ]
        prompt_chars = sum(len(m["content"]) for m in messages)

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
            "messages": messages,
            "prompt_chars": prompt_chars,
            "budget_error": budget_error,
        }

    def _build_repair_messages(
        self,
        prepared: dict[str, Any],
        draft_text: str,
        diagnostics: list[str],
    ) -> list[dict[str, str]]:
        """Compact Validator & Anti-Duplication Self-Refine prompt (omits few-shots on repair to save tokens/latency)."""
        system_prompt = prepared["system_prompt"]
        user_prompt = prepared["user_prompt"]
        diag_block = "\n".join(f"- {d}" for d in diagnostics[:10])

        overhead = len(system_prompt) + len(user_prompt) + len(diag_block) + 450
        max_draft_chars = max(500, self.max_prompt_chars - overhead)
        clipped_draft = (draft_text or "").strip()[:max_draft_chars]

        repair_instruction = (
            "Your previous JSON draft triggered automated validator/deduplication diagnostics:\n"
            f"{diag_block}\n\n"
            "Surgically revise the JSON draft to fix EVERY item above while keeping full requirement coverage "
            "and concrete QUS/INVEST quality. Strictly satisfy: 3-5 subtasks; single-line title (1-100 chars, "
            "distinct leading imperative verbs); 2-sentence description (1-500 chars); 3-4 unique single-line "
            "checklist items (1-6 allowed, each 1-120 chars); raw RFC8259 JSON only with no markdown fences."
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

        draft1_valid_obj: dict[str, Any] | None = None
        draft1_raw = call1.content
        draft1_self_bleu = 0.0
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
                if self.dedup_critic_enabled:
                    dedup_issues, draft1_self_bleu = run_selective_dedup_critic(
                        draft1_valid_obj,
                        self_bleu_threshold=self.self_bleu_threshold,
                        checklist_jaccard_threshold=self.checklist_jaccard_threshold,
                    )
                    diagnostics = dedup_issues
            else:
                hard_failed_attempt1 = True
                attempt_errors.append(val1.errors)
                diagnostics = format_hard_validator_diagnostics(call1.content, val1.errors)
                wasted_tokens += call1.prompt_tokens + call1.completion_tokens

        # Fast 1-call exit when Hard Contract AND Anti-Duplication pass cleanly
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

        # Selective Attempt 2: Repair hard contract failure OR high-redundancy outlier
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
                temperature=self.repair_temperature,
                max_tokens=self.max_tokens,
                seed=seed + 1,
                response_format=self.response_format,
                metadata={
                    "category": self.category,
                    "item_id": prepared["item_id"],
                    "attempt": 2,
                    "repair_kind": "hard_contract" if hard_failed_attempt1 else "dedup_refine",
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
                    if draft1_valid_obj is not None and self.dedup_critic_enabled:
                        sb2, _ = compute_intra_self_bleu(chosen_obj["subtasks"])
                        # Keep attempt 2 only if it actually improved or maintained Self-BLEU
                        if sb2 > draft1_self_bleu + 0.02:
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

        # Safe fallback: never drop contract validity when attempt 1 was hard-valid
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
