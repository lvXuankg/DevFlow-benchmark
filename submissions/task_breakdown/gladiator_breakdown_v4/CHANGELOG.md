# Changelog — Gladiator Breakdown v4 (`task_breakdown`)

## Parent Diagnostics (`gladiator_breakdown-task-breakdown-v3`)
- **DEV Score:** `89.86 ± 0.14` (`Δ vs v0 = -0.29`, `0 DEV errors`, not promoted)
- **Key Findings from `v3` (`dev`) and 2-Step Showdown (`train`):**
  1. `v3`'s 2 domain-specific few-shot exemplars + 15 negative prompt rules added `+$0.26/1K` input token overhead (`$0.8362/1K`, `p95 = 13,497 ms`) and lowered `G-Eval QUS/INVEST` (`3.57 -> 3.51`) by nudging the model to omit clauses or hallucinate unstated fixtures/mocks.
  2. In a head-to-head position-swapped MT-Bench showdown on `data/splits/train/task_breakdown.jsonl`, a clean zero-shot **2-Step *Decompose + Critic-Verify*** architecture went undefeated against `v0` (`3-0` vs `3-3` for *Plan-then-Format*), and running both steps at `reasoning_effort="none"` further improved both `Self-BLEU` (`0.1052 -> 0.0823`, `-22%`) and latency (`-1.0s` mean) while staying undefeated vs `v0`.

## Hypothesis
A clean, zero-shot **2-Step *Decompose + Critic-Verify*** pipeline (`Step 1: Faithful Decomposer @ none` -> `Deterministic Self-BLEU / Verb / Contract Audit Bridge` -> `Step 2: Senior Agile Tech Lead QUS/INVEST Critic-Verify @ none, temp=0.0`) with safe Step-1 fallback will:
1. Decouple faithful requirement extraction (Step 1) from holistic QUS/INVEST & anti-duplication refinement (Step 2), lifting `G-Eval QUS/INVEST` above `v0` (`3.57`) and `v3` (`3.51`) while driving `Intra-Proposal Self-BLEU` down sharply below `v0` (`0.0928`) and `v3` (`0.0831`).
2. Maintain `100%` `Strict Pass@1`, `JSON Schema Compliance`, and `Repair Pass@2` with `0 DEV errors` via Native Strict `response_format=json_schema`, Safe Step-1 Fallback, and Emergency Hard-Contract Repair.
3. Provide a direct empirical comparison against `v3` and `v0` on the Quality vs `p95 Latency` & `Cost/1K` Pareto frontier.

## Architectural & Code Changes
- **Step 1 (`invoke` — Faithful Decomposer):** Zero-shot neutral prompt at `reasoning_effort="none"`, `temperature=0.1`, `max_tokens=1200`, Native Strict `json_schema`, preceded by lossless Jira markup/BOM normalization.
- **Deterministic Audit Bridge (`build_clean_audit_note`):** Computes `TaskBreakdownValidator` checks, smoothed 4-gram `Self-BLEU`, most-overlapping subtask pair, duplicated checklist bullets, and repeated leading title verbs (zero noisy regex term dumps).
- **Step 2 (`postprocess_validate_retry` — QUS/INVEST Critic-Verify):** Holistic Senior Agile Tech Lead audit & JSON upgrade at `reasoning_effort="none"`, `temperature=0.0`, `max_tokens=1600`, Native Strict `json_schema`.
- **Safe Fallback & Emergency Repair:** Safely returns validated Step-1 draft if Step 2 ever fails transiently; runs `reasoning_effort="low"` field-delta hard repair only if both steps fail contract validation.

## Observed Results
*(To be populated after `arena_cli.py submit --split dev` and `promote` if DEV beats `90.19`.)*
