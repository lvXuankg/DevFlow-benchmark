# Changelog — Gladiator Breakdown v5 (`task_breakdown`)

## Parent & Baseline Diagnostics (`v0..v4` Analysis)
- **Baseline `v0`:** DEV `90.15 ± 0.08`, Eval `90.34 ± 0.17`, `INVEST = 3.57`, `Self-BLEU = 0.0928`, `p95 = 10,672 ms`, `Cost/1K = $0.5804`
- **Parent `v4`:** DEV `88.78 ± 0.35`, Eval `89.35 ± 0.29`, `INVEST = 3.37`, `Self-BLEU = 0.0882`, `p95 = 19,695 ms`, `Cost/1K = $0.9973`
- **Five Root Causes Diagnosed Across `v0..v4`:**
  1. **Verbose JSON Overflow / Truncation Cliff:** Prior improved prompts (`v2`, `v3`, `v4`) pushed 2-sentence verbose descriptions + 3–5 long checklist steps per subtask, pushing serialized JSON past `2,500 chars`, cutting off trailing subtasks/checklists before downstream evaluation and dropping `INVEST` from `3.58 -> 3.07` on truncated outputs.
  2. **Sequential SDLC Waterfall & Technical-Layer Slicing:** Subtasks structured as `Investigate/Design -> Implement -> Test -> Document` drew systematic independence & estimability penalties.
  3. **Discovery-Only Breakdowns on Brief Epics:** On short epics (`<200 chars`), emitting purely administrative/audit/planning cards without deliverable software increments caused severe `INVEST` (`2–3/5`) and coverage drops.
  4. **Unbalanced Mega-Cards & Scope Drift:** Dumping implementation into one broad card or inventing unstated tools/numeric limits hurt Small, Estimable, and Grounded Coverage scores.
  5. **`reasoning_effort="none"` & 2-Step Latency Inflation (`v4`):** Removing reasoning degraded decomposition quality (`3.57 -> 3.37`) while doubling calls (`p95 = 19.7s`, `$1.00/1K`).

## Hypothesis
A fast **single-pass Zero-Truncation Vertical-INVEST** architecture (`reasoning_effort="low"`, `temperature=0.0`, `max_tokens=1536`, Native Strict `json_schema`, zero few-shots) will:
1. Eliminate serialized-JSON truncation completely via a crisp Kanban card budget (`<2,200 chars` target: 3–4 vertical cards by default, `120–195 char` descriptions, `2–3` concise `40–75 char` checklist steps) backed by an outlier-only compaction guard (`>2,460 chars`).
2. Lift `G-Eval QUS/INVEST` decisively above `v0`'s `3.57` by enforcing vertical capability slicing, balanced estimable scope, contract/stub decoupling, deliverable increments (never discovery-only) on brief epics, strict grounding with zero invented scope, and observable pass/fail verification criteria.
3. Drive `Intra-Proposal Self-BLEU` below `0.06` via unique leading title verbs and varied description phrasing, backed by an outlier-only `title+description` Self-BLEU guard (`>= 0.30`).
4. Keep `>98%` of requests on a fast 1-call path (`p95 < 9.5s`, `Cost/1K < $0.45`, `Pass@1/Pass@2/JSON = 100%`, `Wasted = 0%`).

## Architectural & Code Changes
- **Single-Pass Architecture:** Removed `v4`'s slow 2-step Critic-Verify loop; restored single-pass `cx/gpt-6.1-terra` with `reasoning_effort="low"`, `temperature=0.0`, `max_tokens=1536`, Native Strict `json_schema`.
- **Lossless Jira Normalizer (`preprocess`):** Preserved lossless Jira wiki markup, BOM, and Primavera footer cleaning.
- **Compact Vertical-INVEST System Prompt:** Zero-shot Principal Agile Tech Lead prompt encoding vertical slicing, balanced bounded cards, deliverable brief-epic increments, strict grounding, `<2,200 char` compact card budget, and anti-duplication.
- **Outlier-Only Surgical Repair:** Exact `title+description` Self-BLEU (`>= 0.30`), serialized JSON length (`> 2,460 chars`), and `TaskBreakdownValidator` field-delta repair with safe Attempt-1 fallback.

## Observed Results
*(To be populated after `arena_cli.py submit --split dev --trials 1 --max-workers 2`.)*
