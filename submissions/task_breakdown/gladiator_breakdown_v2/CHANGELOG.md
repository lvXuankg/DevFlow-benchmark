# Changelog — Gladiator Breakdown v2 (`task_breakdown`)

## Parent DEV Diagnostics (`gladiator_breakdown-task-breakdown-v1`)
- **DEV Score:** `90.03 ± 0.39` (`Δ vs v0 = -0.12`, Dev-Only; not promoted)
- **Efficiency Gain Confirmed in v1:** `p95 Latency` dropped `10,672 ms -> 9,157 ms` (`-14.2%`) and `Cost/1K` dropped `$0.5804 -> $0.4346` (`-25.1%`) with `100.0%` Strict Pass@1 / JSON Schema Compliance / Pass@2.
- **Root Bottlenecks Diagnosed on DEV:**
  1. `G-Eval QUS/INVEST` remained flat at `3.54 ± 0.05 / 5.0` because `v1` kept DevFlow's minimal prompt (producing shallow 1-sentence descriptions, generic horizontal waterfall slices, and weak testability).
  2. **1 categorized DEV error (`high_redundancy` on `tawos::FAB-2293`, `Self-BLEU = 0.59`):** parallel workstreams triggered copy-pasted template sentences and identical checklist items across sibling subtasks.
  3. Blind retry had no mechanism to detect or surgically repair field-length violations, redundancy spikes, or QUS/INVEST structural defects.

## Hypothesis
Per **Self-Refine (NeurIPS 2023)** and **CRITIC (ICLR 2024)** (`T-081`):
1. Replacing blind retry with a **2-Tier Validator-Feedback Self-Refine Retry**—reporting exact field paths and character-count deltas from `TaskBreakdownValidator` (`[HARD]`) plus tool-verified deterministic checks for 4-gram `Self-BLEU >= 0.20`, duplicate checklist steps, `1..3` sentence bounds, description depth, explicit verification steps, and waterfall anti-patterns (`[CRITIC]`)—eliminates `high_redundancy` errors and ensures rapid surgical recovery on any constraint violation.
2. Adding concise QUS/INVEST structural contract guidance (vertical independent slices, 2-3 plain sentences with explicit scope + testable acceptance criteria, 3-5 concrete non-duplicated checklist steps) should lift `G-Eval QUS/INVEST` substantially above `3.57` while keeping `Pass@1 / Pass@2 / JSON Schema Compliance = 100%` and low conditional retry overhead (`reasoning_effort="low"` on surgical repair).

## Architectural & Code Changes
- **Validator-Feedback Self-Refine (`_build_repair_messages`):** Feeds previous JSON draft + itemized `[HARD]` field/length deltas and `[CRITIC]` structural/redundancy diagnostics to a fast `reasoning_effort="low"` repair pass with strict `response_format=json_schema`.
- **Deterministic CRITIC Linter (`run_deterministic_critic`, `compute_intra_self_bleu`):** Checks smoothed 4-gram Self-BLEU (`< 0.20`), cross-subtask duplicate checklist bullets, `1..3` sentence constraint, minimum description depth (`>= 115` chars), explicit verification/test keyword coverage, and generic waterfall slicing.
- **Safe Fallback Guard:** If attempt 1 is already hard-valid and attempt 2 fails hard validation or degrades Self-BLEU, safely retains attempt 1's valid proposal so contract compliance never regresses.
- **QUS/INVEST Prompt Guidance:** Upgraded system instructions with explicit INVEST vertical slicing, testable acceptance criteria, and zero-boilerplate checklist differentiation.

## Observed Results
*(To be populated after `arena_cli.py submit --split dev` and `promote` if DEV beats `90.15`.)*
