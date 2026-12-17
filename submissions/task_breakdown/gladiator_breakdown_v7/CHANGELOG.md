# Changelog — Gladiator Breakdown v7 (`task_breakdown`)

## Parent Diagnostics (`v6` DEV + Controlled 8-Item Stratified `train` Ablation)
- **`v6` DEV (N=1):** `88.57` (`INVEST = 3.32`, `Self-BLEU = 0.0914`, `p95 = 9,592 ms`, `$0.5095/1K`, `0 DEV errors`).
- **Root Cause Discovered via Telemetry & `train` Ablations:**
  1. **Completion Token Starvation (`v5/v6`):** Putting micro-character limits (`130-210 chars`, `40-80 chars`, `30-75 chars`) inside the prompt shrank mean completion tokens from `393` (`v0`) down to `269–283` (`~1,160` chars — less than half of the `2,500`-char ceiling), starving descriptions and checklists of concrete detail and dropping `cov=5` from `43%` (`v0`) to `30%` (`v6`).
  2. **Over-Aggressive Negative Rule (`v6`):** Blanket `"NEVER produce discovery-only; ALWAYS implement & E2E verify"` forced coding/automation onto pure study/gap-analysis epics, dropping items that scored `5/5` on `v0` down to `3/5` on `v6`.
  3. **Controlled 8-Item Stratified `train` Ablation (`v0` vs `v7_low` vs `v7_med` vs `v7_goldilocks`):**
     - `v0_baseline` (`low`, `T=0.2`): Composite `89.80`, `INVEST = 3.500`, `cov=5` on `4/8` (`50%`), `1/8` truncated (`2,605` chars -> `inv=3`).
     - `v7_med` (`medium`, `T=0.0`): Composite `90.04`, `INVEST = 3.620` (confirmed `low` beats `medium`).
     - `v7_goldilocks` (`low`, `T=0.0`): Composite **`91.09` (`+1.29` vs `v0`)**, `INVEST = 3.750` (`+0.250`), `cov=5` on **`7/8` (`87.5%`)**, `0/8` truncated (`1,467–2,457` chars), `7/8` single-pass (`c=400` tokens).
  4. **Greedy Decoding `Self-BLEU` Echo:** Across all runs, `T=0.0` produced higher `Self-BLEU` (`0.091–0.115`) than `T=0.1` (`0.071–0.088`) due to repeated greedy n-grams/structural labels.

## Hypothesis
Combining the verified `v7_goldilocks` rich-specificity `<2,300`-char prompt with (a) balanced epic-nature fidelity (honoring pure study/audit/doc epics while delivering concrete coding slices on brief implementation/refactoring epics), (b) `temperature = 0.1` + explicit anti-3gram-echo / no-label-repetition rules, and (c) outlier-only repair at `>2,495` chars / `Self-BLEU >= 0.40` will:
1. Beat `v0` decisively on DEV (`>= 90.8–92.5+`) by lifting `G-Eval INVEST` above `3.70–3.95` with `0%` JSON truncation and high `cov=5` coverage.
2. Lower `Self-BLEU` cleanly below `v0`'s `0.0928`.
3. Maintain `100%` `Pass@1 / Pass@2 / JSON Schema Compliance`, `0%` `Wasted Token Rate`, fast single-pass `p95 <= 10.5s`, and competitive `Cost/1K`.

## Architectural & Code Changes
- **Goldilocks Prompt (`architecture.json`):** Removed all field-level micro-char caps; kept natural DevFlow field bounds (`1-100`, `1-500`, `1-120`) with a single `<2,300-char` compact JSON target, 2 crisp sentences, and 3–4 concrete checklist steps (3 when 5 subtasks).
- **Epic-Nature Fidelity:** Explicitly distinguishes pure study/audit/doc epics from brief implementation/refactoring epics.
- **Anti-Echo Decoding & Prompting:** Tuned `temperature: 0.0 -> 0.1` (`reasoning_effort="low"`, `max_tokens=2048`) and banned repeated structural labels (`Acceptance criteria:`, `Done when:`) and identical 3-word phrases across siblings.
- **Outlier-Only Guard (`pipeline.py`):** Raised compaction trigger to `>2,495` serialized chars (strictly protecting the `2,500`-char ceiling with minimal 2nd-call rate).

## Observed Results
*(To be populated after `arena_cli.py submit --split dev --trials 1 --max-workers 2`.)*
