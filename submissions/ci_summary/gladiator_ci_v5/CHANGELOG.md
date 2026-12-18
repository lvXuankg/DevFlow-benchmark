# Gladiator CI v5 (`ci_summary`)

- **Parent:** `gladiator_ci-ci-summary-v4` (Dev `82.76` N=1, `+3.38` vs `v2` | `ROUGE-L=0.5236`, `BERTScore=0.8721`, `Diag=0.6518`, `G-Eval=4.41`, 4 DEV errors)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=low`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `gladiator_ci_v4` DEV Error Diagnostics)
`v4` lifted DEV by `+3.38` (`79.38 -> 82.76`), completely eliminating all `logdx-ci`, `icpc25-gha`, and Sphinx DEV errors while jumping `+0.1479` ROUGE-L, `+0.0615` BERTScore, and `+0.0618` Diag v1.1 — **but `G-Eval` dipped `4.55 -> 4.41`** due to 4 concrete root causes exposed by `v4`'s 4 DEV errors:
1. **Anti-Pattern "Edit the Unit Test" Fixes (`lca-ci-builds-repair::164` `g_eval=3.5`, `lca-ci-builds-repair::111` `g_eval=2.5`):** Forcing Bullet 3 to start with `Update <repo file>` when only test files ranked first caused the model to advise modifying `tests/ui/test_editor.py` and `test/test_extractor.py` instead of fixing the underlying application/naming defects.
2. **Pytest `file.py:line: Exception` & Upward Traceback Cutoff (`lca-ci-builds-repair::143`, `164`):** Pytest exception lines without a trailing colon (e.g. `khal/ui/editor.py:456: WidgetError`) scored `0`, and `before=3` above `E   Error` sliced off application source stack frames.
3. **Modified Test Files Demoted in Pre-Commit Diffs (`lca-ci-builds-repair::117`):** Ranking `is_test=True` below incidental stack frames pushed `diff --git` modified test files (e.g. `test_sync_tb.py`) behind Go timeout stack files (`watcher.go`).
4. **Over-Compressed Bullet 3 Word Budget (`38-65 words` + 5-step Bullet 2):** Listing 5 verbose matrix step names consumed ~28 words in Bullet 2, starving Bullet 3 of space for concrete code/symbol/command remediation (`geval_actionability = 4.38`).

## Architectural & Code Changes
- **Tier-4 Categorized Evidence Index (`max_signals_chars=1060`):** Separates `Flagged/modified files:` (Tier-4 diff/lint/format/compiler files — without demoting modified test files) from `Source files:` and `Test files:`, and adds `file:line: Exception` (no trailing colon) to Tier-1 anchors.
- **Upward Pytest Traceback + Diversity LogSieve (`log_budget_chars=9400`):** Walks up to 24 lines upward across `_ _ _ _` and indented code lines above `E   Error` / `Traceback` to keep application source frames inside `reduced_log`.
- **2-Shot Canonical Prompt + Application-vs-Test Fix Policy (`48-78 words`):** Adds 2 compact synthetic canonical exemplars (lint/format + app-bug unit test), caps verbatim step listing at 4 steps, and explicitly instructs targeting application code rather than weakening test assertions.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
