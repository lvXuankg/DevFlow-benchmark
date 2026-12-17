# Gladiator CI v2 (`ci_summary`)

- **Parent:** `gladiator_ci-ci-summary-v1` (DEV `78.73±0.20`, Sealed Eval `78.93±0.02`, Overfit `-0.20`, Rank `#1`, 4 DEV errors)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=low`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `gladiator_ci_v1` DEV Error Diagnostics)
Inspecting all 4 remaining DEV errors in `gladiator_ci_v1` (`4/39`, all `low_diagnosis_quality`):
1. **Sphinx & Doctest Blind Spot (`lca-ci-builds-repair::68`, `g_eval=3.0`, `diag=0.29`):** Sphinx outputs warnings in `file.py:docstring of ...:line: WARNING:` format (not start-of-line `WARNING:`), so `v1` missed the warning details and deflected with *"reduced log does not show the warning details"*.
2. **Multi-Failure Truncation (`argocd-race-conditions-batch5-v2-001`, `g_eval=3.0`; `lca-ci-builds-repair::117`, `g_eval=2.0`):** In multi-failure Go race and pre-commit runs, heavy trace windows crowded out the 3rd failing test or the Python files modified by `ruff`/`black-jupyter`.
3. **Missing Application Source File Citation (`lca-ci-builds-repair::164`, `g_eval=5.0`, `diag=0.26`):** The summary cited only the test file (`tests/ui/test_editor.py`) while omitting the repository source file (`khal/ui/editor.py`) from the stack trace.
4. **Pareto Latency/Cost Overhead (`p95=4320ms`, `Cost/1K=$0.7228`):** Bold markdown labels (`**Root cause:**`) wasted output tokens and `log_budget_chars=11200` fed unnecessary tail/window padding.

## Architectural & Code Changes
- **Deterministic Log Evidence Extractor (`[VERIFIED LOG SIGNALS]`):** Single-pass O(N) extraction across all cleaned lines *before* truncation, emitting a compact `<=760`-char header listing unique failing tests, repo-relative source & test files (prioritizing non-test source files + Sphinx docstring modules), failed pre-commit hooks/Gradle tasks, and top Tier-1 error headlines.
- **Sphinx & Doctest Tier-1 Capture:** Adds `file:line: WARNING:` / `docstring of ...: WARNING:` and `Doctest summary` to Tier-1 anchors.
- **Structured Diagnostic Prompting & Tighter 8.8KB Budget:** Removes bold-prefix overhead, targets concise 45–75 content words, and lowers `log_budget_chars` from `11,200` to `8,800` chars to improve latency and cost.
- **Citation & Grounding Verifier:** Post-generation verifier checks that cited file paths exist in the log/metadata and catches false *"details omitted"* deflections when Tier-1 signals exist, triggering up to 2 targeted repair retries.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
