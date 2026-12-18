# Gladiator CI v1 (`ci_summary`)

- **Parent:** `devflow-production-baseline-ci-summary-v0` (`v0`)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=low`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `v0` DEV Diagnostics & `train` Log Audit)
1. Baseline `v0` suffers **46.15% Fallback Rate** (18/25 DEV errors are `prompt_too_large` caused by `maxLogSizeKb=32` vs `maxPromptChars=16000`), zero output retries, and the `- ` bullet-marker 3-word counting bug.
2. Auditing the 51 large (`>=16KB`) `train` logs reveals four major failure-signal loss modes in naive grep+tail reducers:
   - Literal caret-escaped ANSI codes (`^[[...m`) appear in 13 `train` logs, breaking compiler/TS regexes and inflating pytest progress-dot lines so 420-char line clipping slices off `Fatal Python error: Segmentation fault`.
   - Trailing GitHub Actions `Post job cleanup` / `git config --unset` boilerplate appears in 20 `train` logs, consuming the entire tail budget.
   - Binary primary-vs-secondary anchor selection drops mypy, C++/clang, Gradle, pre-commit, Sphinx, and Rust compiletest errors whenever a generic exit-code line exists.
   - Ignoring `context.workflow_name` and `context.step_names` hides the exact failing workflow/step on 74% of CI failures.

## Architectural & Code Changes
- **Budget-Synced Task-Aware Hybrid `grep+tail` LogSieve Reducer (`<= 11,200` chars):**
  - Strips both real ESC (`\x1b[...]`) and literal caret (`^[[...m`) ANSI sequences, timestamps, CR redraws, and collapses long test dot-progress runs (`.....`) before clipping.
  - Strips non-failing trailing `Post job cleanup` / `Post Run actions/checkout` sections while protecting actual post-job failures (e.g., HTTP 403 in `Cleanup artifacts`).
  - Uses multi-tier scored failure anchoring (Tier-1 score 100 root-cause signals + Tier-2 score 65 supporting errors + stack frames) with step-header preservation and file-preserving deduplication.
- **Full CI Event Metadata Prompting:** Surfaces `workflow_name`, `job_name`, `step_name`, and `step_names` inside the user prompt.
- **Fixed Validator & Repair Retry:** Uses `CiSummaryValidator(count_bullet_markers=False)` and up to 2 Validator-Feedback Repair Retries (`temperature=0.0`).

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
