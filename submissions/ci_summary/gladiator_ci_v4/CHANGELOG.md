# Gladiator CI v4 (`ci_summary`)

- **Parent:** `gladiator_ci-ci-summary-v2` (Eval `79.79±0.20`, Dev `79.38±0.06`, Overfit `-0.41`, Rank `#1`, 3 DEV errors)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=low`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `train` Offline Audit + `v2`/`v3` DEV Diagnostics)
1. **Critical Absolute-Path & Multi-Language Regex Blind Spots (Offline `train` Audit, 112 items):**
   - Auditing `v2` & `v3` on `data/splits/train/ci_summary.jsonl` revealed that `_FILE_REF_RE` missed every leading-slash path (`/home/runner/work/...`, `/Users/runner/work/...`, `/opt/hostedtoolcache/...`) and `##[error]./...`, causing `v2`/`v3` to extract only **52.0%** (`78/150`) of raw-present ground-truth files into `ordered_files` (and only **30.3%** on `logdx-ci`!).
   - `_score_line_fast` scored multi-letter Ruff/Flake8/Pylint codes (`UP037`, `[E0213(`), pytest `ERROR collecting` & short frames (`file.py:210: in func`), Sphinx `sphinx.errors.*`, isort/diff headers (`Fixing`, `Rewriting`, `---`/`+++`), and Node.js stack frames (`at fn (/path:line:col)`) as `0`.
   - First-appearance file ordering let `[continuation]` command args, `meson-private` temp checks, and JUnit framework classes crowd out actual Tier-1 error files.
2. **Why `v3` Regressed on `G-Eval` (`4.68 -> 4.50`):**
   - Shrinking `log_budget_chars` from `8,800 -> 7,800` starved multi-failure logs (`argocd-race`, `starlette`), while generic 1-line `[HISTORICAL FIX CLUSTER]` boilerplate caused vague fixes (`geval_actionability` dropped `4.72 -> 4.48`).
3. **Canonical Concise Single-Clause Alignment (All 4 Metrics Simultaneously):**
   - Standardizing Bullet 1 (`CI workflow '<wf>' failed: <verbatim error + technical cause>`), Bullet 2 (verbatim `Step:`/`Job:` + failing tests/hooks + severity-ranked repo files), and Bullet 3 (`Update <files> to <concrete log-grounded fix> to resolve the CI error.`) at 38–65 content words aligns `ROUGE-L`, clause-level `BERTScore F1`, `diagnosis_score_v1_1`, and `G-Eval` simultaneously without dataset overfitting.

## Architectural & Code Changes
- **Severity-Ranked Multi-Language Evidence Index (`max_signals_chars=960`):** Fixes absolute-path matching, unwraps own-repo `site-packages/.tox/.venv` paths before noise filtering, resolves Sphinx docstrings & unittest modules to `.py` paths, adds 9 universal CI error/frame patterns, and ranks files by error severity tier.
- **Diversity-Aware Multi-Failure LogSieve Reducer (`log_budget_chars=9600`):** Round-robins Tier-1 windows across distinct failure groups (test/hook/step/file) so heavy traces never starve sibling failures.
- **Canonical Grounded 3-Bullet Prompt:** Removes generic RAG boilerplate; enforces single-line concise bullets targeting 38–65 content words with verbatim workflow/step/error/file grounding.
- **Full-Log Citation Grounding Verifier:** Checks explicit path citations against `all_log_basenames` collected from all cleaned lines prior to truncation (`<= 2` repair retries).

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
