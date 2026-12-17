# Gladiator CI v3 (`ci_summary`)

- **Parent:** `gladiator_ci-ci-summary-v2` (DEV `79.38±0.06`, Sealed Eval `79.79±0.20`, Overfit `-0.41`, Rank `#1`, 3 DEV errors)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=low`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `gladiator_ci_v2` DEV Error Diagnostics & Pareto Comparison)
Inspecting `gladiator_ci_v2`'s 3 remaining DEV errors and `compare v1 vs v2`:
1. **`.tox` / `site-packages` Own-Repo Filtering (`lca-ci-builds-repair::164`, `diag=0.23`):** `v2`'s `_SITE_PKG_NOISE_RE` discarded `.tox/.../site-packages/<repo_pkg>/...` frames, hiding application source files (e.g. `khal/ui/editor.py`) installed inside `tox` virtualenvs. Unwrapping `site-packages/<pkg>/...` when `<pkg>` matches tokens derived from `repo` recovers repo source paths across all tox/nox/conda Python projects.
2. **Sphinx Dotted Module vs `.py` File Path (`lca-ci-builds-repair::68`, `diag=0.40`):** `v2` emitted dotted module names (`optuna.samplers._tpe.sampler.TPESampler`) instead of resolving `docstring of ...` to repo-relative `.py` paths (`optuna/samplers/_tpe/sampler.py`).
3. **False-Positive Citation Retries (`p95 Latency +160ms` in `v2`):** Checking citations only against the truncated `reduced_log` caused unnecessary retries when a cited file came from the raw log or bare filenames. Checking explicit slash-paths against the full-log basename index removes latency overhead while keeping hallucination protection.
4. **Historical-Fix Cluster RAG (LogSage ASE '25):** Connecting multi-language CI failure signatures (shared with `ci_clustering`) to 13 `train`-derived historical failure clusters injects concise remediation playbooks (`<= 180` chars) to boost root-cause precision & fix actionability while trimming `log_budget_chars` to `7,800` and target length to 38–68 words.

## Architectural & Code Changes
- **Failure-Cluster Historical-Fix RAG (`historical_fix_clusters.json`, `train`-only):** 13 canonical failure clusters matched via multi-language signature rules + TF-IDF cosine (`sim >= 0.25`), injecting a 1-line `[HISTORICAL FIX CLUSTER]` remediation hint.
- **Repo-Aware Path Unwrapping & Sphinx `.py` Resolution:** Unwraps own-repo `site-packages/` / `dist-packages/` paths using `repo` package tokens; resolves `docstring of a.b.c.Class` -> `a/b/c.py`.
- **Full-Log Citation Grounding Verifier:** Verifies slash-path citations against `all_log_basenames` collected from all cleaned lines prior to truncation.
- **Compact 7.8KB Budget & 38–68 Word Prompting:** Improves latency and Cost/1K while increasing lexical & semantic density.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
