# Gladiator CI v6 (`ci_summary`)

- **Parent:** `gladiator_ci-ci-summary-v4` (Dev `82.76` N=1, `+3.38` vs `v2` | `ROUGE-L=0.5236`, `BERTScore=0.8721`, `Diag=0.6518`, `G-Eval=4.41`)
- **Category:** `ci_summary`
- **Model:** `cx/gpt-6.1-terra` via `9router` (`reasoning_effort=medium`, `temperature=0.0`, `max_tokens=512`)

## Hypothesis (Grounded in `v4` vs `v5` Ablation Diagnostics)
Comparing `v4` (`82.76`) and `v5` (`81.57`):
1. **Why `v5` Lost `-1.19` vs `v4`:** Adding 2 few-shot exemplars + expanding target word count to `48-78w` + capping steps at 4 cut `ROUGE-L` (`0.5236 -> 0.4820`), `BERTScore` (`0.8721 -> 0.8521`), added `+$0.14/1K` token overhead, and biased `cowrie` (`lca-ci-builds-repair::195`) toward Ruff-only lint diagnosis (`g_eval=2.0`).
2. **What `v5` Proved Works:** The Application-vs-Test Root-Cause Fix rule completely eliminated `khal` (`lca-ci-builds-repair::164`) and `gallery-dl` (`lca-ci-builds-repair::111`) from DEV errors!
3. **Deep Reasoning (`reasoning_effort=medium`) Without Output Bloat:** Upgrading `v4` cleanly to `reasoning_effort="medium"` (matching the LLMJudge's depth) lets the model trace stack frames & multi-hook failures accurately while keeping `v4`'s zero-shot, 9.6KB, 40–65w single-sentence canonical format intact — targeting **G-Eval `4.70–4.85+`** on top of `v4`'s **`ROUGE-L=0.52+`, `BERTScore=0.87+`, `Diag=0.65+`**!

## Architectural & Code Changes
- **Branches directly from `v4` (`parent_id=gladiator_ci-ci-summary-v4`):** Removes `v5`'s few-shot turns & 48–78w verbosity; restores full 9.6KB LogSieve budget and 5-step verbatim preservation.
- **Model Reasoning Upgrade:** Sets `reasoning_effort = "medium"` (`temperature = 0.0`, `max_tokens = 512`).
- **Surgical Evidence Index & LogSieve Upgrades:** Adds Tier-4 priority exclusively for true diff/formatter-modified files (`diff --git`, `would reformat`, `Fixing`, `Rewriting`, `Imports are incorrectly sorted`, codespell `==>`) without suppressing tracebacks or mypy frequency ranking; adds `file:line: Exception` Tier-1 detection, upward pytest traceback walk (up to 20 lines), and Go `_testmain.go` filtering.
- **Canonical Prompt Refinement:** Keeps strict single-sentence 40–65w compactness, enforces Application-vs-Test root-cause fixes, and forbids paraphrasing file paths.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev` and `promote`.)*
