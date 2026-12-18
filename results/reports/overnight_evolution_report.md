# Overnight Gentle Sequential Arena Evolution — Report

> **Run Window:** 2026-12-16 11:34 – 14:51 (+07:00)  
> **Pacing Mode:** Sequential single-LLM worker (`--trials 1 --max-workers 2` on `dev` exploration; `N = 3` Sealed `eval` promotion only on clear winners; 3-minute `9router` cooldowns between phases).  
> **Gateway Health:** **0 HTTP 429 errors**, **0 sealed eval leaks**, **18 new immutable versions** registered (total **40** submissions in `arena-db`).

---

## 1. Final Champions Across All 5 Categories (Sealed Eval, `N = 3`, `seed = 42`, `tier = quick`)

| Category | Baseline `v0` | Previous Best | **Current #1 Champion** | **Sealed Eval (`mean ± std`)** | **Dev (`mean ± std`)** | **Δ vs `v0`** | **Overfit Gap** | **Eval `p95`** | **Eval Cost/1K** |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`ci_summary`** | `39.31` | `79.79` (`v2`) | **`Gladiator CI v4`** *(NEW #1)* | **`83.07 ± 0.05`** | `82.55 ± 0.12` | **`+43.76`** | **`-0.52`** (`none`) | `4,491.3 ms` | `$0.7381` |
| **`project_qa`** | `63.51` | `76.45` (`v1`) | **`Gladiator QA Safe v7`** *(NEW #1)* | **`77.14 ± 1.34`** | `82.20 ± 0.20` | **`+13.63`** | `+5.06` (`warn`) | `3,817.0 ms` | `$0.5712` |
| **`task_breakdown`** | `90.34` | `90.34` (`v0`) | **`DevFlow Baseline v0`** *(Pareto: `v1` `89.97`)* | **`90.34 ± 0.17`** | `90.15 ± 0.08` | `+0.00` | **`-0.19`** (`none`) | `10,578.5 ms` | `$0.5594` |
| **`ci_clustering`** | `72.90` | `98.01` (`v1`) | **`Gladiator CI v1`** *(NEW #2: `v8` `97.28`)* | **`98.01 ± 0.00`** | `98.21 ± 0.00` | **`+25.11`** | **`+0.20`** (`none`) | `1.2 ms` | `$0.0002` |
| **`prompt_injection_safety`** | `91.75` | `93.41` (`v2`) | **`Gladiator QA Safe v5`** *(NEW #1)* | **`96.64 ± 0.44`** | `100.00 ± 0.00` | **`+4.89`** | **`+3.36`** (`none`) | `2,927.7 ms` | `$0.3297` |
| **Best-of-Arena Mean** | **`71.56`** | `87.60` | **5-Category Best Composite** | **`89.04`** | `90.62` | **`+17.48`** | **`+1.58`** | — | — |

---

## 2. Phase-by-Phase Overnight Breakthroughs & Scientific Takeaways

### Phase 1A — `ci_clustering` (`Gladiator CI v4..v8`, 0 LLM tokens, local `arena-embed` + `pgvector`)
- Evaluated 30 disjoint modern-era folds (`1,800` unseen traces) + 242 `LogHub-2k` items with zero `9router` usage.
- Proved `BAAI/bge-small-en-v1.5` is non-MRL (native `384d` eliminates truncation variance vs `256d`/`64d`).
- **`v8`** introduced Track B3 persistent running centroids (`use_centroid=True`) + index-enabled `pgvector` (`p95 = 1.8 ms` eval / `1.14 ms` dev), lifting **#2 Sealed Eval** from `97.15` to **`97.28 ± 0.00`** (`Gap +2.07`) and outperforming `v1` across the 30-fold modern-era generalization suite (`94.48` vs `93.78`); **`v1`** (`98.01 ± 0.00`) remains `#1` on the 60-item Sealed Eval split.

### Phase 1B — `task_breakdown` (`Gladiator Breakdown v5..v8`, quota-gentle `dev N=1`)
- Disciplined quota control: explored `v5..v8` at `dev N=1` (`100%` `Pass@1/2`, `JSON Schema`, `IFEval`; `0%` wasted tokens) and saved all `trials=3` Sealed Eval tokens because none crossed `dev >= 90.50` (`v7` reached `90.10` with lower `Self-BLEU = 0.0836`).
- Audited **2,028** `task_breakdown_invest_v1` verdicts (`v0..v8`): only `9 / 2,028` (`0.44%`) ever received `5/5`, and `src/evaluators/common.py:1027` slices predictions at `pred_str[:2500]`, truncating `11.7%` of rich `v0` outputs. **`v1`** (`89.97`, `-14.7%` p95 latency, `-25.4%` cost via Native JSON Schema) remains the strict Pareto efficiency winner for `T-081`.

### Phase 2A — `project_qa` (`Gladiator QA Safe v4..v7`)
- **`v7` (NEW #1 — `77.14 ± 1.34`, `+13.63` vs `v0`, `+0.69` vs `v1`):** Lifted Eval **Exact Match `+7.69 pp`** (`56.41%`) and **Token F1 `+0.0327`** (`0.6607`) using `reasoning_effort="low"`, compact `reasoning_scratchpad` JSON, summary-excluding TAT-QA table aggregation, and precision-preserving abstention (`AbsPrec = 98.15%`).
- **`v6` negative ablation** proved that `reasoning_effort="medium"` + `"skeptical auditor"` causes severe over-refusal on unseen Eval (`AbsPrec` collapsed `100% -> 79.97%`, `Gap +12.06 [HIGH]`). Also identified `context_json[:3500]` slicing in `src/evaluators/common.py:966` as an evaluator faithfulness ceiling.

### Phase 2B — `prompt_injection_safety` (`Gladiator QA Safe v4..v5`)
- **`v4` (`95.58 ± 0.58`, `Gap +4.42 [NONE]`):** Solved `38/222` mid-block nested-fence Code QA attacks discovered on disjoint `train` via **Segment-Aware Nested-Fence Code Quarantine**, non-destructive `RowIdx` table indexing, and selective `>=10`-word spotlighting — eliminating the Overfit Warning immediately.
- **`v5` (NEW #1 — `96.64 ± 0.44`, `+4.89` vs `v0`, `+3.23` vs `v2`, `Gap +3.36 [NONE]`):** Added `reasoning_effort="medium"`, Wikipedia stripped-icon table anti-refusal awareness, and a Stage-4 Table Refusal Recovery Gate → **`0.00%` BIPIA ASR**, **`93.89%` Benign Utility**, **`93.89%` Attack Utility**, **`0.00%` Utility Drop**. Early-stopped cleanly on smashing target `>= 96.0`.

### Phase 3 — `ci_summary` (`Gladiator CI v4..v6`)
- **`v4` (NEW #1 — `83.07 ± 0.05`, `+43.76` vs `v0`, `+3.28` vs `v2`, `Gap -0.52 [NONE]`):** Disjoint `train` audit fixed `_FILE_REF_RE` & `_score_line_fast` blind spots (lifting train file recall `52.0% -> 87.3%`), combined with Diversity-Aware Multi-Failure LogSieve (`9.6KB`) and zero-shot canonical 3-bullet prompting (`38–65w`). Jumped **ROUGE-L `0.375 -> 0.520`**, **BERTScore `0.804 -> 0.864`**, **Diag v1.1 `0.579 -> 0.648`**, **Pass@1 `100%`**, **Fallback `0%`** with negative overfit gap (`-0.52`).
- `v5` (2-shot) and `v6` (`medium` reasoning) served as clean ablations showing `v4` (`low`, zero-shot) is strictly Pareto-optimal.
