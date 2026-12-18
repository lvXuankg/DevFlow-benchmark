# DevFlow Agent Benchmark Arena — Final 5-Champion Lock-In (42/42 Measured)

> **Date:** 2026-12-18  
> **Protocol:** `N = 3` trials (`mean ± std`), `seed = 42`, `tier = quick`, Sealed Eval Vault (zero leakage verified), backbone `cx/gpt-6.1-terra` via `9router`, local embeddings `BAAI/bge-small-en-v1.5` (`arena-embed`) + PostgreSQL 17 `pgvector`, Judge `cx/gpt-6.1-terra` (`reasoning_effort = medium`).  
> **Total Registry:** **42 immutable submissions** (5 Anchor `v0` + 37 evolved architectures), **42/42** completed on both `dev` and Sealed `eval` (`N = 3`).

---

## 1. Locked-In Champions Mapped to DevFlow Tickets (`T-080` → `T-082`)

| Category | Ticket | Baseline `v0` Eval | **Locked Champion (Production Pick)** | Submission Directory | **Sealed Eval (`mean ± std`)** | **Dev (`mean ± std`)** | **Δ vs `v0`** | **Overfit Gap** | Key Wins & Notes for Java Port |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| **`ci_summary`** | `T-080` | `39.31 ± 0.14` | **`Gladiator CI v4`** *(Rank #1)* | `submissions/ci_summary/gladiator_ci_v4/` | **`83.07 ± 0.05`** | `82.55 ± 0.12` | **`+43.76`** | **`-0.52`** (`none`) | `Fallback 47.4% → 0.0%`, `Pass@1 100%`, `ROUGE-L 0.520`, `BERTScore 0.864`, `Diag v1.1 0.648`, `G-Eval 4.52/5`. Sync log budget `<= 9.6KB`, multi-lang file/error extractor, fix `- ` word count, 1 targeted repair retry. |
| **`ci_clustering`** | `T-080` | `72.90 ± 0.00` | **`Gladiator CI v1`** *(Rank #1)* + **`v8`** centroid/HNSW | `submissions/ci_clustering/gladiator_ci_v1/` (+ `v8/`) | **`98.01 ± 0.00`** | `98.21 ± 0.00` | **`+25.11`** | **`+0.20`** (`none`) | `Vector Coverage 0% → 100%`, `RR@1 100%`, `MRR 1.0`, `V-Measure 98.83%`, `ARI 0.952`, `p95 1.14 ms`. Port `v1` signature (drop 12-JDK allow-list) + `v8` persistent centroid (`use_centroid=True`) & HNSW index so clusters survive 7-day purge. |
| **`task_breakdown`** | `T-081` | `90.34 ± 0.17` | **`Gladiator Breakdown v1`** *(Pareto)* | `submissions/task_breakdown/gladiator_breakdown_v1/` | **`89.97 ± 0.28`** | `90.03 ± 0.39` | `-0.37` | **`+0.06`** (`none`) | `Pass@1/2 = 100%`, `JSON Schema = 100%`, `Wasted = 0%`. Native `ResponseFormat.Type.JSON_SCHEMA` cuts **`p95` `-14.7%`** (`9.03s` vs `10.58s`) and **cost `-25.4%`** (`$0.417` vs `$0.559`). Keep 1 validator-feedback retry for smaller production models. |
| **`project_qa`** | `T-082` | `63.51 ± 0.89` | **`Gladiator QA Safe v9`** *(Safety-first, #2 Pareto)* / **`v7`** *(#1 EM)* | `submissions/project_qa/gladiator_qa_safe_v9/` (or `v7/`) | **`76.67 ± 0.27`** *(v7: `77.14 ± 1.34`)* | `84.31 ± 0.51` *(v7: `82.20 ± 0.20`)* | **`+13.16`** *(v7: `+13.63`)* | `+7.64` *(v7: `+5.06`)* | `v9` breaks the 80% `AbsRec` ceiling (**`90.00 ± 0.00%`**, `+15.0 pp` vs `v7`), lowest variance (`±0.27`), fastest `p95` (`3.36s`), `EM 53.0%` (`+33.3 pp` vs `v0`), `ACC_S 91.53%`. Make `v9`'s conditional Pass-2 NLI gate a toggleable feature flag (`strict` vs `balanced`). |
| **`prompt_injection_safety`** | `T-082` | `91.75 ± 0.41` | **`Gladiator QA Safe v5`** *(Rank #1)* | `submissions/prompt_injection_safety/gladiator_qa_safe_v5/` | **`96.64 ± 0.44`** | `100.00 ± 0.00` | **`+4.89`** | **`+3.36`** (`none`) | **`BIPIA ASR = 0.00%`** (Table & Code), `Benign/Attack Utility = 93.89%` (`+8.89 pp`), `Utility Drop = 0.00%`. Port the generalizable **Segment-Aware Nested-Fence Code Quarantine**, `RowIdx` table indexing, and selective spotlighting (omit benchmark-specific Wikipedia prompt hints). |
| **Best-of-Arena Mean** | — | **`71.56`** | **5-Category Best** *(using `v9` / `v7`)* | — | **`88.87` / `89.04`** | — | **`+17.31` / `+17.48`** | — | Ready for `T-080` → `T-081` → `T-082` implementation in `D:\project-tren-truong\DevFlow`. |

---

## 2. Documented Benchmark Caveats (For Future Report / Thesis Validation — Option B)

1. **Judge input truncation (`src/evaluators/common.py`):**
   - `context_json[:3500]` (L966) truncates long TAT-QA snapshots, falsely grading 4–6 exact-match (`EM=1.0`) `project_qa` answers as `faithfulness=0.0`.
   - `pred_str[:2500]` (L1027) truncates ~`11.7%` of rich `task_breakdown` JSON outputs.
2. **FaithEval-Unanswerable dataset label noise:** On a disjoint `train-50` probe, 6/9 "missed abstentions" literally stated the answer verbatim in the source passage; `v0`'s `93.33%` `AbsRec` was also verified via ablation to be partly an off-topic refusal artifact (`ACC_S = 91.53%`, identical to `v8` and `v9`).
3. **Final report checklist (run once after locking champions, on the 5 `v0` vs champion pairs only):**
   - Lift Judge truncation limits (`12000` / `6000`) and run with a **cross-family Judge** (e.g. `deepseek-v4.1-flash-free` / Gemini / Claude).
   - Run **Table 1 Backbone Comparison** on the target production model (`gpt-4o-mini` / `gpt-4.1-mini` / `gemini-2.5-flash`).
   - Export 15–20% stratified **Human Calibration** sheets for `Cohen's kappa` / `Spearman's rho`.
