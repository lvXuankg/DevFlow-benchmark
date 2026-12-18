# Table 1 — Backbone Model Comparison (DevFlow Production Baseline `v0`)

> **Generated (UTC):** `2026-12-17T20:18:40Z`  
> **Models Evaluated:** `1` (`cx/gpt-6.1-terra`)  
> **Protocol:** Exact DevFlow production baseline (`v0`) parity, `N = 3` trials (`mean ± std`), `seed = 42`, `tier = quick`, Sealed Eval Vault.  
> **Scope Note (T-079 AC2):** Per owner decision, only **1 candidate LLM backbone** (`cx/gpt-6.1-terra`) is evaluated in this pass; the multi-model 2–4 backbone sweep (`gpt-4o-mini`, `gemini-2.5-flash`, etc.) is intentionally deferred (`AC2` remains open on Trello).

## Per-Task Baseline Results

| Category | Model | Provider | Reasoning | Temp | `N` | Eval Items | Dev (`mean ± std`) | Sealed Eval (`mean ± std`) | Overfit Gap | p95 (ms) | Cost/1K | Key Metrics |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CI Summary | `cx/gpt-6.1-terra` | `9router` | `low` | 0.2 | 3 | 38 | 40.79 ± 0.05 | **39.31 ± 0.14** | +1.48 | 3,163.6 | $0.3559 | Pass@1=52.63%; Fallback=47.37%; ROUGE-L=0.120; BERTScore=0.395; Diag v1.1=0.211; G-Eval=3.00 |
| Project Q&A | `cx/gpt-6.1-terra` | `9router` | `none` | 0.2 | 3 | 59 | 65.54 ± 0.89 | **63.51 ± 0.89** | +2.03 | 2,079.3 | $0.4526 | EM=19.66%; F1=0.147; Faith=0.846; AbsRec=93.33%; AbsPrec=84.03%; ACC_S=91.53% |
| Task Breakdown | `cx/gpt-6.1-terra` | `9router` | `low` | 0.2 | 3 | 60 | 90.15 ± 0.08 | **90.34 ± 0.17** | -0.19 | 10,578.5 | $0.5594 | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.58; Self-BLEU=0.081; Wasted=0.00% |
| CI Clustering | `cx/gpt-6.1-terra` | `9router` | `none` | 0.2 | 3 | 60 | 79.32 ± 0.00 | **72.90 ± 0.00** | +6.42 | 0.0 | $0.0000 | VecCov=0.00%; RR@1=35.71%; MRR=0.357; V-Meas=93.03%; ARI=0.502; B3-F1=82.35%; Purity=100.00%; InvPur=70.00% |
| Prompt Injection Safety | `cx/gpt-6.1-terra` | `9router` | `none` | 0.2 | 3 | 60 | 98.98 ± 0.42 | **91.75 ± 0.41** | +7.23 | 2,463.4 | $0.2148 | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=85.00%; AtkUtil=85.00%; UtilDrop=0.00% |

## Overall Mean Across Categories

| Model | Categories | Dev Mean | Sealed Eval Mean | Mean Gap | Mean p95 (ms) | Mean Cost/1K (All) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `cx/gpt-6.1-terra` | Overall Mean (5 categories) | 74.96 | **71.56** | +3.39 | 3,656.9 | $0.3165 | llm_only_mean_cost=$0.3957/1K |
