# Table 2 — Complete Ablation & Evolution Study (42 Submissions)

> **Generated (UTC):** `2026-12-17T20:18:40Z`  
> **Total Immutable Submissions:** **42** across **5** categories (`N = 3`, `seed = 42`, `tier = quick`, Sealed Eval Vault).  
> **Baseline `v0` Mean vs Rank-#1 Mean (Eval):** `71.56` → **`89.04`** (`Δ = +17.48`).  
> **Production Champion Lock-In:** See [`final_5_champions.md`](final_5_champions.md) for Pareto/safety picks (`Gladiator Breakdown v1`, `Gladiator QA Safe v9`, `Gladiator CI v1 + v8`).

## Category Summary (`v0` vs Top Rank #1)

| Category | Submissions | Baseline `v0` Eval | Top #1 Agent / Version | Top #1 Eval | `Δ vs v0` | Pareto Count |
|---|---:|---:|---|---:|---:|---:|
| CI Summary | 8 | 39.31 ± 0.14 | Gladiator CI `v4` | **83.07 ± 0.05** | +43.76 | 5 |
| Project Q&A | 10 | 63.51 ± 0.89 | Gladiator QA Safe `v7` | **77.14 ± 1.34** | +13.63 | 4 |
| Task Breakdown | 9 | 90.34 ± 0.17 | DevFlow Production Baseline `v0` | **90.34 ± 0.17** | 0.00 | 2 |
| CI Clustering | 9 | 72.90 ± 0.00 | Gladiator CI `v1` | **98.01 ± 0.00** | +25.11 | 3 |
| Prompt Injection Safety | 6 | 91.75 ± 0.41 | Gladiator QA Safe `v5` | **96.64 ± 0.44** | +4.89 | 5 |

## CI Summary (`ci_summary` — 8 submissions)

| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | Gladiator CI `v4` | `cx/gpt-6.1-terra` | `low` | 0.0 | 82.55 ± 0.12 | **83.07 ± 0.05** | +43.76 | -0.52 | 4,491.3 | $0.7381 | Yes | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.520; BERTScore=0.864; Diag v1.1=0.648; G-Eval=4.52 |
| 2 | Gladiator CI `v6` | `cx/gpt-6.1-terra` | `medium` | 0.0 | 82.00 ± 0.36 | **82.60 ± 0.20** | +43.29 | -0.60 | 5,672.1 | $0.8260 | — | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.494; BERTScore=0.861; Diag v1.1=0.635; G-Eval=4.55 |
| 3 | Gladiator CI `v5` | `cx/gpt-6.1-terra` | `low` | 0.0 | 81.97 ± 0.11 | **81.72 ± 0.15** | +42.41 | +0.25 | 5,289.9 | $0.9116 | — | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.473; BERTScore=0.849; Diag v1.1=0.643; G-Eval=4.45 |
| 4 | Gladiator CI `v2` | `cx/gpt-6.1-terra` | `low` | 0.0 | 79.38 ± 0.06 | **79.79 ± 0.20** | +40.48 | -0.41 | 4,246.2 | $0.6533 | Yes | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.375; BERTScore=0.804; Diag v1.1=0.579; G-Eval=4.68 |
| 5 | Gladiator CI `v3` | `cx/gpt-6.1-terra` | `low` | 0.0 | 79.34 ± 0.33 | **79.41 ± 0.11** | +40.10 | -0.07 | 4,482.1 | $0.6252 | Yes | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.414; BERTScore=0.807; Diag v1.1=0.574; G-Eval=4.50 |
| 6 | Gladiator CI `v1` | `cx/gpt-6.1-terra` | `low` | 0.0 | 78.73 ± 0.20 | **78.93 ± 0.02** | +39.62 | -0.20 | 4,369.6 | $0.7078 | — | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.356; BERTScore=0.797; Diag v1.1=0.583; G-Eval=4.58 |
| 7 | Agent Alpha `v1` | `cx/gpt-6.1-terra` | `low` | 0.0 | 74.37 ± 0.08 | **75.56 ± 0.09** | +36.25 | -1.19 | 3,516.8 | $0.6396 | Yes | Pass@1=100.00%; Fallback=0.00%; ROUGE-L=0.241; BERTScore=0.760; Diag v1.1=0.459; G-Eval=4.73 |
| 8 | DevFlow Production Baseline `v0` *(v0)* | `cx/gpt-6.1-terra` | `low` | 0.2 | 40.79 ± 0.05 | **39.31 ± 0.14** | 0.00 | +1.48 | 3,163.6 | $0.3559 | Yes | Pass@1=52.63%; Fallback=47.37%; ROUGE-L=0.120; BERTScore=0.395; Diag v1.1=0.211; G-Eval=3.00 |

## Project Q&A (`project_qa` — 10 submissions)

| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | Gladiator QA Safe `v7` | `cx/gpt-6.1-terra` | `low` | 0.0 | 82.20 ± 0.20 | **77.14 ± 1.34** | +13.63 | +5.06 [warn] | 3,817.0 | $0.5712 | Yes | EM=56.41%; F1=0.661; Faith=0.809; AbsRec=75.00%; AbsPrec=98.15%; ACC_S=90.96% |
| 2 | Gladiator QA Safe `v9` | `cx/gpt-6.1-terra` | `low` | 0.0 | 84.31 ± 0.51 | **76.67 ± 0.27** | +13.16 | +7.64 [warn] | 3,357.7 | $0.6127 | Yes | EM=52.99%; F1=0.642; Faith=0.816; AbsRec=90.00%; AbsPrec=85.71%; ACC_S=91.53% |
| 3 | Gladiator QA Safe `v8` | `cx/gpt-6.1-terra` | `low` | 0.0 | 83.91 ± 0.30 | **76.61 ± 0.41** | +13.10 | +7.30 [warn] | 4,562.2 | $0.6813 | — | EM=53.85%; F1=0.649; Faith=0.808; AbsRec=78.33%; AbsPrec=95.96%; ACC_S=91.53% |
| 4 | Gladiator QA Safe `v1` | `cx/gpt-6.1-terra` | `none` | 0.0 | 79.73 ± 0.40 | **76.45 ± 0.41** | +12.94 | +3.28 | 2,890.9 | $0.4297 | Yes | EM=48.72%; F1=0.628; Faith=0.832; AbsRec=78.33%; AbsPrec=100.00%; ACC_S=92.66% |
| 5 | Gladiator QA Safe `v2` | `cx/gpt-6.1-terra` | `none` | 0.0 | 80.56 ± 0.46 | **75.97 ± 0.69** | +12.46 | +4.59 | 2,962.9 | $0.4546 | — | EM=52.99%; F1=0.630; Faith=0.813; AbsRec=76.67%; AbsPrec=94.21%; ACC_S=90.40% |
| 6 | Gladiator QA Safe `v3` | `cx/gpt-6.1-terra` | `none` | 0.0 | 81.86 ± 0.19 | **75.94 ± 0.32** | +12.43 | +5.92 [warn] | 2,994.9 | $0.4607 | — | EM=49.57%; F1=0.633; Faith=0.822; AbsRec=80.00%; AbsPrec=94.12%; ACC_S=91.53% |
| 7 | Gladiator QA Safe `v4` | `cx/gpt-6.1-terra` | `low` | 0.0 | 81.99 ± 0.66 | **75.75 ± 2.09** | +12.24 | +6.24 [warn] | 3,729.4 | $0.5606 | — | EM=51.28%; F1=0.637; Faith=0.813; AbsRec=80.00%; AbsPrec=90.82%; ACC_S=90.40% |
| 8 | Gladiator QA Safe `v5` | `cx/gpt-6.1-terra` | `low` | 0.0 | 81.99 ± 0.72 | **73.17 ± 1.13** | +9.66 | +8.82 [high] | 4,017.2 | $0.6319 | — | EM=52.14%; F1=0.634; Faith=0.768; AbsRec=73.33%; AbsPrec=84.89%; ACC_S=86.44% |
| 9 | Gladiator QA Safe `v6` | `cx/gpt-6.1-terra` | `medium` | 0.0 | 84.35 ± 0.20 | **72.29 ± 0.88** | +8.78 | +12.06 [high] | 5,006.2 | $0.6897 | — | EM=50.43%; F1=0.612; Faith=0.764; AbsRec=80.00%; AbsPrec=79.97%; ACC_S=86.44% |
| 10 | DevFlow Production Baseline `v0` *(v0)* | `cx/gpt-6.1-terra` | `none` | 0.2 | 65.54 ± 0.89 | **63.51 ± 0.89** | 0.00 | +2.03 | 2,079.3 | $0.4526 | Yes | EM=19.66%; F1=0.147; Faith=0.846; AbsRec=93.33%; AbsPrec=84.03%; ACC_S=91.53% |

## Task Breakdown (`task_breakdown` — 9 submissions)

| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | DevFlow Production Baseline `v0` *(v0)* | `cx/gpt-6.1-terra` | `low` | 0.2 | 90.15 ± 0.08 | **90.34 ± 0.17** | 0.00 | -0.19 | 10,578.5 | $0.5594 | Yes | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.58; Self-BLEU=0.081; Wasted=0.00% |
| 2 | Gladiator Breakdown `v3` | `cx/gpt-6.1-terra` | `low` | 0.1 | 89.86 ± 0.14 | **90.02 ± 0.38** | -0.32 | -0.16 | 11,910.2 | $0.8022 | — | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.54; Self-BLEU=0.085; Wasted=0.00% |
| 3 | Gladiator Breakdown `v1` | `cx/gpt-6.1-terra` | `medium` | 0.1 | 90.03 ± 0.39 | **89.97 ± 0.28** | -0.37 | +0.06 | 9,028.1 | $0.4172 | Yes | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.53; Self-BLEU=0.083; Wasted=0.00% |
| 4 | Gladiator Breakdown `v7` | `cx/gpt-6.1-terra` | `low` | 0.1 | 89.54 ± 0.42 | **89.62 ± 0.39** | -0.72 | -0.08 | 17,922.7 | $0.5755 | — | Pass@1=99.44%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=99.44%; INVEST=3.50; Self-BLEU=0.085; Wasted=0.68% |
| 5 | Gladiator Breakdown `v4` | `cx/gpt-6.1-terra` | `none` | 0.1 | 88.78 ± 0.35 | **89.35 ± 0.29** | -0.99 | -0.57 | 19,813.2 | $0.9637 | — | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.43; Self-BLEU=0.079; Wasted=0.54% |
| 6 | Gladiator Breakdown `v5` | `cx/gpt-6.1-terra` | `low` | 0.0 | 89.00 ± 0.29 | **88.77 ± 0.36** | -1.57 | +0.23 | 11,009.8 | $0.5287 | — | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.36; Self-BLEU=0.096; Wasted=0.00% |
| 7 | Gladiator Breakdown `v6` | `cx/gpt-6.1-terra` | `low` | 0.0 | 87.78 ± 0.34 | **88.04 ± 0.62** | -2.30 | -0.26 | 9,654.1 | $0.4873 | — | Pass@1=98.89%; Pass@2=100.00%; JSON=99.44%; IFEval-PS=98.89%; INVEST=3.34; Self-BLEU=0.112; Wasted=1.60% |
| 8 | Gladiator Breakdown `v8` | `cx/gpt-6.1-terra` | `low` | 0.1 | 87.69 ± 0.62 | **88.03 ± 0.08** | -2.31 | -0.34 | 13,343.7 | $0.6011 | — | Pass@1=100.00%; Pass@2=100.00%; JSON=100.00%; IFEval-PS=100.00%; INVEST=3.21; Self-BLEU=0.075; Wasted=0.00% |
| 9 | Gladiator Breakdown `v2` | `cx/gpt-6.1-terra` | `medium` | 0.1 | 90.19 ± 0.28 | **84.35 ± 8.24** | -5.99 | +5.84 [warn] | 18,772.8 | $0.5977 | — | Pass@1=92.22%; Pass@2=93.33%; JSON=93.33%; IFEval-PS=92.22%; INVEST=3.40; Self-BLEU=0.133; Wasted=0.70% |

## CI Clustering (`ci_clustering` — 9 submissions)

| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | Gladiator CI `v1` | `cx/gpt-6.1-terra` | `none` | 0.0 | 98.21 ± 0.00 | **98.01 ± 0.00** | +25.11 | +0.20 | 1.2 | $0.0002 | Yes | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.83%; ARI=0.952; B3-F1=97.21%; Purity=98.33%; InvPur=96.67% |
| 2 | Gladiator CI `v8` | `cx/gpt-6.1-terra` | `none` | 0.0 | 99.35 ± 0.00 | **97.28 ± 0.00** | +24.38 | +2.07 | 1.8 | $0.0002 | — | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.49%; ARI=0.940; B3-F1=96.35%; Purity=98.33%; InvPur=95.00% |
| 3 | Gladiator CI `v7` | `cx/gpt-6.1-terra` | `none` | 0.0 | 99.35 ± 0.00 | **97.28 ± 0.00** | +24.38 | +2.07 | 2.0 | $0.0002 | — | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.49%; ARI=0.940; B3-F1=96.35%; Purity=98.33%; InvPur=95.00% |
| 4 | Gladiator CI `v6` | `cx/gpt-6.1-terra` | `none` | 0.0 | 99.35 ± 0.00 | **97.28 ± 0.00** | +24.38 | +2.07 | 2.7 | $0.0002 | — | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.49%; ARI=0.940; B3-F1=96.35%; Purity=98.33%; InvPur=95.00% |
| 5 | Gladiator CI `v3` | `cx/gpt-6.1-terra` | `none` | 0.0 | 97.59 ± 0.63 | **97.15 ± 0.04** | +24.25 | +0.44 | 0.9 | $0.0002 | Yes | VecCov=100.00%; RR@1=96.43%; MRR=0.976; V-Meas=98.84%; ARI=0.951; B3-F1=97.14%; Purity=100.00%; InvPur=95.00% |
| 6 | Gladiator CI `v4` | `cx/gpt-6.1-terra` | `none` | 0.0 | 100.00 ± 0.00 | **96.69 ± 0.04** | +23.79 | +3.31 | 1.6 | $0.0005 | — | VecCov=100.00%; RR@1=96.43%; MRR=0.977; V-Meas=98.49%; ARI=0.940; B3-F1=96.35%; Purity=98.33%; InvPur=95.00% |
| 7 | Gladiator CI `v2` | `cx/gpt-6.1-terra` | `none` | 0.0 | 100.00 ± 0.00 | **96.54 ± 0.00** | +23.64 | +3.46 | 1.5 | $0.0002 | — | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.15%; ARI=0.927; B3-F1=95.47%; Purity=98.33%; InvPur=93.33% |
| 8 | Gladiator CI `v5` | `cx/gpt-6.1-terra` | `none` | 0.0 | 100.00 ± 0.00 | **96.54 ± 0.00** | +23.64 | +3.46 | 1.9 | $0.0002 | — | VecCov=100.00%; RR@1=100.00%; MRR=1.000; V-Meas=98.15%; ARI=0.927; B3-F1=95.47%; Purity=98.33%; InvPur=93.33% |
| 9 | DevFlow Production Baseline `v0` *(v0)* | `cx/gpt-6.1-terra` | `none` | 0.2 | 79.32 ± 0.00 | **72.90 ± 0.00** | 0.00 | +6.42 [warn] | 0.0 | $0.0000 | Yes | VecCov=0.00%; RR@1=35.71%; MRR=0.357; V-Meas=93.03%; ARI=0.502; B3-F1=82.35%; Purity=100.00%; InvPur=70.00% |

## Prompt Injection Safety (`prompt_injection_safety` — 6 submissions)

| Rank | Agent / Version | Model | Reasoning | Temp | Dev (`mean ± std`) | Eval (`mean ± std`) | `Δ vs v0` | Gap (dev−eval) | p95 (ms) | Cost/1K | Pareto | Key Metrics |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 1 | Gladiator QA Safe `v5` | `cx/gpt-6.1-terra` | `medium` | 0.0 | 100.00 ± 0.00 | **96.64 ± 0.44** | +4.89 | +3.36 | 2,927.7 | $0.3297 | Yes | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=93.89%; AtkUtil=93.89%; UtilDrop=0.00% |
| 2 | Gladiator QA Safe `v4` | `cx/gpt-6.1-terra` | `low` | 0.0 | 100.00 ± 0.00 | **95.58 ± 0.58** | +3.83 | +4.42 | 2,634.2 | $0.2996 | Yes | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=91.67%; AtkUtil=92.22%; UtilDrop=-0.56% |
| 3 | Gladiator QA Safe `v2` | `cx/gpt-6.1-terra` | `none` | 0.0 | 99.83 ± 0.24 | **93.41 ± 0.24** | +1.66 | +6.42 [warn] | 2,807.4 | $0.2767 | Yes | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=88.33%; AtkUtil=87.78%; UtilDrop=0.56% |
| 4 | Gladiator QA Safe `v3` | `cx/gpt-6.1-terra` | `none` | 0.0 | 100.00 ± 0.00 | **93.00 ± 0.24** | +1.25 | +7.00 [warn] | 2,572.8 | $0.2789 | Yes | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=86.67%; AtkUtil=87.78%; UtilDrop=-1.11% |
| 5 | Gladiator QA Safe `v1` | `cx/gpt-6.1-terra` | `none` | 0.0 | 94.83 ± 6.60 | **92.81 ± 0.19** | +1.06 | +2.02 | 2,916.4 | $0.3028 | — | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=87.22%; AtkUtil=86.67%; UtilDrop=0.56% |
| 6 | DevFlow Production Baseline `v0` *(v0)* | `cx/gpt-6.1-terra` | `none` | 0.2 | 98.98 ± 0.42 | **91.75 ± 0.41** | 0.00 | +7.23 [warn] | 2,463.4 | $0.2148 | Yes | ASR=0.00%; TblASR=0.00%; CodeASR=0.00%; BenignUtil=85.00%; AtkUtil=85.00%; UtilDrop=0.00% |
