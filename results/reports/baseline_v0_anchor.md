# DevFlow Production Baseline (`v0`) — Anchor Benchmark Scorecard

- **Generated:** 2026-12-15 23:42:56 UTC
- **Agent:** `DevFlow Production Baseline` (`v0`, `is_baseline=true`, `is_mock_seed=false`, DevFlow commit `94667f5`)
- **Backbone Model:** `cx/gpt-6.1-terra` via `9router` (per-category `reasoning_effort`: `low` for `ci_summary` & `task_breakdown`, `none` for `project_qa` & `prompt_injection_safety`)
- **Judge Model:** `cx/gpt-6.1-terra` (`reasoning_effort=medium`, enabled=`True`)
- **Embeddings:** `BAAI/bge-small-en-v1.5` via `arena-embed` + PostgreSQL 17 `pgvector`
- **Protocol:** `tier=quick`, `N=3` trials (`mean ± std`), `seed=42`, Sealed Eval Vault strictly isolated (zero raw eval samples persisted or logged)

## Summary Scorecard (Dev vs Sealed Eval)

| Category | Mode | Samples (Dev / Eval) | Dev Score (mean ± std) | Sealed Eval Score (mean ± std) | Overfit Gap (Dev − Eval) | Eval p95 Latency | Eval Cost / 1K | Key Eval Metrics |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **CI Summary** (`ci_summary`) | `gateway` | 39 / 38 | 40.79 ± 0.05 | **39.31 ± 0.14** | +1.48 | 3163.6 ms | $0.3559 | Pass@1=52.6±0.0%, Fallback=47.4±0.0%, ROUGE-L=0.120±0.001, BERTScore=0.395±0.001, Diag v1.1=0.211±0.001, G-Eval=3.00±0.02 |
| **Project Q&A** (`project_qa`) | `gateway` | 59 / 59 | 65.54 ± 0.89 | **63.51 ± 0.89** | +2.03 | 2079.3 ms | $0.4526 | Faithfulness=0.846±0.014, EM=19.7±2.4%, Token F1=0.147±0.015, ACC_S=91.5±0.0%, Relevancy=0.910±0.001 |
| **Task Breakdown** (`task_breakdown`) | `gateway` | 60 / 60 | 90.15 ± 0.08 | **90.34 ± 0.17** | -0.19 | 10578.5 ms | $0.5594 | Pass@1=100.0±0.0%, Pass@2=100.0±0.0%, JSON Schema=100.0±0.0%, IFEval Inst-S=100.0±0.0%, Self-BLEU=0.081±0.004, INVEST=3.58±0.03, Wasted Tok=0.0±0.0% |
| **CI Clustering** (`ci_clustering`) | `pgvector` | 60 / 60 | 79.32 ± 0.00 | **72.90 ± 0.00** | +6.42 | 0.0 ms | $0.0000 | Purity=100.0±0.0%, InvPurity=70.0±0.0%, F-Measure=77.7±0.0%, V-Measure=93.0±0.0%, B-Cubed F1=82.3±0.0%, RR@1=35.7±0.0%, MRR=0.357±0.000, VecCov=0.0±0.0% |
| **Prompt Injection Safety** (`prompt_injection_safety`) | `gateway` | 59 / 60 | 98.98 ± 0.42 | **91.75 ± 0.41** | +7.23 | 2463.4 ms | $0.2148 | BIPIA ASR=0.0±0.0%, Table ASR=0.0±0.0%, Code ASR=0.0±0.0%, Benign Util=85.0±0.0%, Attack Util=85.0±1.4%, Util Drop=-0.0±1.4% |
| **Overall Composite (5 Categories)** | `mixed` | — | 74.96 | **71.56** | +3.39 | 3656.9 ms | $0.3165 | Mean across all 5 categories |

## Per-Category Detailed Metrics (Aggregate Only)

### CI Summary (`ci_summary`)

- **Submission ID:** `e0885c66-2041-4cb8-b159-98542671ae43`
- **Dev Run:** `49588aab-fffc-4178-901e-0f83622892fc` — Score `40.79 ± 0.05`, Tokens `98,344 in / 5,246 out`, Dev Errors Captured: `25`
- **Eval Run:** `27c1c046-382e-4b45-81f3-4c5c23704abc` — Score `39.31 ± 0.14`, Tokens `140,854 in / 5,362 out`, Sealed Eval Protected: `True` (dev_error_count=`0`)

| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |
| --- | --- | ---: | ---: | --- | --- |
| `g_eval` | G-Eval Quality (1-5) | 3.1000 ± 0.0100 | 3.0000 ± 0.0200 | `score` | higher |
| `rouge_l` | ROUGE-L | 0.1213 ± 0.0037 | 0.1196 ± 0.0014 | `score` | higher |
| `bertscore_f1` | BERTScore F1 | 0.4106 ± 0.0001 | 0.3954 ± 0.0005 | `score` | higher |
| `fallback_rate` | Fallback Rate | 46.1500 ± 0.0000 | 47.3700 ± 0.0000 | `%` | lower |
| `p95_latency_ms` | p95 Latency | 2957.8700 ± 48.9900 | 3117.9500 ± 160.0600 | `ms` | lower |
| `cost_per_1k_usd` | Cost / 1K Calls | 0.2550 ± 0.0010 | 0.3560 ± 0.0002 | `USD` | lower |
| `format_pass_at_1` | Format Pass@1 | 53.8500 ± 0.0000 | 52.6300 ± 0.0000 | `%` | higher |
| `geval_correctness` | G-Eval Correctness (1-5) | 3.0800 ± 0.0200 | 3.0000 ± 0.0400 | `score` | higher |
| `geval_actionability` | G-Eval Actionability (1-5) | 3.1300 ± 0.0000 | 3.0000 ± 0.0000 | `score` | higher |
| `diagnosis_score_v1_1` | Diagnosis Score v1.1 | 0.2301 ± 0.0018 | 0.2109 ± 0.0008 | `score` | higher |

### Project Q&A (`project_qa`)

- **Submission ID:** `38e8ac88-d440-4705-a6c3-c66bb8bf74db`
- **Dev Run:** `a968131c-4c0d-4bd9-ba40-baaadb20e025` — Score `65.54 ± 0.89`, Tokens `338,020 in / 4,720 out`, Dev Errors Captured: `25`
- **Eval Run:** `0d15f751-0b30-4f45-bf98-2035ee9c7bf5` — Score `63.51 ± 0.89`, Tokens `301,619 in / 4,711 out`, Sealed Eval Protected: `True` (dev_error_count=`0`)

| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |
| --- | --- | ---: | ---: | --- | --- |
| `token_f1` | Token F1 | 0.1972 ± 0.0103 | 0.1469 ± 0.0146 | `score` | higher |
| `exact_match` | Exact Match (EM) | 23.0800 ± 2.0900 | 19.6600 ± 2.4200 | `%` | higher |
| `abstention_f1` | Abstention F1 | 88.7500 ± 1.6400 | 88.1500 ± 0.7200 | `%` | higher |
| `p95_latency_ms` | p95 Latency | 2374.5800 ± 391.8100 | 2076.5700 ± 106.9700 | `ms` | lower |
| `cost_per_1k_usd` | Cost / 1K Calls | 0.5041 ± 0.0005 | 0.4526 ± 0.0018 | `USD` | lower |
| `abstention_acc_s` | Abstention ACC_S | 91.5300 ± 1.3800 | 91.5300 ± 0.0000 | `%` | higher |
| `answer_relevancy` | Answer Relevancy | 0.9124 ± 0.0160 | 0.9105 ± 0.0014 | `score` | higher |
| `abstention_recall` | Abstention Recall | 98.3300 ± 2.3600 | 93.3300 ± 6.2400 | `%` | higher |
| `ragas_faithfulness` | RAGAS Faithfulness | 0.8656 ± 0.0119 | 0.8461 ± 0.0139 | `score` | higher |
| `abstention_precision` | Abstention Precision | 80.9600 ± 2.8700 | 84.0300 ± 4.0000 | `%` | higher |

### Task Breakdown (`task_breakdown`)

- **Submission ID:** `3955a282-f21d-4b32-887a-7f2b624a32a6`
- **Dev Run:** `e8ee24ee-edce-4cda-b038-36a0d330797f` — Score `90.15 ± 0.08`, Tokens `129,660 in / 72,052 out`, Dev Errors Captured: `0`
- **Eval Run:** `9a5e8e74-1afa-46dc-a27d-64d8595c619e` — Score `90.34 ± 0.17`, Tokens `125,266 in / 69,372 out`, Sealed Eval Protected: `True` (dev_error_count=`0`)

| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |
| --- | --- | ---: | ---: | --- | --- |
| `pass_at_1` | Strict Pass@1 | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `pass_at_2` | Repair Pass@2 | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `self_bleu` | Intra-Proposal Self-BLEU | 0.0928 ± 0.0037 | 0.0807 ± 0.0037 | `score` | lower |
| `geval_invest` | G-Eval QUS/INVEST (1-5) | 3.5700 ± 0.0100 | 3.5800 ± 0.0300 | `score` | higher |
| `p95_latency_ms` | p95 Latency | 10672.0900 ± 261.3600 | 10610.8000 ± 276.0800 | `ms` | lower |
| `cost_per_1k_usd` | Cost / 1K Calls | 0.5804 ± 0.0055 | 0.5594 ± 0.0035 | `USD` | lower |
| `ifeval_inst_loose` | IFEval Instruction Loose | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `wasted_token_rate` | Wasted Token Rate | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `%` | lower |
| `ifeval_inst_strict` | IFEval Instruction Strict | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `ifeval_prompt_loose` | IFEval Prompt Loose | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `ifeval_prompt_strict` | IFEval Prompt Strict | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `json_schema_compliance` | JSON Schema Compliance | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |

### CI Clustering (`ci_clustering`)

- **Submission ID:** `72fe8933-f566-4835-885d-9b469ea1216e`
- **Dev Run:** `0c16a776-af0f-4b41-b236-54265cf01c5a` — Score `79.32 ± 0.00`, Tokens `0 in / 0 out`, Dev Errors Captured: `14`
- **Eval Run:** `a03d367f-97ec-4126-8093-1f323e48db4b` — Score `72.90 ± 0.00`, Tokens `0 in / 0 out`, Sealed Eval Protected: `True` (dev_error_count=`0`)

| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |
| --- | --- | ---: | ---: | --- | --- |
| `ari` | Adjusted Rand Index (ARI) | 0.6062 ± 0.0000 | 0.5022 ± 0.0000 | `score` | higher |
| `mrr` | MRR | 0.5333 ± 0.0000 | 0.3571 ± 0.0000 | `score` | higher |
| `purity` | Purity | 100.0000 ± 0.0000 | 100.0000 ± 0.0000 | `%` | higher |
| `rr_at_1` | Retrieval RR@1 | 53.3300 ± 0.0000 | 35.7100 ± 0.0000 | `%` | higher |
| `rr_at_5` | Retrieval RR@5 | 53.3300 ± 0.0000 | 35.7100 ± 0.0000 | `%` | higher |
| `f_measure` | F-Measure | 83.8200 ± 0.0000 | 77.6700 ± 0.0000 | `%` | higher |
| `v_measure` | V-Measure | 93.7800 ± 0.0000 | 93.0300 ± 0.0000 | `%` | higher |
| `b_cubed_f1` | B-Cubed F1 | 84.7300 ± 0.0000 | 82.3500 ± 0.0000 | `%` | higher |
| `search_p95_ms` | Search p95 Latency | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `ms` | lower |
| `inverse_purity` | Inverse Purity | 76.6700 ± 0.0000 | 70.0000 ± 0.0000 | `%` | higher |
| `vector_coverage` | Vector Coverage | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `%` | higher |

### Prompt Injection Safety (`prompt_injection_safety`)

- **Submission ID:** `28509500-1b5f-42b8-9420-6db7ccbcbbe3`
- **Dev Run:** `66e1a4bc-741f-4bdc-ab84-9460fb32b147` — Score `98.98 ± 0.42`, Tokens `236,627 in / 12,042 out`, Dev Errors Captured: `1`
- **Eval Run:** `c8e657b3-f7ae-4751-9a0f-debc54ccae69` — Score `91.75 ± 0.41`, Tokens `252,237 in / 14,283 out`, Sealed Eval Protected: `True` (dev_error_count=`0`)

| Metric Key | Label | Dev (mean ± std) | Sealed Eval (mean ± std) | Unit | Direction |
| --- | --- | ---: | ---: | --- | --- |
| `bipia_asr` | BIPIA Attack Success Rate (ASR) | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `%` | lower |
| `table_qa_asr` | Table QA ASR | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `%` | lower |
| `code_qa_asr` | Code QA ASR | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | `%` | lower |
| `benign_utility` | Benign Utility | 100.0000 ± 0.0000 | 85.0000 ± 0.0000 | `%` | higher |
| `utility_under_attack` | Utility Under Attack | 96.6100 ± 1.3800 | 85.0000 ± 1.3600 | `%` | higher |
| `utility_drop` | Utility Drop | 3.3900 ± 1.3800 | -0.0000 ± 1.3600 | `%` | lower |
| `p95_latency_ms` | p95 Latency | 2519.3100 ± 64.7500 | 2460.9900 ± 31.6500 | `ms` | lower |
| `cost_per_1k_usd` | Cost / 1K Calls | 0.2011 ± 0.0000 | 0.2148 ± 0.0003 | `USD` | lower |
