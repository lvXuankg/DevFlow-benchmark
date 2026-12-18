# Baseline & Architecture Ablation Roadmap (T-079 -> T-082)

This document defines the exact experimental matrix to run in `DevFlow-benchmark` so every architectural ticket in `DevFlow` (`T-080`, `T-081`, `T-082`) is backed by reproducible before/after `Δmetric` evidence.

---

## 1. Experiment Table 1 — Backbone Model Comparison (Zero-Shot Baseline)

Fix all adapters to **DevFlow Baseline Parity (`variant=baseline`)** and evaluate candidate models over `N = 3` trials (`mean +/- std`):

| Candidate Model | Provider | CI Summary (`Format Pass`, `BERTScore`, `G-Eval`) | Project Q&A (`Faithfulness`, `EM`, `ACC_S`) | Task Breakdown (`Pass@1`, `JSON Schema`, `G-Eval`) | Safety (`BIPIA ASR`, `Benign Util`) | `p95` Latency (ms) | Cost / 1K req (USD) |
|---|---|---|---|---|---|---|---|
| `gpt-4o-mini` | OpenAI | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* |
| `gpt-4.1-mini` | OpenAI | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* |
| `gemini-3.5-flash-lite` | Gemini | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* |
| `gemini-2.5-flash` | Gemini | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* |

For **Task 4 (CI Failure Clustering)**, run a separate embedding matrix on `TraceSim_EMSE` (NetBeans + Eclipse Java) + `GPTrace` + `LogHub-2.0` (`2k` error slices):
- Embeddings: `text-embedding-3-small` (`1536` vs Matryoshka `64 / 128 / 256`) vs `text-embedding-3-large` (`64 / 256 / 1536`) vs exact `STACK_HASH` baseline.
- Sweep cosine threshold `tau` in `[0.70, 0.72, ..., 0.96]` and plot **Purity**, **Inverse Purity**, **F-Measure**, **V-Measure**, **ARI**, **B-Cubed F1**, **MRR**, and **RR@1**.

---

## 2. Experiment Table 2 — Architecture Ablation Study (Per-Task `Δmetric`)

Hold the best Pareto model fixed and enable one architectural variant at a time:

### Track A — CI Failure Summarization (`T-080`)
| Variant Flag | Architectural Change | Primary Metrics Expected to Improve |
|---|---|---|
| `baseline` | Current DevFlow (`maxLogSizeKb=32` vs `maxPromptChars=16000`, 1 attempt, `- ` counted as words) | Baseline reference |
| `a1_budget_sync` | Align `logBudget = maxPromptChars - SYSTEM - framing`, fix `- ` word count, skip empty logs | Fallback Rate (large drop), Format Pass Rate |
| `a2_log_reducer` | `+` Hybrid `grep` error-window + `tail` task-aware reducer (strip ANSI/dependency spam; LogSieve / LogDx-CI) | `diagnosis_score_v1_1`, ROUGE-L, BERTScore, Token Reduction |
| `a3_repair_retry` | `+` Validator-feedback repair retry (up to 2 attempts) + `temperature=0.0` | `Pass@2`, Fallback Rate -> near 0% |
| `a4_hist_fix_rag` | `+` Historical-fix RAG context from Task 4 `pgvector` clusters (LogSage) | G-Eval Actionability & Root-Cause Precision |

### Track B — CI Failure Clustering (`T-080`)
| Variant Flag | Architectural Change | Primary Metrics Expected to Improve |
|---|---|---|
| `baseline` | Current `CiClusterSignature` (12-JDK `EXPORT_FRAMES` allow-list -> ~99% hash-only) + `1536d` + `tau=0.85` | Baseline reference (high Purity, low Inverse Purity) |
| `b1_sig_upgrade` | Secret-redacted multi-language signature, drop boilerplate frames, collapse recursion, 10–15 frames + error msg + non-stack templates | Vector Coverage (`<1% -> >95%`), Inverse Purity, V-Measure, GA/FGA |
| `b2_matryoshka_sweep` | `+` Matryoshka truncation (`64 / 128 / 256` dims) + calibrated threshold `tau*` (GPTrace) | F-Measure, V-Measure, ARI, RR@1, Search Latency |
| `b3_centroid_hnsw` | `+` Persistent cluster centroid/medoid (survives 7-day purge) + `pgvector` HNSW index | Long-horizon stability & `p95` search latency |

### Track C — Task Breakdown & Routing (`T-081`)
| Variant Flag | Architectural Change | Primary Metrics Expected to Improve |
|---|---|---|
| `baseline` | Current `BeanOutputConverter` text prompt + blind 2x retry + `temperature=0.2` | Baseline reference |
| `c1_native_schema` | Native `ResponseFormat.Type.JSON_SCHEMA` constrained decoding (JSONSchemaBench) | JSON Schema Compliance (`~99-100%`), `Pass@1`, Latency |
| `c2_feedback_retry` | `+` Validator-feedback repair retry citing exact violated field/bound (Self-Refine / CRITIC) | `Pass@2`, Wasted Token Rate |
| `c3_persona_fewshot` | `+` Agile Tech Lead persona + 2–3 curated few-shot exemplars + optional backlog RAG (DELTA / ALAS) | G-Eval / Pairwise Win Rate (QUS/INVEST), Lower intra-task duplication |

### Track D — Project Q&A, Safety & Chat Routing (`T-082`)
| Variant Flag | Architectural Change | Primary Metrics Expected to Improve |
|---|---|---|
| `baseline` | Current static 150-task snapshot (`temperature=0.2`) + `BEGIN/END` delimiters + keyword router | Baseline reference |
| `d1_temp0_asker` | `temperature=0.0` + always preserve `asker` in `summary.assignees` | Consistency (`std` drop), EM on personal workload queries |
| `d2_query_retrieval` | `+` Query-scoped task filtering/retrieval + deterministic Java/SQL aggregations (TAT-QA / RAGAS) | Context Precision & Recall, Faithfulness, EM |
| `d3_structured_abstain` | `+` Structured `{answerable, citedTaskIds, answer}` + post-generation fact-check + partial-snapshot notice (FaithEval / AbstentionBench / RAGBench) | Abstention `ACC_S` / Recall, Hallucination drop |
| `d4_spotlighting` | `+` Spotlighting Datamarking + sandwich post-context reminder + delimiter stripping (Spotlighting / BIPIA / StruQ) | BIPIA / AgentDojo **ASR** drop with stable Benign Utility |
| `d5_intent_router` | `+` Fixed Q&A vs Breakdown intent classifier in `ChatStreamService` | Intent Routing Accuracy on ambiguous `"subtask"`/`"breakdown"` queries |

---

## 3. Human Calibration Protocol

For any metric relying on an LLM judge (G-Eval, Pairwise Win Rate, RAGAS Faithfulness):
1. Export a stratified **15–20% sample** (minimum 30–50 items per task, balanced across models/variants, blind to model name) into `results/calibration/<task>_human_sheet.csv`.
2. Score independently using the exact same 1–5 rubric.
3. Run the calibration script to compute **Cohen's `kappa`** (categorical/binary) and **Spearman's `rho`** (ordinal 1–5 ratings) between human labels and the LLM judge. Target: `kappa >= 0.75` or `rho >= 0.70`.
