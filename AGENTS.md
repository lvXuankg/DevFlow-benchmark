# DevFlow-benchmark — AI Agent Workspace Guide

> Primary entry point for AI agents working inside `D:\project-tren-truong\DevFlow-benchmark`. Read this file and the documents under `docs/` before writing benchmark loaders, evaluators, or reports.

---

## 1. Mission & Relationship to DevFlow

- **Target System Repository:** `D:\project-tren-truong\DevFlow` (Java 21 / Spring Boot 3.4.5 modular monolith, Spring AI `1.0.0`, PostgreSQL 17 + `pgvector`).
- **This Repository (`DevFlow-benchmark`):** Standalone, reproducible **benchmarking, evaluation, and ablation suite** for DevFlow's AI capabilities (tracked under Trello ticket **T-079**).
- **Boundary Rule:** Do **NOT** edit files inside `D:\project-tren-truong\DevFlow` unless the user explicitly asks you to implement `T-080`, `T-081`, or `T-082` there. All benchmark scripts, dataset loaders, evaluators, and reports belong in `D:\project-tren-truong\DevFlow-benchmark`.

---

## 2. Mandatory Context Documents

Read these before implementing any task evaluator or adapter:

1. [`docs/DEVFLOW_CONTEXT.md`](docs/DEVFLOW_CONTEXT.md) — Verbatim DevFlow prompts, JSON schemas, validator rules, `LogSanitizer`, `CiClusterSignature`, `AiProperties` limits, REST endpoints, and verified P0–P2 codebase bottlenecks.
2. [`docs/DATASETS_AND_PAPERS.md`](docs/DATASETS_AND_PAPERS.md) — Verified English-only dataset catalog (with live URLs), closely related published papers, exact metrics, and plain-language definitions.
3. [`docs/ABLATION_ROADMAP.md`](docs/ABLATION_ROADMAP.md) — Exact experiment matrix for Table 1 (Backbone Comparison), Table 2 (Ablation Study mapping to `T-080`..`T-082`), and Human Calibration (`Cohen's kappa`).

---

## 3. Non-Negotiable Engineering & Scientific Rules

1. **English Datasets Only:** Every benchmark dataset downloaded or sampled must be **English-only** (no Vietnamese datasets).
2. **Baseline Parity First (Zero Silent Drift):**
   - Baseline adapters MUST reproduce DevFlow's **exact** current production behavior before testing improvements — including known quirks/bugs (e.g., `CiSummaryValidator` counting `- ` bullets as words, `maxPromptChars = 16000` vs `maxLogSizeKb = 32` truncation behavior, global `temperature = 0.2`, `TaskBreakdownService` blind retry without validator feedback, `CiClusterSignature`'s 12-JDK `EXPORT_FRAMES` allow-list).
   - Write unit tests under `tests/` verifying parity against the exact rules in `docs/DEVFLOW_CONTEXT.md`.
   - Every fix/upgrade must be a toggleable ablation flag (`--variant baseline|p0_log_budget|p1_json_schema|...`) so Table 2 measures clean `Δmetric`.
3. **Reproducibility & Statistical Rigor:**
   - Pin dataset slice sampling with a deterministic seed (e.g., `seed = 42`) and save sampled item IDs/manifests under `configs/manifests/` (small ID lists only; never commit raw datasets).
   - Run `N = 3` trials per model/variant where generation is non-deterministic and report `mean +/- std`.
   - Log every raw model call (input ID, variant, model, prompt/completion tokens, latency ms, validator outcome, error reason — **never** log API keys) to JSONL under `results/raw/` (git-ignored or summarized cleanly) so metrics can be recomputed offline without re-paying API costs.
4. **Debiased LLM-as-a-Judge Protocol:**
   - Use a **cross-family** stronger judge model (never let a model grade itself in pairwise comparisons).
   - Apply **position swapping** on pairwise win-rate evaluations (MT-Bench protocol) to neutralize position bias.
   - Always generate a stratified 15–20% human annotation sheet (CSV/JSON) to compute **Cohen's `kappa`** / **Spearman's `rho`**.
5. **Security & Repository Hygiene:**
   - Never commit `.env`, API keys, tokens, or downloaded multi-megabyte/gigabyte raw datasets (`data/` is git-ignored).
   - Never log raw credentials; mirror DevFlow's redaction rules when storing CI log outputs.
6. **Two Execution Modes (Support Both):**
   - **Mode A — Direct Provider Mode (fast, scalable):** Calls OpenAI/Gemini/local OpenAI-compatible endpoints directly using exact replicas of DevFlow's prompts, sanitizers, and validators. Ideal for fast Backbone Comparison & Ablation sweeps across hundreds of examples.
   - **Mode B — Live DevFlow HTTP Integration Mode (end-to-end verification):** Calls a running DevFlow backend (`http://localhost:8080/api/v1/ai/...`, `/api/v1/gitci/failures/cluster`) and scrapes `/actuator/prometheus` (`8081`) to confirm end-to-end parity with Java/pgvector code after `T-080`–`T-082` land.

---

## 4. Recommended Implementation Stack (Python)

- **Runtime:** Python 3.11+ managed with `uv` (or `venv` + `pyproject.toml`).
- **Core Libraries:**
  - HTTP / LLM Clients: `openai` (covers both OpenAI and Gemini's OpenAI-compatible endpoint `/v1beta/openai/chat/completions`), `httpx`, `tenacity`, `pydantic`
  - Datasets: `datasets` (HuggingFace), `huggingface_hub`
  - Deterministic & NLP Metrics: `rouge-score`, `bert-score`, `scikit-learn` (`adjusted_rand_score`, `normalized_mutual_info_score`, `v_measure_score`, `homogeneity_completeness_v_measure`), `scipy` (`spearmanr`), `numpy`, `pandas`, `jsonschema`
  - RAG & Judge Evaluation: `ragas` (or clean custom RAGAS/G-Eval judge modules with cached JSONL responses for reproducibility & cost control)
  - Visualization / Reporting: `matplotlib` (Pareto Frontier + cosine threshold curves), `tabulate`

---

## 5. Implementation Order (T-079 Milestones)

1. **Scaffold & Parity Validators:** Set up `pyproject.toml`, `.env` loader, JSONL telemetry logger, and exact Python ports + unit tests of DevFlow's `LogSanitizer`, `CiSummaryValidator`, `TaskBreakdownValidator`, `ProjectSnapshot`, `CiClusterSignature`, and prompt builders.
2. **Dataset Loaders (Quick-Start 5):** Implement seeded download & stratified sampling (`50–200` items/task) for `lca-ci-builds-repair`, `LogDx-CI`, `FaithEval`, `TAT-QA`, `TAWOS`, `IFEval`, `TraceSim_EMSE`, `GPTrace`, `BIPIA`.
3. **Evaluators:** Implement Tier-1 deterministic metrics (`Pass@1/2`, `EM`, `Token F1`, `ACC_S`, `Purity/Inverse Purity/F-Measure/V-Measure/ARI/B-Cubed F1/MRR/RR@1`, `ASR`) + Tier-2 semantic/judge metrics (`ROUGE-L`, `BERTScore`, `RAGAS Faithfulness`, `G-Eval`, position-swapped `Pairwise Win Rate`).
4. **Baseline Run (Table 1):** Run `N = 3` across configured candidate models, export `results/reports/baseline_comparison.md`, cost/latency summary, and Pareto plot.
5. **Ablation Runner (Table 2):** Wire toggleable flags matching `T-080`, `T-081`, `T-082` and generate before/after `Δmetric` tables + human calibration export.

---

## 6. Developer Identity & Communication Preferences

- **Owner:** Xuan Le (`@xuanle2`, GitHub `lvXuankg`) — coordinating `ai-impl` reviews with Tien Lam (`@tienlam15`).
- **Language:** Respond in Vietnamese in chat discussion when asked in Vietnamese; keep code, docstrings, configs, dataset manifests, and metric column headers in English.
- **Trello Reference:** Tickets `T-079`, `T-080`, `T-081`, `T-082` on DevFlow's `development` board.
