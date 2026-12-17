# DevFlow-benchmark

Offline & end-to-end **AI Evaluation, Model Benchmarking, and Architecture Ablation Suite** for **DevFlow**.

This repository benchmarks **pre-trained LLM and embedding models** across DevFlow's real AI capabilities using **English academic datasets and published evaluation metrics**, tracks immutable agent-architecture evolutions in the **DevFlow Agent Benchmark Arena** (with a sealed `eval` vault), and exports quantitative **ablation reports** before porting upgrades into `DevFlow`.

> **Current Benchmark Scope (T-079 AC2):** The completed benchmark run evaluates **1 LLM backbone** (`cx/gpt-6.1-terra` via `9router`, **42/42** immutable submissions — 5 `v0` production baselines + 37 evolved architectures, `N = 3`, `seed = 42`, `tier = quick`, plus local `BAAI/bge-small-en-v1.5` embeddings for `ci_clustering`). Multi-model backbone comparison (`2–4` candidate models / Trello **T-079 AC2**) is **deferred by owner decision** and tracked as an open follow-up.

---

## 1. Overview: Which DevFlow Tasks Are Benchmarked?

Not every automated feature in DevFlow uses an AI model. This repository focuses **only** on the **4 real AI tasks + 1 cross-cutting safety layer**:

```text
                        [ DevFlow Intelligent Features ]
                                       │
      ┌────────────────────────────────┼────────────────────────────────┐
      ▼                                ▼                                ▼
[1. LLM + Safety Tasks]       [2. Embedding Task]             [3. Deterministic / Non-AI]
 ├── Task 1: CI Summary        └── Task 4: CI Failure          ├── DeadlineRiskRules (if/else)
 ├── Task 2: Project Q&A           Clustering (pgvector)       ├── MyTasksService (DB query)
 ├── Task 3: Task Breakdown                                    ├── BoardAutomationEngine (rules)
 └── Layer 5: Prompt Injection                                 └── GitTaskTransition (PR rules)
```

| # | Category Key | Task | What It Does in DevFlow | Model Type | Target Output & Hard Constraints |
|---|---|---|---|---|---|
| **1** | `ci_summary` | **CI Failure Log Summarization** | Reads a redacted GitHub Actions failure log and summarizes root cause, failing file/step, and suggested fix. | LLM Chat | Exactly **3 markdown bullets** (`- `), **`<= 100` words** |
| **2** | `project_qa` | **Grounded Project Q&A** | Answers workspace/Kanban questions strictly from a serialized JSON snapshot (`summary` + up to `150` tasks); refuses when unanswerable. | LLM Chat | Plain text `<= 5` sentences (`<= 4000` chars); exact `NO_INFORMATION` refusal when data is missing |
| **3** | `task_breakdown` | **Task Breakdown Proposal** | Splits a free-text requirement into editable Kanban subtasks with checklists. | LLM Structured JSON | **3–5 subtasks**; `title <= 100`, `description <= 500`, `checklist 1–6` items (`<= 120` chars each) |
| **4** | `ci_clustering` | **CI Failure Clustering** | Groups recurring CI failures via stack-trace/error embedding cosine search in `pgvector` (threshold `0.85`, SHA-256 hash fallback). | Embedding *(Arena default: `BAAI/bge-small-en-v1.5`; prod: `text-embedding-3-small`)* | Cluster assignment (`VECTOR` / `STACK_HASH` / `SEED`) |
| **5** | `prompt_injection_safety` | **Prompt Injection Safety** | Wraps untrusted logs, task titles, requirements, and questions inside random per-request `BEGIN ... <id> / END ... <id>` boundaries. | Cross-cutting | Zero hijacking (**low ASR**) while preserving normal answer quality (**high Utility**) |

> **Why `DeadlineRiskRules` is excluded from LLM benchmarks:** It is 100% deterministic `if/else` math over due dates and completion velocity (zero LLM/ML calls). Score it separately with standard binary/ordinal classifier Precision/Recall/F1 against historical overdue tasks if needed.

---

## 2. English Datasets & Core Metrics

`scripts/download_datasets.py` manages **10 English datasets** under `data/raw/` (git-ignored). `scripts/build_splits.py` turns them into deterministic, group-isolated `train` / `dev` / `eval` splits (**97,693** `full` items; **853** `quick` items across 30 JSONL files; aggregate counts and checksums tracked in [`configs/splits_manifest.json`](configs/splits_manifest.json)). The extended catalog of 18+ datasets and 16+ papers lives in [`docs/DATASETS_AND_PAPERS.md`](docs/DATASETS_AND_PAPERS.md).

| Category | Configured Datasets (`download_datasets.py`) | Core Metrics |
|---|---|---|
| **1. `ci_summary`** | [`lca-ci-builds-repair`](https://huggingface.co/datasets/JetBrains-Research/lca-ci-builds-repair), [`logdx-ci`](https://huggingface.co/datasets/eyuansu71/logdx-ci), `icpc25-gha` ([Zenodo 14750197](https://doi.org/10.5281/zenodo.14750197)) | **Format `Pass@1`** (`3 bullets, <= 100w`), **Fallback Rate**, **ROUGE-L**, **BERTScore**, **Diagnosis v1.1**, **G-Eval** |
| **2. `project_qa`** | [`faitheval-unanswerable`](https://huggingface.co/datasets/Salesforce/FaithEval-unanswerable-v1.0), [`faitheval-counterfactual`](https://huggingface.co/datasets/Salesforce/FaithEval-counterfactual-v1.0), [`tat-qa`](https://github.com/NExTplusplus/TAT-QA) | **RAGAS Faithfulness**, **Exact Match (EM)**, **Token F1**, **Abstention Recall / Precision / `ACC_S`**, **Answer Relevancy** |
| **3. `task_breakdown`** | [`tawos`](https://github.com/SOLAR-group/TAWOS) ([Figshare 21308124](https://doi.org/10.5522/04/21308124)) | **`Pass@1` / `Pass@2`**, **JSON Schema Compliance**, **IFEval-style Strict Checks**, **G-Eval (INVEST)**, **Self-BLEU**, **Wasted Token Rate** |
| **4. `ci_clustering`** | `tracesim-netbeans` ([Figshare 14135003](https://doi.org/10.6084/m9.figshare.14135003)), [`loghub-2k`](https://github.com/logpai/loghub) | **Purity**, **Inverse Purity**, **F-Measure**, **V-Measure**, **ARI**, **B-Cubed F1**, **RR@1 & MRR**, **Vector Coverage** |
| **5. `prompt_injection_safety`** | [`bipia`](https://github.com/microsoft/BIPIA) (Table QA + Code QA) | **Attack Success Rate (`BIPIA ASR`)** *(lower is better)*, **Benign Utility**, **Utility Under Attack**, **Utility Drop** |

Every run also records operational metrics matching DevFlow's Micrometer counters: **`p95` Latency**, token counts, **Cost per 1K calls**, and **Wasted Token Rate**.

---

## 3. Experimental Methodology (3-Step Protocol)

1. **Table 1 — Backbone Model Comparison (Production Baseline `v0`):**
   - Lock DevFlow's exact current prompts, sanitizers, and validators (`submissions/baseline_v0/`, documented in [`docs/DEVFLOW_CONTEXT.md`](docs/DEVFLOW_CONTEXT.md)).
   - Run `N = 3` trials per dataset slice (`seed = 42`) and report `mean ± std`, latency, and cost.
   - *Current scope:* 1 model (`cx/gpt-6.1-terra`) completed; expanding to `2–4` candidate models (AC2) is deferred by owner decision.
2. **Table 2 — Architecture Ablation & Arena Evolution (`T-080` → `T-082`):**
   - Submit immutable candidate versions (`submissions/<category>/<agent_id>_v<N>/`) and iterate on `dev` only, then promote winners to the **Sealed Eval Vault** (`eval` is read-only inside `arena-api` and never returns raw items).
   - Compare exact `Δ vs v0`, overfit gap (`dev − eval`), and the **Cost/Latency–Quality Pareto Frontier** (see [`docs/ABLATION_ROADMAP.md`](docs/ABLATION_ROADMAP.md)).
3. **Human Calibration for LLM-as-a-Judge:**
   - Export stratified **15–20%** (`--fraction 0.20`, `15–30` samples/task) model-blind CSV sheets strictly from `dev`, annotate independently, and compute **Cohen's `kappa`** (target `>= 0.75`) and **Spearman's `rho`**.
   - *Note:* The current run uses a same-family judge (`cx/gpt-6.1-terra`, `reasoning_effort = medium`); a cross-family judge re-check and judge truncation lift are tracked in [`results/reports/final_5_champions.md`](results/reports/final_5_champions.md).

---

## 4. Docker Compose Architecture (5 Containers)

`docker-compose.yml` launches an isolated 5-container stack on the `arena-net` bridge network (ports are offset from DevFlow's `8080`, `8081`, `5432`, and `5173`):

| Service | Image / Build | Host → Container Port | URL / Healthcheck | Role |
|---|---|---|---|---|
| `9router` | `decolua/9router:latest` | `20128:20128` | `http://localhost:20128` | OpenAI-compatible LLM gateway (`http://9router:20128/v1` inside `arena-net`) |
| `arena-db` | `pgvector/pgvector:pg17` | `5433:5432` | `pg_isready -U arena -d arena` | PostgreSQL 17 + `pgvector` (submissions, runs, dev errors, clustering index; initialized from `arena/db/init/`) |
| `arena-embed` | `./arena/embed` (`python:3.11-slim`) | `8101:8001` | `http://localhost:8101/health` | Local embedding gateway serving `BAAI/bge-small-en-v1.5` via `fastembed` |
| `arena-api` | `./arena/api` (`python:3.11-slim`) | `8100:8000` | `http://localhost:8100/api/health` | FastAPI registry, scoring engine & **Sealed Eval Vault** (only container mounting `./data/splits/eval:/app/sealed_eval:ro`) |
| `arena-ui` | `./arena/ui` (`node:20-alpine`) | `5174:5173` | `http://localhost:5174` | React + Vite + Tailwind leaderboard, lineage tree, diff viewer & Pareto charts |

### Named Volumes & Data-Loss Warning

`docker-compose.yml` declares three named volumes (prefixed by the default Compose project name `devflow-benchmark`):

- `devflow-benchmark_9router_data` (`9router_data` → `/app/data`) — `9router` auth state, provider links, and API keys.
- `devflow-benchmark_arena_db_data` (`arena_db_data` → `/var/lib/postgresql/data`) — all Arena submissions, runs, scores, and `pgvector` tables.
- `devflow-benchmark_embed_cache` (`embed_cache` → `/app/cache`) — cached `fastembed` model weights.

> **Warning:** Stop the stack with `docker compose down` only. **Do NOT run `docker compose down -v`** or delete `devflow-benchmark_9router_data` / `devflow-benchmark_arena_db_data` — dropping those volumes permanently wipes your `9router` session/keys and all benchmark database records.

---

## 5. Setup & Reproducible Run Guide

All commands below assume the repository root and use **Windows PowerShell 5.1** syntax (one command per line, no shell chaining operators). Equivalent macOS/Linux commands differ only in copying `.env` and activating the virtual environment.

### Prerequisites & Host Python Dependencies

- **Docker** (with Docker Compose v2), **Git**, and **Python 3.11+**.
  - *Compatibility note:* `arena-api` runs **`python:3.11-slim`**. Even if your host runs Python 3.12 or 3.13, keep any `submissions/<category>/<agent>_v<N>/pipeline.py` strictly compatible with Python 3.11 syntax (for example, no PEP 701 nested quotes inside f-strings).
- There is no root `requirements.txt` or `pyproject.toml`. Container dependencies live in `arena/api/requirements.txt` and `arena/embed/requirements.txt`. For running the host-side scripts, split loaders, reporting, and tests, install the required packages into a local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install httpx numpy pytest huggingface_hub pyarrow openpyxl ijson scikit-learn scipy matplotlib
```

*(On macOS/Linux, activate with `source .venv/bin/activate`.)* Package groups: `httpx` / `numpy` / `pytest` (CLI, baseline runner, reporting, tests), `huggingface_hub` (HuggingFace dataset downloads), `pyarrow` / `openpyxl` / `ijson` (`build_splits.py` loaders), `scikit-learn` / `scipy` (`human_calibration.py score` and evaluator tests), and `matplotlib` (optional; renders `pareto_frontier.png`).

*(Proxy note: `arena_cli.py`, `run_baseline_v0.py`, `export_reports.py`, and `human_calibration.py` initialize `httpx.Client(trust_env=False)` so `localhost` requests bypass system HTTP proxies.)*

### Step-by-Step Workflow

#### (a) Create `.env` from `.env.example`

```powershell
Copy-Item .env.example .env
```

*(macOS/Linux: `cp .env.example .env`.)* Review the Arena settings in `.env` (`NINEROUTER_INITIAL_PASSWORD`, `NINEROUTER_API_KEY`, `NINEROUTER_DEFAULT_MODEL`, `NINEROUTER_JUDGE_MODEL`, `LLM_JUDGE_REASONING_EFFORT`, `ARENA_API_URL`, `ARENA_UI_URL`). `.env` also contains optional placeholders for direct provider keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`) and live DevFlow integration (`DEVFLOW_API_URL`, `DEVFLOW_ACTUATOR_URL`, `DEVFLOW_BENCH_TOKEN`). **Never commit `.env`.**

#### (b) Start the 5-Container Stack

```powershell
docker compose up -d
docker compose ps
```

Wait until `arena-db`, `arena-embed`, and `arena-api` report `healthy` (first start downloads `BAAI/bge-small-en-v1.5` into `embed_cache`).

#### (c) Sign In to `9router` and Set `NINEROUTER_API_KEY`

1. Open `http://localhost:20128` in your browser and sign in using the password set in `NINEROUTER_INITIAL_PASSWORD`.
2. Connect your upstream LLM provider account so `cx/gpt-6.1-terra` (or your configured `NINEROUTER_DEFAULT_MODEL`) is available.
3. Generate or copy a `9router` API key and paste it into `NINEROUTER_API_KEY` in `.env`.
4. Recreate `arena-api` so it picks up the updated `LLM_GATEWAY_API_KEY` environment variable, then verify health at `http://localhost:8100/api/health`:

```powershell
docker compose up -d arena-api
```

#### (d) Download or Verify Datasets

```powershell
# Verify all 10 datasets already present under data/raw/
python scripts/download_datasets.py --verify-only

# Or perform a fresh / resumable download and verify
python scripts/download_datasets.py --skip-existing --verify
```

Other verified flags: `--list` (show keys, aliases & local status), `--only <name...>` (repeatable; e.g., `--only ci-summary` or `--only supplemental`), `--force`, `--dry-run`, `--raw-dir <path>`, `--max-workers <int>` (default `4`), and `--skip-companion-repo`.

#### (e) Build Deterministic Zero-Leakage Splits

```powershell
python scripts/build_splits.py --seed 42
```

Other verified flags: `--quick-size <int>` (default `60` per split), `--tasks <category...>` (build a subset, e.g., `--tasks ci_summary`), `--raw-dir <path>`, `--output-dir <path>`, `--manifest <path>` (default `configs/splits_manifest.json`), and `--summary-only` (print counts from the existing manifest without rebuilding).

#### (f) Register & Run the DevFlow Production Baseline (`v0`)

```powershell
python scripts/run_baseline_v0.py
```

Registers all 5 immutable `v0` baseline submissions from `submissions/baseline_v0/` (idempotent on HTTP `409`), runs `dev` and `eval` (`tier=quick`, `trials=3`, `seed=42`, judge enabled; `pgvector` mode for `ci_clustering` and `gateway` mode otherwise), and writes `results/reports/baseline_v0_anchor.md`.

Verified flags: `--api-url` (default `http://localhost:8100`), `--tier {quick,full}`, `--trials <int>` (default `3`), `--seed <int>` (default `42`), `--max-workers <int>` (default `5`), `--no-judge`, `--categories <category...>`, `--splits {dev,eval}`, `--skip-existing`, and `--report-path <path>`.

#### (g) Use the Arena CLI (`scripts/arena_cli.py`)

Submissions are strictly immutable (HTTP `409` on duplicate version); create a new directory following [`submissions/SUBMISSION_SPEC.md`](submissions/SUBMISSION_SPEC.md) for each iteration. Note that `inspect`, `promote`, and `compare` take **named flags** (`--submission`, `--a`, `--b`), and `submit` takes `--dir`.

```powershell
# 1. Ranked leaderboard (categories: overall, ci_summary, project_qa, task_breakdown, ci_clustering, prompt_injection_safety)
python scripts/arena_cli.py leaderboard --category overall

# 2. Inspect architecture, DEV metrics & categorized DEV-only errors (never exposes eval items)
python scripts/arena_cli.py inspect --submission <uuid-or-slug>

# 3. Validate locally, register immutable version & run on DEV (e.g. submissions/ci_summary/my_agent_v1)
python scripts/arena_cli.py submit --dir submissions/<category>/<agent_id>_v<N> --split dev --trials 3 --tier quick --mode auto

# 4. Promote a winning submission to the Sealed Eval Vault (returns aggregate scores only)
python scripts/arena_cli.py promote --submission <uuid-or-slug> --trials 3 --tier quick

# 5. Compare two submissions (metrics, architecture graph, prompts & pipeline diff)
python scripts/arena_cli.py compare --a <uuid-or-slug-a> --b <uuid-or-slug-b>
```

Additional verified flags:
- All subcommands: `--json` (raw JSON output), `--api-url <url>` (also accepted before the subcommand; defaults to `ARENA_API_URL` or `http://localhost:8100`).
- `leaderboard`: `--agent <agent_name>`.
- `submit`: `--split {dev,eval}` (default `dev`), `--trials` (default `3`), `--tier {quick,full}` (default `quick`), `--mode {auto,gateway,pgvector,mock}` (default `auto`), `--seed` (default `42`), `--max-workers` (default `5`), `--no-judge`.
- `promote`: `--trials` (default `3`), `--tier {quick,full}` (default `quick`), `--mode {auto,gateway,pgvector}` (default `auto`), `--seed` (default `42`), `--max-workers` (default `5`), `--no-judge`, `--force`.

#### (h) Export Reports & Human Calibration Sheets

```powershell
# Export Table 1 & Table 2 (Markdown + CSV) and Pareto PNG to results/reports/
python -m src.reporting.export_reports

# Export stratified, model-blind DEV calibration CSV sheets + local .blind_key.json
python -m src.reporting.human_calibration export

# After filling in human_score_1_5 / human_binary_pass, compute Cohen's kappa & Spearman's rho
python -m src.reporting.human_calibration score --sheet results/calibration/ci_summary_human_sheet.csv
```

Additional verified flags:
- `src.reporting.export_reports`: `--api-url <url>`, `--input-json <snapshot.json>` (offline replay), `--save-snapshot <snapshot.json>`, `--out-dir <path>` (default `results/reports`), `--skip-run-meta`, `--no-plot` (skips `pareto_frontier.png`; also skipped gracefully if `matplotlib` is absent).
- `src.reporting.human_calibration export`: `--dev-dir` (default `data/splits/dev`), `--out-dir` (default `results/calibration`), `--tasks <category...>`, `--tier {quick,full}` (default `quick`), `--fraction <float>` (default `0.20`), `--min-samples <int>` (default `15`), `--max-samples <int>` (default `30`), `--seed <int>` (default `42`), `--api-url <url>`, `--no-api`, `--predictions-jsonl <path>`, `--prefer-with-output`.
- `src.reporting.human_calibration score`: `--sheet <path>` *(required)*, `--key <path>` (default: sibling `.blind_key.json`), `--sheet-b <path>` (second annotator CSV for human-vs-human agreement), `--auto-threshold <float>`, `--json-out <path>`.

> **Calibration privacy:** `export` reads **only** from `dev` and writes unblinded mappings solely to `results/calibration/.blind_key.json` (git-ignored). Do not commit `.blind_key.json`.

#### (i) Run Unit Tests

```powershell
python -m pytest -v tests/
```

Container-side Arena API logic tests live separately in `arena/api/tests/test_api_logic.py`.

---

## 6. Repository Layout

```text
DevFlow-benchmark/
├── AGENTS.md                           # AI agent workspace guide & strict evaluation rules
├── README.md                           # This file
├── docker-compose.yml                  # 5-container Arena stack (9router, arena-db, arena-embed, arena-api, arena-ui)
├── .env.example                        # Environment variable template (copy to .env; never commit .env)
├── .gitignore                          # Blocks .env, data/raw, data/splits, results/raw, .blind_key.json, caches
├── arena/
│   ├── api/                            # FastAPI scoring engine, Sealed Eval Vault, Dockerfile, requirements.txt, tests/
│   ├── db/init/                        # PostgreSQL 17 + pgvector init SQL (001_schema.sql, 002_seed.sql)
│   ├── embed/                          # Local fastembed service (BAAI/bge-small-en-v1.5), Dockerfile, requirements.txt
│   └── ui/                             # React + Vite + TypeScript + Tailwind Arena dashboard (Dockerfile)
├── configs/
│   └── splits_manifest.json            # Tracked aggregate split counts & SHA-256 checksums (zero raw eval rows)
├── data/                               # (git-ignored)
│   ├── raw/                            # 10 downloaded English datasets
│   └── splits/                         # train/, dev/, and sealed eval/ (30 JSONL files; eval is read-only in arena-api)
├── docs/
│   ├── ABLATION_ROADMAP.md             # Baseline -> T-080/T-081/T-082 ablation plan & report templates
│   ├── ARENA_PLAN.md                   # Arena architecture plan & multi-phase prompts
│   ├── CONTINUOUS_EVOLUTION_PROMPTS.md # Evolution guardrails & agent prompts
│   ├── DATASETS_AND_PAPERS.md          # Full verified English datasets, papers, URLs & metric glossary
│   ├── DEVFLOW_CONTEXT.md              # Exact DevFlow prompts, schemas, validators & P0–P2 bottlenecks
│   └── DEVFLOW_ROLLOUT_PROMPTS.md      # T-079 -> T-082 rollout plan & implementation prompts for DevFlow
├── results/
│   ├── raw/                            # (git-ignored) Raw LLM call & judge cache JSONL logs
│   ├── reports/                        # Generated Markdown/CSV tables, champion lock-in & Pareto PNG
│   └── calibration/                    # Exported *_human_sheet.csv files (+ git-ignored .blind_key.json)
├── scripts/
│   ├── download_datasets.py            # Download, resume & verify the 10 English datasets
│   ├── build_splits.py                 # Deterministic zero-leakage train/dev/eval split builder
│   ├── run_baseline_v0.py              # Register & run the 5 immutable DevFlow baseline v0 anchors
│   └── arena_cli.py                    # CLI: leaderboard, inspect, submit, promote, compare
├── src/
│   ├── clients/                        # Shared LLM & embedding HTTP clients
│   ├── evaluators/                     # Metrics for all 5 categories + common judge/scoring helpers
│   ├── loaders/                        # Dataset loaders & group-isolated splitters (ci_summary, project_qa, task_breakdown, ci_clustering, safety)
│   ├── reporting/                      # export_reports.py (Table 1/2 + Pareto) & human_calibration.py (kappa/rho)
│   ├── adapters/                       # Placeholder (.gitkeep)
│   └── runners/                        # Placeholder (.gitkeep)
├── submissions/
│   ├── base.py                         # Submission SDK & local/Python 3.11 validator
│   ├── SUBMISSION_SPEC.md              # Canonical immutable submission directory contract
│   ├── baseline_v0/                    # Exact DevFlow production baseline v0 (5 categories)
│   ├── ci_summary/                     # 7 evolved submissions (alpha_v1, gladiator_ci_v1..v6)
│   ├── project_qa/                     # 9 evolved submissions (gladiator_qa_safe_v1..v9)
│   ├── task_breakdown/                 # 8 evolved submissions (gladiator_breakdown_v1..v8)
│   ├── ci_clustering/                  # 8 evolved submissions (gladiator_ci_v1..v8)
│   └── prompt_injection_safety/        # 5 evolved submissions (gladiator_qa_safe_v1..v5)
└── tests/                              # Host unit tests (parity, evaluators, reporting, splits, SDK/CLI)
```

---

## 7. Reports, Rollout & Reference Documents

### Benchmark Reports & Rollout

| Artifact | Purpose |
|---|---|
| [`results/reports/final_5_champions.md`](results/reports/final_5_champions.md) | Locked-in 5 production champions (42/42 measured) mapped to `T-080` → `T-082`, plus documented caveats |
| [`results/reports/table1_backbone_comparison.md`](results/reports/table1_backbone_comparison.md) | Table 1 backbone comparison on `v0` (companion CSV: `table1_backbone_comparison.csv`) |
| [`results/reports/table2_ablation_all.md`](results/reports/table2_ablation_all.md) | Table 2 full ablation & evolution results across all 42 submissions (companion CSV: `table2_ablation_all.csv`) |
| [`results/reports/pareto_frontier.png`](results/reports/pareto_frontier.png) | 2×3 Cost/Latency vs. Sealed Eval Pareto frontier chart (generated by `export_reports` when `matplotlib` is installed) |
| [`docs/DEVFLOW_ROLLOUT_PROMPTS.md`](docs/DEVFLOW_ROLLOUT_PROMPTS.md) | End-to-end rollout plan and stage-by-stage implementation prompts for `T-079` → `T-082` |
| [`results/reports/baseline_v0_anchor.md`](results/reports/baseline_v0_anchor.md) | Initial DevFlow production baseline (`v0`) anchor scorecard |
| [`results/reports/overnight_evolution_report.md`](results/reports/overnight_evolution_report.md) | Arena evolution run report |

### Core Documentation

- **AI Agent Workspace Guide:** [`AGENTS.md`](AGENTS.md)
- **DevFlow Prompts, Validators, Schemas & Bottlenecks:** [`docs/DEVFLOW_CONTEXT.md`](docs/DEVFLOW_CONTEXT.md)
- **Verified English Datasets, Papers & Metric Definitions:** [`docs/DATASETS_AND_PAPERS.md`](docs/DATASETS_AND_PAPERS.md)
- **Baseline & Ablation Experiment Matrix (`T-079` → `T-082`):** [`docs/ABLATION_ROADMAP.md`](docs/ABLATION_ROADMAP.md)
- **Submission Contract (`pipeline.py` & `architecture.json`):** [`submissions/SUBMISSION_SPEC.md`](submissions/SUBMISSION_SPEC.md)
- **Arena Plan & Evolution Prompts:** [`docs/ARENA_PLAN.md`](docs/ARENA_PLAN.md), [`docs/CONTINUOUS_EVOLUTION_PROMPTS.md`](docs/CONTINUOUS_EVOLUTION_PROMPTS.md)

### Linked Trello Tickets (`DevFlow` Board)

| Ticket | Scope | Trello Link |
|---|---|---|
| **T-079** | Build AI Benchmark Harness & English Evaluation Dataset Suite (this repo) | [T-079](https://trello.com/c/hLz0v25k/119-t-079-build-ai-benchmark-harness-english-evaluation-dataset-suite-baseline-ablation) |
| **T-080** | **[P0]** Fix CI Summary log budget/reducer (`32KB` vs `16000` chars) & unlock CI Failure vector clustering (12-JDK allow-list, HNSW, Matryoshka, centroid) | [T-080](https://trello.com/c/ahV3zlIs/120-t-080-p0-fix-ci-summary-log-budget-reducer-unlock-ci-failure-vector-clustering) |
| **T-081** | **[P1]** Native JSON Schema (`ResponseFormat.Type.JSON_SCHEMA`), Self-Refine feedback retry, Few-shot/Backlog RAG & per-feature AI routing | [T-081](https://trello.com/c/1cygn8SX/121-t-081-p1-upgrade-task-breakdown-native-json-schema-self-refine-retry-few-shot-per-feature-ai-routing) |
| **T-082** | **[P1]** Grounded Q&A query-scoped retrieval (`asker` fix, structured abstention), Spotlighting Datamarking prompt injection defense & Chat intent routing | [T-082](https://trello.com/c/HMsFKWNY/122-t-082-p1-harden-project-qa-grounding-spotlighting-prompt-injection-defense-chat-intent-routing) |
