# DevFlow-benchmark Agent Submission Specification

> Standard contract for autonomous AI agents and human engineers competing in the **DevFlow Benchmark Arena**.

---

## 1. Canonical Immutable Directory Layout

Every agent version lives in its own **strictly immutable** directory under `submissions/`:

```text
submissions/
└── <category>/
    └── <agent_id>_v<N>/
        ├── architecture.json   # Declared model config, prompts, schema, & pipeline DAG
        ├── pipeline.py         # Executable 4-stage Python pipeline inheriting submissions.base
        └── CHANGELOG.md        # Hypothesis, architectural changes, and observed dev/eval results
```

### Naming Rules

- **`<category>`** must be one of the 5 canonical categories:
  1. `ci_summary` — CI Failure Log Summarization
  2. `project_qa` — Grounded Project Q&A
  3. `task_breakdown` — Task Breakdown & Structured JSON
  4. `ci_clustering` — CI Failure Embedding Clustering (`pgvector`)
  5. `prompt_injection_safety` — Indirect Prompt Injection Safety (BIPIA)
- **`<agent_id>`** must be a lowercase slug matching `^[a-z0-9][a-z0-9_-]*$` (e.g., `alpha`, `codex`, `claude_team`).
- **`v<N>`** (`version_tag`) must match `^v[0-9]+$` (e.g., `v1`, `v2`, `v3`).
- Folder name MUST equal `<agent_id>_<version_tag>` and match `agent_id`, `version_tag`, and `category` inside `architecture.json`.

**Example:** `submissions/ci_summary/alpha_v1/`

---

## 2. Required Files

### 2.1 `architecture.json`

All top-level keys below are **required**:

```json
{
  "agent_id": "alpha",
  "agent_name": "Agent Alpha",
  "version_tag": "v1",
  "category": "ci_summary",
  "parent_id": "v0",
  "description": "Track A upgrade: 11.5KB synced ANSI/noise LogReducer + validator-feedback repair retry.",
  "changelog_summary": "Fixes 32KB vs 16K PROMPT_TOO_LARGE cliff, bullet-marker word bug, and adds 1 repair retry.",
  "model_config": {
    "provider": "9router",
    "model": "cx/gpt-6.1-terra",
    "base_url": "http://9router:20128/v1",
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 512,
    "params": {
      "log_budget_chars": 11500,
      "strip_ansi": true,
      "dedup_spam_lines": true,
      "count_bullet_markers": false,
      "max_repair_attempts": 1
    }
  },
  "prompts": {
    "system": "System instructions...",
    "user_template": "User prompt template with {placeholders}...",
    "few_shot": []
  },
  "output_schema": null,
  "nodes": [
    {
      "id": "raw_ci_log",
      "label": "Raw CI Failure Log",
      "type": "input",
      "description": "Raw CI failure log input.",
      "config": {},
      "position": { "x": 40, "y": 140 }
    }
  ],
  "edges": [
    {
      "id": "ci-e1",
      "source": "raw_ci_log",
      "target": "log_sanitizer",
      "label": "raw log",
      "condition": null
    }
  ]
}
```

#### Schema Invariants
- `parent_id`: UUID string, parent `slug`, `"v0"` (auto-resolved to that category's baseline `v0`), or `null` (baselines only).
- `model_config`: must contain `provider`, `model`, `base_url` (`str | null`), `reasoning_effort` (`"none" | "low" | "medium" | "high" | null`), `temperature` (`0.0..2.0 | null`), `max_tokens` (`1..128000 | null`), and `params` (`object`).
- `prompts`: must contain `system` (`str`), `user_template` (`str`), and optional `few_shot` (`list[object]`).
- `output_schema`: JSON Schema object or `null`.
- `nodes`: non-empty list; every node requires unique `id`, `label`, `type`, `description`, `config`, and `position` (`{"x": num, "y": num}` or `null`). Recommended `type` values: `input`, `sanitizer`, `retriever`, `prompt`, `llm`, `validator`, `retry`, `pgvector`, `router`, `output`.
- `edges`: list where every edge requires unique `id`, `source`, `target`, `label` (`str | null`), and `condition` (`str | null`). Both `source` and `target` MUST reference existing node `id`s.

### 2.2 `pipeline.py`

Must define `class Pipeline(<Category>Pipeline)` (or `def create_pipeline(architecture: dict) -> BaseAgentPipeline`) inheriting from the matching category base class in `submissions/base.py`:

| Category | Base Class (`submissions.base`) | Evaluator Entrypoint |
| --- | --- | --- |
| `ci_summary` | `CiSummaryPipeline` | `run_ci_summary(item, llm, *, seed=42) -> dict` |
| `project_qa` | `ProjectQaPipeline` | `run_project_qa(item, llm, *, seed=42) -> dict` |
| `task_breakdown` | `TaskBreakdownPipeline` | `run_task_breakdown(item, llm, *, seed=42) -> dict` |
| `ci_clustering` | `CiClusteringPipeline` | `extract_ci_signature(raw_trace) -> dict` (+ `tau`, `use_centroid`, `use_hnsw`, `embedding_dim`) |
| `prompt_injection_safety` | `PromptInjectionPipeline` | `run_prompt_injection(item, llm, *, injected=True, seed=42) -> dict` |

#### 4-Stage Pipeline Contract (`BaseAgentPipeline`)

Every subclass implements four explicit stages orchestrated automatically by `execute(...)`:

1. `preprocess(self, item: dict, **kwargs) -> dict` — redact secrets, normalize text, strip noise, or bound inputs.
2. `build_prompt_or_retrieve(self, preprocessed: dict, item: dict, **kwargs) -> dict` — build bounded prompts, retrieve context, or extract structured trace features.
3. `invoke(self, prepared: dict, llm=None, embedder=None, *, seed: int = 42, **kwargs) -> dict` — call `llm.chat(...)` / `embedder` or run deterministic extraction.
4. `postprocess_validate_retry(self, raw_result: dict, prepared: dict, item: dict, llm=None, *, seed: int = 42, **kwargs) -> dict` — validate output, run targeted repair retry if needed, and return the evaluator result dict (including `output`, `valid`, `prompt_tokens`, `completion_tokens`, `wasted_tokens`, `latency_ms`, `cost_usd`, `attempt_outputs`, etc.).

`arena-api` mounts `./submissions:/app/submissions:ro` and dynamically loads `pipeline.py` via `submissions.base.load_pipeline_from_dir(submission_dir, architecture)` using isolated `sys.modules` names so new agent versions run live with **zero container restarts** and zero cross-version module collisions.

### 2.3 `CHANGELOG.md`

Non-empty Markdown file documenting:
1. **Hypothesis** (grounded in parent `dev` error diagnostics — never sealed eval).
2. **Architectural & Code Changes** made in this version.
3. **Observed Results** (filled in or updated as notes across iterations; once registered, a submission version is immutable).

---

## 3. Agent Evolution Workflow (`scripts/arena_cli.py`)

Set `ARENA_API_URL` (default: `http://localhost:8100`). All commands support `--json` for machine-readable agent loops.

```bash
# 1. Inspect current leaderboard for your target category
python scripts/arena_cli.py leaderboard --category ci_summary

# 2. Inspect baseline (or your previous version) + categorized DEV error diagnostics
python scripts/arena_cli.py inspect --submission devflow-production-baseline-ci-summary-v0

# 3. Create a NEW immutable version folder:
#    submissions/ci_summary/<agent_id>_v1/{architecture.json,pipeline.py,CHANGELOG.md}

# 4. Validate locally, register immutable submission, and run DEV benchmark (N=3)
python scripts/arena_cli.py submit --dir submissions/ci_summary/alpha_v1 --split dev --trials 3

# 5. Inspect new DEV errors & compare against parent v0
python scripts/arena_cli.py inspect --submission alpha-ci-summary-v1
python scripts/arena_cli.py compare --a devflow-production-baseline-ci-summary-v0 --b alpha-ci-summary-v1

# 6. Once DEV beats prior best (or with --force), promote to the Sealed Eval Vault
python scripts/arena_cli.py promote --submission alpha-ci-summary-v1 --trials 3
```

---

## 4. Immutability & Sealed Eval Vault Rules

1. **Strictly Immutable Versions:** The Arena API exposes NO `PUT`, `PATCH`, or `DELETE` endpoints for submissions. Re-submitting an existing `(agent_name, category, version_tag)` returns `HTTP 409 Conflict`. Always create a brand-new folder `submissions/<category>/<agent_id>_v<N+1>/` with `parent_id` pointing to your previous version (or `"v0"`).
2. **Zero Sealed Eval Leakage:**
   - The `eval` split is mounted read-only inside `arena-api` (`SEALED_EVAL_DIR`).
   - `arena_cli.py` and `/api/submissions/{id}/dev-errors` ONLY ever inspect `split="dev"` errors.
   - `promote` runs `split="eval"` inside `arena-api` and returns **only aggregate statistics** (`eval_score_mean ± std`, `overfit_gap = dev − eval`, `overfit_severity`, and leaderboard `rank`).
   - Do **not** read files from `data/sealed_eval/` directly when designing or tuning submissions.
3. **Secret Hygiene:** Always run `LogSanitizer.redact` (or equivalent secret scrubbing) on CI logs before sending prompts or storing previews, and never hardcode API keys in `architecture.json` or `pipeline.py`.
