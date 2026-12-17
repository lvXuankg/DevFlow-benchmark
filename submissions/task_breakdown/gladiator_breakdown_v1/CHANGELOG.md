# Changelog — Gladiator Breakdown v1 (`task_breakdown`)

## Parent Baseline Diagnostics (`devflow-production-baseline-task-breakdown-v0`)
- **DEV Score:** `90.15 ± 0.08` (`Eval: 90.34 ± 0.17`, `Overfit: -0.19`)
- **Contract Metrics (DEV):** `Strict Pass@1 = 100.00%`, `JSON Schema Compliance = 100.00%`, `Repair Pass@2 = 100.00%`, `Wasted Token Rate = 0.00%`
- **Quality & Efficiency Bottlenecks (DEV):**
  - `G-Eval QUS/INVEST (1-5) = 3.57 ± 0.01` — primary bottleneck accounting for nearly all missing ranking points (`~9.85` pts below ceiling).
  - `Intra-Proposal Self-BLEU = 0.0928 ± 0.0037` — sibling subtasks repeat boilerplate phrases.
  - `p95 Latency = 10,672.09 ± 261.36 ms` and `Cost/1K = $0.5804 ± 0.0055` — inflated by the ~950-char Spring AI `BeanOutputConverter` JSON Schema text dump appended to every user prompt.

## Hypothesis
Per **JSONSchemaBench (ICML 2025)** and DevFlow ticket `T-081`:
1. Enabling native **Structured Outputs** (`response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}`) paired with a compact ~40-token defense-in-depth JSON format line in the system prompt removes ~200+ redundant prompt tokens per call while preserving 100% RFC8259 JSON compliance even across gateway proxies (`9router` Codex backend) that may ignore `response_format` when JSON is omitted from instructions (verified empirically on `data/splits/train/task_breakdown.jsonl`).
2. Tuning `reasoning_effort` from `low` -> `medium` and `temperature` from `0.2` -> `0.1` improves architectural decomposition reasoning and reduces intra-proposal lexical overlap while still cutting latency and cost by ~30% relative to `v0` (verified on 5 diverse `train` epics).

## Architectural & Code Changes
- **Native Structured Outputs:** Added strict `output_schema` and wired `response_format={"type": "json_schema", "json_schema": {"name": "task_breakdown_proposal", "strict": True, "schema": ...}}` into `llm.chat(...)`.
- **Prompt De-bloating (Defense-in-Depth):** Dropped `BEAN_OUTPUT_CONVERTER_FORMAT` (~950 chars) from user prompt; appended a single ~40-token strict JSON contract sentence to the system prompt.
- **Decoding Config:** Updated `reasoning_effort: "low" -> "medium"` and `temperature: 0.2 -> 0.1` (`max_tokens: 2048`).
- **4-Stage `TaskBreakdownPipeline`:** Cleanly separated `preprocess`, `build_prompt_or_retrieve`, `invoke`, and `postprocess_validate_retry` inheriting `submissions.base.TaskBreakdownPipeline`.

## Observed Results
*(To be populated from `arena_cli.py submit --split dev` and `promote` if DEV improves.)*
