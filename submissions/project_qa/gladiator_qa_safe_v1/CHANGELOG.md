# Changelog — `gladiator_qa_safe_v1` (`project_qa`)

## Parent
- `v0` (`devflow-production-baseline-project-qa-v0`) — Dev `65.54 ± 0.89`, Eval `63.51 ± 0.89`.

## Diagnosis of Parent `v0` DEV Errors (25 total)
1. **`numeric_or_fact_mismatch` (15/25 = 60.0%, EM = 23.08%, Token F1 = 0.1972):**
   - `v0` emitted verbose multi-sentence prose (`"According to the project data,..."`), destroying EM and Token F1 even when facts were right.
   - TAT-QA numeric errors: rescaled native table units (`338` thousand -> `$338,000`, `3545.67` thousand -> `$3.546 million`), lost minus signs (`decreased by 10.8%` vs `-10.78`), and rounded to 1 decimal instead of 2 decimals.
2. **`over_refusal` (5/25 = 20.0%, Abstention Precision = 80.96%):**
   - All 5 over-refusals occurred on answerable `faitheval-counterfactual` queries due to `v0`'s *"or the question is not about this project"* refusal trap, 3x redundant JSON duplication (`tasks` + `facts` + `passage` overflowing 10KB and chopping tails), and reluctance to accept counterfactual premises.
3. **`hallucinated_claim` (5/25 = 20.0%, RAGAS Faithfulness = 0.8656):**
   - Speculative extra clauses, parametric world-knowledge overrides on counterfactual facts (`Sun` before `Earth`), and truncated context paragraphs.

## Hypothesis & Architectural Changes (Track D: `d1 + d2 + d3`)
1. **Deterministic Inference (`temperature=0.0`, `reasoning_effort="none"`):** Eliminates sampling drift and avoids the ~24% Abstention Recall drop documented in AbstentionBench (NeurIPS '25).
2. **Query-Scoped Deduplicated Snapshot + Always Pin `asker` (`d1 + d2`):**
   - Pins `asker=true` in `summary.assignees` when `> 30` assignees.
   - Emits explicit `partialSnapshotWarning` whenever `summary.tasksNotListed > 0`.
   - Removes 3x duplicate `tasks`/`facts`/`passage` bloat on document and hybrid-table snapshots, assigns stable evidence IDs (`S0`, `T*`, `R*`, `P*`, `F*`, `A*`), and applies query-scoped lexical scoring if budget trimming is needed.
3. **Deterministic Aggregation (TAT-QA + Kanban):**
   - Detects native table scales (`thousand`/`million`/`billion`/`percent`) and pre-computes chronological `change_later_minus_earlier`, `pct_change`, `avg`, and `sum` for top query-matched table rows (`A1..A4`), plus exact Kanban status/overdue/asker totals.
4. **Structured JSON Output & Post-Generation Verification (`d3`):**
   - Enforces `{answerable, citedTaskIds, evidence_quote, derivation_expr, scale, answer}` via explicit schema prompt + native `response_format: json_schema`.
   - Removes `v0`'s off-topic refusal trap and enforces strict counterfactual fidelity + concise direct answers.
   - Stage 4 verifies `citedTaskIds` against context IDs, executes AST-safe Python arithmetic on `derivation_expr` (reconciling sign/rounding/scale drift), enforces exact `NO_INFORMATION` on abstention, and supports 1 targeted validator-feedback repair retry.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v0`.)*
