# Changelog — `gladiator_qa_safe_v4` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v1` (Eval #1: `76.45 ± 0.41`, Dev `79.73 ± 0.40`, Overfit `+3.28`, Eval Abstention Precision `100.00%`).
- Explicitly discards `v2` (`Eval 75.97`, Gap `+4.59`) and `v3` (`Eval 75.94`, Gap `+5.92 [WARN]`) because their brittle heuristic overlap gates and prompt complexity degraded Eval Abstention Precision (`100% -> 94.12%`) while overfitting `dev`.

## Diagnosis of `v1..v3` Generalization Gaps
1. **Shallow `reasoning_effort="none"` with zero reasoning scratchpad (`Abstention Recall`: `78.3%` Eval / `85%` Dev; counterfactual multi-step & distractor errors):**
   - Without an internal reasoning budget or scratchpad before `answerable`, `cx/gpt-6.1-terra` reflexively leaked parametric world knowledge on omitted/vague-placeholder unanswerables and defaulted to textbook background or real-world orderings on counterfactual passages.
2. **TAT-QA Table Aggregator Bug (`Total`/`Change`/`%` Column Contamination):**
   - `v1..v3`'s `_build_table_aggregations` blindly included `Total`, `Change`, and `%` columns inside pre-computed row `sum` and `avg`, actively poisoning averages on financial tables with summary columns.
3. **Grammatical Form & Completeness Drift:**
   - `v1` included trailing explanations hurting EM/Token F1, while `v3` over-compressed clauses into incomplete fragments (`attracts other metals` vs complete clause), hurting `_answer_exact_match`.

## Hypothesis & Architectural Changes
1. **`reasoning_effort = "low"` (`max_tokens = 1024`, `temperature = 0.0`) + Evidence-First `reasoning_scratchpad` Schema:**
   - Schema order: `citedTaskIds -> evidence_quote -> reasoning_scratchpad -> answerable -> derivation_expr -> scale -> answer`.
   - Enforces explicit closed-world entailment verification BEFORE committing to `answerable`, while Stage 4 strips `reasoning_scratchpad` and outputs ONLY the verified concise `answer` (or exact `NO_INFORMATION`).
2. **Clean Summary-Excluding Table Aggregator:**
   - Excludes `Total`/`Subtotal`/`Change`/`Variance`/`%`/`Avg` columns from row `sum`/`avg` and labels `aggregatedColumns` explicitly; adds plural stemming for stronger row retrieval and guards `count` questions from inheriting table million/thousand scales.
3. **Zero Heuristic Over-Refusal Gates (Anti-Overfit Design):**
   - Domain-general prompt with zero dev-specific examples, no brittle token-overlap force-abstain, and no heuristic second-pass audit, preserving single-pass reliability and 100% Abstention Precision.

## Observed Results
- *(Pending DEV N=1 exploration run.)*
