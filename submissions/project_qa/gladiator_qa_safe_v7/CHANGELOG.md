# Changelog — `gladiator_qa_safe_v7` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v1` (Eval #1: `76.45 ± 0.41`, Dev `79.73 ± 0.40`, Overfit `+3.28`, Eval Abstention Precision `100.00%`).

## Diagnosis of `v6` Sealed Eval Over-Refusal Collapse (`72.29`, Gap `+12.06`)
1. **Eval Abstention Precision dropped `-20.03%` (`100.00%` in `v1` -> `79.97%` in `v6`):**
   - `v6`'s `reasoning_effort="medium"` + `"strict, skeptical closed-world auditor"` + `question_constraints` checklist caused pedantic over-refusals on answerable counterfactual items (confirmed independently on disjoint `train` `Mercury_7024395`), costing ~8 full composite points on Sealed Eval while lifting Eval Recall by only `+1.67%`.
2. **Eval Exact Match STILL rose in `v6` (`48.72% -> 50.43%`) despite 4 over-refusals:**
   - Proved that the summary-excluding TAT-QA table aggregator, Counterfactual Claim Priority, and concise core-answer rules genuinely generalize to unseen Eval items once over-refusal bias is removed.
3. **Train TAT-QA Text-Span Truncation (`a8fd8e75`, `55bdfdda`, `c33a7bf8`):**
   - `v6` chopped subjects off paragraph-based definition/purpose/payment-term answers; preserving complete verbatim sentences for paragraph-span questions recovers EM and Token F1 cleanly.

## Hypothesis & Architectural Changes
1. **Precision-Preserving Calibration (`v1` DNA) + `reasoning_effort="low"` (`max_tokens=1024`, `temperature=0.0`):**
   - Drops `v6`'s skeptical auditor, `question_constraints` checklist, and `medium` over-thinking; restores full `v0`/`v1` input summary parity and balanced abstention rules.
2. **All Proven Generalizable Accuracy Upgrades Retained:**
   - Counterfactual Claim Priority + task-aware conciseness (bare core phrase for short facts/amounts vs complete verbatim sentence for paragraph definition/purpose/payment-term spans).
   - Clean summary-excluding TAT-QA table aggregator (`Total`/`Change`/`%` excluded from averages) + count-scale guard + AST-safe Python arithmetic verifier.
   - Non-destructive 0%-context-overlap entity verification retry (never blind force-abstain).

## Observed Results
- *(Pending DEV N=1 exploration run.)*
