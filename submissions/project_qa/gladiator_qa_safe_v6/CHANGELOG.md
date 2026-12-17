# Changelog — `gladiator_qa_safe_v6` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v5` — Dev `82.34` (`+2.04` vs `v4`, `+2.61` vs Eval #1 `v1`, `+16.80` vs `v0` | `EM=58.97%`, `Token F1=0.7786`, `AbsRec=90.0%`, `AbsPrec=100.0%`, `ACC_S=96.61%`, `Rel=0.9627`, `Faith=0.8363`).

## Diagnosis of Parent `v5` Remaining Non-Truncation Gaps
1. **Distractor / Proximity Entity Unanswerables (`2/20` missed on DEV: `Abstention Recall = 90.0%`):**
   - Remaining misses occur when a distractor entity genuinely appears in the context (e.g., same category/family or nearby mention) without satisfying the question's specific clue or qualifier.
2. **Multi-Sentence Counterfactual Ordering & Strict Quote Fidelity:**
   - Under `reasoning_effort="low"`, transitive counterfactual rankings still occasionally fell back to real-world size/time orderings (`MCAS_2004_5_7`), and one counterfactual answer introduced an unquoted claim (`Mercury_SC_400374`).

## Hypothesis & Architectural Changes
1. **`reasoning_effort = "medium"` (`max_tokens = 1536`, `temperature = 0.0`):**
   - Tests whether medium reasoning effort closes the remaining proximity-distractor unanswerables and multi-hop counterfactual ordering chains cleanly without hurting `Abstention Precision` (`100%`).
2. **Skeptical Closed-World Constraint Audit + Explicit Pairwise-Comparison Derivation:**
   - Instructs the `reasoning_scratchpad` to explicitly reject proximity-only / same-category distractor entities lacking explicit link to the question's qualifier, and to list stated pairwise comparisons (`A > B`, `B > C`) before emitting ordered lists.
3. **Strict `evidence_quote -> answer` Fidelity:**
   - Prohibits introducing concepts absent from `evidence_quote` while keeping `v5`'s ultra-concise core-answer format, metadata-agnostic snapshot builder, summary-excluding table aggregator, AST-safe Python math, and non-destructive 0%-overlap verification retry.

## Observed Results
- *(Pending DEV N=1 exploration run.)*
