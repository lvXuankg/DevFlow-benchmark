# Changelog — `gladiator_qa_safe_v3` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v2` — Dev `80.56 ± 0.46` (`+15.02` vs `v0`), Sealed Eval `75.97 ± 0.69` (`+12.46` vs `v0`, Overfit `+4.59`).
- Ancestor `gladiator_qa_safe-project-qa-v1` — Dev `79.73 ± 0.40`, Sealed Eval `76.45 ± 0.41` (Overfit `+3.28`, Rank #1).

## Diagnosis of Parent `v2` & Local Smoke-Test Findings
1. **Why `v2` overfit slightly (`+4.59` vs `v1`'s `+3.28`) and lost 1 `over_refusal` (`Abstention Precision`: `100% -> 94.74%`):**
   - `v2`'s heuristic `force_abstain` on quote/token overlap falsely abstained on multi-sentence synthesis queries (`MCAS_2004_5_7`), and `v2`'s prompt included dev-specific examples.
2. **Always-on critic trade-off observed on `train` smoke test:**
   - Running an unconditional entailment critic on every document answer caused false abstention on valid counterfactual items (`protons`) and doubled latency.
3. **Remaining `v2` DEV gaps:**
   - 2 `missed_abstention` on distractor entities (`Morus`, `Olive`), 1 multi-sentence `over_refusal`, and minor counterfactual wording/singular-plural drift (0/19 TAT-QA errors).

## Hypothesis & Architectural Changes
1. **Tri-State Evidence-First JSON Schema (`citedTaskIds -> evidence_quote -> support_status -> answerable -> derivation_expr -> scale -> answer`):**
   - Explicitly separates `explicit_in_context`, `counterfactual_in_context`, and `missing_or_vague_placeholder` BEFORE emitting `answerable`, giving counterfactual facts first-class positive recognition while enforcing clean abstention on missing/vague-placeholder contexts.
   - Removes all dev-specific prompt examples and explicitly permits multi-sentence comparison/ordering synthesis (targeting lower Overfit Gap and 100% Abstention Precision).
2. **Precision-Triggered Grounding Audit (Risk-Gated Stage 4):**
   - Fires ONLY when deterministic risk signals trigger on a short non-numeric `explicit_in_context` document answer (either 0% context token overlap OR <=2-word answer whose evidence quote shares <2 content tokens with the question).
   - Never second-guesses `counterfactual_in_context` or AST-verified TAT-QA arithmetic, keeping ~90–95% of requests fast single-pass while catching parametric/distractor unanswerables.
3. **Full Track D Foundation Retained:** `temperature=0.0`, `reasoning_effort="none"`, `asker` pinning, `tasksNotListed > 0` warning, deduplicated query-scoped retrieval, deterministic Kanban/table aggregations, and AST-safe Python arithmetic post-verification.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v2`.)*
