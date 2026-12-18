# Changelog — `gladiator_qa_safe_v2` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v1` — Dev `79.73 ± 0.40` (`+14.19` vs `v0`), Sealed Eval `76.45 ± 0.41` (`+12.94` vs `v0`, Rank #1).

## Diagnosis of Parent `v1` DEV Errors (21 total)
1. **`missed_abstention` (3/21 = 14.3%, Abstention Recall = 85.00% vs Precision = 100.00%):**
   - Under `reasoning_effort="none"`, `v1` placed `"answerable"` as the **first** JSON key, forcing the model to commit before extracting verbatim evidence. As a result, 3 unanswerable queries leaked parametric world knowledge / unrelated entity names (`Tian'anmen Square`, `Morus`, `Olive`).
2. **`numeric_or_fact_mismatch` (10/21 = 47.6% — 0/19 TAT-QA, 10/10 FaithEval-Counterfactual):**
   - Parametric textbook overrides on counterfactual passages (e.g. ordering `Sun` before `Earth`, answering `union of sperm and egg` instead of counterfactual `division of egg`, answering generic background instead of the passage's specific claim).
   - Secondary trailing clauses hurting EM & Token F1 (`"$0.2 million to increase deferred tax liability..."`, `"Both can form spores under unfavorable conditions."`).
3. **`hallucinated_claim` (8/21 = 38.1%, RAGAS Faithfulness = 0.8489):**
   - Extra trailing clauses added unsupported claims alongside the core answer (`"through a molecular process not yet fully understood by science"`, `"generate sound waves and temporarily..."`).

## Hypothesis & Architectural Changes
1. **Evidence-First (Extract-Then-Decide) JSON Schema:** Reorders output fields to `citedTaskIds -> evidence_quote -> explicitly_answered -> answerable -> derivation_expr -> scale -> answer` so the model must locate verbatim context support BEFORE deciding answerability under `reasoning_effort="none"`.
2. **Deterministic Quote-Overlap & Zero-Overlap Entity Grounding Post-Verifier:**
   - Checks that `evidence_quote` tokens genuinely match the provided context (blocks fabricated quotes).
   - Flags short non-numeric answers whose content tokens have 0% overlap with the entire context (classic signature of parametric memory leak on deleted entities) and triggers a targeted Grounding & Abstention Audit retry (abstaining safely with exact `NO_INFORMATION` if still ungrounded).
   - Forces exact `NO_INFORMATION` whenever `explicitly_answered=false` or `answerable=false`.
3. **Full-Context Scan + Counterfactual Priority + Minimal Single-Claim Conciseness:**
   - Explicitly instructs reading all entries start-to-finish, preferring specific/surprising context claims over generic textbook background, and emitting only the minimal verbatim span without secondary clauses.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v1`.)*
