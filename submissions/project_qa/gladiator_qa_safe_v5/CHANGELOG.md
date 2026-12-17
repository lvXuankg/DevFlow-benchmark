# Changelog — `gladiator_qa_safe_v5` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v4` — Dev `80.30` (`+0.57` vs `v1`, `EM=56.41%`, `Token F1=0.7268`, `AbsRec=85.0%`, `AbsPrec=100.0%`, `Faith=0.8334`, `p95=3824ms`, `$0.6134/1K`).

## Diagnosis of Parent `v4` (DEV Errors + Train X-Ray Diagnostics)
1. **Counterfactual Textbook Override (`Mercury_7015995` on train, `MCAS_2004_5_7` / `Mercury_7218628` on dev):**
   - Train X-ray showed `v4` read the counterfactual finding and explicitly dismissed it in favor of the passage's opening textbook background sentence.
2. **Wordy Trailing Clauses Hurting EM & Token F1 (`Token F1`: `0.7268` vs `v3`'s `0.7818`):**
   - `v4` appended trailing purpose/causal/condition clauses (`"$0.2 million to increase..."`, `"...allowing more sunlight... resulting in..."`, `"...under unfavorable conditions"`), depressing both `EM` and `Token F1`.
3. **Distractor & Parametric Unanswerables (`Abstention Recall = 85.0%`):**
   - Without explicit constraint-by-constraint verification and without a non-destructive 0%-overlap entity-presence check, 3/20 unanswerable items still slipped through via parametric memory or partial-match distractor entities.
4. **Missing `citedTaskIds` Instructions & Benchmark Metadata Hygiene:**
   - `v4`'s prompt omitted explicit `citedTaskIds` population instructions (causing empty `[]` on train X-ray), and `compact_summary` still copied benchmark `domain`/`subset` tags.

## Hypothesis & Architectural Changes
1. **Constraint-Checklist Reasoning Schema (`question_constraints -> citedTaskIds -> evidence_quote -> reasoning_scratchpad -> answerable -> derivation_expr -> scale -> answer`):**
   - Forces explicit constraint decomposition and verification BEFORE `answerable`, catching distractor entities that fail a specific question constraint while explicitly protecting multiple-choice-phrased questions without shown choices from false over-refusal.
2. **Strict Counterfactual Claim Priority + Ultra-Concise Core Answer Rules:**
   - Instructs prioritizing specific surprising/counter-intuitive findings over opening textbook background and stripping all trailing causal/purpose/condition clauses from `answer`.
3. **Non-Destructive 0%-Overlap Entity Verification Retry (Zero Blind Force-Abstain):**
   - On attempt 1 only, if a short (1..4 words) non-numeric, non-boolean answer has 0% stemmed overlap with the entire context, invokes 1 verification retry asking the model either to abstain (if recalled from memory) or snap to verbatim context wording (if paraphrased).
4. **Metadata-Agnostic Snapshot & Clean Table Aggregator:**
   - Strips benchmark `domain`/`subset` tags from `summary` and retains `v4`'s summary-excluding TAT-QA table aggregator + AST-safe Python arithmetic.

## Observed Results
- *(Pending DEV N=1 exploration run.)*
