# Changelog — `gladiator_qa_safe_v8` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v7` (Eval #1: `77.14 ± 1.34`, Dev `82.20 ± 0.20`, Overfit `+5.06 [WARN]`, Eval `AbsPrec = 98.15%`, Eval `AbsRec = 75.00% ± 7.07%` vs `v0` `93.33%`, `EM = 56.41%`, `Token F1 = 0.6607`, `p95 = 3,817 ms`).

## Root-Cause Diagnosis (Parent `dev` Errors + Disjoint `train` X-Ray, Zero Sealed Eval Access)
1. **Why `v7` regressed `-18.33 pp` on `AbsRec` (`75.00%` vs `v0` `93.33%`) with high trial variance (`±7.07%`):**
   - `v7` kept `AbsPrec` at `98.15%` by removing `v6`'s aggressive `"skeptical auditor"` + `reasoning_effort="medium"`, but introduced confirmation bias (`"confirm that the data actually states or entails"`, `"ONLY when"`).
   - Across `v7`'s `3/20` `dev` missed abstentions (`0da8e05b`, `cd4e2a97`, `5ba8b125`) and `6/30` disjoint `train` missed abstentions (`Rec = 80.0%`, `Prec = 96.0%`), four distinct, dataset-agnostic failure modes drove non-noise misses (every single miss had 100% verbatim `evidence_quote` overlap, so `zero_context_overlap_entity` never fired):
     - **Absent key qualifier/event/predicate:** candidate matched entity/definition while another concrete qualifier in the question was absent (e.g. `dev` `0da8e05b` missing `"metaphor for peace"`, `cd4e2a97` missing `"square dancing"`; `train` `bea68dc6` missing `"highest pressure"` / year).
     - **Omitted specificity / vague fallback:** `train` `1efa1656` literally wrote `"does not specify a date or season"` inside `reasoning_scratchpad` yet returned `"Yearly."` with `answerable=true`!
     - **Unstated cross-entry link:** `train` `b016f632` bridged overlapping dates across two separate paragraphs without an explicit statement of the asked action.
     - **Underspecified bare-noun query:** `train` `eb745369` had no question predicate at all (`"Kasseri"`).
2. **Why `v7` over-refused `Mercury_7024395` on `train` (and `v6` collapsed to `79.97%` `AbsPrec` on Eval):**
   - Demanding literal negative phrasing rejected softened/contrastive counterfactual evidence (e.g. a factor described as inconsistent and deemphasized in favor of other metrics).
3. **Verbose counterfactual answers & pairwise ordering:**
   - `v7`'s `"paragraph-based ... purpose/definition"` complete-sentence rule occasionally expanded short `F1..Fn` factual/counterfactual answers into multi-clause summaries, while `v7` omitted explicit pairwise-comparison derivation for ordering queries (`dev` `MCAS_2004_5_7`).
4. **Benchmark metadata parity note:**
   - `v8` preserves exact `v0`/`v1`/`v7` `_build_enriched_snapshot` `summary` forwarding parity (no code or prompt rule inspects or references `domain`/`subset`).

## Hypothesis & Architectural Changes (Portable to DevFlow Java `T-082`)
1. **Neutral `missing_element` Field Before `answerable`:**
   - Schema order: `citedTaskIds -> evidence_quote -> missing_element -> reasoning_scratchpad -> answerable -> derivation_expr -> scale -> answer`.
   - Neutral prompt rule enumerates the 4 gap classes (omitted/vague specificity, absent key qualifier/predicate, unstated cross-entry link, underspecified/missing-referent query) paired with 3 explicit anti-over-refusal guards (paraphrased/softened/contrastive support, MC stems without choices, applied/hypothetical scenario framing).
   - Portable to DevFlow `T-082` as a single `String missingElement` field in the structured JSON output record.
2. **Deterministic Stage 4 Groundedness Consistency:**
   - Forces exact `NO_INFORMATION` when `answerable=false`, extended loose-refusal phrasing is emitted, or `missing_element` is non-empty.
   - On attempt 1 (for non-arithmetic answers), requires at least one valid `citedTaskIds` entry and a verbatim `evidence_quote` (`>= 0.40` stemmed content-token overlap when `>= 4` tokens), triggering up to 1 non-destructive verification retry (never blind force-abstain).
3. **Scoped Complete-Sentence Rule & Pairwise Ordering:**
   - Scopes complete-sentence span preservation to structured document paragraphs (`P1..Pm`), keeps `F*`/`R*`/`T*`/`S0` answers ultra-concise, and adds explicit pairwise-comparison ordering (`A > B, B > C`) in `reasoning_scratchpad`.
   - Retains `reasoning_effort="low"`, `temperature=0.0`, `max_tokens=1024`, summary-excluding TAT-QA table aggregator, count-scale guard, and AST-safe Python arithmetic.

## Disjoint `train` Pre-Check (`n=45` exact paired vs `v7`, `30` unanswerable + `15` counterfactual, plus `5` extra scenario CFs)
- `v7` (`TRAIN-45`): `AbsRec = 80.0%` (24/30), `AbsPrec = 96.0%` (1 FP: `Mercury_7024395`), `CF EM = 33.3%`, `CF F1 = 0.471`, `p95 = 3,846 ms`.
- `v8` (`TRAIN-45`): `AbsRec = 93.3%` (28/30, **`+13.3 pp`**), `AbsPrec = 100.0%` (**0 FP**), `CF EM = 33.3%`, `CF F1 = 0.535` (**`+0.064`**), `p95 = 3,603 ms` (**`-243 ms`**), `0` retries, `0` self-contradictions.
- `v8` (`TRAIN-50`, +5 hard scenario CFs): `AbsRec = 93.3%` (28/30), `AbsPrec = 100.0%` (**0/20 FP**), `CF F1 = 0.540`, `p95 = 3,664 ms`.

## Observed Results
- *(Pending DEV N=1 exploration run.)*
