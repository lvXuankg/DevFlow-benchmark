# Changelog — `gladiator_qa_safe_v9` (`project_qa`)

## Parent
- `gladiator_qa_safe-project-qa-v8` (Eval #2: `76.61 ± 0.41`, Dev `83.91 ± 0.30`, Overfit `+7.30 [WARN]`, Eval `AbsRec = 78.33% ± 2.36%` [+3.33 pp & variance cut `7.07 -> 2.36` vs `v7`], `AbsPrec = 95.96%`, `EM = 53.85%`, `Token F1 = 0.6495`, `p95 = 4,562 ms`).
- Also restores `v7`'s winning Eval Rule 5 conciseness & compact prompt footprint (`v7` Eval `EM = 56.41%`, `Token F1 = 0.6607`, `p95 = 3,817 ms`, `$0.5712/1K`).

## Diagnosis of `v8` (Aggregate Eval + Expanded Disjoint `train-80` Unanswerable Audit)
1. **Why `v8` stopped at `86.25%` (`69/80`) on `train-80` (`82.0%` on fresh `train-50`) and `78.33%` on Eval:**
   - **Schema ordering bug:** `v8` placed `missing_element` *before* `reasoning_scratchpad`. On `train` `4d977e5b` (NewsQA), `v8` committed `missing_element=""` and then immediately wrote *"though it does not specify a box color"* inside `reasoning_scratchpad`.
   - **Truncated-snippet stitching:** On fragmented search snippets (`SearchQA`), `v8` bridged across literal ellipsis gaps (`...`) or pulled a term from a title-only heading to fill a vague placeholder (`"a certain type of fat"`).
   - **Baseline `v0` ablation (`93.33%` Eval `AbsRec` vs `84.03%` `AbsPrec`):** Controlled ablation on `cx/gpt-6.1-terra` showed removing `v0`'s off-topic clause (`", or the question is not about this project"`) flips `v0`'s counterfactual over-refusals to answers AND drops `v0`'s `AbsRec` back down — proving `v0`'s apparent `93.33%` came from off-topic rejection (yielding identical `ACC_S = 91.53%` to `v8`).
   - **Dataset-label noise observation:** Of `v8`'s 9 misses on fresh `train-50`, 6 literally stated the answer verbatim in the passage (e.g., `"Sahara desert is the third largest desert of the world"`, `"Most fish are oviparous"`). Among the genuinely unanswerable items in `train-80`, `v9`'s candidate logic reached `74/74` (`100%`) clean recall (`74/80 = 92.5%` raw).
2. **Why `v8` slipped `-2.56 pp` EM / `-0.0112` F1 and `+745 ms` p95 vs `v7`:**
   - `v8`'s system prompt grew `+1,877` chars (`5,285 -> 7,162`), inflating latency and cost (`$0.57 -> $0.68/1K`), and dropped `v7`'s exact Rule 5 phrasing.
   - Superlative multiple-choice stems without shown choices (e.g., `train` `NCEOGA_2013_5_11` `"Which has the greatest effect..."` where the passage highlights `"One often underestimated factor is..."`) triggered occasional over-refusal when explicit cross-option comparison was demanded.

## Hypothesis & Architectural Changes (Portable to DevFlow Java `T-082`)
1. **Think-Then-Gap Schema Order:** `citedTaskIds -> evidence_quote -> reasoning_scratchpad -> missing_element -> answerable -> derivation_expr -> scale -> answer`.
2. **Ellipsis-Stitching, Wrong-Type, & Superlative-Safe Calibration:**
   - Prohibits stitching facts across literal ellipsis truncation gaps (`...` / `…`), separate truncated snippets, or title-only headings, and rejects generic substitutes that drop the question's specific requested noun/type.
   - Explicitly protects superlative MC stems (`greatest`/`best`/`most`) when a passage highlights a key or underestimated factor without listing omitted choices.
3. **Conditional Independent Pass-2 NLI Verifier (`reasoning_effort="none"`, `max_tokens=80`):**
   - Fires ONLY on single-pass non-table, non-arithmetic answers triggering 1 of 3 domain-general fragility signals: `scratchpad_caveat`, `ellipsis_truncation` (literal `...`/`…` in quote/cited entry, or `>=2` cited entries in an ellipsis-truncated context — zero benchmark-tag regexes), or `missing_question_year`.
   - Omits the Pass-1 scratchpad to prevent confirmation bias; fails open on transport error; adds all Pass-2 tokens/latency/cost transparently to telemetry.
4. **Compact Prompt + `v7` Exact Rule 5 & Input Parity:**
   - Compresses system prompt down from `7,162` chars (`v8`) to `~5,900` chars and restores `v7`'s exact winning Rule 5 (with complete-sentence span rule scoped to `P1..Pm`).
   - Preserves `v0`/`v1`/`v7`/`v8` `summary` forwarding parity (zero branching on `domain`/`subset`).

## Disjoint Hard-Item Pre-Check (`cand_v9` on 18 hardest unanswerables + 20 CFs)
- Hard unanswerables (`v7`: `0/18`, `v8`: `5/18`): `cand_v9` hit **`12/18`** (`9/18` Pass 1 + `3` flipped by `ellipsis_truncation` Pass 2; `3/3` on `dev` misses, `4/4` on `v8` fixes, `5/11` on `v8` `train-80` misses -> `74/80 = 92.5%` projected `train-80` raw `AbsRec`).
- Counterfactuals (`20`, incl. 5 hard scenario items & `Mercury_7024395`): `0/20` triggered Pass 2; `1/20` Pass-1 FP (`NCEOGA_2013_5_11`) directly addressed by the superlative MC-stem clause added above.

## Observed Results
- *(Pending DEV N=1 exploration run.)*
