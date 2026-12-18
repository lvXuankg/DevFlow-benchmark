# Changelog — Gladiator Breakdown v8 (`task_breakdown`)

## Parent DEV Diagnostics (`gladiator_breakdown-task-breakdown-v7`)
- **`v7` DEV (N=1):** `90.10` (`+1.53` vs `v6`, `-0.05` vs `v0`, `INVEST = 3.55`, `Self-BLEU = 0.0836`, `0 DEV errors`, `Pass@1 = 100%`, `Wasted = 0%`).
- **Exact Residual Bottlenecks Found Across `v7`'s 24 `inv <= 3` Rationales & Telemetry:**
  1. **Attempt-2 Latency Inflation & Residual Truncation:** 7/60 items (`11.7%`) slightly exceeded `2,495` chars on Attempt 1 (`ct = 403–483`), inflating `p95 Latency` from `9,642 ms` (Attempt 1) to `17,737 ms` (`+84%`) and `$0.6226/1K`, while `FAB-11161` STILL exceeded `2,500` chars after Attempt 2 (`inv=3`).
  2. **5 Residual Discovery-Only Failures (`cov=1–2`, `inv=2–3`):** On brief change/upgrade/cleanup epics (`Mule 4 Notifications`, `Private data cleanup`, `Upgrade build-system`, `BDD framework`, `Module issues`), `v7` still emitted planning/inventory-only cards.
  3. **Pretraining-Memory Scope Drift:** Unmentioned historical project tools (`Fastdev`, `TypeScript definitions`) slipped in on 2 items.
  4. **Per-Phase vs. Per-Unit Slicing & Residual `Self-BLEU = 0.0836`:** Multi-controller cleanup / multi-test-group epics were still sliced by SDLC phase across all items rather than by unit/group.

## Hypothesis
Building directly on `v7`'s proven Goldilocks richness (`<2,380`-char budget, `reasoning_effort="low"`, `temperature=0.1`) with four surgical fixes will beat `v0` (`90.15` DEV) cleanly while beating `v0` on latency and cost:
1. **0ms Lossless Structural Compactor (`compact_proposal_lossless`):** Resolves minor `2,480–2,800`-char overflows deterministically in `0 ms` (stripping trailing checklist periods and trimming excess `>3`-step checklists while keeping leading core steps + final verification step intact), eliminating `~85–100%` of Attempt-2 overflow calls (`p95: 17.7s -> ~9.2s`, `Cost/1K: $0.62 -> ~$0.49`) and guaranteeing `0/60` truncations.
2. **Crisp Study-vs-Delivery Trigger:** Explicitly restricts analysis-only cards to epics asking to study/audit/investigate/analyze gaps, forcing concrete bounded implementation & verification increments on all build/upgrade/cleanup/refactor/change epics.
3. **Zero-Pretraining-Memory Grounding + Per-Unit Vertical Slicing:** Prohibits introducing unmentioned historical tools/typings from outside memory and directs splitting by controller/module/test group + option-aligned downstream cards.
4. **Tighter Anti-Repetition (`Self-BLEU` outlier guard `0.40 -> 0.22` + no repeated epic boilerplate):** Drives `Self-BLEU` below `0.065`.

## Architectural & Code Changes
- **0ms Lossless Structural Compactor (`compact_proposal_lossless`):** Added to `pipeline.py` prior to Attempt-2 trigger and after Attempt-2 validation; also passes exact character-reduction deltas if Attempt 2 ever fires.
- **Surgical System Prompt (`architecture.json`):** Refined `v7`'s system prompt with Rules 1–5 (zero pretraining-memory drift, crisp study-vs-delivery fidelity, per-unit vertical slicing + option alignment, `<2,380`-char rich budget, anti-epic-boilerplate repetition).
- **Tighter `Self-BLEU` Outlier Guard:** Lowered `self_bleu_outlier_threshold` from `0.40` to `0.22` and `max_serialized_chars` to `2480`.

## Observed Results
*(To be populated after `arena_cli.py submit --split dev --trials 1 --max-workers 2`.)*
