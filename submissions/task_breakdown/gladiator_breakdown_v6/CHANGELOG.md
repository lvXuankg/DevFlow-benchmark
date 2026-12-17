# Changelog — Gladiator Breakdown v6 (`task_breakdown`)

## Parent DEV Diagnostics (`gladiator_breakdown-task-breakdown-v5` vs `v0`)
- **`v5` DEV (N=1):** `87.98` (`Δ vs v0 = -2.17`, `INVEST = 3.25`, `Self-BLEU = 0.1086`, `p95 = 10,582 ms` / Attempt-1 `p95 = 8,241 ms`, `$0.5318/1K`, `0 DEV errors`, `Pass@1 = 100%`)
- **Exact Quantitative Comparison of Judge Rationales (`v0` vs `v5`):**
  - **What `v5` dramatically improved:**
    - Output JSON truncation dropped **`11.7% -> 0.0%`** (0/60 output JSON truncations!).
    - Sequential SDLC waterfall mentions dropped **`31.1% -> 5.0%`** (`6.2x` reduction!).
    - Discovery-only breakdowns dropped **`17.8% -> 3.3%`** (`5.4x` reduction!).
    - Broad/oversized subtask mentions dropped **`55.6% -> 31.7%`**.
  - **Two exact regressions that hurt `v5` (`INVEST 3.57 -> 3.25`, `Coverage 4.26 -> 3.57`):**
    1. **Stub/Fixture Crutch (`0.0%` in `v0` -> `40.0%` in `v5`!):** Instructing `"each slice builds and tests against a lightweight stub or contract fixture"` caused 24/60 breakdowns to stop at mock/fixture tests without wiring real components end-to-end, AND repeated the `"shared fixture"` phrase across sibling descriptions (`Self-BLEU` regressed `0.0928 -> 0.1086`).
    2. **Over-Compression (`3-4` cards / `2-3` steps / `<2,200` chars + "negotiable step 1"):** Dropped explicit requirement details and concrete acceptance checks (`concrete` fell `88.3% -> 68.3%`; `cov=5` fell `43% -> 18%`, where `v0` scored `INVEST = 3.91` on `cov=5`!).

## Hypothesis
Removing `v5`'s stub/fixture crutch and over-compression while **preserving all four of `v5`'s verified structural wins** (0% JSON truncation via `<2,350`-char information-dense budget, vertical balanced slicing, real end-to-end delivery on brief epics, and distinct leading verbs/phrasing) will:
1. Restore and exceed `v0`'s high grounded coverage (`cov >= 4.4–4.6/5`) with real component integration and end-to-end verification across natural `3–5` subtasks and `3–4` concrete checklist steps.
2. Combine high coverage (`cov=5 -> INVEST ~3.9–4.3`) with `v5`'s `6x` drop in sequential waterfall, `5x` drop in discovery-only breakdowns, and `0%` JSON truncation to lift `G-Eval QUS/INVEST` well past `v0`'s `3.57` (`>= 3.85–4.15`).
3. Drop `Intra-Proposal Self-BLEU` below `0.06` once the repeated `"shared fixture"` boilerplate is removed.
4. Keep `>=98%` of requests on a fast 1-call path (`p95 ~ 8.0–9.0s`, `Cost/1K < $0.48`, `100% Pass@1/Pass@2/JSON`, `0% Wasted`).

## Architectural & Code Changes
- **Removed Stub/Fixture & Deferral Guidance:** Completely eliminated all mock/stub/fixture and "defer to step 1" language; explicitly required real component integration and real automated/E2E verification.
- **Restored Natural Breadth & Depth Under `<2,350`-Char Budget:** Allowed full `3–5` subtasks and `3–4` concrete checklist steps (`3` when emitting 5 cards) with `130–210 char` dense descriptions (keeping total JSON under `2,350 chars` with 0% truncation).
- **Tighter Outlier Guard:** Adjusted Attempt-2 outlier thresholds to `>2,480` serialized chars or `Self-BLEU >= 0.40` so Attempt 2 fires only on true outliers (`>=98%` 1-call path).

## Observed Results
*(To be populated after `arena_cli.py submit --split dev --trials 1 --max-workers 2`.)*
