# Changelog — Gladiator Breakdown v3 (`task_breakdown`)

## Parent Diagnostics (`gladiator_breakdown-task-breakdown-v2`)
- **DEV Score:** `90.19 ± 0.28` (`Δ vs v0 = +0.04`, `0 DEV errors`, `Self-BLEU = 0.0708` vs `0.0928` in `v0`)
- **Sealed EVAL Result:** `84.35 ± 8.24` (`Overfit = +5.84 [WARN]`, `p95 Latency = 17,881 ms`)
- **Root Bottlenecks Diagnosed:**
  1. `v2`'s aggressive multi-rule Critic triggered Attempt 2 on too many items, spiking `p95 Latency` from `9.2s -> 16.1–17.9s` and exposing Trial 3 of Eval to transient gateway/timeout failures (`Pass@1 = 92.22 ± 11.00`).
  2. `G-Eval QUS/INVEST` stayed flat at `3.54 / 5.0` because `v2` had no Principal Agile Tech Lead persona or curated few-shot exemplars; on brief epics it emitted abstract placeholder subtasks ("Refactor one component" / "Refactor a second component") and bureaucratic acceptance phrasing.
  3. Raw TAWOS Jira inputs contain UTF-8 BOM, word-splitting `{color}` tags, verbose `{panel}` / `{{code}}` markup, and Primavera auto-footers.

## Hypothesis
Per **DELTA (ASE 2026)** and **Quattrocchi et al. (IEEE TSE 2025)** (`T-081`):
1. Adopting a **Principal Agile Tech Lead Persona** plus **2 curated pure-INVEST few-shot exemplars selected strictly from `data/splits/train/task_breakdown.jsonl`** (`tawos::DM-25614` brief system integration epic + `tawos::COMPASS-4182` breaking-change investigation epic; zero prerequisite backlog/plan tasks and zero trailing test/doc waterfall tasks) will eliminate placeholder/waterfall slicing and lift `G-Eval QUS/INVEST` above `v0`'s `3.57` (validated on 5 held-out `train` items: `2-shot` outperformed both `v0` and `3-shot`).
2. Combining **lossless Jira markup normalization** in `preprocess()` with **explicit anti-duplication rules** (distinct leading imperative verbs, varied sentence structures, component-specific checklists) and a **selective Anti-Duplication Self-Refine retry** (firing ONLY on hard `TaskBreakdownValidator` failure or genuine high redundancy: `Self-BLEU >= 0.22`, checklist Jaccard `>= 0.65`, or `>= 3` repeated title verbs) at `reasoning_effort="low"` will keep >92% of requests on a fast 1-call path (`p95 ~ 9-11s`), drive `Self-BLEU` well below `v2`'s `0.0708`, maintain `100%` `Pass@1 / Pass@2 / JSON Schema Compliance`, and eliminate the `v2` Eval instability.

## Architectural & Code Changes
- **Lossless Jira Normalizer (`normalize_jira_requirement`):** Strips `\ufeff`, heals word-splitting `{color}` tags, simplifies `{panel}` / `{{code}}` / `[label|url]` / `h[1-6].` markup, removes auto-created Primavera footers.
- **Principal Agile Tech Lead Persona + 2 Curated `train` Few-Shot Exemplars:** Embedded cleanly in `architecture.json` (`prompts.few_shot`) with graceful budget guarding (`<= 16,000` chars).
- **Selective Anti-Duplication Critic (`run_selective_dedup_critic`):** Checks smoothed 4-gram `Self-BLEU >= 0.22`, cross-subtask checklist Jaccard `>= 0.65`, and `>= 3` repeated leading title verbs; omits few-shots on repair calls (`reasoning_effort="low"`, `temperature=0.0`) to keep repair latency and cost minimal.
- **Decoding Config:** `reasoning_effort="low"`, `temperature=0.1`, Native Strict `response_format=json_schema`.

## Observed Results
*(To be populated after `arena_cli.py submit --split dev` and `promote` if DEV beats `90.19`.)*
