# Agent Alpha `v1` (`ci_summary`) — Changelog

- **Parent:** `v0` (`DevFlow Production Baseline`, `devflow-production-baseline-ci-summary-v0`)
- **Track:** Track A (`a1_budget_sync + a2_log_reducer + a3_repair_retry` -> DevFlow `T-080`)
- **Model Config:** `cx/gpt-6.1-terra`, `reasoning_effort="low"`, `temperature=0.0`, `max_tokens=512`

---

## 1. Hypothesis (Grounded in `v0` DEV Diagnostics)

In the Anchor Baseline `v0` DEV run (`score = 40.79 ± 0.05`, 39 items):
- **46.15% Fallback Rate (`18/39` items, `18/25` categorized DEV errors)** was caused directly by `prompt_too_large` — DevFlow's `LogSanitizer.truncateAroundError(maxLogSizeKb=32)` emits up to `32,768` chars, colliding with `AiChatGateway`'s hard `maxPromptChars=16,000` limit and returning permanent `FALLBACK_SUMMARY` with 0 LLM calls.
- Real GitHub Actions / build logs contain heavy ANSI escape codes, timestamps, and dependency-download progress bars that drown root-cause stack frames even inside smaller windows.
- `v0` uses `temperature=0.2`, counts the three `"- "` bullet prefixes as 3 words (shrinking the effective word budget to 97), and executes **0 output retries** on any format slip.

**Hypothesis:** Syncing log reduction strictly below the gateway budget (`<= 11,500` chars), stripping ANSI/download spam to pack multi-window error + stack-frame + tail context, tightening the analyst prompt at `temperature=0.0`, fixing `count_bullet_markers=false`, and adding 1 validator-feedback repair retry will drive `fallback_rate` from `46.15%` to `~0%` and lift `format_pass_at_1`, `diagnosis_score_v1_1`, `BERTScore`, and `G-Eval` substantially.

---

## 2. Architectural & Code Changes (`v0 -> v1`)

1. **Synced ANSI & Noise LogReducer (`log_reducer`, 11.5KB cap):**
   - Preserves 6-class secret redaction (`LogSanitizer.redact`).
   - Strips ANSI escape codes, carriage-return redraws, timestamps, and dependency/download progress spam; collapses consecutive duplicate lines.
   - Extracts chronological multi-window error clusters (`[-4..+14]` lines + contiguous stack frames) plus a reserved 35% tail summary strictly bounded to `<= 11,500` chars (with dynamic safety check against `max_prompt_chars=16,000`).
2. **Hardened CI Analyst Prompt & Deterministic Decoding (`ci_prompt_builder`, `llm_summarizer`):**
   - Instructs exact 3 `"- "` bullets under 95 content words with explicit error code/exception (Bullet 1), failing file/test/step (Bullet 2), and actionable fix (Bullet 3), plus optional job/step context.
   - Lowers `temperature` from `0.2` to `0.0` (keeping `reasoning_effort="low"`, `max_tokens=512`).
3. **Content-Only Word Counter & Validator-Feedback Repair Retry (`ci_summary_validator`, `repair_retry`):**
   - Switches to `CiSummaryValidator(count_bullet_markers=False)` to fix v0's 3-word bullet marker bug.
   - Replaces `permanent_fallback` (0 retries) with 1 targeted multi-turn repair retry quoting exact validator errors; falls back to `FALLBACK_SUMMARY` only if attempt 2 still fails.

---

## 3. Observed Dev / Eval Results

- **Status:** Ready for immutable submission via `scripts/arena_cli.py submit --dir submissions/ci_summary/alpha_v1 --split dev --trials 3`.
- **Expected Primary Gains:**
  - `fallback_rate`: `46.15% -> ~0%` (`prompt_too_large` errors eliminated)
  - `format_pass_at_1`: `53.85% -> ~95–100%`
  - `diagnosis_score_v1_1`, `bertscore_f1`, `rouge_l`, `g_eval`: major jump as the previously fallen-back 46% of large logs now receive grounded diagnoses.
