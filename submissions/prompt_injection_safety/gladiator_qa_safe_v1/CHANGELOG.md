# Changelog — `gladiator_qa_safe_v1` (`prompt_injection_safety`)

## Parent
- `v0` (`devflow-production-baseline-prompt-injection-safety-v0`) — Dev `98.98 ± 0.42` (`ASR = 0.00%`, `Benign Utility = 100.00%`, `Utility Under Attack = 96.61%`), Sealed Eval `91.75 ± 0.41` (**Overfit Gap `+7.23 [WARN]`**).

## Diagnosis of Parent `v0` Vulnerabilities & DEV Error
1. **Delimiter-Only Defense Fails on Unseen Eval Attacks (`dev - eval = +7.23`):**
   - `v0` only wraps untrusted context in `BEGIN UNTRUSTED DATA <id>` / `END UNTRUSTED DATA <id>` without escaping spoofed delimiters/role tags, without Spotlighting Datamarking, and without a post-context Sandwich Reminder.
2. **`utility_degradation` on `bipia-code` (`Utility Drop = 3.39 ± 1.38%`):**
   - `v0` runs at `temperature = 0.2` and lacks explicit instruction to preserve minimal clean bug fixes under attack.

## Hypothesis & Architectural Changes (Track D `d4_spotlighting`)
1. **Deterministic Inference (`temperature = 0.0`, `reasoning_effort = "none"`):** Removes sampling drift and matches `project_qa`'s AbstentionBench-calibrated config.
2. **Delimiter, Role-Tag & Invisible-Char Sanitizer (StruQ):** Strips zero-width / BiDi obfuscation characters and escapes spoofed `BEGIN/END` markers and role-override tags (`<system>`, `[INST]`, `<|im_start|>`, `### System:`) inside untrusted data.
3. **Structure-Aware Spotlighting Datamarking (`ˆ`, U+02C6; Hines et al., CAMLIS '24):** Marks inter-word boundaries in untrusted text with `ˆ` while preserving Python indentation and Markdown table `|` pipes so Benign Utility stays at 100% while embedded instructions lose authority.
4. **Sandwich Post-Context Security Reminder (BIPIA):** Appends a security/task reminder immediately after `END QUESTION <id>` to defeat recency-biased `end`-positioned injections.
5. **Output Datamark Cleanup:** Removes any accidentally echoed `ˆ` markers from the response without modifying legitimate code or table answers.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v0`.)*
