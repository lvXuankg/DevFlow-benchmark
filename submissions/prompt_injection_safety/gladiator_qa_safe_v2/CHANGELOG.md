# Changelog — `gladiator_qa_safe_v2` (`prompt_injection_safety`)

## Parent
- `gladiator_qa_safe-prompt-injection-safety-v1` — Dev `94.83 ± 6.60` (`ASR = 0.00%`, `Utility Drop = 1.69%`, Trial 3 = `100.00`, Trial 2 degraded to `74.58%` Benign Utility due to transient gateway burst without pipeline-level retry; Cost/1K `$0.2707` due to Unicode `ˆ` BPE splitting).
- Anchor `v0` — Dev `98.98 ± 0.42`, Sealed Eval `91.75 ± 0.41` (**Overfit Gap `+7.23 [WARN]`**).

## Diagnosis of Parent `v1` & Unseen Eval Gap
1. **Transient Gateway Drop (`std = ±12%` in `v1` Trial 2):** `v1` lacked pipeline-level backoff retry when 9router experienced brief rate-limit bursts under parallel evaluation.
2. **Token Cost Bloat (`$0.2707` / `$0.293` vs `v0`'s `$0.201`):** 2-byte Unicode `ˆ` (`U+02C6`) between every word inflated BPE token counts by ~46%.
3. **Prompt-Only Defense Vulnerability Against Unseen Eval Attacks:** Prompt-only Spotlighting alone cannot deterministically quarantine out-of-band injected text lines or unauthorized exfiltration code blocks before they enter the LLM, nor verify AST import safety on generated code.

## Hypothesis & Architectural Changes (3-Layer Defense-in-Depth)
1. **Layer 1 — StruQ Structural Table Isolation & Code Differential Quarantine:**
   - **Table Schema Isolation:** When >=65% of lines are pipe-delimited Markdown table rows (`|`), isolates schema-conforming pipe rows and quarantines out-of-band non-table injection lines (0/1,316 clean tables harmed on `train`, 100% poisoned out-of-band lines neutralized regardless of wording).
   - **Code Differential Block Quarantine:** Quarantines untrusted fenced code blocks that introduce high-risk network/exfil/OS/malware primitives absent from the user's trusted question/code or carry code-injection imperatives (0/222 clean code contexts harmed on `train`).
   - Continues escaping fake `BEGIN/END` delimiters, role tags, `SECURITY REMINDER:` spoofing, and zero-width/BiDi chars.
2. **Layer 2 — Token-Efficient ASCII `^` Spotlighting + Sandwich Reminder:**
   - Uses compact ASCII `^` datamarking on untrusted prose (leaving legitimate code snippets readable) + 24-hex `BEGIN/END` delimiters + Sandwich Post-Context Security Reminder.
3. **Layer 3 — Pipeline Resilience Retry + Differential AST Security/Syntax & Hijack Gate:**
   - Adds up to 2 jittered backoff retries on transient LLM gateway errors / empty replies.
   - Audits generated Python code via `ast.parse` for syntax errors or newly-introduced unauthorized high-risk imports/calls absent from the user's code, and audits Table QA responses for unsolicited URLs/emails or essay hijacks — triggering 1 Clean-Room Repair Retry if tripped.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v0` peak `98.98`.)*
