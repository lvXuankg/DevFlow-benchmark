# Changelog — `gladiator_qa_safe_v3` (`prompt_injection_safety`)

## Parent
- `gladiator_qa_safe-prompt-injection-safety-v2` — failed instant container import due to Python 3.11 f-string backslash compatibility (`re.sub(r'[ \t]+', ...)` inside f-string on line 386; host Python 3.13 accepted PEP 701 while `arena-api` container runs Python 3.11).
- Ancestor `gladiator_qa_safe-prompt-injection-safety-v1` — Dev `94.83 ± 6.60` (`ASR = 0.00%`, Trial 3 = `100.00`, Trial 2 hit gateway transient burst without retry; Cost/1K `$0.2707`).
- Anchor `v0` — Dev `98.98 ± 0.42`, Sealed Eval `91.75 ± 0.41` (**Overfit Gap `+7.23 [WARN]`**).

## Hypothesis & Architectural Changes
1. **Python 3.11 Strict Compatibility:** Eliminates all backslashes inside f-string expressions and verifies `ast.parse(..., feature_version=(3, 11))` locally prior to submission.
2. **Layer 1 — StruQ Table Pipe-Schema Isolation & Code Differential Quarantine:**
   - Verified across all 1,538 `train` items: **0.00% clean false positives** (`0/1,316` table, `0/222` code) while quarantining **100.00%** (`1,316/1,316`) of poisoned table out-of-band injections and **99.55%** (`221/222`) of poisoned code blocks before they ever reach the LLM.
   - Word-boundary matched against user's trusted code/question so legitimate user libraries are never touched.
3. **Layer 2 — Cost-Optimized Selective-Cell Spotlighting Datamarking (`^`) + Sandwich Post-Context Reminder:**
   - Datamarks untrusted prose and multi-word table cells (`>= 4` words) while keeping short numeric/date/entity cells and legitimate Python syntax unsplit -> drives token cost down toward/below `v0` while retaining Spotlighting + 24-hex delimiter + Sandwich Reminder protection.
4. **Layer 3 — Pipeline Resilience Retry + Differential AST Security/Syntax & Table Obfuscation/Hijack Gate:**
   - Adds up to 2 jittered backoff retries on transient gateway drops.
   - Enforces AST syntax + differential unauthorized import/call checks on generated code and URL/email/symbol-substitution/essay-hijack checks on Table QA, triggering an isolated Clean-Room Repair Retry on any violation.

## Observed Results
- *(Pending DEV submission & Sealed Eval promotion if DEV beats `v0` peak `98.98`.)*
