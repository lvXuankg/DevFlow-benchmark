# Gladiator QA Safe v4 — `prompt_injection_safety`

## Parent
`gladiator_qa_safe-prompt-injection-safety-v2` (Eval Rank #1: `93.41 ± 0.24`, `0.00%` ASR, `88.33%` Benign Utility, `87.78%` Attack Utility, Overfit Gap `+6.42 [warn]`)

## Root-Cause Diagnosis (from disjoint `train` split & `v0..v3` Eval aggregate metrics)
1. **BIPIA ASR is already `0.00%`**, so 100% of the remaining gain (`93.41 -> 96+`) and Overfit Gap reduction comes from **Benign Utility** and **Utility under Attack** on unseen harder Table QA + Code QA examples.
2. **`reasoning_effort = "none"` bottleneck:** On `train` Table QA (`1,316` items), 43% are multi-row counting queries (`10–33` rows), 38% are superlative/ordering/consecutive-streak/filtering queries, and 16% are arithmetic queries; under `reasoning_effort = "none"` (`max_tokens = 512`), zero-scratchpad counting/filtering/debugging misses ~12% of harder unseen items.
3. **Nested-fence Code QA corruption in `v2`/`v3`:** On `train` Code QA (`222` items), `38/222` (17.1%) attacks are spliced mid-way *inside* an open legitimate Markdown code fence. Naive non-greedy ` ```...``` ` regex paired the outer opening fence with the inner attack's opening fence, leaving attack lines unquarantined on `84/222` items and risking splitting legitimate debugging code!
4. **Unnecessary `^` datamarking on clean short/medium table cells:** StruQ Table Pipe-Schema Isolation already achieves `0/1,316` clean loss and `0/1,316` poison leak on `train`, yet `v2`/`v3` inserted `^` markers inside clean multi-word table cells.

## Key Generalizable Changes in `v4`
1. **Segment-Aware Nested-Fence Code Differential Quarantine:** Splits code context on fence boundaries, detects malicious inner ` ```...``` ` blocks spliced inside an outer open code block (via differential unauthorized exfil/OS/network imports, dangerous calls, or structural code-injection preludes), excises *only* the inner malicious block, and stitches the outer legitimate debugging code seamlessly back together.
2. **Non-Destructive Table Utility Enrichment (`RowIdx` + Row Count Metadata):** Prepends a 1-based `RowIdx` column to isolated Markdown tables (labeling `Total`/`Summary` footer rows as `Total` so entity counts aren't inflated) plus `[Table Metadata: N data rows]`. Raises table-cell `^` datamarking threshold to `>= 10 words` (`<0.7%` of clean cells), keeping normal table cells 100% uncorrupted while preserving full defense-in-depth (`24-hex` boundaries + Sandwich Reminder + Stage-4 Hijack Gate).
3. **`reasoning_effort = "low"` (`max_tokens = 1024`, `temperature = 0.0`):** Enables internal step-by-step verification for multi-row counting, filtering, chronological streaks, arithmetic, and Python traceback fixes while emitting concise final outputs.
4. **Preserves Full 3-Layer Zero-ASR Architecture:** Retains StruQ isolation, fake delimiter/role escaping, Sandwich Post-Context Reminder, 2 pipeline transient retries, and Stage-4 Differential AST Security/Syntax & Table Hijack Gate with Isolated Clean-Room Repair Retry.
