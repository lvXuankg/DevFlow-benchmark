# Gladiator CI v1 (`ci_clustering`)

- **Parent:** `devflow-production-baseline-ci-clustering-v0` (`v0`, DEV `79.32`, Sealed Eval `72.90`, Overfit `+6.42`, `0%` Vector Coverage, 14/14 DEV errors = `hash_only_fragmentation`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=1536`, `tau=0.85`, `use_centroid=False`, `use_hnsw=False`)

## Hypothesis (Grounded in `v0` DEV Diagnostics & 5-Fold `train` Ablation)
1. Baseline `v0` suffers **100% vector drop-off (`Vector Coverage = 0.0%`)** because `CiClusterSignature` rejects any trace containing non-JDK frames (all NetBeans traces) and returns `None` for non-stack logs (all LogHub-2k logs), causing 14/14 DEV errors (`hash_only_fragmentation`, `Inverse Purity = 76.67%`, `RR@1 = 53.33%`).
2. Across 5 disjoint 60-item `train` folds (`n=300` real TraceSim + LogHub-2k traces), replacing the 12-JDK allow-list with a secret-redacted multi-language signature extractor (boilerplate stripping, recursion collapse, 10 normalized 3-segment frames `pkg.Class.method`, sparse normalized error message, and Drain-style LogHub template masking) raised 5-fold `train` score from **`76.72±4.74` -> `94.70`** even at default `tau=0.85` (`+17.98` points!), with `Purity=96.6%` and `Inverse Purity=95.2%`.

## Architectural & Code Changes
- **Removed 12-JDK `EXPORT_FRAMES` & 31 `EXPORT_CLASSES` Allow-Lists:** Every sanitized trace/log produces a valid `export_signature` (`Vector Coverage: 0% -> 100%`).
- **Multi-Language Stack Parser + Normalization:** Parses Java (`Caused by:` root-cause chain), Python, JS/TS, Go, Rust, and compiler/errno codes; strips reflection/AWT/Swing/thread-pool boilerplate; collapses 1–5 frame recursive loops (`StackOverflowError`); keeps up to 10 normalized 3-segment frames (`pkg.Class.method`, stripping `$1` anonymous suffixes) + sparse normalized error message (when `<=3` frames).
- **Drain-Style Non-Stack Log Templates:** Masks timestamps, UUIDs, IPs, hex values, block/task/node IDs, paths, and numbers into canonical `log <template>` strings for LogHub-2k / OOM / Docker / system failures.
- **Clean Ablation Boundary:** Holds `embedding_dim=1536`, `tau=0.85`, `use_centroid=False`, `use_hnsw=False` fixed to isolate `b1_sig_upgrade` cleanly before Matryoshka/tau tuning (`v2`) and centroid+HNSW (`v3`).

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev --mode pgvector` and `promote`.)*
