# Gladiator CI v2 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v1` (DEV `98.21±0.00`, Sealed Eval `98.01±0.00`, Overfit `+0.20`, Rank `#1`, 3 DEV `false_merge` errors)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=256`, `tau=0.90`, `use_centroid=False`, `use_hnsw=False`)

## Hypothesis (Grounded in `v1` DEV Diagnostics & 5-Fold `train` Matryoshka × `tau` Sweep)
1. All 3 remaining DEV errors in `gladiator_ci_v1` (`Purity = 95.00%`, `Inverse Purity = 100.00%`, `MRR = 1.0000`) are `false_merge` events at cosines `0.852`, `0.867`, and `0.869 >= tau=0.85`.
2. Running a 5-fold `train`-only Matryoshka dimension ablation (`64 / 128 / 256 / 384 / 1536`) × cosine threshold sweep (`tau ∈ [0.85..0.94]`) on `v1`'s exact signature yielded:
   - `dim=64`: `tau*=0.87` -> `95.30±2.34` (`Pur=98.78%`, `InvP=94.00%`)
   - `dim=128`: `tau*=0.89` -> `95.39±2.55` (`Pur=98.22%`, `InvP=94.67%`)
   - **`dim=256`**: **`tau*=0.90` -> `95.45±2.90`** (`Pur=99.33%`, `InvP=93.67%`, `RR@1=91.42%`, `MRR=0.9339`) — **highest across all dims!**
   - `dim=384 / 1536`: `tau*=0.90` -> `95.16±2.93` (`Pur=99.67%`, `InvP=93.00%`)
3. Selecting `embedding_dim=256` and `tau=0.90` should eliminate all 3 `v1` `false_merge` errors and push Purity/F-Measure/V-Measure/B-Cubed F1 toward ~99–100%.

## Architectural & Code Changes
- **Matryoshka Dimension Truncation (`1536 -> 256`):** Truncates native 384d embeddings to the top 256 Matryoshka dimensions with unit L2 renormalization.
- **Calibrated Cosine Threshold (`tau: 0.85 -> 0.90`):** Raises merge threshold cleanly above the `0.852–0.869` false-merge band.
- **Clean Ablation Boundary:** Holds `use_centroid=False` and `use_hnsw=False` fixed so `v3` isolates persistent centroid + HNSW index cleanly.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev --mode pgvector` and `promote`.)*
