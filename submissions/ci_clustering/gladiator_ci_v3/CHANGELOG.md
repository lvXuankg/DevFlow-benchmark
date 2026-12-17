# Gladiator CI v3 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v2` (DEV `100.00±0.00`, Sealed Eval `96.54±0.00`, Overfit `+3.46`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=64`, `tau=0.875`, `use_centroid=True`, `use_hnsw=True`)

## Hypothesis (Grounded in `v1`/`v2` Results & 5-Fold `train` Centroid × Matryoshka Fine Sweep)
1. While `v2` (`dim=256, tau=0.90`) reached a perfect `100.00` on DEV (`0` errors), its Sealed Eval dropped `-1.47` (`98.01 -> 96.54`, Overfit `+3.46`), showing `tau=0.90` over-splits slightly noisier unseen duplicate crashes.
2. Fine 5-fold `train` sweeping with `use_centroid=True` across `dim ∈ {64, 256, 384}` and `tau ∈ [0.860..0.900]` revealed that **`dim=64, tau=0.875, use_centroid=True`** achieves the **highest F-Measure (`95.67%`), V-Measure (`98.43%`), B-Cubed F1 (`96.16%`)**, `99.44%` Purity, higher `Inverse Purity` (`93.89%` vs `93.00%` at `384d@0.90`), and lower cross-fold variance (`±2.65` vs `±2.83`/`±3.00`).
3. Enabling `embedding_dim=64` + `use_centroid=True` + `use_hnsw=True` activates PostgreSQL `pgvector`'s native `vector(64)` column (`centroid_64`) and HNSW index (`idx_ci_clusters_centroid_64_hnsw`), cutting storage 24× vs `1536d`, surviving DevFlow's 7-day member purge, and eliminating `v2`'s over-strict threshold split.

## Architectural & Code Changes
- **Native 64-dim Matryoshka Subspace (`embedding_dim: 256 -> 64`):** Uses `ci_clusters.centroid_64` (`vector(64)`), 24× smaller than `1536d` (GPTrace ICSE '26).
- **Persistent Running Centroid (`use_centroid: False -> True`):** Incrementally updates L2-normalized `centroid_64` on every merge.
- **pgvector HNSW Index (`use_hnsw: False -> True`):** Enables real PostgreSQL HNSW cosine index scan (`idx_ci_clusters_centroid_64_hnsw`).
- **Generalizable Cosine Threshold (`tau: 0.90 -> 0.875`):** Balances Purity and Inverse Purity cleanly above `v1`'s `0.852–0.869` false-merge band without over-splitting unseen clusters.

## Observed Results
*(To be recorded after `arena_cli.py submit --split dev --mode pgvector` and `promote`.)*
