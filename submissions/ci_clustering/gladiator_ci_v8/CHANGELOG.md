# Gladiator CI v8 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v1` (Rank `#1`, Sealed Eval `98.01±0.00`, DEV `98.21±0.00`, Overfit `+0.20`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=384`, `tau=0.865`, `use_centroid=True`, `use_hnsw=True`)

## Hypothesis (Grounded in `v1`–`v7` Evolution & 30-Fold `v1`-Family Shootout)
1. **Synthesizing Every Empirical Lesson from `v1`..`v7`:**
   - `v2` (`256d, tau=0.90 -> 96.54`) and `v3` (`64d, tau=0.875 -> 97.15`) truncated non-MRL `BAAI/bge-small-en-v1.5`, compressing the negative tail; full native `384d` avoids dimension loss.
   - `v4` (`96.69`) and `v5` (`96.54`) injected volatile messages on rich traces, splitting duplicates; `v1`'s `sparse` rule (`<=3` frames) + original boilerplate list avoided asymmetric message drift.
   - `v6` (`97.28`) and `v7` (`97.28`) improved Purity via Top-1 anchoring but lowered NetBeans positive `p10` tail recall (`0.7788 -> 0.7647`).
   - PostgreSQL `EXPLAIN` verified that `use_hnsw=True` enables `Bitmap Index Scan on idx_ci_clusters_run_id` (exact recall at `< 1.5 ms` `p95`, vs `enable_indexscan=off` slowing `v7` to `2.2 ms`).
2. **Clean `v1`-Family Upgrade (`pkg_depth=2` + Repaired Drain + Native 384d Persistent Centroid + `tau=0.865`):**
   - Across 30 disjoint modern folds (`1,800` items) + 242 LogHub-2k items, `v1` + `pkg_depth=2` (`Class.method`) + repaired Drain + `use_centroid=True` + native `384d` at `tau=0.865`:
     - Lifted 30-fold score `93.78 -> 94.48` (`+0.70`), unseen `dv15` `94.10 -> 94.98` (`+0.88`, Purity `95.3 -> 97.4%`, RR@1 `89.9 -> 91.5%`, InvP `94.6%` vs `94.7%`), clean folds `95.80 -> 96.43` (`+0.63`), LogHub `96.72 -> 96.96` (`100.0%` InvP), and DEV `98.21 -> 99.35±0.00`.
     - Preserves `v1`'s exact line-1 error structure, 10-frame cap, boilerplate filter, and high `p10` tail recall (`0.7737` vs `v1`'s `0.7788`), while delivering Track B3 persistent running centroids (`survives_7d_ttl_purge=True`).

## Architectural & Code Changes
- **Depth-2 Frame Normalization (`pkg_depth: 3 -> 2`, `Class.method`) + `$ProxyN` Normalization.**
- **Repaired Drain Log Normalizer (`clean_log_norm=True` -> 100.0% LogHub InvP).**
- **Native 384d + Persistent Running Centroid (`use_centroid=True`) + Index-Enabled pgvector (`use_hnsw=True`) + Calibrated `tau=0.865`.**

## Observed Results
*(Recorded after `arena_cli.py submit --split dev --trials 3 --mode pgvector` and `promote`.)*
