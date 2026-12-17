# Gladiator CI v7 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v6` (Rank `#2`, Sealed Eval `97.28±0.00`, DEV `99.35±0.00`, Overfit `+2.07`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=384`, `tau=0.835`, `use_centroid=False`, `use_hnsw=False`)

## Hypothesis (Grounded in `v1` vs `v6` Empirical Cosine Distribution Shift)
1. **Measured Cosine Scale Shift in `v6`:** Measuring positive-pair and hardest-negative cosine quantiles across 15 unseen `dev_full` folds (`900` items) showed that `v6`'s Top-1 frame `[CLS]` anchoring + LogHub prefix removal shifted hard-negative similarities DOWN by `-0.022` to `-0.029` while increasing positive-pair similarity:
   - NetBeans hard_neg `p50`: `0.8116` (`v1`) -> `0.7868` (`v6`, `-0.0248`), `p90`: `0.8599 -> 0.8384` (`-0.0215`)
   - LogHub hard_neg `p50`: `0.7108` (`v1`) -> `0.6877` (`v6`, `-0.0231`), `p95`: `0.7985 -> 0.7698` (`-0.0287`)
   - NetBeans pos `p25`: `0.8929 -> 0.8960` (`+0.0031`), LogHub pos `p10`: `0.9810 -> 0.9832` (`+0.0022`)
2. **Threshold Recalibration (`tau: 0.850 -> 0.835`):** Keeping `tau=0.850` in `v6` was effectively as strict as `v1` at `tau=0.872`. Recalibrating `tau=0.835` aligns cleanly with `v6`'s shifted cosine distribution:
   - Unseen `dv15` Inverse Purity rises ABOVE `v1` (`95.0%` vs `94.7%`).
   - Unseen `dv15` Purity stays `+1.4%` above `v1` (`96.7%` vs `95.3%`), RR@1 `+1.6%` (`91.5%` vs `89.9%`), `dv15` `+0.95` (`95.05` vs `94.10`).
   - DEV stays at `99.35±0.00` (`+1.14` over `v1`).

## Architectural & Code Changes
- **Single-Parameter Scale Recalibration (`tau: 0.850 -> 0.835`):** Holds `v6`'s signature extractor, native `384d` embeddings, and exact cosine scan completely unchanged for a clean ablation.

## Observed Results
*(Recorded after `arena_cli.py submit --split dev --trials 3 --mode pgvector` and `promote`.)*
