# Gladiator CI v6 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v1` (Rank `#1`, Sealed Eval `98.01±0.00`, DEV `98.21±0.00`, Overfit `+0.20`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=384`, `tau=0.85`, `use_centroid=False`, `use_hnsw=False`)

## Hypothesis (Grounded in `v5` Post-Mortem & BGE `[CLS]` Positional-Attention Discovery)
1. **Why `v5` Lost `-1.47` (`98.01 -> 96.54`):** Pairwise diagnosis across 15 unseen `dev_full` folds uncovered an asymmetric bug in `v5`: stripping `RequestProcessor` boilerplate reduced 5-frame traces to 3 frames, accidentally triggering `len(frames) <= 3` message injection on one duplicate while its 6-frame twin had no message (`netbeans_cluster::203994`: cosine plunged `0.8639 -> 0.8186`), and `strict_jdk_msg` split `NoClassDefFoundError` vs `NullPointerException` duplicates (`215224`, `228782`).
2. **Crash-Site Top-1 Frame `[CLS]` Anchoring:** `BAAI/bge-small-en-v1.5` pools via `[CLS]`, whose attention concentrates on line 1. Placing `error <ExceptionKind>` on line 1 (`v1`) caused both false merges among unrelated `IllegalStateException` crashes and false splits among duplicate crashes with varying exception types (`NullPointerException` vs `IllegalStateException` / `ArrayIndexOutOfBoundsException`). Moving the crash-site top frame (`at <frame_0>`) to line 1 and placing `error <ExceptionKind>` on line 2:
   - Lifted 30-fold modern-era score (`1,800` items) from `93.78 -> 94.63` (`+0.85`).
   - Lifted 15-fold unseen `dev_full` from `94.10 -> 95.32` (`+1.22`: Purity `+2.5%` `95.3 -> 97.8%`, RR@1 `+2.2%` `89.9 -> 92.1%`) with **ZERO Inverse Purity loss (`94.7%` vs `94.7%`)**.
   - Lifted clean high-agreement folds (`v1 >= 95.0`) from **`95.80 -> 97.11` (`+1.31`!)**.
   - Kept `dev_quick` at a clean, non-overfit **`99.35±0.00`** (`+1.14` over `v1`).
3. **Modality-Aligned Drain Log Normalizer:** Removing the synthetic `"log "` prefix and bracketed severity tags (`[INFO ...]`, `[W ...]`) while preserving component names (`[ActivityManager]`, `[spark.SecurityManager]`) plus unified `<HOST>`, Windows paths, fixed hex-vs-decimal & alphanumeric boundaries, and repeated token cycle collapse lifted the 242-item LogHub-2k stress pool to **`97.02`** (`100.0%` Inverse Purity) aligned cleanly at the same `tau=0.850`.

## Architectural & Code Changes
- **Top-1 Crash-Site Frame `[CLS]` Anchor (`error_position="after_top1"`):** Outputs `at <frame_0>\nerror <Kind>\nat <frame_1>...` (keeps `max_frames=10`).
- **Safe Sparse-Message Gating (`include_msg_mode="safe_sparse"`):** Gates sparse message inclusion on pre-strip raw frame count (`<= 3`), eliminating asymmetric message drift.
- **Extended Boilerplate & Bridge Stripping:** Strips AWT/Swing dispatch, `RequestProcessor$Task/Processor`, javac `access$N` bridges, and `$ProxyN` numbering.
- **Modality-Aligned Drain Log Normalizer (`strip_log_prefix=True`).**
- **Native 384d Exact Cosine Scan (`embedding_dim=384, use_hnsw=False, use_centroid=False, tau=0.85`).**

## Observed Results
*(Recorded after `arena_cli.py submit --split dev --trials 3 --mode pgvector` and `promote`.)*
