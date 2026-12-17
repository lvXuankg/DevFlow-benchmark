# Gladiator CI v4 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v1` (Rank `#1`, Sealed Eval `98.01±0.00`, DEV `98.21±0.00`, Overfit `+0.20`, 3 DEV `false_merge` errors at cosine `0.852–0.869`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=384`, `tau=0.86`, `use_centroid=False`, `use_hnsw=True`)

## Hypothesis (Grounded in `v1`–`v3` Error Diagnostics & 16-Fold Modern-Era Ablation)
1. **Non-MRL Dimension Truncation Hurt `v2`/`v3` Generalization:** `arena-embed` serves `BAAI/bge-small-en-v1.5` (384d native BERT encoder, NOT Matryoshka-trained). Slicing to 256d (`v2`) or 64d (`v3`) compressed the hardest-negative tail (`n95`: `0.872` at 384d -> `0.899` at 256d / `0.885` at 64d), forcing `v2` into an over-strict `tau=0.90` that split unseen duplicates on Sealed Eval (`96.54`, gap `+3.46`). Restoring full native `embedding_dim=384` with `use_hnsw=True` preserves full semantic capacity while keeping `p95 < 2.0 ms`.
2. **CamelCase Lexicalization Widens Separation Margin by +44%:** `v1`'s `error FooException\nat pkg.BarBaz.doSomething` format introduced repetitive `at ` syntax glue and mangled camelCase WordPiece tokens, causing unrelated Java traces to score `0.85–0.87`. Splitting camelCase/dotted symbols into English words plus removing `at ` glue widened the `p25 - n95` positive-vs-hardest-negative separation gap from `+0.080` (`v1`) to **`+0.115` (`+44%`)**, dropping `n95` from `0.872` down to `0.833` while keeping `p25` at `0.948`!
3. **Critical-Exception Messages + Extended Boilerplate + Repaired Drain Normalizer:**
   - Including normalized messages for message-critical exceptions (`ClassNotFoundException`, `IllegalStateException`, `IllegalArgumentException`, `ClassCastException`, `AssertionError`, etc.) and JDK-only stacks eliminates high-cosine false merges on identical generic JDK frames (`URLClassLoader`, `TimSort`).
   - Stripping extended UI/thread-pool boilerplate (`RequestProcessor$Task/Processor`, AWT/Swing dispatchers, javac `access$N` bridges, `$ProxyN`) and focusing on the top 6 crash-site frames improved 16-fold modern-era score from `94.14` (`v1`) -> `95.26` (`+1.12`) at `tau=0.86`, with a flat `100.00±0.00` DEV plateau across `tau ∈ [0.825..0.880]`.
   - Fixed Drain normalizer regexes (unified `<HOST>` for IP & FQDN:port, Windows paths, hex-vs-decimal ordering, `u0a37` boundary fix, optional byte parentheticals, and repeated token cycle collapse).

## Architectural & Code Changes
- **Native 384d + pgvector HNSW (`embedding_dim=384, use_hnsw=True`):** Full native BGE-small-en-v1.5 vectors stored in `ci_clusters.centroid` with `idx_ci_clusters_centroid_hnsw`.
- **CamelCase Lexicalization (`lexicalize_camel=True`):** Converts exception and frame identifiers to clean space-separated tokens without repetitive `at ` prefixes.
- **Critical-Exception & JDK-Stack Message Inclusion (`include_msg_mode="critical"`, `msg_max_len=100`):** Preserves normalized root-cause messages when stack frames alone are ambiguous.
- **Extended Boilerplate & Top-6 Crash-Site Focus (`max_frames=6`, `strip_access_bridge=True`).**
- **Repaired Drain Template Normalizer (`clean_log_norm=True`) + Calibrated Threshold (`tau=0.86`).**

## Observed Results
*(Recorded after `arena_cli.py submit --split dev --trials 3 --mode pgvector` and `promote`.)*
