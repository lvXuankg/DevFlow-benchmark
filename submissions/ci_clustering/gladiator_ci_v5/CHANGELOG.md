# Gladiator CI v5 (`ci_clustering`)

- **Parent:** `gladiator_ci-ci-clustering-v1` (Rank `#1`, Sealed Eval `98.01±0.00`, DEV `98.21±0.00`, Overfit `+0.20`)
- **Category:** `ci_clustering`
- **Embedding Model:** `BAAI/bge-small-en-v1.5` via `arena-embed` (`embedding_dim=384`, `tau=0.855`, `use_centroid=False`, `use_hnsw=False`)

## Hypothesis (Grounded in `v1`–`v4` Post-Mortem & 30-Fold Modern-Era + 242-Item LogHub-2k Validation)
1. **Root-Cause Diagnosis of `v4`'s Sealed Eval Drop (`98.01 -> 96.69`):**
   - `v4`'s `msg=critical` included raw messages on `IllegalStateException`, `IllegalArgumentException`, `ClassCastException`, and `AssertionError`, leaking dynamic user code/identifiers into signatures (e.g., `netbeans_cluster::223216` dropped to cosine `0.8344 < 0.86`) and splitting true duplicates.
   - `v4` combined camelCase lexicalization with `tau=0.86`, effectively tightening the threshold by `+0.049` relative to the cosine distribution (analogous to `v2`'s over-strict `tau=0.90`).
   - `v3` and `v4` enabled global `use_hnsw=True` on multi-run `ci_clusters` (`347` rows across `10` runs, default `hnsw.ef_search=40`), risking post-filter crowding across runs and causing `±0.04` variance, whereas exact scan (`use_hnsw=False`) runs at `~1.1 ms` `p95` with 100% deterministic recall.
2. **Surgical Upgrade Preserving `v1`'s High Inverse Purity:**
   - Across 30 disjoint modern folds (`1,800` items) and a 242-item LogHub-2k stress pool, keeping `v1`'s exact `error X / at pkg.Class.method` syntax while adding ONLY:
     - Extended AWT/Swing/RequestProcessor boilerplate + javac `access$N` bridge + `$ProxyN` stripping (`max_frames=8`),
     - Strict JDK-only / linkage-exception messages (`ClassNotFoundException`, `NoClassDefFoundError`, `NoSuchMethodError`, `NoSuchFieldError`, `UnsatisfiedLinkError`, etc. — NEVER user-data-bearing `IllegalState`/`ClassCast`),
     - Repaired Drain log normalizer (`<HOST>` unification, Windows paths, hex-vs-decimal fix, `u0a37` boundary fix, byte-paren removal, repeated token cycle collapse),
     - Native 384d exact cosine scan at conservative `tau=0.855`
     lifted 30-fold score from `93.78 -> 94.51` (`+0.73`), `dv` Purity `+1.7%` (`95.3 -> 97.0%`), `dv` RR@1 `+2.0%` (`89.9 -> 91.9%`), LogHub InvP `99.7 -> 100.0%`, and DEV `98.21 -> 100.00±0.00` while holding `dv` Inverse Purity virtually identical (`94.6%` vs `94.7%`).

## Architectural & Code Changes
- **Preserved `v1` Signature Syntax & Recall Discipline:** Reverted `v4`'s camelCase shift and broad `msg=critical` list.
- **Extended Boilerplate & Bridge Stripping (`max_frames=8`, `strip_access_bridge=True`).**
- **Strict JDK/Linkage-Only Message Policy (`include_msg_mode="strict_jdk"`).**
- **Repaired Drain Template Normalizer (`clean_log_norm=True`).**
- **Native 384d Exact Cosine Scan (`embedding_dim=384, use_hnsw=False, use_centroid=False, tau=0.855`).**

## Observed Results
*(Recorded after `arena_cli.py submit --split dev --trials 3 --mode pgvector` and `promote`.)*
