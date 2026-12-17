"""Category 4 Evaluator: CI Failure Embedding Clustering (`ci_clustering`).

Executes REAL incremental clustering using ``arena-db`` PostgreSQL + ``pgvector``
when ``db_conn`` is supplied, and an exact pure-NumPy cosine mirror when ``db_conn``
is ``None`` (e.g., offline unit tests).

Evaluates any duck-typed plugin exposing ``extract_ci_signature(raw_trace) -> dict``
(plus optional clustering config ``tau``, ``use_centroid``, ``use_hnsw``, ``embedding_dim``).

Composite 0-100 Score per trial:
    0.25 * v_measure
  + 0.20 * f_measure
  + 0.20 * b_cubed_f1
  + 0.15 * inverse_purity
  + 0.10 * rr_at_1
  + 0.10 * (mrr * 100)
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from src.evaluators.common import (
    _call_embedder,
    build_eval_result,
    compute_cost_per_1k,
    compute_p95_latency,
    make_metric_stat,
)

CATEGORY = "ci_clustering"


# =============================================================================
# 1. Exact Extrinsic Clustering & Retrieval Math (Pure Python + NumPy)
# =============================================================================


def _comb2(n: int) -> int:
    return n * (n - 1) // 2 if n >= 2 else 0


def compute_clustering_metrics(
    true_labels: Sequence[str],
    pred_labels: Sequence[str],
    *,
    reciprocal_ranks: Sequence[float] | None = None,
    rr1_hits: Sequence[bool] | None = None,
    rr5_hits: Sequence[bool] | None = None,
    vector_used_flags: Sequence[bool] | None = None,
) -> dict[str, float]:
    """Compute exact clustering and retrieval metrics.

    Metrics returned:
      - ``purity`` (`%`, 0..100)
      - ``inverse_purity`` (`%`, 0..100)
      - ``f_measure`` (`%`, 0..100 — class-weighted F1, GPTrace ICSE 2026 standard)
      - ``v_measure`` (`%`, 0..100 — exact match to scikit-learn ``v_measure_score * 100``)
      - ``ari`` (`-1..1` — exact match to scikit-learn ``adjusted_rand_score``)
      - ``b_cubed_f1`` (`%`, 0..100 — exact Amigo et al. 2009 B-Cubed Precision/Recall F1)
      - ``mrr`` (`0..1`)
      - ``rr_at_1`` (`%`, 0..100)
      - ``rr_at_5`` (`%`, 0..100)
      - ``vector_coverage`` (`%`, 0..100)
    """
    n = len(true_labels)
    if n == 0 or len(pred_labels) != n:
        return {
            "purity": 0.0,
            "inverse_purity": 0.0,
            "f_measure": 0.0,
            "v_measure": 0.0,
            "ari": 0.0,
            "b_cubed_f1": 0.0,
            "mrr": 0.0,
            "rr_at_1": 0.0,
            "rr_at_5": 0.0,
            "vector_coverage": 0.0,
        }

    contingency: dict[tuple[str, str], int] = Counter(zip(true_labels, pred_labels))
    true_counts: dict[str, int] = Counter(true_labels)
    pred_counts: dict[str, int] = Counter(pred_labels)

    by_cluster: dict[str, list[int]] = defaultdict(list)
    by_bug: dict[str, list[int]] = defaultdict(list)
    for (b, c), cnt in contingency.items():
        by_cluster[c].append(cnt)
        by_bug[b].append(cnt)

    # 1. Purity & Inverse Purity
    purity = sum(max(counts) for counts in by_cluster.values()) / n
    inverse_purity = sum(max(counts) for counts in by_bug.values()) / n

    # 2. Class-weighted F-Measure
    f_measure = 0.0
    for b, b_cnt in true_counts.items():
        best_f1 = 0.0
        for c, c_cnt in pred_counts.items():
            inter = contingency.get((b, c), 0)
            if inter > 0:
                f1 = (2.0 * inter) / (b_cnt + c_cnt)
                if f1 > best_f1:
                    best_f1 = f1
        f_measure += (b_cnt / n) * best_f1

    # 3. Information-theoretic Homogeneity, Completeness, V-Measure
    h_b = -sum((cnt / n) * math.log(cnt / n) for cnt in true_counts.values() if cnt > 0)
    h_c = -sum((cnt / n) * math.log(cnt / n) for cnt in pred_counts.values() if cnt > 0)
    h_b_given_c = 0.0
    h_c_given_b = 0.0
    for (b, c), cnt in contingency.items():
        if cnt <= 0:
            continue
        h_b_given_c -= (cnt / n) * math.log(cnt / pred_counts[c])
        h_c_given_b -= (cnt / n) * math.log(cnt / true_counts[b])

    homogeneity = 1.0 if h_b == 0.0 else max(0.0, 1.0 - (h_b_given_c / h_b))
    completeness = 1.0 if h_c == 0.0 else max(0.0, 1.0 - (h_c_given_b / h_c))
    v_measure = (
        (2.0 * homogeneity * completeness) / (homogeneity + completeness)
        if (homogeneity + completeness) > 0.0
        else 0.0
    )

    # 4. Hubert-Arabie Adjusted Rand Index (ARI)
    sum_comb_ij = sum(_comb2(cnt) for cnt in contingency.values())
    sum_comb_b = sum(_comb2(cnt) for cnt in true_counts.values())
    sum_comb_c = sum(_comb2(cnt) for cnt in pred_counts.values())
    comb_n = _comb2(n)
    if comb_n == 0:
        ari = 1.0
    elif (sum_comb_b == comb_n and sum_comb_c == comb_n) or (sum_comb_b == 0 and sum_comb_c == 0):
        ari = 1.0
    else:
        expected_idx = (sum_comb_b * sum_comb_c) / comb_n
        max_idx = 0.5 * (sum_comb_b + sum_comb_c)
        denom = max_idx - expected_idx
        ari = 0.0 if abs(denom) < 1e-12 else (sum_comb_ij - expected_idx) / denom

    # 5. Exact Amigo et al. (2009) B-Cubed Precision, Recall, and F1
    # P_B3 = (1/N) * sum_{b,c} (n_{bc}^2 / |c|),  R_B3 = (1/N) * sum_{b,c} (n_{bc}^2 / |b|)
    bcubed_prec = sum((cnt * cnt) / pred_counts[c] for (_b, c), cnt in contingency.items()) / n
    bcubed_rec = sum((cnt * cnt) / true_counts[b] for (b, _c), cnt in contingency.items()) / n
    bcubed_f1 = (
        (2.0 * bcubed_prec * bcubed_rec) / (bcubed_prec + bcubed_rec)
        if (bcubed_prec + bcubed_rec) > 0.0
        else 0.0
    )

    # 6. Online retrieval metrics (MRR, RR@1, RR@5) & vector coverage
    mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
    rr_at_1 = (sum(1 for h in rr1_hits if h) / len(rr1_hits)) if rr1_hits else 0.0
    rr_at_5 = (sum(1 for h in rr5_hits if h) / len(rr5_hits)) if rr5_hits else 0.0
    vector_coverage = (
        (sum(1 for u in vector_used_flags if u) / len(vector_used_flags))
        if vector_used_flags
        else 0.0
    )

    return {
        "purity": round(purity * 100.0, 2),
        "inverse_purity": round(inverse_purity * 100.0, 2),
        "f_measure": round(f_measure * 100.0, 2),
        "v_measure": round(v_measure * 100.0, 2),
        "ari": round(float(ari), 4),
        "b_cubed_f1": round(bcubed_f1 * 100.0, 2),
        "mrr": round(float(mrr), 4),
        "rr_at_1": round(rr_at_1 * 100.0, 2),
        "rr_at_5": round(rr_at_5 * 100.0, 2),
        "vector_coverage": round(vector_coverage * 100.0, 2),
    }


def compute_ci_clustering_composite(
    *,
    v_measure: float,
    f_measure: float,
    b_cubed_f1: float,
    inverse_purity: float,
    rr_at_1: float,
    mrr: float,
) -> float:
    """Compute exact 0-100 composite score for CI Clustering."""
    raw = (
        0.25 * v_measure
        + 0.20 * f_measure
        + 0.20 * b_cubed_f1
        + 0.15 * inverse_purity
        + 0.10 * rr_at_1
        + 0.10 * (mrr * 100.0)
    )
    return round(float(min(100.0, max(0.0, raw))), 2)


# =============================================================================
# 2. Vector & Plugin Config Helpers
# =============================================================================


def _deterministic_feature_embedding(signature_text: str, error_kind: str = "", dim: int = 64) -> np.ndarray:
    """Offline unit-norm feature-hashed fallback embedding when ``embedder`` is ``None``."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens: list[tuple[str, float]] = []
    if error_kind:
        tokens.append((f"err:{error_kind.lower()}", 3.5))
    lines = [ln.strip() for ln in (signature_text or "").splitlines() if ln.strip()]
    for idx, line in enumerate(lines):
        weight = 2.6 if idx == 0 else max(1.0, 2.2 - 0.2 * idx)
        norm_line = re.sub(r":\d+", "", line.lower())
        norm_line = re.sub(r"\b\d+\b", "", norm_line)
        tokens.append((f"line:{norm_line}", weight))
        parts = re.findall(r"[a-z][a-z0-9_$]{2,}", norm_line)
        for p in parts:
            tokens.append((f"tok:{p}", 1.2))
        for i in range(len(parts) - 1):
            tokens.append((f"bi:{parts[i]}_{parts[i + 1]}", 1.5))

    for tok, w in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for k in range(3):
            bucket = int.from_bytes(digest[k * 4 : k * 4 + 2], "big") % dim
            sign = 1.0 if (digest[k * 4 + 2] & 1) == 0 else -1.0
            vec[bucket] += sign * w

    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec[0] = 1.0
    else:
        vec /= norm
    return vec


def _normalize_vector(raw_vec: Sequence[float], target_dim: int) -> np.ndarray:
    """Ensure exact ``target_dim`` length and unit L2 norm (preserving exact cosine similarity)."""
    arr = np.asarray(raw_vec, dtype=np.float64).ravel()
    if arr.size > target_dim:
        arr = arr[:target_dim]
    elif arr.size < target_dim:
        padded = np.zeros(target_dim, dtype=np.float64)
        padded[: arr.size] = arr
        arr = padded
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        arr[0] = 1.0
    else:
        arr = arr / norm
    return arr


def _format_pgvector(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(v):.6f}" for v in vec.tolist()) + "]"


def _extract_signature_fields(raw_sig: Any) -> dict[str, Any]:
    """Normalize dict or dataclass return from ``plugin.extract_ci_signature``."""
    if isinstance(raw_sig, dict):
        canonical = str(raw_sig.get("canonical") or "")
        sig_hash = str(
            raw_sig.get("signature_hash")
            or hashlib.sha256(f"v1\n{canonical}".encode("utf-8")).hexdigest()
        )
        export_sig = raw_sig.get("export_signature")
        return {
            "error_kind": str(raw_sig.get("error_kind") or "UnknownError"),
            "frames": list(raw_sig.get("frames") or []),
            "canonical": canonical,
            "signature_hash": sig_hash,
            "export_signature": str(export_sig) if export_sig is not None and str(export_sig).strip() else None,
        }
    canonical = str(getattr(raw_sig, "canonical", "") or "")
    sig_hash = str(
        getattr(raw_sig, "signature_hash", "")
        or hashlib.sha256(f"v1\n{canonical}".encode("utf-8")).hexdigest()
    )
    export_sig = getattr(raw_sig, "export_signature", None)
    return {
        "error_kind": str(getattr(raw_sig, "error_kind", "UnknownError") or "UnknownError"),
        "frames": list(getattr(raw_sig, "frames", []) or []),
        "canonical": canonical,
        "signature_hash": sig_hash,
        "export_signature": str(export_sig) if export_sig is not None and str(export_sig).strip() else None,
    }


def _resolve_clustering_config(
    plugin: Any,
    *,
    tau: float | None,
    use_centroid: bool | None,
    use_hnsw: bool | None,
    embedding_dim: int | None,
) -> tuple[float, bool, bool, int]:
    """Read clustering hyperparameters from explicit overrides or duck-typed plugin config."""
    cfg: dict[str, Any] = {}
    if hasattr(plugin, "get_clustering_config") and callable(plugin.get_clustering_config):
        raw_cfg = plugin.get_clustering_config()
        if isinstance(raw_cfg, dict):
            cfg = raw_cfg
    elif isinstance(getattr(plugin, "clustering_config", None), dict):
        cfg = dict(plugin.clustering_config)

    resolved_tau = (
        float(tau)
        if tau is not None
        else float(
            cfg.get("tau")
            if cfg.get("tau") is not None
            else (
                cfg.get("cosine_threshold")
                if cfg.get("cosine_threshold") is not None
                else getattr(plugin, "tau", getattr(plugin, "cosine_threshold", 0.85))
            )
        )
    )
    resolved_centroid = (
        bool(use_centroid)
        if use_centroid is not None
        else bool(cfg.get("use_centroid", getattr(plugin, "use_centroid", False)))
    )
    resolved_hnsw = (
        bool(use_hnsw)
        if use_hnsw is not None
        else bool(cfg.get("use_hnsw", getattr(plugin, "use_hnsw", False)))
    )
    raw_dim = (
        embedding_dim
        if embedding_dim is not None
        else cfg.get(
            "embedding_dim",
            cfg.get(
                "embedding_dimensions",
                cfg.get(
                    "dimensions",
                    getattr(
                        plugin,
                        "embedding_dim",
                        getattr(
                            plugin,
                            "embedding_dimensions",
                            getattr(plugin, "dimensions", 64),
                        ),
                    ),
                ),
            ),
        )
    )
    resolved_dim = max(16, int(raw_dim or 64))
    return resolved_tau, resolved_centroid, resolved_hnsw, resolved_dim


def _extract_true_bug_id(item: dict[str, Any], idx: int) -> str:
    gt = item.get("ground_truth") if isinstance(item.get("ground_truth"), dict) else {}
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    val = (
        gt.get("cluster_id")
        or item.get("true_bug_id")
        or meta.get("cluster_id")
        or item.get("group_key")
        or item.get("id")
        or f"bug-{idx}"
    )
    return str(val)


def _row_field(row: Any, key: str, pos: int) -> Any:
    if isinstance(row, dict):
        return row[key]
    return row[pos]


def _dominant_bug(bug_counter: Counter[str]) -> str | None:
    if not bug_counter:
        return None
    return bug_counter.most_common(1)[0][0]


# =============================================================================
# 3. Public Category 4 Evaluator
# =============================================================================


def evaluate_ci_clustering(
    plugin: Any,
    items: Sequence[dict[str, Any]],
    *,
    embedder: Any | None = None,
    db_conn: Any | None = None,
    run_id: str | None = None,
    submission_id: str | None = None,
    split: str = "dev",
    trials: int = 1,
    seed: int = 42,
    tau: float | None = None,
    use_centroid: bool | None = None,
    use_hnsw: bool | None = None,
    embedding_dim: int | None = None,
) -> dict[str, Any]:
    """Evaluate a duck-typed plugin on Category 4 (CI Failure Embedding Clustering)."""
    item_list = list(items)
    n_items = len(item_list)
    eff_tau, eff_centroid, eff_hnsw, eff_dim = _resolve_clustering_config(
        plugin,
        tau=tau,
        use_centroid=use_centroid,
        use_hnsw=use_hnsw,
        embedding_dim=embedding_dim,
    )

    # PostgreSQL pgvector schema has vector(64) (`centroid_64`) and vector(1536) (`centroid`).
    # Any intermediate Matryoshka dimension (e.g. 128, 256, 384) is zero-padded cleanly to 1536
    # for storage in `centroid` while preserving exact unit-norm cosine similarity.
    pg_vec_dim = 64 if eff_dim == 64 else 1536
    pg_centroid_col = "centroid_64" if pg_vec_dim == 64 else "centroid"
    pg_emb_col = "embedding_64" if pg_vec_dim == 64 else "embedding"

    # Pre-extract deterministic signatures once (signature extraction is deterministic per item)
    extracted_sigs: list[dict[str, Any]] = []
    export_indices: list[int] = []
    export_texts: list[str] = []
    for idx, item in enumerate(item_list):
        raw_trace = str(item.get("input") or "")
        sig = _extract_signature_fields(plugin.extract_ci_signature(raw_trace))
        extracted_sigs.append(sig)
        if sig["export_signature"] is not None:
            export_indices.append(idx)
            export_texts.append(sig["export_signature"])

    # Pre-compute normalized embedding vectors in one batch for speed
    item_vectors: dict[int, np.ndarray] = {}
    embed_prompt_tokens = 0
    if export_texts:
        embed_prompt_tokens = sum(max(1, len(t.split())) for t in export_texts)
        if embedder is not None:
            raw_vecs, _ = _call_embedder(embedder, export_texts, dimensions=eff_dim)
            for item_idx, rvec in zip(export_indices, raw_vecs):
                # First normalize at requested Matryoshka dimension, then zero-pad if pgvector needs 1536
                base_vec = _normalize_vector(rvec, eff_dim)
                item_vectors[item_idx] = (
                    _normalize_vector(base_vec, pg_vec_dim) if db_conn is not None else base_vec
                )
        else:
            for item_idx in export_indices:
                sig = extracted_sigs[item_idx]
                base_vec = _deterministic_feature_embedding(
                    sig["export_signature"] or "", sig["error_kind"], dim=eff_dim
                )
                item_vectors[item_idx] = (
                    _normalize_vector(base_vec, pg_vec_dim) if db_conn is not None else base_vec
                )

    trial_purity: list[float] = []
    trial_inv_purity: list[float] = []
    trial_f_measure: list[float] = []
    trial_v_measure: list[float] = []
    trial_ari: list[float] = []
    trial_bcubed: list[float] = []
    trial_mrr: list[float] = []
    trial_rr1: list[float] = []
    trial_rr5: list[float] = []
    trial_vec_cov: list[float] = []
    trial_search_p95: list[float] = []
    ranking_trials: list[float] = []

    all_search_latencies: list[float] = []
    dev_errors: list[dict[str, Any]] = []
    n_trials = max(1, int(trials))

    for trial_idx in range(n_trials):
        rng = np.random.default_rng(int(seed) + trial_idx * 97)
        order = rng.permutation(n_items) if n_items > 0 else np.array([], dtype=int)

        if db_conn is not None and run_id is not None:
            with db_conn.cursor() as cur:
                cur.execute("DELETE FROM ci_failure_embeddings WHERE run_id = %s", (run_id,))
                cur.execute("DELETE FROM ci_clusters WHERE run_id = %s", (run_id,))

        true_labels: list[str] = []
        pred_labels: list[str] = []
        reciprocal_ranks: list[float] = []
        rr1_hits: list[bool] = []
        rr5_hits: list[bool] = []
        vector_used_flags: list[bool] = []
        trial_search_latencies: list[float] = []

        hash_to_cluster_id: dict[str, str] = {}
        cluster_bug_counts: dict[str, Counter[str]] = defaultdict(Counter)
        cluster_vec_sums: dict[str, np.ndarray] = {}
        cluster_counts: dict[str, int] = {}
        seen_bugs: set[str] = set()

        # In-memory vector index for db_conn=None mirror
        mem_cluster_ids: list[str] = []
        mem_cluster_vecs: list[np.ndarray] = []
        mem_cluster_id_to_pos: dict[str, int] = {}
        next_mem_cid = 1

        for raw_idx in order.tolist():
            item = item_list[raw_idx]
            sig = extracted_sigs[raw_idx]
            true_bug = _extract_true_bug_id(item, raw_idx)
            raw_trace = str(item.get("input") or "")
            used_vector = sig["export_signature"] is not None and raw_idx in item_vectors
            vector_used_flags.append(used_vector)

            # Sealed Eval Vault safety: NEVER persist raw eval stack text or raw IDs to DB
            safe_sample_id = (
                str(item.get("id") or item.get("sample_id") or f"item-{raw_idx}")
                if split == "dev"
                else f"sealed-{sig['signature_hash'][:12]}"
            )
            safe_true_bug = (
                true_bug
                if split == "dev"
                else f"sealed-bug-{hashlib.sha256(true_bug.encode('utf-8')).hexdigest()[:8]}"
            )
            safe_export_sig = (
                sig["export_signature"]
                if split == "dev"
                else (f"sealed:{sig['signature_hash'][:24]}" if sig["export_signature"] else None)
            )
            safe_rep_sig = (
                (sig["export_signature"] or sig["canonical"])[:512]
                if split == "dev"
                else f"sealed:{sig['signature_hash'][:24]}"
            )

            matched_cid: str | None = None
            matched_sim: float | None = None
            vec = item_vectors.get(raw_idx)
            vec_literal = _format_pgvector(vec) if (vec is not None and db_conn is not None) else None

            if used_vector and vec is not None:
                ranked_candidates: list[tuple[str, float]] = []

                if db_conn is not None:
                    with db_conn.cursor() as cur:
                        t0 = time.perf_counter()
                        if not eff_hnsw:
                            # Explicitly disable index scan when evaluating non-HNSW linear scan
                            try:
                                cur.execute("SET LOCAL enable_indexscan = off")
                            except Exception:
                                pass
                        cur.execute(
                            f"""
                            SELECT id, 1.0 - ({pg_centroid_col} <=> %s::vector) AS similarity
                            FROM ci_clusters
                            WHERE run_id = %s AND {pg_centroid_col} IS NOT NULL
                            ORDER BY {pg_centroid_col} <=> %s::vector ASC
                            LIMIT 50
                            """,
                            (vec_literal, run_id, vec_literal),
                        )
                        rows = cur.fetchall() or []
                        search_ms = (time.perf_counter() - t0) * 1000.0
                        trial_search_latencies.append(search_ms)
                        all_search_latencies.append(search_ms)

                        for r in rows:
                            cid_str = str(_row_field(r, "id", 0))
                            sim_val = float(_row_field(r, "similarity", 1))
                            ranked_candidates.append((cid_str, sim_val))

                        if ranked_candidates and ranked_candidates[0][1] >= eff_tau:
                            matched_cid, matched_sim = ranked_candidates[0]
                            cluster_counts[matched_cid] = cluster_counts.get(matched_cid, 1) + 1
                            if eff_centroid and matched_cid in cluster_vec_sums:
                                new_sum = cluster_vec_sums[matched_cid] + vec
                                cluster_vec_sums[matched_cid] = new_sum
                                new_centroid = _normalize_vector(new_sum, pg_vec_dim)
                                cur.execute(
                                    f"""
                                    UPDATE ci_clusters
                                    SET member_count = member_count + 1, {pg_centroid_col} = %s::vector
                                    WHERE id = %s
                                    """,
                                    (_format_pgvector(new_centroid), matched_cid),
                                )
                            else:
                                cur.execute(
                                    "UPDATE ci_clusters SET member_count = member_count + 1 WHERE id = %s",
                                    (matched_cid,),
                                )
                        else:
                            cur.execute(
                                f"""
                                INSERT INTO ci_clusters (
                                    run_id, submission_id, cluster_key, representative_signature,
                                    embedding_dim, {pg_centroid_col}, member_count
                                )
                                VALUES (%s, %s, %s, %s, %s, %s::vector, 1)
                                RETURNING id
                                """,
                                (
                                    run_id,
                                    submission_id,
                                    f"vec:{sig['signature_hash'][:16]}",
                                    safe_rep_sig,
                                    eff_dim,
                                    vec_literal,
                                ),
                            )
                            new_row = cur.fetchone()
                            matched_cid = str(_row_field(new_row, "id", 0))
                            matched_sim = 1.0
                            cluster_counts[matched_cid] = 1
                            cluster_vec_sums[matched_cid] = vec.copy()

                        cur.execute(
                            f"""
                            INSERT INTO ci_failure_embeddings (
                                run_id, submission_id, cluster_id, sample_id, true_bug_id,
                                signature_hash, export_signature, used_vector, {pg_emb_col}, cosine_similarity
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                            """,
                            (
                                run_id,
                                submission_id,
                                matched_cid,
                                safe_sample_id,
                                safe_true_bug,
                                sig["signature_hash"],
                                safe_export_sig,
                                True,
                                vec_literal,
                                matched_sim,
                            ),
                        )
                else:
                    # Pure NumPy exact cosine mirror
                    t0 = time.perf_counter()
                    if mem_cluster_vecs:
                        mat = np.vstack(mem_cluster_vecs)
                        sims = mat @ vec
                        order_idx = np.argsort(-sims)
                        ranked_candidates = [
                            (mem_cluster_ids[int(k)], float(sims[int(k)]))
                            for k in order_idx[:50]
                        ]
                    search_ms = (time.perf_counter() - t0) * 1000.0
                    trial_search_latencies.append(search_ms)
                    all_search_latencies.append(search_ms)

                    if ranked_candidates and ranked_candidates[0][1] >= eff_tau:
                        matched_cid, matched_sim = ranked_candidates[0]
                        cluster_counts[matched_cid] = cluster_counts.get(matched_cid, 1) + 1
                        if eff_centroid and matched_cid in cluster_vec_sums:
                            new_sum = cluster_vec_sums[matched_cid] + vec
                            cluster_vec_sums[matched_cid] = new_sum
                            pos = mem_cluster_id_to_pos[matched_cid]
                            mem_cluster_vecs[pos] = _normalize_vector(new_sum, vec.size)
                    else:
                        matched_cid = f"vec-{next_mem_cid:05d}"
                        next_mem_cid += 1
                        matched_sim = 1.0
                        mem_cluster_id_to_pos[matched_cid] = len(mem_cluster_ids)
                        mem_cluster_ids.append(matched_cid)
                        mem_cluster_vecs.append(vec.copy())
                        cluster_counts[matched_cid] = 1
                        cluster_vec_sums[matched_cid] = vec.copy()

                # Compute online retrieval metrics (MRR, RR@1, RR@5) when bug has prior cluster(s)
                if true_bug in seen_bugs:
                    hit_rank: int | None = None
                    for rank_1, (cand_cid, _cand_sim) in enumerate(ranked_candidates, start=1):
                        if _dominant_bug(cluster_bug_counts[cand_cid]) == true_bug:
                            hit_rank = rank_1
                            break
                    reciprocal_ranks.append((1.0 / hit_rank) if hit_rank is not None else 0.0)
                    rr1_hits.append(hit_rank == 1)
                    rr5_hits.append(hit_rank is not None and hit_rank <= 5)

                # Detect false merge on dev (merged into an existing cluster owned by a different bug)
                if (
                    split == "dev"
                    and trial_idx == n_trials - 1
                    and matched_cid is not None
                    and cluster_bug_counts[matched_cid]
                ):
                    dom_bug = _dominant_bug(cluster_bug_counts[matched_cid])
                    if dom_bug is not None and dom_bug != true_bug:
                        dev_errors.append(
                            {
                                "sample_id": safe_sample_id,
                                "dataset_name": str(item.get("source") or item.get("dataset_name") or "ci_clustering"),
                                "error_type": "false_merge",
                                "severity": "high",
                                "input_preview": raw_trace[:360],
                                "expected_output": f"Keep distinct from bug {dom_bug} (belongs to {true_bug})",
                                "actual_output": f"Merged into cluster {matched_cid} (sim={matched_sim:.3f} >= tau={eff_tau})",
                                "validator_errors": [f"false_merge: cosine {matched_sim:.3f} >= tau {eff_tau}"],
                                "metrics_snapshot": {
                                    "used_vector": True,
                                    "cosine_similarity": round(float(matched_sim or 0.0), 4),
                                    "tau": eff_tau,
                                },
                                "diagnosis_note": (
                                    f"Vector similarity ({matched_sim:.3f}) exceeded threshold tau={eff_tau} "
                                    f"and merged bug '{true_bug}' into existing cluster for '{dom_bug}'."
                                ),
                            }
                        )
            else:
                # Strict exact STACK_HASH fallback (DevFlow baseline 12-JDK allowlist behavior)
                t0 = time.perf_counter()
                existing_cid = hash_to_cluster_id.get(sig["signature_hash"])
                search_ms = (time.perf_counter() - t0) * 1000.0
                trial_search_latencies.append(search_ms)
                all_search_latencies.append(search_ms)

                if existing_cid is not None:
                    matched_cid = existing_cid
                    matched_sim = 1.0
                    if true_bug in seen_bugs:
                        hit = _dominant_bug(cluster_bug_counts[matched_cid]) == true_bug
                        reciprocal_ranks.append(1.0 if hit else 0.0)
                        rr1_hits.append(hit)
                        rr5_hits.append(hit)
                    if db_conn is not None:
                        with db_conn.cursor() as cur:
                            cur.execute(
                                "UPDATE ci_clusters SET member_count = member_count + 1 WHERE id = %s",
                                (matched_cid,),
                            )
                            cur.execute(
                                f"""
                                INSERT INTO ci_failure_embeddings (
                                    run_id, submission_id, cluster_id, sample_id, true_bug_id,
                                    signature_hash, export_signature, used_vector, {pg_emb_col}, cosine_similarity
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, %s)
                                """,
                                (
                                    run_id,
                                    submission_id,
                                    matched_cid,
                                    safe_sample_id,
                                    safe_true_bug,
                                    sig["signature_hash"],
                                    safe_export_sig,
                                    False,
                                    1.0,
                                ),
                            )
                else:
                    if true_bug in seen_bugs:
                        reciprocal_ranks.append(0.0)
                        rr1_hits.append(False)
                        rr5_hits.append(False)

                    if db_conn is not None:
                        with db_conn.cursor() as cur:
                            cur.execute(
                                """
                                INSERT INTO ci_clusters (
                                    run_id, submission_id, cluster_key, representative_signature,
                                    embedding_dim, member_count
                                )
                                VALUES (%s, %s, %s, %s, %s, 1)
                                RETURNING id
                                """,
                                (
                                    run_id,
                                    submission_id,
                                    f"hash:{sig['signature_hash'][:16]}",
                                    safe_rep_sig,
                                    eff_dim,
                                ),
                            )
                            new_row = cur.fetchone()
                            matched_cid = str(_row_field(new_row, "id", 0))
                            cur.execute(
                                f"""
                                INSERT INTO ci_failure_embeddings (
                                    run_id, submission_id, cluster_id, sample_id, true_bug_id,
                                    signature_hash, export_signature, used_vector, {pg_emb_col}, cosine_similarity
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL, %s)
                                """,
                                (
                                    run_id,
                                    submission_id,
                                    matched_cid,
                                    safe_sample_id,
                                    safe_true_bug,
                                    sig["signature_hash"],
                                    safe_export_sig,
                                    False,
                                    1.0,
                                ),
                            )
                    else:
                        matched_cid = f"hash-{next_mem_cid:05d}"
                        next_mem_cid += 1
                    hash_to_cluster_id[sig["signature_hash"]] = matched_cid

                    if split == "dev" and trial_idx == n_trials - 1 and true_bug in seen_bugs:
                        dev_errors.append(
                            {
                                "sample_id": safe_sample_id,
                                "dataset_name": str(item.get("source") or item.get("dataset_name") or "ci_clustering"),
                                "error_type": "hash_only_fragmentation",
                                "severity": "high",
                                "input_preview": raw_trace[:360],
                                "expected_output": f"Merge into existing cluster for {true_bug}",
                                "actual_output": f"Created fragmented hash cluster hash:{sig['signature_hash'][:12]}",
                                "validator_errors": [
                                    "export_signature_null: fell back to exact STACK_HASH matching"
                                ],
                                "metrics_snapshot": {
                                    "used_vector": False,
                                    "tau": eff_tau,
                                },
                                "diagnosis_note": (
                                    "extract_ci_signature returned export_signature=None, bypassing vector "
                                    "search and fragmenting a recurring bug into separate exact-hash clusters."
                                ),
                            }
                        )

            assert matched_cid is not None
            cluster_bug_counts[matched_cid][true_bug] += 1
            true_labels.append(true_bug)
            pred_labels.append(matched_cid)
            seen_bugs.add(true_bug)

        cm = compute_clustering_metrics(
            true_labels,
            pred_labels,
            reciprocal_ranks=reciprocal_ranks,
            rr1_hits=rr1_hits,
            rr5_hits=rr5_hits,
            vector_used_flags=vector_used_flags,
        )
        p95_t = compute_p95_latency(trial_search_latencies)

        trial_purity.append(cm["purity"])
        trial_inv_purity.append(cm["inverse_purity"])
        trial_f_measure.append(cm["f_measure"])
        trial_v_measure.append(cm["v_measure"])
        trial_ari.append(cm["ari"])
        trial_bcubed.append(cm["b_cubed_f1"])
        trial_mrr.append(cm["mrr"])
        trial_rr1.append(cm["rr_at_1"])
        trial_rr5.append(cm["rr_at_5"])
        trial_vec_cov.append(cm["vector_coverage"])
        trial_search_p95.append(p95_t)

        ranking_trials.append(
            compute_ci_clustering_composite(
                v_measure=cm["v_measure"],
                f_measure=cm["f_measure"],
                b_cubed_f1=cm["b_cubed_f1"],
                inverse_purity=cm["inverse_purity"],
                rr_at_1=cm["rr_at_1"],
                mrr=cm["mrr"],
            )
        )

    metrics = {
        "purity": make_metric_stat("purity", "Purity", trial_purity, "%", True, 2),
        "inverse_purity": make_metric_stat("inverse_purity", "Inverse Purity", trial_inv_purity, "%", True, 2),
        "f_measure": make_metric_stat("f_measure", "F-Measure", trial_f_measure, "%", True, 2),
        "v_measure": make_metric_stat("v_measure", "V-Measure", trial_v_measure, "%", True, 2),
        "ari": make_metric_stat("ari", "Adjusted Rand Index (ARI)", trial_ari, "score", True, 4),
        "b_cubed_f1": make_metric_stat("b_cubed_f1", "B-Cubed F1", trial_bcubed, "%", True, 2),
        "mrr": make_metric_stat("mrr", "MRR", trial_mrr, "score", True, 4),
        "rr_at_1": make_metric_stat("rr_at_1", "Retrieval RR@1", trial_rr1, "%", True, 2),
        "rr_at_5": make_metric_stat("rr_at_5", "Retrieval RR@5", trial_rr5, "%", True, 2),
        "vector_coverage": make_metric_stat("vector_coverage", "Vector Coverage", trial_vec_cov, "%", True, 2),
        "search_p95_ms": make_metric_stat("search_p95_ms", "Search p95 Latency", trial_search_p95, "ms", False, 2),
    }

    overall_p95 = compute_p95_latency(all_search_latencies)
    # Embedding token cost ($0.02/1M tokens for text-embedding-3-small, ~$0 for local arena-embed)
    est_cost_usd = (embed_prompt_tokens / 1_000_000.0) * 0.02
    cost_1k = compute_cost_per_1k(est_cost_usd, n_items)

    return build_eval_result(
        category=CATEGORY,
        split=split,
        trials=n_trials,
        seed=seed,
        sample_count=n_items,
        ranking_trials=ranking_trials,
        metrics=metrics,
        p95_latency_ms=overall_p95,
        cost_per_1k_usd=cost_1k,
        total_prompt_tokens=embed_prompt_tokens,
        total_completion_tokens=0,
        wasted_token_rate=0.0,
        dev_error_samples=dev_errors,
    )
