"""Streaming loader for CI Failure Clustering (`TraceSim NetBeans` + optional `LogHub-2k`).

Memory & Anti-Leakage Guarantees
--------------------------------
- Streams the 1.22 GB ``netbeans_stacktraces.json`` file via ``ijson`` so peak RAM
  stays low and raw comment/description blobs are immediately discarded.
- Resolves transitive duplicate chains (``A -> B -> C``) via Union-Find so every
  crash report maps to its canonical root bug cluster.
- Splits TraceSim NetBeans strictly **by canonical bug cluster AND chronologically
  by cluster anchor ``min_bug_id``** (~70% train / ~15% dev / ~15% eval), verifying
  ZERO overlapping ``cluster_id`` and ZERO overlapping ``bug_id`` across splits.
- When ``data/raw/loghub-2k/`` is available, additionally loads non-stack-trace
  system log template clusters grouped strictly by ``(system, EventId)`` with
  ZERO template-cluster overlap across splits.
- Samples ``quick`` subsets using **complete multi-member clusters** plus realistic
  singleton clusters so clustering metrics (Purity, Inverse Purity, F-Measure,
  V-Measure, ARI, RR@1) remain meaningful on quick sweeps.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.loaders.common import (
    SPLITS,
    CategorySplitResult,
    ensure_english_text,
    group_stratified_split,
    make_record,
    stable_hash,
    validate_category_result,
)

CATEGORY = "ci_clustering"

MAX_STACKTRACE_FRAMES = 30
MAX_NESTED_DEPTH = 3
MAX_MESSAGE_CHARS = 300
MAX_LOGHUB_ITEMS_PER_TEMPLATE = 25

_WS_RE = re.compile(r"\s+")


class _UnionFind:
    """Path-compressed Union-Find preferring the smallest integer ID as root."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        root = x
        while self._parent.get(root, root) != root:
            root = self._parent[root]
        curr = x
        while self._parent.get(curr, curr) != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _clean_single_line(text: Any, max_chars: int = MAX_MESSAGE_CHARS) -> str:
    if text is None:
        return ""
    cleaned = _WS_RE.sub(" ", str(text)).strip()
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _format_frame_line(frame: dict[str, Any]) -> str | None:
    fn = _clean_single_line(frame.get("function"), max_chars=240)
    if not fn:
        return None
    file_name = _clean_single_line(frame.get("file"), max_chars=120)
    file_line = frame.get("fileline")
    if file_name and file_line is not None and str(file_line).strip() != "":
        return f"\tat {fn}({file_name}:{file_line})"
    if file_name:
        return f"\tat {fn}({file_name})"
    return f"\tat {fn}(Unknown Source)"


def _append_trace_block(
    trace: dict[str, Any],
    lines: list[str],
    *,
    is_caused_by: bool,
    remaining_frames: int,
    depth: int,
) -> tuple[str, int]:
    """Append one exception + frames + optional nested chain into ``lines``."""
    exc = _clean_single_line(trace.get("exception"), max_chars=180)
    msg = _clean_single_line(trace.get("message"), max_chars=MAX_MESSAGE_CHARS)
    frames = trace.get("frames") or []

    header = exc or "java.lang.Exception"
    if msg:
        header = f"{header}: {msg}"
    if is_caused_by:
        header = f"Caused by: {header}"
    lines.append(header)

    frames_added = 0
    for fr in frames:
        if remaining_frames <= 0:
            break
        if not isinstance(fr, dict):
            continue
        formatted = _format_frame_line(fr)
        if formatted:
            lines.append(formatted)
            frames_added += 1
            remaining_frames -= 1

    if depth < MAX_NESTED_DEPTH and remaining_frames > 0:
        nested = trace.get("nested")
        if isinstance(nested, list):
            for child in nested:
                if remaining_frames <= 0:
                    break
                if isinstance(child, dict):
                    _, added = _append_trace_block(
                        child,
                        lines,
                        is_caused_by=True,
                        remaining_frames=remaining_frames,
                        depth=depth + 1,
                    )
                    frames_added += added
                    remaining_frames -= added

    return exc or "java.lang.Exception", frames_added


def _format_netbeans_stacktrace(
    stacktraces: Any,
    *,
    max_frames: int = MAX_STACKTRACE_FRAMES,
) -> tuple[str, str, int]:
    """Format a TraceSim NetBeans stacktrace entry as realistic Java stack-trace text.

    Returns ``(formatted_text, primary_exception_class, frame_count)``.
    """
    if not isinstance(stacktraces, list) or not stacktraces:
        return "", "", 0

    # Pick the first stacktrace object with non-empty frames (fall back to index 0).
    primary: dict[str, Any] | None = None
    for entry in stacktraces:
        if isinstance(entry, dict) and (entry.get("frames") or []):
            primary = entry
            break
    if primary is None:
        return "", "", 0

    lines: list[str] = []
    primary_exc, frame_count = _append_trace_block(
        primary,
        lines,
        is_caused_by=False,
        remaining_frames=max_frames,
        depth=0,
    )
    if frame_count == 0 or not lines:
        return "", "", 0

    return "\n".join(lines), primary_exc, frame_count


def _stream_netbeans_reports(json_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stream-parse ``netbeans_stacktraces.json`` via ``ijson`` with low RAM footprint."""
    try:
        import ijson
    except ImportError as exc:
        raise ImportError(
            "ijson is required to stream-parse netbeans_stacktraces.json. "
            "Install it with: python -m pip install ijson"
        ) from exc

    reports: list[dict[str, Any]] = []
    seen_bug_ids: set[int] = set()
    counters: dict[str, int] = {
        "raw_items": 0,
        "skipped_duplicate_bug_id": 0,
        "skipped_empty_trace": 0,
        "dup_edges": 0,
    }

    with json_path.open("rb") as handle:
        for item in ijson.items(handle, "item"):
            counters["raw_items"] += 1
            raw_bug_id = item.get("bug_id")
            if raw_bug_id is None:
                counters["skipped_empty_trace"] += 1
                continue
            bug_id = int(raw_bug_id)
            if bug_id in seen_bug_ids:
                counters["skipped_duplicate_bug_id"] += 1
                continue
            seen_bug_ids.add(bug_id)

            raw_dup_id = item.get("dup_id")
            dup_id = int(raw_dup_id) if raw_dup_id is not None else None
            if dup_id is not None:
                counters["dup_edges"] += 1

            formatted, primary_exc, frame_count = _format_netbeans_stacktrace(
                item.get("stacktrace")
            )
            if not formatted or frame_count == 0:
                counters["skipped_empty_trace"] += 1
                continue

            raw_ts = item.get("creation_ts")
            creation_ts = float(raw_ts) if raw_ts is not None else None

            reports.append(
                {
                    "bug_id": bug_id,
                    "dup_id": dup_id,
                    "input": formatted,
                    "exception_class": primary_exc,
                    "frame_count": frame_count,
                    "resolution": str(item.get("resolution") or ""),
                    "product": str(item.get("product") or ""),
                    "component": str(item.get("component") or ""),
                    "creation_ts": creation_ts,
                }
            )

    return reports, counters


def _build_tracesim_splits(
    raw_dir: Path,
    *,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build chronologically ordered, zero-leakage cluster splits for TraceSim NetBeans."""
    json_path = raw_dir / "tracesim-netbeans" / "netbeans_stacktraces.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Missing TraceSim NetBeans file: {json_path}")

    reports, stream_counters = _stream_netbeans_reports(json_path)

    # Resolve transitive duplicate chains (A -> B -> C) via Union-Find.
    uf = _UnionFind()
    for rep in reports:
        bid = rep["bug_id"]
        did = rep["dup_id"]
        if did is not None:
            uf.union(bid, did)

    # Group kept crash reports by their canonical root bug_id.
    grouped_raw: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rep in reports:
        root_id = uf.find(rep["bug_id"])
        grouped_raw[root_id].append(rep)

    # Build chronological cluster descriptors sorted by cluster anchor min_bug_id.
    cluster_entries: list[tuple[int, int, int, list[dict[str, Any]]]] = []
    for root_id, members in grouped_raw.items():
        members.sort(key=lambda r: r["bug_id"])
        min_bid = members[0]["bug_id"]
        max_bid = members[-1]["bug_id"]
        cluster_entries.append((min_bid, root_id, max_bid, members))
    cluster_entries.sort(key=lambda entry: (entry[0], entry[1]))

    total_items = len(reports)
    train_target = round(total_items * train_ratio)
    dev_target = round(total_items * (train_ratio + dev_ratio))

    split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    split_cluster_anchors: dict[str, list[int]] = {s: [] for s in SPLITS}
    split_cluster_counts: dict[str, int] = {s: 0 for s in SPLITS}
    split_multi_cluster_counts: dict[str, int] = {s: 0 for s in SPLITS}
    split_bug_ids: dict[str, set[int]] = {s: set() for s in SPLITS}

    cum_items = 0
    num_clusters = len(cluster_entries)
    for idx, (min_bid, root_id, max_bid, members) in enumerate(cluster_entries):
        remaining_clusters = num_clusters - idx
        # Guarantee every split receives at least one cluster.
        if split_cluster_counts["train"] == 0:
            split = "train"
        elif remaining_clusters <= 1 and split_cluster_counts["eval"] == 0:
            split = "eval"
        elif remaining_clusters <= 2 and split_cluster_counts["dev"] == 0:
            split = "dev"
        elif cum_items < train_target:
            split = "train"
        elif cum_items < dev_target:
            split = "dev"
        else:
            split = "eval"

        cluster_id = f"netbeans_cluster::{root_id}"
        cluster_size = len(members)
        split_cluster_anchors[split].append(min_bid)
        split_cluster_counts[split] += 1
        if cluster_size >= 2:
            split_multi_cluster_counts[split] += 1

        for rep in members:
            bid = rep["bug_id"]
            split_bug_ids[split].add(bid)
            rec = make_record(
                record_id=f"tracesim_netbeans::{bid}",
                category=CATEGORY,
                split=split,
                source="tracesim-netbeans",
                group_key=cluster_id,
                input_text=rep["input"],
                context=None,
                ground_truth={
                    "cluster_id": cluster_id,
                    "canonical_root_bug_id": root_id,
                    "cluster_size": cluster_size,
                    "is_duplicate": rep["dup_id"] is not None,
                },
                metadata={
                    "bug_id": bid,
                    "dup_id": rep["dup_id"],
                    "canonical_root_bug_id": root_id,
                    "cluster_id": cluster_id,
                    "cluster_size": cluster_size,
                    "cluster_min_bug_id": min_bid,
                    "cluster_max_bug_id": max_bid,
                    "resolution": rep["resolution"],
                    "product": rep["product"],
                    "component": rep["component"],
                    "exception_class": rep["exception_class"],
                    "frame_count": rep["frame_count"],
                    "creation_ts": rep["creation_ts"],
                    "has_stack_trace": True,
                },
            )
            split_records[split].append(rec)
        cum_items += cluster_size

    # Verify strict anti-leakage & chronological anchor invariants.
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            overlap = split_bug_ids[s1] & split_bug_ids[s2]
            if overlap:
                raise ValueError(
                    f"TraceSim bug_id overlap between {s1} and {s2}: {len(overlap)}"
                )

    train_max_anchor = max(split_cluster_anchors["train"])
    dev_min_anchor = min(split_cluster_anchors["dev"])
    dev_max_anchor = max(split_cluster_anchors["dev"])
    eval_min_anchor = min(split_cluster_anchors["eval"])
    if not (train_max_anchor < dev_min_anchor and dev_max_anchor < eval_min_anchor):
        raise ValueError(
            "Chronological cluster anchor ordering violated: "
            f"train_max={train_max_anchor}, dev=[{dev_min_anchor},{dev_max_anchor}], "
            f"eval_min={eval_min_anchor}"
        )

    stats = {
        "stream_counters": stream_counters,
        "kept_items": total_items,
        "total_clusters": num_clusters,
        "total_multi_member_clusters": sum(split_multi_cluster_counts.values()),
        "split_item_counts": {s: len(split_records[s]) for s in SPLITS},
        "split_cluster_counts": split_cluster_counts,
        "split_multi_member_cluster_counts": split_multi_cluster_counts,
        "chronological_anchor_cutoffs": {
            "train_min_anchor_bug_id": min(split_cluster_anchors["train"]),
            "train_max_anchor_bug_id": train_max_anchor,
            "dev_min_anchor_bug_id": dev_min_anchor,
            "dev_max_anchor_bug_id": dev_max_anchor,
            "eval_min_anchor_bug_id": eval_min_anchor,
            "eval_max_anchor_bug_id": max(split_cluster_anchors["eval"]),
        },
    }
    return split_records, stats


def _find_loghub_structured_csvs(loghub_dir: Path) -> list[tuple[str, Path]]:
    """Discover ``*_2k.log_structured.csv`` files inside ``data/raw/loghub-2k/``."""
    if not loghub_dir.exists():
        return []
    found: list[tuple[str, Path]] = []
    for csv_path in sorted(loghub_dir.rglob("*_2k.log_structured.csv")):
        stem = csv_path.name
        system = stem.split("_2k.log_structured.csv")[0].strip()
        if not system:
            system = csv_path.parent.name
        found.append((system, csv_path))
    return found


def _load_loghub_splits(
    raw_dir: Path,
    *,
    seed: int = 42,
    max_per_template: int = MAX_LOGHUB_ITEMS_PER_TEMPLATE,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load optional LogHub-2k non-stack-trace log template clusters with zero cluster overlap."""
    loghub_dir = raw_dir / "loghub-2k"
    csv_files = _find_loghub_structured_csvs(loghub_dir)
    if not csv_files:
        return {s: [] for s in SPLITS}, {"enabled": False, "systems": []}

    rng = random.Random(seed)
    all_records: list[dict[str, Any]] = []
    systems_loaded: list[str] = []
    raw_row_count = 0
    template_clusters_total = 0

    for system, csv_path in csv_files:
        by_event: dict[str, list[dict[str, str]]] = defaultdict(list)
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                raw_row_count += 1
                event_id = (row.get("EventId") or "").strip()
                content = (row.get("Content") or "").strip()
                if not event_id or not content:
                    continue
                if not ensure_english_text(content):
                    continue
                by_event[event_id].append(row)

        if not by_event:
            continue
        systems_loaded.append(system)

        for event_id in sorted(by_event.keys()):
            rows = by_event[event_id]
            template_clusters_total += 1
            # Cap oversized repetitive templates deterministically so full splits stay balanced
            if len(rows) > max_per_template:
                rows_sorted = sorted(
                    rows,
                    key=lambda r: (
                        int(r["LineId"]) if (r.get("LineId") or "").isdigit() else 0,
                        r.get("Content") or "",
                    ),
                )
                # Evenly spaced deterministic subsample across the 2k file
                step = len(rows_sorted) / max_per_template
                sampled_rows = [rows_sorted[int(i * step)] for i in range(max_per_template)]
            else:
                sampled_rows = rows

            cluster_id = f"loghub2k::{system}::{event_id}"
            cluster_size = len(sampled_rows)
            for idx, row in enumerate(sampled_rows):
                line_id = (row.get("LineId") or str(idx + 1)).strip()
                content = (row.get("Content") or "").strip()
                level = (row.get("Level") or "").strip()
                component = (row.get("Component") or "").strip()
                event_template = (row.get("EventTemplate") or "").strip()

                # Format realistic single-line CI/system log text
                prefix_parts = [p for p in (level, component) if p]
                log_line = f"[{' '.join(prefix_parts)}] {content}" if prefix_parts else content

                rec_id = f"loghub2k::{system}::{line_id}::{stable_hash(content)[:8]}"
                all_records.append(
                    make_record(
                        record_id=rec_id,
                        category=CATEGORY,
                        split="train",  # overwritten by group_stratified_split
                        source="loghub-2k",
                        group_key=cluster_id,
                        input_text=log_line,
                        context=None,
                        ground_truth={
                            "cluster_id": cluster_id,
                            "canonical_root_bug_id": None,
                            "cluster_size": cluster_size,
                            "is_duplicate": cluster_size > 1,
                            "event_id": event_id,
                            "event_template": event_template,
                        },
                        metadata={
                            "system": system,
                            "line_id": line_id,
                            "event_id": event_id,
                            "cluster_id": cluster_id,
                            "cluster_size": cluster_size,
                            "level": level,
                            "component": component,
                            "has_stack_trace": False,
                        },
                    )
                )

    if not all_records:
        return {s: [] for s in SPLITS}, {"enabled": False, "systems": []}

    # Keep deterministic ordering before splitting by (system, EventId) cluster
    rng.shuffle(all_records)
    split_records = group_stratified_split(
        all_records,
        group_fn=lambda r: r["group_key"],
        stratify_fn=lambda r: r["metadata"]["system"],
        ratios=(0.70, 0.15, 0.15),
        seed=seed,
    )

    stats = {
        "enabled": True,
        "systems": systems_loaded,
        "system_count": len(systems_loaded),
        "raw_rows_read": raw_row_count,
        "template_clusters_total": template_clusters_total,
        "kept_items": len(all_records),
        "split_item_counts": {s: len(split_records[s]) for s in SPLITS},
        "split_cluster_counts": {
            s: len({r["group_key"] for r in split_records[s]}) for s in SPLITS
        },
    }
    return split_records, stats


def _sample_complete_clusters_for_source(
    records: list[dict[str, Any]],
    *,
    target_size: int,
    seed: int,
    multi_fraction: float = 0.75,
    max_cluster_size_preferred: int = 8,
) -> list[dict[str, Any]]:
    """Sample complete multi-member clusters plus realistic singletons up to ``target_size``.

    Every selected cluster is included in FULL (never split mid-cluster) so
    clustering evaluation metrics (Purity, Inverse Purity, F-Measure, V-Measure,
    ARI, B-Cubed F1, RR@1) remain faithful on ``quick`` sweeps.
    """
    if target_size <= 0 or not records:
        return []
    if len(records) <= target_size:
        return [dict(r) for r in records]

    rng = random.Random(seed)
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cluster[rec["group_key"]].append(rec)

    preferred_multi: list[tuple[str, list[dict[str, Any]]]] = []
    large_multi: list[tuple[str, list[dict[str, Any]]]] = []
    singletons: list[tuple[str, list[dict[str, Any]]]] = []

    for cid in sorted(by_cluster.keys()):
        members = by_cluster[cid]
        if len(members) == 1:
            singletons.append((cid, members))
        elif len(members) <= max_cluster_size_preferred:
            preferred_multi.append((cid, members))
        else:
            large_multi.append((cid, members))

    rng.shuffle(preferred_multi)
    rng.shuffle(large_multi)
    rng.shuffle(singletons)

    multi_budget = round(target_size * multi_fraction) if singletons else target_size
    selected: list[dict[str, Any]] = []
    selected_cids: set[str] = set()

    # Pass 1: pack complete multi-member clusters into multi_budget
    for pool in (preferred_multi, large_multi):
        for cid, members in pool:
            if len(selected) >= multi_budget:
                break
            if len(selected) + len(members) <= target_size:
                # Allow slight overflow above multi_budget as long as <= target_size
                if len(selected) + len(members) <= multi_budget or len(selected) == 0:
                    selected.extend(dict(r) for r in members)
                    selected_cids.add(cid)

    # Pass 2: add realistic singleton clusters for remaining slots
    for cid, members in singletons:
        if len(selected) >= target_size:
            break
        selected.append(dict(members[0]))
        selected_cids.add(cid)

    # Pass 3: if still below target_size (e.g., no singletons in LogHub-2k),
    # top up with additional complete multi-member clusters that fit.
    if len(selected) < target_size:
        for pool in (preferred_multi, large_multi):
            for cid, members in pool:
                if cid in selected_cids:
                    continue
                if len(selected) + len(members) <= target_size:
                    selected.extend(dict(r) for r in members)
                    selected_cids.add(cid)
                    if len(selected) >= target_size:
                        break

    # Fallback if every cluster was larger than target_size (should not happen for >= 20)
    if not selected and by_cluster:
        smallest_cid = min(by_cluster.keys(), key=lambda c: (len(by_cluster[c]), c))
        selected.extend(dict(r) for r in by_cluster[smallest_cid][:target_size])

    return selected


def build_category_splits(
    raw_dir: Path,
    seed: int = 42,
    quick_per_split: int = 60,
) -> CategorySplitResult:
    """Build deterministic full and quick splits for ``ci_clustering``."""
    raw_dir = Path(raw_dir)
    tracesim_splits, tracesim_stats = _build_tracesim_splits(raw_dir)
    loghub_splits, loghub_stats = _load_loghub_splits(raw_dir, seed=seed)

    full: dict[str, list[dict[str, Any]]] = {}
    quick: dict[str, list[dict[str, Any]]] = {}

    has_loghub = bool(loghub_stats.get("enabled"))

    for split_idx, split in enumerate(SPLITS):
        ts_recs = tracesim_splits[split]
        lh_recs = loghub_splits[split]
        full[split] = ts_recs + lh_recs

        split_seed = seed + (split_idx + 1) * 1009
        if has_loghub and lh_recs:
            lh_quota = max(12, round(quick_per_split * 0.25))
            ts_quota = max(20, quick_per_split - lh_quota)
            q_ts = _sample_complete_clusters_for_source(
                ts_recs,
                target_size=ts_quota,
                seed=split_seed,
                multi_fraction=0.75,
                max_cluster_size_preferred=6,
            )
            q_lh = _sample_complete_clusters_for_source(
                lh_recs,
                target_size=lh_quota,
                seed=split_seed + 17,
                multi_fraction=0.85,
                max_cluster_size_preferred=5,
            )
            quick[split] = q_ts + q_lh
        else:
            quick[split] = _sample_complete_clusters_for_source(
                ts_recs,
                target_size=quick_per_split,
                seed=split_seed,
                multi_fraction=0.75,
                max_cluster_size_preferred=6,
            )

    # Compute aggregate quick-set cluster stats (never raw eval text!)
    quick_cluster_stats: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        c_sizes = Counter(r["group_key"] for r in quick[split])
        src_counts = Counter(r["source"] for r in quick[split])
        quick_cluster_stats[split] = {
            "items": len(quick[split]),
            "clusters": len(c_sizes),
            "multi_member_clusters": sum(1 for sz in c_sizes.values() if sz >= 2),
            "singleton_clusters": sum(1 for sz in c_sizes.values() if sz == 1),
            "by_source": dict(src_counts),
        }

    stats: dict[str, Any] = {
        "seed": seed,
        "quick_per_split_target": quick_per_split,
        "tracesim_netbeans": tracesim_stats,
        "loghub_2k": loghub_stats,
        "quick_cluster_stats": quick_cluster_stats,
    }

    result = CategorySplitResult(
        category=CATEGORY,
        full=full,
        quick=quick,
        stats=stats,
    )
    stats["validation"] = validate_category_result(result)
    return result
