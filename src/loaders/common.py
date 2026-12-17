"""Shared data structures, hashing, splitting, and I/O utilities for dataset loaders."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

SPLITS: tuple[str, str, str] = ("train", "dev", "eval")

REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "split",
    "source",
    "group_key",
    "input",
    "context",
    "ground_truth",
    "metadata",
)


@dataclass
class CategorySplitResult:
    """Container for a category's deterministic full/quick splits and aggregate stats.

    IMPORTANT: ``stats`` must contain aggregate counts and metadata ONLY — never
    raw eval inputs, contexts, or ground-truth text.
    """

    category: str
    full: dict[str, list[dict[str, Any]]]
    quick: dict[str, list[dict[str, Any]]]
    stats: dict[str, Any] = field(default_factory=dict)


def stable_hash(text: str) -> str:
    """Return the deterministic SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_non_latin_script(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0400 <= code <= 0x052F  # Cyrillic
        or 0x0600 <= code <= 0x06FF  # Arabic
        or 0x0900 <= code <= 0x097F  # Devanagari
        or 0x0E00 <= code <= 0x0E7F  # Thai
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0x1E00 <= code <= 0x1EFF  # Latin Extended Additional (Vietnamese diacritics)
    )


def ensure_english_text(text: str) -> bool:
    """Lightweight ASCII/English heuristic filter.

    Rejects empty strings, strings with no alphabetic letters, or text with a
    significant fraction of non-ASCII alphabetic / non-Latin script characters.
    Bounded to the first 20,000 characters so huge logs evaluate in <1ms.
    """
    if not text or not isinstance(text, str):
        return False

    sample = text.strip()[:20_000]
    if not sample:
        return False

    total_len = len(sample)
    ascii_printable = 0
    total_alpha = 0
    non_ascii_alpha = 0
    non_latin_script = 0

    for ch in sample:
        code = ord(ch)
        if (32 <= code <= 126) or ch in "\n\r\t":
            ascii_printable += 1
        if ch.isalpha():
            total_alpha += 1
            if code > 127:
                non_ascii_alpha += 1
                if _is_non_latin_script(ch):
                    non_latin_script += 1

    if total_alpha == 0:
        return False
    if ascii_printable / total_len < 0.85:
        return False
    if non_ascii_alpha / total_alpha > 0.10:
        return False
    if non_latin_script > 5 and (non_latin_script / total_alpha) > 0.02:
        return False
    return True


def _normalize_stratum_key(value: Any) -> tuple[str, ...]:
    if isinstance(value, (tuple, list)):
        return tuple(str(v) for v in value)
    return (str(value),)


def _choose_group_stratum(
    group_records: list[dict[str, Any]],
    stratify_fn: Callable[[dict[str, Any]], Any],
) -> tuple[str, ...]:
    counts: Counter[tuple[str, ...]] = Counter(
        _normalize_stratum_key(stratify_fn(rec)) for rec in group_records
    )
    # Deterministic mode: highest count first, then lexicographically smallest key
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def group_stratified_split(
    records: Sequence[dict[str, Any]],
    *,
    group_fn: Callable[[dict[str, Any]], Any],
    stratify_fn: Callable[[dict[str, Any]], Any] | None = None,
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    split_names: Sequence[str] = SPLITS,
) -> dict[str, list[dict[str, Any]]]:
    """Split records strictly at the group level while balancing strata.

    Every record sharing ``group_fn(record)`` is assigned to the exact same
    split (guaranteeing zero group leakage). Within each stratum, groups are
    assigned deterministically using ``random.Random(seed)`` and sorted keys to
    closely match ``ratios`` by record count while ensuring every active split
    receives at least one group whenever a stratum has enough groups.

    Returned records are shallow copies with ``record["split"]`` set to the
    assigned split name.
    """
    if len(ratios) != len(split_names):
        raise ValueError(
            f"ratios length ({len(ratios)}) must match split_names length ({len(split_names)})"
        )
    if any(r < 0 for r in ratios):
        raise ValueError("ratios must be non-negative")
    ratio_sum = float(sum(ratios))
    if ratio_sum <= 0.0:
        raise ValueError("sum(ratios) must be positive")

    norm_ratios = {
        name: float(r) / ratio_sum for name, r in zip(split_names, ratios)
    }
    active_splits = [name for name in split_names if norm_ratios[name] > 0.0]

    result: dict[str, list[dict[str, Any]]] = {name: [] for name in split_names}
    if not records:
        return result

    effective_stratify = stratify_fn or (lambda _rec: "__all__")

    # 1. Group records strictly by group_key (sorted deterministically)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gkey = str(group_fn(rec))
        grouped[gkey].append(rec)

    # 2. Bucket groups by stratum
    strata_groups: dict[tuple[str, ...], list[tuple[str, list[dict[str, Any]]]]] = (
        defaultdict(list)
    )
    for gkey in sorted(grouped.keys()):
        g_recs = grouped[gkey]
        st_key = _choose_group_stratum(g_recs, effective_stratify)
        strata_groups[st_key].append((gkey, g_recs))

    rng = random.Random(seed)
    global_counts: dict[str, int] = {name: 0 for name in active_splits}
    total_records = len(records)
    global_targets = {
        name: max(total_records * norm_ratios[name], 1e-9) for name in active_splits
    }

    # 3. Assign groups per stratum deterministically
    for st_key in sorted(strata_groups.keys()):
        items = list(strata_groups[st_key])
        rng.shuffle(items)
        # Largest groups first (stable sort keeps equal-sized groups randomly shuffled)
        items.sort(key=lambda pair: -len(pair[1]))

        st_total = sum(len(g_recs) for _, g_recs in items)
        st_targets = {
            name: max(st_total * norm_ratios[name], 1e-9) for name in active_splits
        }
        st_counts: dict[str, int] = {name: 0 for name in active_splits}
        st_group_counts: dict[str, int] = {name: 0 for name in active_splits}

        num_items = len(items)
        for idx, (_gkey, g_recs) in enumerate(items):
            remaining_items = num_items - idx
            empty_splits = [s for s in active_splits if st_group_counts[s] == 0]

            if empty_splits and remaining_items <= len(empty_splits):
                candidates = empty_splits
            else:
                candidates = active_splits

            if num_items < len(active_splits):
                # Tiny stratum: lean on global relative deficit so small strata
                # don't all pile into the largest split.
                best_split = max(
                    candidates,
                    key=lambda s: (
                        round((global_targets[s] - global_counts[s]) / global_targets[s], 9),
                        norm_ratios[s],
                        rng.random(),
                    ),
                )
            else:
                best_split = max(
                    candidates,
                    key=lambda s: (
                        round((st_targets[s] - st_counts[s]) / st_targets[s], 9),
                        norm_ratios[s],
                        rng.random(),
                    ),
                )

            for rec in g_recs:
                copied = dict(rec)
                copied["split"] = best_split
                result[best_split].append(copied)

            st_counts[best_split] += len(g_recs)
            st_group_counts[best_split] += 1
            global_counts[best_split] += len(g_recs)

    return result


def sample_quick_subset(
    records: Sequence[dict[str, Any]],
    *,
    target_size: int,
    stratify_fn: Callable[[dict[str, Any]], Any] | None = None,
    group_fn: Callable[[dict[str, Any]], Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample a quick subset preserving strata and group integrity.

    - Capped at ``min(target_size, len(records))`` (or slightly fewer if whole-group
      packing cannot exactly hit ``target_size``, unless every available group
      exceeds the stratum quota, in which case the smallest group is truncated
      so the stratum stays represented without blowing up size).
    - Preserves stratum proportions deterministically using ``random.Random(seed)``.
    """
    if target_size <= 0 or not records:
        return []
    if len(records) <= target_size:
        return [dict(r) for r in records]

    rng = random.Random(seed)
    effective_stratify = stratify_fn or (lambda _rec: "__all__")

    # Build groups (each record is its own unit if group_fn is None)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if group_fn is None:
        for idx, rec in enumerate(records):
            rec_id = str(rec.get("id", idx))
            grouped[f"{idx:09d}::{rec_id}"].append(rec)
    else:
        for rec in records:
            gkey = str(group_fn(rec))
            grouped[gkey].append(rec)

    strata_groups: dict[tuple[str, ...], list[tuple[str, list[dict[str, Any]]]]] = (
        defaultdict(list)
    )
    strata_rec_counts: dict[tuple[str, ...], int] = defaultdict(int)
    for gkey in sorted(grouped.keys()):
        g_recs = grouped[gkey]
        st_key = _choose_group_stratum(g_recs, effective_stratify)
        strata_groups[st_key].append((gkey, g_recs))
        strata_rec_counts[st_key] += len(g_recs)

    sorted_strata = sorted(strata_groups.keys())
    total_records = len(records)

    # Allocate proportional quotas across strata (largest-remainder method)
    quotas: dict[tuple[str, ...], int] = {}
    remainders: list[tuple[float, tuple[str, ...]]] = []
    allocated = 0
    for st in sorted_strata:
        exact = target_size * (strata_rec_counts[st] / total_records)
        base = int(exact)
        if base == 0 and target_size >= len(sorted_strata):
            base = 1
        base = min(base, strata_rec_counts[st])
        quotas[st] = base
        allocated += base
        remainders.append((exact - base, st))

    # Adjust quotas to sum exactly to target_size
    if allocated < target_size:
        remainders.sort(key=lambda item: (-item[0], item[1]))
        idx = 0
        while allocated < target_size and idx < len(remainders):
            _, st = remainders[idx]
            if quotas[st] < strata_rec_counts[st]:
                quotas[st] += 1
                allocated += 1
            idx += 1
            if idx == len(remainders) and allocated < target_size:
                # Secondary pass if any stratum still has capacity
                progressed = False
                for st in sorted_strata:
                    if allocated >= target_size:
                        break
                    if quotas[st] < strata_rec_counts[st]:
                        quotas[st] += 1
                        allocated += 1
                        progressed = True
                if not progressed:
                    break
    elif allocated > target_size:
        # Trim from strata with largest quotas (>1)
        while allocated > target_size:
            trimmable = [st for st in sorted_strata if quotas[st] > 1]
            if not trimmable:
                trimmable = [st for st in sorted_strata if quotas[st] > 0]
            if not trimmable:
                break
            st_max = max(trimmable, key=lambda st: (quotas[st], st))
            quotas[st_max] -= 1
            allocated -= 1

    selected: list[dict[str, Any]] = []
    selected_gkeys: set[str] = set()
    stratum_taken: dict[tuple[str, ...], int] = {st: 0 for st in sorted_strata}
    shuffled_by_stratum: dict[
        tuple[str, ...], list[tuple[str, list[dict[str, Any]]]]
    ] = {}

    # Pass 1: select whole groups per stratum up to its quota
    for st in sorted_strata:
        quota = quotas[st]
        if quota <= 0:
            shuffled_by_stratum[st] = []
            continue
        items = list(strata_groups[st])
        rng.shuffle(items)
        shuffled_by_stratum[st] = items

        taken = 0
        for gkey, g_recs in items:
            if taken + len(g_recs) <= quota:
                selected.extend(dict(r) for r in g_recs)
                selected_gkeys.add(gkey)
                taken += len(g_recs)
                if taken == quota:
                    break

        # Fallback if every group in this stratum exceeded quota:
        # take a slice of the smallest group so the stratum is still represented.
        if taken == 0 and items:
            smallest_gkey, smallest_recs = min(
                items, key=lambda pair: (len(pair[1]), pair[0])
            )
            slice_len = min(quota, len(smallest_recs), target_size - len(selected))
            if slice_len > 0:
                recs_copy = list(smallest_recs)
                rng.shuffle(recs_copy)
                selected.extend(dict(r) for r in recs_copy[:slice_len])
                selected_gkeys.add(smallest_gkey)
                taken += slice_len

        stratum_taken[st] = taken

    # Pass 2: fill any slack left by whole-group packing across under-filled strata
    remaining_budget = target_size - len(selected)
    if remaining_budget > 0:
        for st in sorted(
            sorted_strata, key=lambda s: (-(quotas[s] - stratum_taken[s]), s)
        ):
            if remaining_budget <= 0:
                break
            for gkey, g_recs in shuffled_by_stratum.get(st, []):
                if gkey in selected_gkeys:
                    continue
                if len(g_recs) <= remaining_budget:
                    selected.extend(dict(r) for r in g_recs)
                    selected_gkeys.add(gkey)
                    stratum_taken[st] += len(g_recs)
                    remaining_budget -= len(g_recs)
                    if remaining_budget == 0:
                        break

    return selected


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> tuple[int, str]:
    """Write records as UTF-8 JSONL (``ensure_ascii=False``) and return ``(count, sha256)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    with path.open("wb") as handle:
        for rec in records:
            line_bytes = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
            handle.write(line_bytes)
            digest.update(line_bytes)
            count += 1
    return count, digest.hexdigest()


def make_record(
    *,
    record_id: str,
    category: str,
    split: str,
    source: str,
    group_key: str,
    input_text: str,
    context: Any | None,
    ground_truth: Any,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build a record conforming to the standard 9-field benchmark schema."""
    return {
        "id": record_id,
        "category": category,
        "split": split,
        "source": source,
        "group_key": group_key,
        "input": input_text,
        "context": context,
        "ground_truth": ground_truth,
        "metadata": metadata,
    }


def validate_category_result(result: CategorySplitResult) -> dict[str, Any]:
    """Verify split completeness, schema conformity, and zero leakage across splits.

    Raises ``ValueError`` if any invariant is violated.
    """
    seen_ids: dict[str, set[str]] = {}
    seen_groups: dict[str, set[str]] = {}

    for split in SPLITS:
        if split not in result.full:
            raise ValueError(f"{result.category}: missing split {split!r} in full")
        if split not in result.quick:
            raise ValueError(f"{result.category}: missing split {split!r} in quick")

        full_recs = result.full[split]
        quick_recs = result.quick[split]
        if not full_recs:
            raise ValueError(f"{result.category}: full[{split!r}] is empty")
        if not quick_recs:
            raise ValueError(f"{result.category}: quick[{split!r}] is empty")

        split_ids: set[str] = set()
        split_groups: set[str] = set()
        for rec in full_recs:
            missing = [f for f in REQUIRED_RECORD_FIELDS if f not in rec]
            if missing:
                raise ValueError(
                    f"{result.category}: record missing fields {missing}"
                )
            if rec["category"] != result.category:
                raise ValueError(
                    f"{result.category}: record category mismatch {rec['category']!r}"
                )
            if rec["split"] != split:
                raise ValueError(
                    f"{result.category}: record split {rec['split']!r} != {split!r}"
                )
            rec_id = str(rec["id"])
            if rec_id in split_ids:
                raise ValueError(
                    f"{result.category}: duplicate id {rec_id!r} inside full[{split!r}]"
                )
            split_ids.add(rec_id)
            split_groups.add(str(rec["group_key"]))

        quick_ids = [str(r["id"]) for r in quick_recs]
        if len(quick_ids) != len(set(quick_ids)):
            raise ValueError(f"{result.category}: duplicate id inside quick[{split!r}]")
        if not set(quick_ids).issubset(split_ids):
            raise ValueError(
                f"{result.category}: quick[{split!r}] contains ids not in full[{split!r}]"
            )

        seen_ids[split] = split_ids
        seen_groups[split] = split_groups

    # Pairwise zero-overlap assertions across train / dev / eval
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            id_overlap = seen_ids[s1] & seen_ids[s2]
            if id_overlap:
                raise ValueError(
                    f"{result.category}: {len(id_overlap)} overlapping ids between {s1} and {s2}"
                )
            grp_overlap = seen_groups[s1] & seen_groups[s2]
            if grp_overlap:
                raise ValueError(
                    f"{result.category}: {len(grp_overlap)} overlapping group_keys between {s1} and {s2}"
                )

    return {
        "category": result.category,
        "full_counts": {s: len(result.full[s]) for s in SPLITS},
        "quick_counts": {s: len(result.quick[s]) for s in SPLITS},
        "group_counts": {s: len(seen_groups[s]) for s in SPLITS},
    }
