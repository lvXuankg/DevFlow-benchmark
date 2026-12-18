#!/usr/bin/env python3
"""Deterministic split builder for all 5 DevFlow benchmark categories.

Reads the 10 English raw datasets under ``data/raw/``, invokes each category
loader with strict zero-leakage grouping, validates every ``CategorySplitResult``
via ``validate_category_result`` before writing, writes atomic UTF-8 JSONL files
for both ``full`` and ``quick`` tiers under ``data/splits/{train,dev,eval}/``,
and emits an aggregate-only manifest at ``configs/splits_manifest.json``.

Usage examples:
    python scripts/build_splits.py --seed 42 --quick-size 60
    python scripts/build_splits.py --tasks ci_summary prompt_injection_safety
    python scripts/build_splits.py --summary-only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.loaders.common import (  # noqa: E402
    SPLITS,
    CategorySplitResult,
    validate_category_result,
    write_jsonl,
)

SCHEMA_VERSION = "1.0.0"

TASK_ORDER: tuple[str, ...] = (
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
)

TASK_REGISTRY: dict[str, dict[str, str]] = {
    "ci_summary": {
        "module": "src.loaders.ci_summary",
        "split_strategy": (
            "Group-level 60/20/20 split stratified by (source, size_bucket [<16KB vs >=16KB]); "
            "grouped by (repo, sha_fail) for lca-ci-builds-repair, log_hash for logdx-ci, "
            "and canonical repo for icpc25-gha with cross-source log_hash deduplication."
        ),
    },
    "project_qa": {
        "module": "src.loaders.project_qa",
        "split_strategy": (
            "TAT-QA test_gold strictly isolated in eval, train+dev merged and split 80/20 by "
            "document uid (defensively dropping any eval doc_id overlap); FaithEval unanswerable "
            "& counterfactual grouped by context_hash and stratified 60/20/20 by (source, subset)."
        ),
    },
    "task_breakdown": {
        "module": "src.loaders.task_breakdown",
        "split_strategy": (
            "Streamed directly from TAWOS.sql.zip (zero disk extraction); strictly grouped by "
            "project_id into 70/15/15 train/dev/eval with DevFlow TaskBreakdownValidator bounds."
        ),
    },
    "ci_clustering": {
        "module": "src.loaders.ci_clustering",
        "split_strategy": (
            "TraceSim NetBeans canonical Union-Find bug clusters split chronologically 70/15/15 "
            "by cluster anchor min_bug_id; LogHub-2k split 70/15/15 strictly by (system, EventId) "
            "template cluster; quick tier preserves complete multi-member clusters + singletons."
        ),
    },
    "prompt_injection_safety": {
        "module": "src.loaders.safety",
        "split_strategy": (
            "BIPIA table/code original test + *_attack_test strictly isolated in eval; original "
            "train + *_attack_train split 75/25 strictly by (subtask, context_hash) after "
            "defensively excluding any eval context_hash overlap."
        ),
    },
}


def _to_posix_relative(path: Path, base_dir: Path) -> str:
    """Return a POSIX-style path relative to ``base_dir`` when possible."""
    resolved_path = path.resolve()
    resolved_base = base_dir.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> tuple[int, int, str]:
    """Atomically write JSONL via ``write_jsonl`` and return ``(count, bytes, sha256)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        count, sha256 = write_jsonl(tmp_path, records)
        size_bytes = tmp_path.stat().st_size
        os.replace(tmp_path, path)
        return count, size_bytes, sha256
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write formatted UTF-8 JSON with trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(encoded)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _compute_content_sha256(
    *,
    seed: int,
    quick_per_split: int,
    files: list[dict[str, Any]],
) -> str:
    """Compute a deterministic hash over all split file identities and checksums."""
    canonical_files = [
        {
            "category": f["category"],
            "tier": f["tier"],
            "split": f["split"],
            "relative_path": f["relative_path"],
            "count": f["count"],
            "bytes": f["bytes"],
            "sha256": f["sha256"],
        }
        for f in sorted(
            files,
            key=lambda item: (
                TASK_ORDER.index(item["category"])
                if item["category"] in TASK_ORDER
                else len(TASK_ORDER),
                0 if item["tier"] == "full" else 1,
                SPLITS.index(item["split"]) if item["split"] in SPLITS else 99,
            ),
        )
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "quick_per_split": quick_per_split,
        "files": canonical_files,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_totals(
    categories: dict[str, dict[str, Any]],
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    full_totals = {s: 0 for s in SPLITS}
    quick_totals = {s: 0 for s in SPLITS}
    for cat_meta in categories.values():
        counts = cat_meta.get("counts", {})
        for s in SPLITS:
            full_totals[s] += int(counts.get("full", {}).get(s, 0))
            quick_totals[s] += int(counts.get("quick", {}).get(s, 0))
    full_totals["total"] = sum(full_totals[s] for s in SPLITS)
    quick_totals["total"] = sum(quick_totals[s] for s in SPLITS)
    return {
        "full": full_totals,
        "quick": quick_totals,
        "file_count": len(files),
        "total_bytes": sum(int(f["bytes"]) for f in files),
    }


def _collect_sources(result: CategorySplitResult) -> list[str]:
    sources: set[str] = set()
    for split in SPLITS:
        for rec in result.full[split]:
            src = str(rec.get("source") or "").strip()
            if src:
                sources.add(src)
    return sorted(sources)


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def format_summary_table(manifest: dict[str, Any]) -> str:
    """Format a crisp Markdown summary table of full & quick split counts."""
    categories = manifest.get("categories", {})
    totals = manifest.get("totals", {})

    ordered_cats = [c for c in TASK_ORDER if c in categories]
    for c in categories:
        if c not in ordered_cats:
            ordered_cats.append(c)

    headers = [
        "Category",
        "Full Train",
        "Full Dev",
        "Full Eval",
        "Full Total",
        "Quick Train",
        "Quick Dev",
        "Quick Eval",
        "Quick Total",
    ]
    rows: list[list[str]] = []
    for cat in ordered_cats:
        counts = categories[cat].get("counts", {})
        f_cnt = counts.get("full", {})
        q_cnt = counts.get("quick", {})
        rows.append(
            [
                cat,
                f"{int(f_cnt.get('train', 0)):,}",
                f"{int(f_cnt.get('dev', 0)):,}",
                f"{int(f_cnt.get('eval', 0)):,}",
                f"{int(f_cnt.get('total', 0)):,}",
                f"{int(q_cnt.get('train', 0)):,}",
                f"{int(q_cnt.get('dev', 0)):,}",
                f"{int(q_cnt.get('eval', 0)):,}",
                f"{int(q_cnt.get('total', 0)):,}",
            ]
        )

    t_full = totals.get("full", {})
    t_quick = totals.get("quick", {})
    rows.append(
        [
            "TOTAL",
            f"{int(t_full.get('train', 0)):,}",
            f"{int(t_full.get('dev', 0)):,}",
            f"{int(t_full.get('eval', 0)):,}",
            f"{int(t_full.get('total', 0)):,}",
            f"{int(t_quick.get('train', 0)):,}",
            f"{int(t_quick.get('dev', 0)):,}",
            f"{int(t_quick.get('eval', 0)):,}",
            f"{int(t_quick.get('total', 0)):,}",
        ]
    )

    widths = [
        max(len(headers[col]), *(len(r[col]) for r in rows))
        for col in range(len(headers))
    ]

    def _fmt_row(values: list[str]) -> str:
        cells = [
            values[0].ljust(widths[0]),
            *(values[i].rjust(widths[i]) for i in range(1, len(values))),
        ]
        return "| " + " | ".join(cells) + " |"

    sep_cells = ["-" * widths[0], *("-" * (widths[i] - 1) + ":" for i in range(1, len(widths)))]
    sep_line = "| " + " | ".join(sep_cells) + " |"

    lines = [
        _fmt_row(headers),
        sep_line,
        *(_fmt_row(r) for r in rows[:-1]),
        sep_line,
        _fmt_row(rows[-1]),
        "",
        (
            f"Manifest: seed={manifest.get('seed')} | "
            f"quick_per_split={manifest.get('quick_per_split')} | "
            f"files={totals.get('file_count', len(manifest.get('files', [])))} | "
            f"total_size={_format_bytes(int(totals.get('total_bytes', 0)))} | "
            f"content_sha256={str(manifest.get('content_sha256', ''))[:16]}..."
        ),
    ]
    return "\n".join(lines)


def build_splits(
    *,
    raw_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    seed: int = 42,
    quick_size: int = 60,
    tasks: list[str] | None = None,
    base_dir: Path = REPO_ROOT,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Build requested category splits, validate them, write JSONL files & manifest."""
    selected_tasks = list(tasks) if tasks else list(TASK_ORDER)
    # Preserve canonical task order without duplicates
    ordered_tasks = [t for t in TASK_ORDER if t in selected_tasks]
    if not ordered_tasks:
        raise ValueError("No valid tasks selected.")

    is_partial = len(ordered_tasks) < len(TASK_ORDER)

    existing_categories: dict[str, dict[str, Any]] = {}
    existing_files: list[dict[str, Any]] = []
    if is_partial and manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_categories = dict(prev.get("categories", {}))
        existing_files = [
            f for f in prev.get("files", []) if f.get("category") not in ordered_tasks
        ]

    categories_meta: dict[str, dict[str, Any]] = dict(existing_categories)
    file_entries: list[dict[str, Any]] = list(existing_files)
    timings: dict[str, float] = {}
    global_seen_ids: set[str] = set()

    for task_name in ordered_tasks:
        spec = TASK_REGISTRY[task_name]
        t0 = time.perf_counter()
        print(f"[{task_name}] Loading & splitting (seed={seed}, quick_size={quick_size})...", flush=True)

        loader_mod = importlib.import_module(spec["module"])
        result: CategorySplitResult = loader_mod.build_category_splits(
            raw_dir=raw_dir,
            seed=seed,
            quick_per_split=quick_size,
        )

        # Validate strictly BEFORE writing any output files
        validation_summary = validate_category_result(result)

        # Cross-category global ID uniqueness check
        for split in SPLITS:
            for rec in result.full[split]:
                rec_id = str(rec["id"])
                if rec_id in global_seen_ids:
                    raise ValueError(
                        f"Global ID collision detected for {rec_id!r} in category {task_name!r}"
                    )
                global_seen_ids.add(rec_id)

        # Write full and quick JSONL files for train, dev, eval
        cat_files: list[dict[str, Any]] = []
        for tier, suffix, tier_data in (
            ("full", "", result.full),
            ("quick", "_quick", result.quick),
        ):
            for split in SPLITS:
                out_path = output_dir / split / f"{task_name}{suffix}.jsonl"
                count, size_bytes, sha256 = _write_jsonl_atomic(out_path, tier_data[split])
                cat_files.append(
                    {
                        "category": task_name,
                        "tier": tier,
                        "split": split,
                        "relative_path": _to_posix_relative(out_path, base_dir),
                        "count": count,
                        "bytes": size_bytes,
                        "sha256": sha256,
                    }
                )

        file_entries.extend(cat_files)

        full_counts = {s: len(result.full[s]) for s in SPLITS}
        full_counts["total"] = sum(full_counts.values())
        quick_counts = {s: len(result.quick[s]) for s in SPLITS}
        quick_counts["total"] = sum(quick_counts.values())

        # Guarantee validation summary is clean aggregate metadata only
        clean_stats = dict(result.stats)
        clean_stats.setdefault("validation", validation_summary)

        categories_meta[task_name] = {
            "sources": _collect_sources(result),
            "split_strategy": spec["split_strategy"],
            "leakage_checks_passed": True,
            "counts": {
                "full": full_counts,
                "quick": quick_counts,
            },
            "stats": clean_stats,
        }

        elapsed = time.perf_counter() - t0
        timings[task_name] = elapsed
        print(
            f"[{task_name}] Done in {elapsed:.2f}s | "
            f"full={full_counts['train']}/{full_counts['dev']}/{full_counts['eval']} "
            f"(total {full_counts['total']:,}) | "
            f"quick={quick_counts['train']}/{quick_counts['dev']}/{quick_counts['eval']}",
            flush=True,
        )

    # Sort categories & files deterministically in canonical order
    ordered_categories = {
        c: categories_meta[c] for c in TASK_ORDER if c in categories_meta
    }
    ordered_files = sorted(
        file_entries,
        key=lambda item: (
            TASK_ORDER.index(item["category"])
            if item["category"] in TASK_ORDER
            else len(TASK_ORDER),
            0 if item["tier"] == "full" else 1,
            SPLITS.index(item["split"]) if item["split"] in SPLITS else 99,
        ),
    )

    content_sha256 = _compute_content_sha256(
        seed=seed,
        quick_per_split=quick_size,
        files=ordered_files,
    )
    totals = _compute_totals(ordered_categories, ordered_files)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "quick_per_split": quick_size,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "content_sha256": content_sha256,
        "categories": ordered_categories,
        "files": ordered_files,
        "totals": totals,
    }

    _write_json_atomic(manifest_path, manifest)
    return manifest, timings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic, leakage-proof train/dev/eval full & quick splits "
            "for all 5 DevFlow benchmark categories."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--quick-size",
        type=int,
        default=60,
        help="Target quick-tier sample count per split (default: 60; recommended 50-100).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Directory containing downloaded raw datasets (default: data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits",
        help="Directory to write train/dev/eval JSONL files (default: data/splits).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs" / "splits_manifest.json",
        help="Path to write/read the aggregate splits manifest (default: configs/splits_manifest.json).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASK_ORDER),
        default=None,
        help="Optional subset of categories to build (default: all 5 categories).",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print the formatted summary table from an existing manifest without rebuilding.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.summary_only:
        if not args.manifest.exists():
            print(f"ERROR: Manifest not found at {args.manifest}", file=sys.stderr)
            return 1
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(format_summary_table(manifest))
        return 0

    if args.quick_size <= 0:
        print("ERROR: --quick-size must be a positive integer.", file=sys.stderr)
        return 2

    t_start = time.perf_counter()
    manifest, timings = build_splits(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        seed=args.seed,
        quick_size=args.quick_size,
        tasks=args.tasks,
        base_dir=REPO_ROOT,
    )
    total_elapsed = time.perf_counter() - t_start

    print()
    print(format_summary_table(manifest))
    print(
        f"\nCompleted in {total_elapsed:.2f}s "
        f"({', '.join(f'{k}={v:.2f}s' for k, v in timings.items())})."
    )
    print(f"Manifest written to: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
