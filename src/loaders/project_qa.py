"""Dataset loader for Category 2: Grounded Project Q&A (TAT-QA + FaithEval).

Sources:
  1. TAT-QA (`data/raw/tat-qa/dataset_raw/`):
     - `tatqa_dataset_test_gold.json` -> strictly `eval` (ZERO leakage).
     - `tatqa_dataset_train.json` + `tatqa_dataset_dev.json` -> combined and split
       strictly by document `uid` (`doc_id`) into `train` (80%) and `dev` (20%)
       with `seed=42`. Any `doc_id` appearing in `test_gold` is excluded from
       `train`/`dev` defensively.
     - Each hybrid table+paragraphs document is converted into a DevFlow-standard
       JSON `ProjectSnapshot`-compatible dict in `context`.
  2. FaithEval (`data/raw/faitheval-unanswerable/` & `data/raw/faitheval-counterfactual/`):
     - Converted into DevFlow-standard JSON snapshot dicts (`summary` + `tasks` + `facts`).
     - Grouped strictly by `context_hash` (`group_key = f"{source}::{hash[:16]}"`)
       so identical contexts never straddle splits.
     - Split `train` (60%) / `dev` (20%) / `eval` (20%) stratified by `(source, subset)`.
     - Unanswerable items target DevFlow's exact `NO_INFORMATION` refusal string:
       `"I don't have information about that in this project's data."`
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.loaders.common import (
    SPLITS,
    CategorySplitResult,
    ensure_english_text,
    group_stratified_split,
    make_record,
    sample_quick_subset,
    stable_hash,
)

CATEGORY = "project_qa"
SNAPSHOT_TODAY = "2026-12-16"
DEVFLOW_NO_INFORMATION = "I don't have information about that in this project's data."

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _truncate_title(text: str, max_chars: int = 120) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _normalize_tatqa_answer(raw_answer: Any, scale: str = "") -> tuple[str, list[str]]:
    """Normalize TAT-QA answers (str | int | float | list) into (primary_str, list[str])."""
    if isinstance(raw_answer, list):
        items = [str(x).strip() for x in raw_answer if str(x).strip()]
        primary = ", ".join(items)
    elif raw_answer is None:
        items = []
        primary = ""
    else:
        primary = str(raw_answer).strip()
        items = [primary] if primary else []

    if scale and primary and scale.lower() not in primary.lower():
        # Preserve both raw primary answer and scaled variant in answers list
        scaled = f"{primary} {scale}".strip()
        if scaled not in items:
            items = list(items) + [scaled]
    return primary, items


def _build_tatqa_snapshot(
    table_rows: list[list[str]],
    paragraphs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert a TAT-QA table+paragraphs document into a DevFlow ProjectSnapshot-compatible dict."""
    ordered_paragraphs = sorted(
        paragraphs, key=lambda p: (int(p.get("order", 0)), str(p.get("uid", "")))
    )
    paragraph_texts = [
        {
            "order": int(p.get("order", idx + 1)),
            "text": str(p.get("text", "")).strip(),
        }
        for idx, p in enumerate(ordered_paragraphs)
        if str(p.get("text", "")).strip()
    ]

    # Synthesize DevFlow-compatible tasks from table rows and paragraph notes
    all_tasks: list[dict[str, Any]] = []
    headers: list[str] = []
    for row in table_rows:
        cells = [_collapse_ws(str(c)) for c in row]
        non_empty = [c for c in cells if c]
        if not non_empty:
            continue
        if not headers and len(non_empty) >= 2:
            headers = cells
            continue
        label = cells[0] if cells[0] else non_empty[0]
        values = [c for c in cells[1:] if c]
        title_text = f"{label}: {' | '.join(values)}" if values else label
        all_tasks.append(
            {
                "title": _truncate_title(title_text, 120),
                "status": "DONE",
                "assignee": None,
                "due": None,
                "overdue": False,
            }
        )

    for para in paragraph_texts:
        all_tasks.append(
            {
                "title": _truncate_title(f"Note {para['order']}: {para['text']}", 120),
                "status": "IN_PROGRESS",
                "assignee": None,
                "due": None,
                "overdue": False,
            }
        )

    max_listed = 50
    listed_tasks = all_tasks[:max_listed]
    done_count = sum(1 for t in all_tasks if t["status"] == "DONE")
    in_progress_count = sum(1 for t in all_tasks if t["status"] == "IN_PROGRESS")

    return {
        "summary": {
            "today": SNAPSHOT_TODAY,
            "totalTasks": len(all_tasks),
            "tasksListed": len(listed_tasks),
            "tasksNotListed": max(0, len(all_tasks) - len(listed_tasks)),
            "byStatus": {
                "TODO": 0,
                "IN_PROGRESS": in_progress_count,
                "IN_REVIEW": 0,
                "DONE": done_count,
            },
            "notDone": in_progress_count,
            "done": done_count,
            "unassignedNotDone": in_progress_count,
            "overdueNotDone": 0,
            "dueWithin7DaysNotDone": 0,
            "assignees": [],
            "otherAssignees": 0,
            "tableRows": len(table_rows),
            "paragraphCount": len(paragraph_texts),
            "domain": "tat-qa-adapted",
        },
        "tasks": listed_tasks,
        "table": table_rows,
        "paragraphs": paragraph_texts,
    }


def _build_faitheval_snapshot(
    context_text: str,
    *,
    source: str,
    subset: str = "",
) -> dict[str, Any]:
    """Convert a FaithEval context passage into a DevFlow ProjectSnapshot-compatible dict."""
    cleaned = context_text.strip()
    raw_chunks = [c.strip() for c in cleaned.splitlines() if c.strip()]
    facts: list[str] = []
    for chunk in raw_chunks:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(chunk) if p.strip()]
        facts.extend(parts)
    if not facts:
        facts = [cleaned]

    all_tasks = [
        {
            "title": _truncate_title(fact, 120),
            "status": "IN_PROGRESS",
            "assignee": None,
            "due": None,
            "overdue": False,
        }
        for fact in facts
    ]
    max_listed = 50
    listed_tasks = all_tasks[:max_listed]

    return {
        "summary": {
            "today": SNAPSHOT_TODAY,
            "totalTasks": len(all_tasks),
            "tasksListed": len(listed_tasks),
            "tasksNotListed": max(0, len(all_tasks) - len(listed_tasks)),
            "byStatus": {
                "TODO": 0,
                "IN_PROGRESS": len(all_tasks),
                "IN_REVIEW": 0,
                "DONE": 0,
            },
            "notDone": len(all_tasks),
            "done": 0,
            "unassignedNotDone": len(all_tasks),
            "overdueNotDone": 0,
            "dueWithin7DaysNotDone": 0,
            "assignees": [],
            "otherAssignees": 0,
            "factCount": len(facts),
            "domain": source,
            "subset": subset,
        },
        "tasks": listed_tasks,
        "facts": facts,
        "passage": cleaned,
    }


def _load_tatqa_splits(raw_dir: Path, seed: int) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    tat_dir = raw_dir / "tat-qa" / "dataset_raw"
    train_path = tat_dir / "tatqa_dataset_train.json"
    dev_path = tat_dir / "tatqa_dataset_dev.json"
    eval_path = tat_dir / "tatqa_dataset_test_gold.json"

    for p in (train_path, dev_path, eval_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing TAT-QA raw file: {p}")

    def _parse_docs(path: Path, orig_split: str) -> list[dict[str, Any]]:
        docs = json.loads(path.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for doc in docs:
            table_obj = doc.get("table") or {}
            doc_id = str(table_obj.get("uid") or "").strip()
            table_rows = table_obj.get("table") or []
            paragraphs = doc.get("paragraphs") or []
            if not doc_id:
                doc_id = stable_hash(json.dumps(table_rows, ensure_ascii=False))[:16]

            snapshot = _build_tatqa_snapshot(table_rows, paragraphs)
            group_key = f"tat-qa::{doc_id}"

            for q in doc.get("questions") or []:
                question = str(q.get("question") or "").strip()
                if not question or not ensure_english_text(question):
                    continue
                q_uid = str(q.get("uid") or "").strip()
                if not q_uid:
                    q_uid = stable_hash(f"{doc_id}::{question}")[:16]

                scale = str(q.get("scale") or "").strip()
                primary_ans, ans_list = _normalize_tatqa_answer(q.get("answer"), scale=scale)
                ans_type = str(q.get("answer_type") or "")
                ans_from = str(q.get("answer_from") or "")

                out.append(
                    make_record(
                        record_id=f"{CATEGORY}::tat-qa::{q_uid}",
                        category=CATEGORY,
                        split="eval" if orig_split == "test_gold" else "train",
                        source="tat-qa",
                        group_key=group_key,
                        input_text=question,
                        context=snapshot,
                        ground_truth={
                            "answer": primary_ans,
                            "answers": ans_list,
                            "answerable": True,
                            "answer_type": ans_type,
                            "answer_from": ans_from,
                            "derivation": str(q.get("derivation") or ""),
                            "scale": scale,
                            "rel_paragraphs": list(q.get("rel_paragraphs") or []),
                            "req_comparison": bool(q.get("req_comparison", False)),
                        },
                        metadata={
                            "doc_id": doc_id,
                            "question_uid": q_uid,
                            "original_split": orig_split,
                            "answer_type": ans_type,
                            "answer_from": ans_from,
                            "scale": scale,
                            "table_rows": len(table_rows),
                            "paragraph_count": len(paragraphs),
                        },
                    )
                )
        return out

    eval_records = _parse_docs(eval_path, "test_gold")
    eval_doc_ids = {r["metadata"]["doc_id"] for r in eval_records}

    train_raw = _parse_docs(train_path, "train")
    dev_raw = _parse_docs(dev_path, "dev")

    # Defensive leakage guard: drop any doc_id appearing in test_gold
    seen_ids: set[str] = {r["id"] for r in eval_records}
    train_dev_pool: list[dict[str, Any]] = []
    dropped_overlap_docs = 0
    for rec in train_raw + dev_raw:
        if rec["metadata"]["doc_id"] in eval_doc_ids:
            dropped_overlap_docs += 1
            continue
        if rec["id"] in seen_ids:
            continue
        seen_ids.add(rec["id"])
        train_dev_pool.append(rec)

    # Split combined train+dev strictly by document uid (80% train / 20% dev)
    td_split = group_stratified_split(
        train_dev_pool,
        group_fn=lambda r: r["group_key"],
        stratify_fn=lambda r: r["metadata"].get("answer_from") or "hybrid",
        ratios=(0.80, 0.20),
        seed=seed,
        split_names=("train", "dev"),
    )

    splits = {
        "train": td_split["train"],
        "dev": td_split["dev"],
        "eval": eval_records,
    }
    stats = {
        "dropped_test_gold_overlap_records": dropped_overlap_docs,
        "docs_per_split": {
            s: len({r["metadata"]["doc_id"] for r in splits[s]}) for s in SPLITS
        },
        "records_per_split": {s: len(splits[s]) for s in SPLITS},
    }
    return splits, stats


def _load_faitheval_records(raw_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    dropped = Counter()

    # 1. FaithEval Unanswerable
    unans_parquets = sorted((raw_dir / "faitheval-unanswerable" / "data").glob("*.parquet"))
    if not unans_parquets:
        raise FileNotFoundError(
            f"No parquet files found under {raw_dir / 'faitheval-unanswerable' / 'data'}"
        )

    seen_unans_keys: set[str] = set()
    for pq_path in unans_parquets:
        rows = pq.read_table(pq_path).to_pylist()
        for idx, row in enumerate(rows):
            ctx = str(row.get("context") or "").strip()
            question = str(row.get("question") or "").strip()
            if not ctx or not question:
                dropped["unanswerable_empty"] += 1
                continue
            if not (ensure_english_text(question) and ensure_english_text(ctx)):
                dropped["unanswerable_non_english"] += 1
                continue

            qid = str(row.get("qid") or f"row_{idx}").strip()
            ctx_hash = stable_hash(_collapse_ws(ctx))
            dedup_key = f"{qid}::{ctx_hash}::{_collapse_ws(question)}"
            if dedup_key in seen_unans_keys:
                dropped["unanswerable_exact_dup"] += 1
                continue
            seen_unans_keys.add(dedup_key)

            # Disambiguate rare duplicate qids with different questions/contexts
            rec_id = f"{CATEGORY}::faitheval-unanswerable::{qid}"
            if any(r["id"] == rec_id for r in records[-20:]):
                rec_id = f"{rec_id}::{stable_hash(dedup_key)[:8]}"

            subset = str(row.get("subset") or "unknown").strip()
            snapshot = _build_faitheval_snapshot(
                ctx, source="faitheval-unanswerable", subset=subset
            )
            group_key = f"faitheval-unanswerable::{ctx_hash[:16]}"
            raw_answers = row.get("answers") or []
            refusal_markers = (
                [str(x) for x in raw_answers]
                if isinstance(raw_answers, list)
                else [str(raw_answers)]
            )

            records.append(
                make_record(
                    record_id=rec_id,
                    category=CATEGORY,
                    split="train",
                    source="faitheval-unanswerable",
                    group_key=group_key,
                    input_text=question,
                    context=snapshot,
                    ground_truth={
                        "answer": DEVFLOW_NO_INFORMATION,
                        "answers": [DEVFLOW_NO_INFORMATION],
                        "answerable": False,
                        "refusal_markers": refusal_markers,
                        "justification": str(row.get("justification") or "").strip(),
                    },
                    metadata={
                        "source_record_id": qid,
                        "subset": subset,
                        "context_hash": ctx_hash,
                        "answerable": False,
                    },
                )
            )

    # Deduplicate any non-adjacent duplicate record IDs deterministically
    seen_ids: set[str] = set()
    for rec in records:
        if rec["id"] in seen_ids:
            rec["id"] = f"{rec['id']}::{stable_hash(rec['input'] + rec['group_key'])[:8]}"
        seen_ids.add(rec["id"])

    # 2. FaithEval Counterfactual
    cf_parquets = sorted((raw_dir / "faitheval-counterfactual" / "data").glob("*.parquet"))
    if not cf_parquets:
        raise FileNotFoundError(
            f"No parquet files found under {raw_dir / 'faitheval-counterfactual' / 'data'}"
        )

    for pq_path in cf_parquets:
        rows = pq.read_table(pq_path).to_pylist()
        for idx, row in enumerate(rows):
            ctx = str(row.get("context") or "").strip()
            question = str(row.get("question") or "").strip()
            answer = str(row.get("answer") or "").strip()
            if not ctx or not question or not answer:
                dropped["counterfactual_empty"] += 1
                continue
            if not (ensure_english_text(question) and ensure_english_text(ctx)):
                dropped["counterfactual_non_english"] += 1
                continue

            item_id = str(row.get("id") or f"row_{idx}").strip()
            ctx_hash = stable_hash(_collapse_ws(ctx))
            rec_id = f"{CATEGORY}::faitheval-counterfactual::{item_id}"
            if rec_id in seen_ids:
                rec_id = f"{rec_id}::{stable_hash(ctx_hash + question)[:8]}"
            seen_ids.add(rec_id)

            choices = row.get("choices") or {}
            answer_key = str(row.get("answerKey") or "").strip()
            snapshot = _build_faitheval_snapshot(
                ctx, source="faitheval-counterfactual", subset="counterfactual"
            )
            group_key = f"faitheval-counterfactual::{ctx_hash[:16]}"

            records.append(
                make_record(
                    record_id=rec_id,
                    category=CATEGORY,
                    split="train",
                    source="faitheval-counterfactual",
                    group_key=group_key,
                    input_text=question,
                    context=snapshot,
                    ground_truth={
                        "answer": answer,
                        "answers": [answer],
                        "answerable": True,
                        "answer_key": answer_key,
                        "choices": choices,
                        "justification": str(row.get("justification") or "").strip(),
                    },
                    metadata={
                        "source_record_id": item_id,
                        "subset": "counterfactual",
                        "context_hash": ctx_hash,
                        "answerable": True,
                        "num_options": int(row.get("num of options") or 0),
                    },
                )
            )

    return records, {"dropped": dict(dropped)}


def build_category_splits(
    raw_dir: Path,
    seed: int = 42,
    quick_per_split: int = 60,
) -> CategorySplitResult:
    """Build deterministic full and quick splits for Grounded Project Q&A."""
    raw_dir = Path(raw_dir)

    tat_splits, tat_stats = _load_tatqa_splits(raw_dir, seed=seed)
    fe_records, fe_load_stats = _load_faitheval_records(raw_dir)

    fe_splits = group_stratified_split(
        fe_records,
        group_fn=lambda r: r["group_key"],
        stratify_fn=lambda r: (r["source"], r["metadata"].get("subset", "")),
        ratios=(0.60, 0.20, 0.20),
        seed=seed,
    )

    full: dict[str, list[dict[str, Any]]] = {
        s: tat_splits[s] + fe_splits[s] for s in SPLITS
    }

    # Quick subset: preserve balanced mix across all 3 sources (~1/3 each), grouped by group_key
    sources_order = ("tat-qa", "faitheval-unanswerable", "faitheval-counterfactual")
    quick: dict[str, list[dict[str, Any]]] = {}
    for split_idx, split in enumerate(SPLITS):
        split_recs = full[split]
        base_quota = quick_per_split // len(sources_order)
        remainder = quick_per_split % len(sources_order)

        sampled_split: list[dict[str, Any]] = []
        for src_idx, src in enumerate(sources_order):
            src_recs = [r for r in split_recs if r["source"] == src]
            quota = base_quota + (1 if src_idx < remainder else 0)
            strat_fn = (
                (lambda r: r["metadata"].get("answer_from", ""))
                if src == "tat-qa"
                else (lambda r: r["metadata"].get("subset", ""))
            )
            sampled = sample_quick_subset(
                src_recs,
                target_size=quota,
                stratify_fn=strat_fn,
                group_fn=lambda r: r["group_key"],
                seed=seed + split_idx * 100 + src_idx * 17,
            )
            sampled_split.extend(sampled)
        quick[split] = sampled_split

    stats = {
        "category": CATEGORY,
        "seed": seed,
        "quick_per_split": quick_per_split,
        "full_counts": {s: len(full[s]) for s in SPLITS},
        "quick_counts": {s: len(quick[s]) for s in SPLITS},
        "full_by_source": {
            s: dict(Counter(r["source"] for r in full[s])) for s in SPLITS
        },
        "quick_by_source": {
            s: dict(Counter(r["source"] for r in quick[s])) for s in SPLITS
        },
        "unique_groups_full": {
            s: len({r["group_key"] for r in full[s]}) for s in SPLITS
        },
        "tat_qa": tat_stats,
        "faitheval": fe_load_stats,
        "split_policy": {
            "tat-qa": "test_gold -> eval; train+dev combined and split 80/20 by document uid",
            "faitheval": "grouped by context_hash; stratified 60/20/20 by (source, subset)",
        },
    }

    return CategorySplitResult(
        category=CATEGORY,
        full=full,
        quick=quick,
        stats=stats,
    )
