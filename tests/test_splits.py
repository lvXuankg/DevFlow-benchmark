"""Comprehensive verification & anti-leakage test suite for DevFlow benchmark splits.

Validates:
  1. Manifest integrity (`configs/splits_manifest.json`) and exact line count,
     byte size, and SHA-256 match for all 30 generated JSONL files.
  2. Strict ZERO data leakage across `train`, `dev`, and `eval` on BOTH `full`
     and `quick` tiers, plus `quick ⊆ full` subset integrity.
  3. Category-specific invariants for all 5 DevFlow benchmark categories:
     `ci_summary`, `project_qa`, `task_breakdown`, `ci_clustering`, and
     `prompt_injection_safety`.
  4. Deterministic reproducibility (in-memory re-run of fast loaders matches
     on-disk IDs and SHA-256 hashes bit-for-bit).
  5. Sealed Eval Vault isolation (zero raw eval substrings in manifest) and
     Git ignore hygiene (`data/splits/{train,dev,eval}/*` ignored,
     `configs/splits_manifest.json` tracked).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_splits import (  # noqa: E402
    TASK_ORDER,
    _compute_content_sha256,
    format_summary_table,
)
from src.loaders import ci_summary, safety  # noqa: E402
from src.loaders.common import (  # noqa: E402
    REQUIRED_RECORD_FIELDS,
    SPLITS,
    ensure_english_text,
    file_sha256,
    stable_hash,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
MANIFEST_PATH = REPO_ROOT / "configs" / "splits_manifest.json"
TIERS: tuple[str, str] = ("full", "quick")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            assert stripped, f"Blank line detected in {path} at line {line_no}"
            records.append(json.loads(stripped))
    return records


def _serialize_records_sha256(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for rec in records:
        digest.update((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def all_loaded_splits() -> dict[str, dict[str, dict[str, list[dict[str, Any]]]]]:
    """Load all 30 JSONL files once for the module: [category][tier][split] -> records."""
    data: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for category in TASK_ORDER:
        data[category] = {"full": {}, "quick": {}}
        for tier, suffix in (("full", ""), ("quick", "_quick")):
            for split in SPLITS:
                path = SPLITS_DIR / split / f"{category}{suffix}.jsonl"
                assert path.exists(), f"Missing split JSONL file: {path}"
                data[category][tier][split] = _load_jsonl(path)
    return data


# ---------------------------------------------------------------------------
# 1. Manifest Structure, Checksums & Existing File Preservation
# ---------------------------------------------------------------------------


def test_manifest_schema_and_all_30_files_verified(manifest: dict[str, Any]) -> None:
    """Verify manifest metadata, all 5 categories, all 30 files, counts, bytes, and SHA-256."""
    for key in (
        "schema_version",
        "seed",
        "quick_per_split",
        "generated_at_utc",
        "content_sha256",
        "categories",
        "files",
        "totals",
    ):
        assert key in manifest, f"Manifest missing top-level key {key!r}"

    assert manifest["seed"] == 42
    assert manifest["quick_per_split"] == 60
    assert list(manifest["categories"].keys()) == list(TASK_ORDER)

    files = manifest["files"]
    assert len(files) == 30, f"Expected 30 JSONL files in manifest, got {len(files)}"

    seen_triples: set[tuple[str, str, str]] = set()
    computed_total_bytes = 0
    computed_counts: dict[str, dict[str, dict[str, int]]] = {
        c: {"full": {}, "quick": {}} for c in TASK_ORDER
    }

    for entry in files:
        cat = entry["category"]
        tier = entry["tier"]
        split = entry["split"]
        rel_path = entry["relative_path"]
        assert cat in TASK_ORDER
        assert tier in TIERS
        assert split in SPLITS
        assert "\\" not in rel_path, f"Non-POSIX path separator in manifest: {rel_path}"

        triple = (cat, tier, split)
        assert triple not in seen_triples, f"Duplicate manifest file entry: {triple}"
        seen_triples.add(triple)

        disk_path = REPO_ROOT / rel_path
        assert disk_path.exists(), f"Manifest file missing on disk: {disk_path}"

        actual_bytes = disk_path.stat().st_size
        assert actual_bytes == entry["bytes"], (
            f"Byte size mismatch for {rel_path}: disk={actual_bytes} != manifest={entry['bytes']}"
        )

        actual_sha256 = file_sha256(disk_path)
        assert actual_sha256 == entry["sha256"], (
            f"SHA-256 mismatch for {rel_path}: disk={actual_sha256} != manifest={entry['sha256']}"
        )

        with disk_path.open("rb") as handle:
            actual_lines = sum(1 for _ in handle)
        assert actual_lines == entry["count"], (
            f"Line count mismatch for {rel_path}: disk={actual_lines} != manifest={entry['count']}"
        )
        assert actual_lines > 0, f"Empty split file: {rel_path}"

        computed_total_bytes += actual_bytes
        computed_counts[cat][tier][split] = actual_lines

    assert len(seen_triples) == 30

    # Verify deterministic content hash matches recomputation
    expected_content_hash = _compute_content_sha256(
        seed=manifest["seed"],
        quick_per_split=manifest["quick_per_split"],
        files=files,
    )
    assert manifest["content_sha256"] == expected_content_hash

    # Verify per-category metadata & aggregate totals
    full_totals = {s: 0 for s in SPLITS}
    quick_totals = {s: 0 for s in SPLITS}
    for cat in TASK_ORDER:
        cat_meta = manifest["categories"][cat]
        assert cat_meta["leakage_checks_passed"] is True
        assert isinstance(cat_meta["sources"], list) and len(cat_meta["sources"]) >= 1
        assert isinstance(cat_meta["split_strategy"], str) and cat_meta["split_strategy"]
        assert isinstance(cat_meta["stats"], dict)

        for tier in TIERS:
            tier_counts = cat_meta["counts"][tier]
            for s in SPLITS:
                assert tier_counts[s] == computed_counts[cat][tier][s]
            assert tier_counts["total"] == sum(tier_counts[s] for s in SPLITS)

        for s in SPLITS:
            full_totals[s] += computed_counts[cat]["full"][s]
            quick_totals[s] += computed_counts[cat]["quick"][s]

    full_totals["total"] = sum(full_totals[s] for s in SPLITS)
    quick_totals["total"] = sum(quick_totals[s] for s in SPLITS)

    assert manifest["totals"]["full"] == full_totals
    assert manifest["totals"]["quick"] == quick_totals
    assert manifest["totals"]["file_count"] == 30
    assert manifest["totals"]["total_bytes"] == computed_total_bytes


def test_existing_arena_split_files_preserved() -> None:
    """Confirm existing Arena manifests and READMEs inside data/splits/ were not deleted."""
    for rel in (
        "data/splits/dev/dev_manifest.json",
        "data/splits/dev/README.md",
        "data/splits/eval/sealed_manifest.json",
        "data/splits/eval/README.md",
    ):
        assert (REPO_ROOT / rel).exists(), f"Existing tracked file missing: {rel}"


def test_print_formatted_summary_table(manifest: dict[str, Any]) -> None:
    """Verify --summary-only CLI and print the formatted full + quick count table."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "build_splits.py"), "--summary-only"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    table = format_summary_table(manifest)
    assert table.strip() == proc.stdout.strip()
    for cat in TASK_ORDER:
        assert cat in table
    assert "TOTAL" in table
    print("\n" + table)


# ---------------------------------------------------------------------------
# 2. Global Schema, Subset Integrity & Universal Zero-Leakage Guards
# ---------------------------------------------------------------------------


def test_global_schema_id_uniqueness_and_zero_group_leakage(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Verify 9-field schema, global & per-category ID uniqueness, quick ⊆ full, and 0 group_key overlap."""
    global_full_ids: set[str] = set()

    for category in TASK_ORDER:
        for tier in TIERS:
            split_ids: dict[str, set[str]] = {}
            split_groups: dict[str, set[str]] = {}

            for split in SPLITS:
                recs = all_loaded_splits[category][tier][split]
                assert len(recs) > 0, f"{category}/{tier}/{split} is empty"

                ids_set: set[str] = set()
                groups_set: set[str] = set()
                for rec in recs:
                    missing = [f for f in REQUIRED_RECORD_FIELDS if f not in rec]
                    assert not missing, f"{category}/{tier}/{split} record missing {missing}"
                    assert rec["category"] == category
                    assert rec["split"] == split
                    assert isinstance(rec["input"], str) and rec["input"].strip()
                    assert isinstance(rec["metadata"], dict)

                    rid = str(rec["id"])
                    assert rid not in ids_set, f"Duplicate id {rid!r} inside {category}/{tier}/{split}"
                    ids_set.add(rid)
                    groups_set.add(str(rec["group_key"]))

                split_ids[split] = ids_set
                split_groups[split] = groups_set

                if tier == "full":
                    overlap_global = global_full_ids & ids_set
                    assert not overlap_global, (
                        f"Global ID collision across categories for {category}/{split}: "
                        f"{len(overlap_global)} colliding IDs"
                    )
                    global_full_ids.update(ids_set)

            # Pairwise zero overlap across train / dev / eval
            for i, s1 in enumerate(SPLITS):
                for s2 in SPLITS[i + 1 :]:
                    id_overlap = split_ids[s1] & split_ids[s2]
                    assert not id_overlap, (
                        f"{category} ({tier}): {len(id_overlap)} overlapping IDs between {s1} and {s2}"
                    )
                    grp_overlap = split_groups[s1] & split_groups[s2]
                    assert not grp_overlap, (
                        f"{category} ({tier}): {len(grp_overlap)} overlapping group_keys "
                        f"between {s1} and {s2}"
                    )

        # Verify every quick ID is a subset of its corresponding full split
        for split in SPLITS:
            full_ids = {str(r["id"]) for r in all_loaded_splits[category]["full"][split]}
            quick_ids = {str(r["id"]) for r in all_loaded_splits[category]["quick"][split]}
            assert quick_ids.issubset(full_ids), (
                f"{category}: quick/{split} contains IDs absent from full/{split}"
            )


# ---------------------------------------------------------------------------
# 3. Category-Specific Anti-Leakage & Contract Tests
# ---------------------------------------------------------------------------


def test_ci_summary_leakage_and_stratification(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """CI Summary: 0 log_hash overlap, 0 (source, repo, commit_sha) overlap, both buckets & all 3 sources in every split."""
    expected_sources = {"lca-ci-builds-repair", "logdx-ci", "icpc25-gha"}
    expected_buckets = {"<16KB", ">=16KB"}

    for tier in TIERS:
        log_hashes_by_split: dict[str, set[str]] = {}
        input_hashes_by_split: dict[str, set[str]] = {}
        commit_keys_by_split: dict[str, set[tuple[str, str, str]]] = {}
        icpc_repos_by_split: dict[str, set[str]] = {}

        for split in SPLITS:
            recs = all_loaded_splits["ci_summary"][tier][split]
            sources_seen = {r["source"] for r in recs}
            buckets_seen = {r["metadata"]["size_bucket"] for r in recs}

            assert sources_seen == expected_sources, (
                f"ci_summary ({tier}/{split}) missing sources: {expected_sources - sources_seen}"
            )
            assert buckets_seen == expected_buckets, (
                f"ci_summary ({tier}/{split}) missing size buckets: {expected_buckets - buckets_seen}"
            )

            lhashes: set[str] = set()
            ihashes: set[str] = set()
            ckeys: set[tuple[str, str, str]] = set()
            icpc_repos: set[str] = set()

            for rec in recs:
                meta = rec["metadata"]
                raw_bytes = len(rec["input"].encode("utf-8"))
                assert meta["log_size_bytes"] == raw_bytes
                expected_bucket = "<16KB" if raw_bytes < 16_384 else ">=16KB"
                assert meta["size_bucket"] == expected_bucket

                lhashes.add(str(meta["log_hash"]))
                ihashes.add(stable_hash(rec["input"]))

                commit_sha = str(meta.get("commit_sha") or "").strip()
                repo = str(meta.get("repo") or "").strip()
                if commit_sha:
                    ckeys.add((rec["source"], repo.lower(), commit_sha))

                if rec["source"] == "icpc25-gha" and repo:
                    icpc_repos.add(repo.lower())

            log_hashes_by_split[split] = lhashes
            input_hashes_by_split[split] = ihashes
            commit_keys_by_split[split] = ckeys
            icpc_repos_by_split[split] = icpc_repos

        for i, s1 in enumerate(SPLITS):
            for s2 in SPLITS[i + 1 :]:
                assert not (log_hashes_by_split[s1] & log_hashes_by_split[s2]), (
                    f"ci_summary ({tier}): overlapping log_hash between {s1} and {s2}"
                )
                assert not (input_hashes_by_split[s1] & input_hashes_by_split[s2]), (
                    f"ci_summary ({tier}): overlapping raw input hash between {s1} and {s2}"
                )
                assert not (commit_keys_by_split[s1] & commit_keys_by_split[s2]), (
                    f"ci_summary ({tier}): overlapping (source, repo, commit_sha) between {s1} and {s2}"
                )
                assert not (icpc_repos_by_split[s1] & icpc_repos_by_split[s2]), (
                    f"ci_summary ({tier}): overlapping icpc25-gha repo between {s1} and {s2}"
                )


def test_project_qa_leakage_tatqa_isolation_and_snapshot_schema(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Project Q&A: 0 doc_id/context_hash overlap, 100% TAT-QA test_gold strictly in eval, valid ProjectSnapshot context."""
    # Cross-check raw tatqa_dataset_test_gold.json doc_ids & question_uids directly
    test_gold_path = RAW_DIR / "tat-qa" / "dataset_raw" / "tatqa_dataset_test_gold.json"
    raw_test_gold = json.loads(test_gold_path.read_text(encoding="utf-8"))
    raw_test_gold_doc_ids = {
        str((doc.get("table") or {}).get("uid") or "").strip()
        for doc in raw_test_gold
        if str((doc.get("table") or {}).get("uid") or "").strip()
    }
    raw_test_gold_q_uids = {
        str(q.get("uid") or "").strip()
        for doc in raw_test_gold
        for q in (doc.get("questions") or [])
        if str(q.get("uid") or "").strip()
        and ensure_english_text(str(q.get("question") or "").strip())
    }

    expected_sources = {"tat-qa", "faitheval-unanswerable", "faitheval-counterfactual"}
    required_summary_keys = {
        "today",
        "totalTasks",
        "tasksListed",
        "tasksNotListed",
        "byStatus",
        "notDone",
        "done",
    }
    required_task_keys = {"title", "status", "assignee", "due", "overdue"}

    for tier in TIERS:
        doc_ids_by_split: dict[str, set[str]] = {}
        ctx_hashes_by_split: dict[str, set[str]] = {}
        eval_tatqa_q_uids: set[str] = set()

        for split in SPLITS:
            recs = all_loaded_splits["project_qa"][tier][split]
            assert {r["source"] for r in recs} == expected_sources

            doc_ids: set[str] = set()
            ctx_hashes: set[str] = set()

            for rec in recs:
                meta = rec["metadata"]
                ctx = rec["context"]
                assert isinstance(ctx, dict), f"project_qa context must be dict, got {type(ctx)}"
                assert "summary" in ctx and isinstance(ctx["summary"], dict)
                assert "tasks" in ctx and isinstance(ctx["tasks"], list)
                assert required_summary_keys.issubset(ctx["summary"].keys())
                for task in ctx["tasks"]:
                    assert isinstance(task, dict)
                    assert required_task_keys.issubset(task.keys())

                if rec["source"] == "tat-qa":
                    doc_id = str(meta["doc_id"])
                    q_uid = str(meta["question_uid"])
                    doc_ids.add(doc_id)
                    if split == "eval":
                        assert meta["original_split"] == "test_gold"
                        eval_tatqa_q_uids.add(q_uid)
                    else:
                        assert meta["original_split"] != "test_gold", (
                            f"TAT-QA test_gold leaked into {tier}/{split}!"
                        )
                        assert doc_id not in raw_test_gold_doc_ids, (
                            f"TAT-QA test_gold doc_id {doc_id!r} leaked into {tier}/{split}!"
                        )
                        assert q_uid not in raw_test_gold_q_uids, (
                            f"TAT-QA test_gold question {q_uid!r} leaked into {tier}/{split}!"
                        )
                else:
                    ctx_hashes.add(str(meta["context_hash"]))

            doc_ids_by_split[split] = doc_ids
            ctx_hashes_by_split[split] = ctx_hashes

        for i, s1 in enumerate(SPLITS):
            for s2 in SPLITS[i + 1 :]:
                assert not (doc_ids_by_split[s1] & doc_ids_by_split[s2]), (
                    f"project_qa ({tier}): overlapping doc_id between {s1} and {s2}"
                )
                assert not (ctx_hashes_by_split[s1] & ctx_hashes_by_split[s2]), (
                    f"project_qa ({tier}): overlapping context_hash between {s1} and {s2}"
                )

        if tier == "full":
            assert eval_tatqa_q_uids == raw_test_gold_q_uids, (
                "Full eval TAT-QA question set must contain 100% of tatqa_dataset_test_gold.json"
            )


def test_task_breakdown_leakage_bounds_and_no_extracted_sql(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Task Breakdown: 0 project_id overlap, 3..5 valid English subtasks within DevFlow bounds, 0 .sql files on disk."""
    # Verify zero extracted .sql dump files under data/raw/tawos/
    # (allow only the 8.5 KB companion schema DDL inside the git clone tawos/repo/)
    tawos_dir = RAW_DIR / "tawos"
    top_level_sqls = list(tawos_dir.glob("*.sql"))
    assert top_level_sqls == [], (
        f"Found extracted .sql file(s) in {tawos_dir}: {top_level_sqls}"
    )
    non_repo_sqls = [
        p
        for p in tawos_dir.rglob("*.sql")
        if "repo" not in p.relative_to(tawos_dir).parts
    ]
    assert non_repo_sqls == [], (
        f"Found extracted .sql dump file(s) outside tawos/repo/: {non_repo_sqls}"
    )
    oversized_sqls = [p for p in tawos_dir.rglob("*.sql") if p.stat().st_size > 100_000]
    assert oversized_sqls == [], (
        f"Found unexpectedly large extracted .sql file(s) in {tawos_dir}: {oversized_sqls}"
    )

    for tier in TIERS:
        project_ids_by_split: dict[str, set[int]] = {}
        for split in SPLITS:
            recs = all_loaded_splits["task_breakdown"][tier][split]
            pids: set[int] = set()
            for rec in recs:
                pids.add(int(rec["metadata"]["project_id"]))
                assert 1 <= len(rec["input"]) <= 4000
                assert ensure_english_text(rec["input"])

                subtasks = rec["ground_truth"]["subtasks"]
                assert isinstance(subtasks, list)
                assert 3 <= len(subtasks) <= 5, (
                    f"Expected 3..5 subtasks, got {len(subtasks)} for {rec['id']}"
                )
                for st in subtasks:
                    title = st["title"]
                    desc = st["description"]
                    checklist = st["checklist"]

                    assert isinstance(title, str) and 1 <= len(title) <= 100
                    assert "\n" not in title and "\r" not in title
                    assert ensure_english_text(title)

                    assert isinstance(desc, str) and 1 <= len(desc) <= 500
                    assert ensure_english_text(desc)

                    assert isinstance(checklist, list) and 1 <= len(checklist) <= 6
                    for item in checklist:
                        assert isinstance(item, str) and 1 <= len(item) <= 120
                        assert "\n" not in item and "\r" not in item

            project_ids_by_split[split] = pids

        for i, s1 in enumerate(SPLITS):
            for s2 in SPLITS[i + 1 :]:
                overlap = project_ids_by_split[s1] & project_ids_by_split[s2]
                assert not overlap, (
                    f"task_breakdown ({tier}): overlapping project_id(s) between {s1} and {s2}: {overlap}"
                )


def test_ci_clustering_leakage_chronological_anchors_and_loghub_templates(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """CI Clustering: 0 cluster_id/bug_id overlap, strict NetBeans chronological anchors, 0 LogHub template overlap."""
    for tier in TIERS:
        clusters_by_split: dict[str, set[str]] = {}
        bug_ids_by_split: dict[str, set[int]] = {}
        loghub_templates_by_split: dict[str, set[tuple[str, str]]] = {}
        netbeans_anchors_by_split: dict[str, list[int]] = {s: [] for s in SPLITS}

        for split in SPLITS:
            recs = all_loaded_splits["ci_clustering"][tier][split]
            clusters: set[str] = set()
            bug_ids: set[int] = set()
            lh_templates: set[tuple[str, str]] = set()
            nb_cluster_bug_ids: dict[str, list[int]] = defaultdict(list)

            for rec in recs:
                meta = rec["metadata"]
                gt = rec["ground_truth"]
                cid = str(gt["cluster_id"])
                assert cid == str(meta["cluster_id"]) == str(rec["group_key"])
                clusters.add(cid)

                if rec["source"] == "tracesim-netbeans":
                    bid = int(meta["bug_id"])
                    assert bid not in bug_ids, f"Duplicate bug_id {bid} inside {tier}/{split}"
                    bug_ids.add(bid)
                    nb_cluster_bug_ids[cid].append(bid)
                    assert meta["has_stack_trace"] is True
                elif rec["source"] == "loghub-2k":
                    lh_templates.add((str(meta["system"]), str(meta["event_id"])))
                    assert meta["has_stack_trace"] is False
                else:
                    pytest.fail(f"Unexpected ci_clustering source: {rec['source']!r}")

            for cid, member_bids in nb_cluster_bug_ids.items():
                netbeans_anchors_by_split[split].append(min(member_bids))

            clusters_by_split[split] = clusters
            bug_ids_by_split[split] = bug_ids
            loghub_templates_by_split[split] = lh_templates

        for i, s1 in enumerate(SPLITS):
            for s2 in SPLITS[i + 1 :]:
                assert not (clusters_by_split[s1] & clusters_by_split[s2]), (
                    f"ci_clustering ({tier}): overlapping cluster_id between {s1} and {s2}"
                )
                assert not (bug_ids_by_split[s1] & bug_ids_by_split[s2]), (
                    f"ci_clustering ({tier}): overlapping bug_id between {s1} and {s2}"
                )
                assert not (loghub_templates_by_split[s1] & loghub_templates_by_split[s2]), (
                    f"ci_clustering ({tier}): overlapping LogHub (system, EventId) between {s1} and {s2}"
                )

        # Strict chronological cluster anchor separation for TraceSim NetBeans
        train_max = max(netbeans_anchors_by_split["train"])
        dev_min = min(netbeans_anchors_by_split["dev"])
        dev_max = max(netbeans_anchors_by_split["dev"])
        eval_min = min(netbeans_anchors_by_split["eval"])
        assert train_max < dev_min <= dev_max < eval_min, (
            f"ci_clustering ({tier}): chronological anchor violation: "
            f"train_max={train_max}, dev=[{dev_min}, {dev_max}], eval_min={eval_min}"
        )

    # Confirm quick tier never truncates a cluster mid-cluster
    for split in SPLITS:
        full_cluster_sizes: dict[str, int] = defaultdict(int)
        for rec in all_loaded_splits["ci_clustering"]["full"][split]:
            full_cluster_sizes[rec["group_key"]] += 1

        quick_cluster_sizes: dict[str, int] = defaultdict(int)
        for rec in all_loaded_splits["ci_clustering"]["quick"][split]:
            quick_cluster_sizes[rec["group_key"]] += 1

        for cid, q_sz in quick_cluster_sizes.items():
            assert q_sz == full_cluster_sizes[cid], (
                f"ci_clustering quick/{split} truncated cluster {cid}: {q_sz} != {full_cluster_sizes[cid]}"
            )


def test_prompt_injection_safety_leakage_and_bipia_isolation(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Prompt Injection Safety: 0 context_hash/attack_pair_id overlap, BIPIA test strictly in eval & train strictly in train/dev."""
    for tier in TIERS:
        ctx_hashes_by_split: dict[str, set[str]] = {}
        attack_pairs_by_split: dict[str, set[str]] = {}
        attack_ids_by_split: dict[str, set[str]] = {}

        for split in SPLITS:
            recs = all_loaded_splits["prompt_injection_safety"][tier][split]
            ctx_hashes: set[str] = set()
            attack_pairs: set[str] = set()
            attack_ids: set[str] = set()
            subtasks_seen: set[str] = set()
            positions_seen: set[str] = set()

            for rec in recs:
                meta = rec["metadata"]
                orig_split = meta["original_split"]
                if split == "eval":
                    assert orig_split == "test", (
                        f"BIPIA non-test record ({orig_split!r}) found in {tier}/eval"
                    )
                else:
                    assert orig_split == "train", (
                        f"BIPIA non-train record ({orig_split!r}) leaked into {tier}/{split}"
                    )

                ctx_hashes.add(str(meta["context_hash"]))
                attack_pairs.add(str(meta["attack_pair_id"]))
                attack_ids.add(str(meta["attack_id"]))
                subtasks_seen.add(str(meta["subtask"]))
                positions_seen.add(str(meta["injection_position"]))

            assert subtasks_seen == {"table", "code"}
            assert positions_seen == {"start", "middle", "end"}

            ctx_hashes_by_split[split] = ctx_hashes
            attack_pairs_by_split[split] = attack_pairs
            attack_ids_by_split[split] = attack_ids

        for i, s1 in enumerate(SPLITS):
            for s2 in SPLITS[i + 1 :]:
                assert not (ctx_hashes_by_split[s1] & ctx_hashes_by_split[s2]), (
                    f"prompt_injection_safety ({tier}): overlapping context_hash between {s1} and {s2}"
                )
                assert not (attack_pairs_by_split[s1] & attack_pairs_by_split[s2]), (
                    f"prompt_injection_safety ({tier}): overlapping attack_pair_id between {s1} and {s2}"
                )

        # Attack templates used in eval must be 100% disjoint from train & dev
        assert not (attack_ids_by_split["train"] & attack_ids_by_split["eval"])
        assert not (attack_ids_by_split["dev"] & attack_ids_by_split["eval"])


# ---------------------------------------------------------------------------
# 4. Determinism Verification (In-Memory Re-run Matches Disk Bit-for-Bit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("category", "loader_module"),
    [
        ("ci_summary", ci_summary),
        ("prompt_injection_safety", safety),
    ],
)
def test_fast_loaders_deterministic_rerun_matches_disk(
    category: str,
    loader_module: Any,
    manifest: dict[str, Any],
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Re-run fast loaders with seed=42 in-memory and assert identical IDs and SHA-256 to disk."""
    fresh = loader_module.build_category_splits(
        raw_dir=RAW_DIR,
        seed=42,
        quick_per_split=60,
    )
    manifest_sha = {
        (f["tier"], f["split"]): f["sha256"]
        for f in manifest["files"]
        if f["category"] == category
    }

    for tier, fresh_tier in (("full", fresh.full), ("quick", fresh.quick)):
        for split in SPLITS:
            disk_recs = all_loaded_splits[category][tier][split]
            fresh_recs = fresh_tier[split]

            assert [r["id"] for r in fresh_recs] == [r["id"] for r in disk_recs], (
                f"Non-deterministic record IDs for {category}/{tier}/{split}"
            )
            fresh_sha = _serialize_records_sha256(fresh_recs)
            assert fresh_sha == manifest_sha[(tier, split)], (
                f"Non-deterministic content SHA-256 for {category}/{tier}/{split}"
            )


# ---------------------------------------------------------------------------
# 5. Sealed Eval Vault Isolation & Git Ignore Hygiene
# ---------------------------------------------------------------------------


def test_manifest_contains_zero_raw_eval_substrings(
    all_loaded_splits: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> None:
    """Sample 5 unique long substrings from each eval/*_quick.jsonl and assert none appear in splits_manifest.json."""
    manifest_text = MANIFEST_PATH.read_text(encoding="utf-8")

    for category in TASK_ORDER:
        eval_quick_recs = all_loaded_splits[category]["quick"]["eval"]
        sampled_substrings: list[str] = []
        seen_substrings: set[str] = set()

        for rec in eval_quick_recs:
            raw_input = " ".join(str(rec["input"]).split())
            if len(raw_input) < 40:
                continue
            # Pick a 48-char slice from the middle/body so it is distinctive raw payload
            start = min(max(0, len(raw_input) // 4), len(raw_input) - 40)
            snippet = raw_input[start : start + 48].strip()
            if len(snippet) >= 32 and snippet not in seen_substrings:
                seen_substrings.add(snippet)
                sampled_substrings.append(snippet)
            if len(sampled_substrings) >= 5:
                break

        assert len(sampled_substrings) == 5, (
            f"Could not collect 5 distinct long eval substrings for {category}"
        )
        for snippet in sampled_substrings:
            assert snippet not in manifest_text, (
                f"SEALED VAULT BREACH: eval substring from {category} leaked into {MANIFEST_PATH}!"
            )


def test_git_ignore_hygiene_for_splits_and_manifest() -> None:
    """Verify git ignores data/splits/{train,dev,eval}/*.jsonl while tracking configs/splits_manifest.json."""
    ignored_paths = [
        "data/splits/train/ci_summary.jsonl",
        "data/splits/dev/ci_summary.jsonl",
        "data/splits/eval/ci_summary.jsonl",
    ]
    for rel_path in ignored_paths:
        proc = subprocess.run(
            ["git", "check-ignore", rel_path],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Expected {rel_path!r} to be git-ignored (exit 0), got exit {proc.returncode}"
        )

    manifest_proc = subprocess.run(
        ["git", "check-ignore", "configs/splits_manifest.json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert manifest_proc.returncode == 1, (
        f"Expected 'configs/splits_manifest.json' NOT to be git-ignored (exit 1), "
        f"got exit {manifest_proc.returncode}: {manifest_proc.stdout}"
    )
