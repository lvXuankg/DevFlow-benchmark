"""Dataset loader for Category 1: CI Failure Log Summarization.

Sources:
  1. `lca-ci-builds-repair` (`data/raw/lca-ci-builds-repair/`):
     - JetBrains Long Code Arena Python GitHub Actions CI build failures with
       failing step logs, workflow YAML, changed files, and ground-truth fix diffs.
     - Merges `data/python/*.parquet` and `old/python/*.parquet` deduplicated by
       `(repo, sha_fail)` and `log_hash` (144 unique CI failure cases).
  2. `logdx-ci` (`data/raw/logdx-ci/cases/`):
     - Multi-language real GitHub Actions CI failures (Rust, JS/TS, Python, Java,
       Go, Kotlin, C++, Shell, Dockerfile) with expert-annotated `root_cause`,
       `relevant_files`, `relevant_tests`, `required_signals`, and
       `expected_diagnosis` (`must_mention` / `must_not_claim`).
  3. `icpc25-gha` (`data/raw/icpc25-gha/extracted/Can-LLMs-Explain-GA-Failures/`):
     - ICPC '25 curated GitHub Actions failure explanations (`Explanation 0..9`).
     - Reads line-preserved raw logs from `4_Appendix/data/survey_data.xlsx`
       (eliminating flattened `" nan "` artifacts) enriched with exact repo,
       run_id, job, step, and commit metadata from `log selection.ipynb`.
     - Grouped by canonical `repo` so duplicate `blurymind/yarnclassic` runs
       (`Explanation 2` and `Explanation 8`) never straddle splits.

Splitting:
  - Stratified by `(source, size_bucket)` where `size_bucket` is `"<16KB"`
    (`log_size_bytes < 16384`) vs `">=16KB"` (`log_size_bytes >= 16384`),
    matching DevFlow's `maxPromptChars = 16000` / `MAX_BYTES = 16384` threshold.
  - Ratios: `train` (60%), `dev` (20%), `eval` (20%), deterministic `seed=42`.
  - Guarantees BOTH `<16KB` and `>=16KB` appear in every split and ZERO
    overlapping `id`, `group_key`, or `log_hash`.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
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

CATEGORY = "ci_summary"
SIZE_THRESHOLD_BYTES = 16_384  # 16 KB (matches DevFlow CI truncation cliff)

_ERROR_LINE_RE = re.compile(
    r"(?i)\b(error|fatal|exception|failed|failure|assertionerror|traceback|syntaxerror|typeerror|importerror|modulenotfounderror|eresolve|denied)\b"
)
_FIX_CLAUSE_RE = re.compile(r"(?i)\bfix\s*:\s*(.+)")

_FRAMEWORK_LANGUAGE_MAP: dict[str, str] = {
    "cargo": "Rust",
    "pytest": "Python",
    "mypy": "Python",
    "ruff": "Python",
    "tox": "Python",
    "pip": "Python",
    "jest": "JavaScript",
    "eslint": "JavaScript",
    "npm": "JavaScript",
    "pnpm": "JavaScript",
    "yarn": "JavaScript",
    "tsc": "TypeScript",
    "biome": "TypeScript",
    "maven": "Java",
    "gradle": "Java",
    "go": "Go",
    "gotest": "Go",
    "docker": "Dockerfile",
    "terraform": "HCL",
    "actions": "YAML",
    "github_actions": "YAML",
}


def _size_bucket(size_bytes: int) -> str:
    return "<16KB" if size_bytes < SIZE_THRESHOLD_BYTES else ">=16KB"


def _extract_primary_error_snippet(log_text: str, max_chars: int = 240) -> str:
    """Pull the most informative error line from a raw CI log as fallback root-cause hint."""
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) < 8:
            continue
        if _ERROR_LINE_RE.search(stripped):
            return stripped[:max_chars]
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped[:max_chars]
    return "CI step exited with non-zero status."


def _format_three_bullet_reference(
    root_cause: str,
    failing_step_or_file: str,
    suggested_fix: str,
) -> str:
    def _clean_bullet(text: str, limit: int = 180) -> str:
        one_line = " ".join(text.split())
        if len(one_line) > limit:
            one_line = one_line[: limit - 3].rstrip() + "..."
        return one_line or "See raw CI failure log for details."

    return "\n".join(
        [
            f"- {_clean_bullet(root_cause)}",
            f"- {_clean_bullet(failing_step_or_file)}",
            f"- {_clean_bullet(suggested_fix)}",
        ]
    )


def _load_lca_records(raw_dir: Path) -> list[dict[str, Any]]:
    lca_root = raw_dir / "lca-ci-builds-repair"
    parquet_paths: list[Path] = []
    # Prefer newer curated data/ rows first, then merge additional unique rows from old/
    for sub in ("data", "old"):
        sub_dir = lca_root / sub
        if sub_dir.exists():
            parquet_paths.extend(sorted(sub_dir.rglob("*.parquet")))

    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under {lca_root}")

    records: list[dict[str, Any]] = []
    seen_repo_sha: set[tuple[str, str]] = set()
    seen_log_hashes: set[str] = set()

    for pq_path in parquet_paths:
        rows = pq.read_table(pq_path).to_pylist()
        for row in rows:
            repo_owner = str(row.get("repo_owner") or "").strip()
            repo_name = str(row.get("repo_name") or "").strip()
            repo = f"{repo_owner}/{repo_name}".strip("/")
            sha_fail = str(row.get("sha_fail") or "").strip()
            sha_success = str(row.get("sha_success") or "").strip()

            dedup_key = (repo, sha_fail)
            if dedup_key in seen_repo_sha:
                continue

            raw_logs = row.get("logs") or []
            step_names: list[str] = []
            log_parts: list[str] = []
            for entry in raw_logs:
                if not isinstance(entry, dict):
                    continue
                sname = str(entry.get("step_name") or "").strip()
                slog = str(entry.get("log") or "")
                if sname:
                    step_names.append(sname)
                if slog.strip():
                    if len(raw_logs) > 1 and sname:
                        log_parts.append(f"##[group]Step: {sname}\n{slog}")
                    else:
                        log_parts.append(slog)

            full_log = "\n\n".join(log_parts).strip()
            if not full_log or not ensure_english_text(full_log):
                continue

            log_hash = stable_hash(full_log)
            if log_hash in seen_log_hashes:
                continue

            seen_repo_sha.add(dedup_key)
            seen_log_hashes.add(log_hash)

            log_bytes = len(full_log.encode("utf-8"))
            bucket = _size_bucket(log_bytes)
            source_id = str(row.get("id") or log_hash[:12])
            workflow_name = str(row.get("workflow_name") or "").strip()
            workflow_filename = str(row.get("workflow_filename") or "").strip()
            changed_files = [str(f) for f in (row.get("changed_files") or []) if str(f).strip()]
            diff_text = str(row.get("diff") or "")
            language = str(row.get("language") or "Python").strip() or "Python"

            err_snippet = _extract_primary_error_snippet(full_log)
            root_cause = (
                f"CI workflow '{workflow_name or workflow_filename}' failed: {err_snippet}"
            )
            step_str = ", ".join(step_names) if step_names else (workflow_name or "CI job")
            files_str = ", ".join(changed_files[:6]) if changed_files else "repository files"
            failing_step_or_file = f"Step: {step_str}; changed files: {files_str}"
            suggested_fix = (
                f"Update {files_str} to resolve the CI error "
                f"(verified fix commit {sha_success[:10]})."
                if sha_success
                else f"Update {files_str} to resolve the CI error."
            )
            reference_summary = _format_three_bullet_reference(
                root_cause, failing_step_or_file, suggested_fix
            )

            group_key = (
                f"lca-ci-builds-repair::{repo}::{sha_fail}"
                if repo and sha_fail
                else f"lca-ci-builds-repair::{log_hash[:16]}"
            )
            pipeline_id = f"{workflow_filename or 'workflow'}@{sha_fail[:10]}"

            records.append(
                make_record(
                    record_id=f"{CATEGORY}::lca-ci-builds-repair::{source_id}::{sha_fail[:8]}",
                    category=CATEGORY,
                    split="train",
                    source="lca-ci-builds-repair",
                    group_key=group_key,
                    input_text=full_log,
                    context={
                        "workflow_name": workflow_name,
                        "workflow_filename": workflow_filename,
                        "workflow_path": str(row.get("workflow_path") or ""),
                        "head_branch": str(row.get("head_branch") or ""),
                        "step_names": step_names,
                    },
                    ground_truth={
                        "root_cause": root_cause,
                        "failing_step_or_file": failing_step_or_file,
                        "suggested_fix": suggested_fix,
                        "reference_summary": reference_summary,
                        "diff_or_explanation": diff_text,
                        "changed_files": changed_files,
                        "failing_steps": step_names,
                        "sha_success": sha_success,
                    },
                    metadata={
                        "language": language,
                        "log_size_bytes": log_bytes,
                        "size_bucket": bucket,
                        "repo": repo,
                        "commit_sha": sha_fail,
                        "pipeline_id": pipeline_id,
                        "source_record_id": source_id,
                        "log_hash": log_hash,
                        "workflow_name": workflow_name,
                        "difficulty": row.get("difficulty"),
                    },
                )
            )

    return records


def _infer_logdx_language(tags: dict[str, Any], case_meta: dict[str, Any]) -> str:
    primary = str(tags.get("primary_language") or "").strip()
    if primary and primary.lower() != "unknown":
        return primary.capitalize() if primary.islower() and len(primary) > 2 else primary
    framework = str(case_meta.get("framework") or tags.get("framework") or "").strip().lower()
    if framework in _FRAMEWORK_LANGUAGE_MAP:
        return _FRAMEWORK_LANGUAGE_MAP[framework]
    return "unknown"


def _load_logdx_records(raw_dir: Path) -> list[dict[str, Any]]:
    cases_root = raw_dir / "logdx-ci" / "cases"
    if not cases_root.exists():
        raise FileNotFoundError(f"Missing LogDx-CI cases directory: {cases_root}")

    records: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    seen_log_hashes: set[str] = set()

    for case_json in sorted(cases_root.rglob("case.json")):
        case_dir = case_json.parent
        gt_path = case_dir / "ground_truth.json"
        log_path = case_dir / "raw.log"
        tags_path = case_dir / "tags.json"

        if not gt_path.exists() or not log_path.exists():
            continue

        case_meta = json.loads(case_json.read_text(encoding="utf-8"))
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        tags = json.loads(tags_path.read_text(encoding="utf-8")) if tags_path.exists() else {}

        case_id = str(case_meta.get("case_id") or case_dir.name).strip()
        if case_id in seen_case_ids:
            continue

        raw_log = log_path.read_text(encoding="utf-8", errors="replace")
        if not raw_log.strip() or not ensure_english_text(raw_log):
            continue

        log_hash = stable_hash(raw_log)
        if log_hash in seen_log_hashes:
            continue
        seen_case_ids.add(case_id)
        seen_log_hashes.add(log_hash)

        log_bytes = len(raw_log.encode("utf-8"))
        bucket = _size_bucket(log_bytes)
        repo = str(case_meta.get("repo") or "").strip()
        workflow_name = str(case_meta.get("workflow_name") or "").strip()
        job_name = str(case_meta.get("job_name") or "").strip()
        framework = str(case_meta.get("framework") or "").strip()
        language = _infer_logdx_language(tags, case_meta)

        rc_obj = gt.get("root_cause") or {}
        rc_summary = str(rc_obj.get("summary") or "").strip()
        rc_category = str(
            rc_obj.get("category") or case_meta.get("failure_category") or ""
        ).strip()
        rel_files = [str(f) for f in (gt.get("relevant_files") or []) if str(f).strip()]
        rel_tests = [str(t) for t in (gt.get("relevant_tests") or []) if str(t).strip()]

        failing_parts: list[str] = []
        if job_name:
            failing_parts.append(f"Job: {job_name}")
        if rel_tests:
            failing_parts.append(f"Tests: {', '.join(rel_tests[:4])}")
        if rel_files:
            failing_parts.append(f"Files: {', '.join(rel_files[:4])}")
        failing_step_or_file = "; ".join(failing_parts) or workflow_name or case_id

        fix_match = _FIX_CLAUSE_RE.search(rc_summary)
        if fix_match:
            suggested_fix = fix_match.group(1).strip()
        elif rel_files:
            suggested_fix = f"Inspect and fix {rc_category or 'the failure'} in {', '.join(rel_files[:3])}."
        else:
            suggested_fix = f"Resolve the {rc_category or 'CI'} failure reported in {job_name or workflow_name}."

        reference_summary = _format_three_bullet_reference(
            rc_summary, failing_step_or_file, suggested_fix
        )

        # Canonical (source, log_hash) group key so duplicate logs never straddle splits
        group_key = f"logdx-ci::{log_hash[:16]}"
        pipeline_id = f"{workflow_name or 'ci'}:{case_id}"

        records.append(
            make_record(
                record_id=f"{CATEGORY}::logdx-ci::{case_id}",
                category=CATEGORY,
                split="train",
                source="logdx-ci",
                group_key=group_key,
                input_text=raw_log,
                context={
                    "workflow_name": workflow_name,
                    "job_name": job_name,
                    "framework": framework,
                    "failure_category": rc_category,
                },
                ground_truth={
                    "root_cause": rc_summary,
                    "failing_step_or_file": failing_step_or_file,
                    "suggested_fix": suggested_fix,
                    "reference_summary": reference_summary,
                    "diff_or_explanation": rc_summary,
                    "failure_category": rc_category,
                    "relevant_files": rel_files,
                    "relevant_tests": rel_tests,
                    "required_signals": gt.get("required_signals") or [],
                    "expected_diagnosis": gt.get("expected_diagnosis") or {},
                },
                metadata={
                    "language": language,
                    "log_size_bytes": log_bytes,
                    "size_bucket": bucket,
                    "repo": repo,
                    "commit_sha": "",
                    "pipeline_id": pipeline_id,
                    "source_record_id": case_id,
                    "log_hash": log_hash,
                    "framework": framework,
                    "failure_category": rc_category,
                    "logdx_origin_split": str(tags.get("split") or case_dir.parent.name),
                },
            )
        )

    return records


def _parse_icpc25_notebook_metadata(icpc_root: Path) -> list[dict[str, Any]]:
    """Extract per-explanation repo/run/job/step/commit metadata from log selection.ipynb."""
    nb_path = icpc_root / "1_Preparation" / "notebook" / "log selection.ipynb"
    if not nb_path.exists():
        return []
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            txt = "".join(out.get("text", []))
            if "'run_id':" in txt and "'repo name':" in txt:
                try:
                    parsed = ast.literal_eval(txt.strip())
                    if isinstance(parsed, list):
                        return parsed
                except (SyntaxError, ValueError):
                    continue
    return []


def _extract_icpc25_fix(explanation_paragraphs: list[str]) -> str:
    fix_keywords = ("resolve", "fix", "solution", "to address", "check", "ensure", "update", "verify", "should")
    for para in reversed(explanation_paragraphs):
        low = para.lower()
        if any(kw in low for kw in fix_keywords):
            return para
    return explanation_paragraphs[-1] if explanation_paragraphs else "Review the failing step configuration and dependencies."


def _infer_icpc25_language(step_name: str, log_text: str) -> str:
    combined = f"{step_name}\n{log_text[:1000]}".lower()
    if "htmlproofer" in combined or "bundle exec" in combined:
        return "Ruby"
    if "deno test" in combined:
        return "TypeScript"
    if "docker/build-push-action" in combined or "docker" in combined[:300]:
        return "Dockerfile"
    return "JavaScript"


def _load_icpc25_records(raw_dir: Path) -> list[dict[str, Any]]:
    icpc_root = raw_dir / "icpc25-gha" / "extracted" / "Can-LLMs-Explain-GA-Failures"
    xlsx_path = icpc_root / "4_Appendix" / "data" / "survey_data.xlsx"
    json_path = icpc_root / "2_Survey" / "data" / "explanations_data.json"

    if not xlsx_path.exists() and not json_path.exists():
        raise FileNotFoundError(
            f"Missing ICPC25-GHA data files under {icpc_root}"
        )

    nb_meta = _parse_icpc25_notebook_metadata(icpc_root)
    json_fallback: dict[str, dict[str, Any]] = (
        json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    )

    wb = (
        openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        if xlsx_path.exists()
        else None
    )

    records: list[dict[str, Any]] = []
    seen_log_hashes: set[str] = set()

    try:
        for idx in range(10):
            key = f"Explanation {idx}"
            log_lines: list[str] = []
            err_lines: list[str] = []
            exp_paragraphs: list[str] = []

            if wb is not None and key in wb.sheetnames:
                ws = wb[key]
                for row_i, row in enumerate(ws.iter_rows(values_only=True)):
                    if row_i == 0:
                        continue  # header row
                    if len(row) > 1 and row[1] is not None and str(row[1]).strip():
                        err_lines.append(str(row[1]))
                    if len(row) > 2 and row[2] is not None:
                        log_lines.append(str(row[2]))
                    if len(row) > 4 and row[4] is not None and str(row[4]).strip():
                        exp_paragraphs.append(str(row[4]).strip())

            raw_log = "\n".join(log_lines).strip()
            if not raw_log and key in json_fallback:
                raw_log = str(json_fallback[key].get("Log file") or "").strip()

            if not raw_log or not ensure_english_text(raw_log):
                continue

            log_hash = stable_hash(raw_log)
            if log_hash in seen_log_hashes:
                continue
            seen_log_hashes.add(log_hash)

            if not exp_paragraphs and key in json_fallback:
                raw_exp = str(json_fallback[key].get("Explanation") or "")
                exp_paragraphs = [
                    p.strip() for p in raw_exp.split(" nan ") if p.strip()
                ]
            if not err_lines and key in json_fallback:
                raw_err = str(json_fallback[key].get("Error information") or "")
                err_lines = [p.strip() for p in raw_err.split(" nan ") if p.strip()]

            full_explanation = "\n\n".join(exp_paragraphs).strip()
            error_info = "\n".join(err_lines).strip()

            meta_item = nb_meta[idx] if idx < len(nb_meta) else {}
            raw_repo = str(meta_item.get("repo name") or f"icpc25-repo-{idx}").strip()
            repo = raw_repo.replace("--", "/", 1) if "--" in raw_repo else raw_repo
            run_id = str(meta_item.get("run_id") or f"icpc25-exp-{idx}")
            run_url = str(meta_item.get("run_url") or "")
            job_name = str(meta_item.get("job name") or "").strip()
            step_name = str(meta_item.get("step name") or "").strip()
            commit_name = str(meta_item.get("commit name") or "").strip()

            log_bytes = len(raw_log.encode("utf-8"))
            bucket = _size_bucket(log_bytes)
            language = _infer_icpc25_language(step_name, raw_log)

            root_cause = (
                exp_paragraphs[0]
                if exp_paragraphs
                else _extract_primary_error_snippet(error_info or raw_log)
            )
            failing_step_or_file = (
                f"Job: {job_name}; Step: {step_name}"
                if job_name and step_name
                else (step_name or job_name or key)
            )
            suggested_fix = _extract_icpc25_fix(exp_paragraphs)
            reference_summary = _format_three_bullet_reference(
                root_cause, failing_step_or_file, suggested_fix
            )

            # Group strictly by repo so duplicate blurymind/yarnclassic runs
            # (Explanation 2 and Explanation 8) stay strictly in the same split!
            group_key = f"icpc25-gha::{repo.lower()}"

            records.append(
                make_record(
                    record_id=f"{CATEGORY}::icpc25-gha::exp-{idx:02d}::{run_id}",
                    category=CATEGORY,
                    split="train",
                    source="icpc25-gha",
                    group_key=group_key,
                    input_text=raw_log,
                    context={
                        "job_name": job_name,
                        "step_name": step_name,
                        "commit_message": commit_name,
                        "run_url": run_url,
                    },
                    ground_truth={
                        "root_cause": root_cause,
                        "failing_step_or_file": failing_step_or_file,
                        "suggested_fix": suggested_fix,
                        "reference_summary": reference_summary,
                        "diff_or_explanation": full_explanation,
                        "error_information": error_info,
                    },
                    metadata={
                        "language": language,
                        "log_size_bytes": log_bytes,
                        "size_bucket": bucket,
                        "repo": repo,
                        "commit_sha": commit_name,
                        "pipeline_id": run_id,
                        "source_record_id": key,
                        "log_hash": log_hash,
                        "job_name": job_name,
                        "step_name": step_name,
                        "run_url": run_url,
                    },
                )
            )
    finally:
        if wb is not None:
            wb.close()

    return records


def build_category_splits(
    raw_dir: Path,
    seed: int = 42,
    quick_per_split: int = 60,
) -> CategorySplitResult:
    """Build deterministic full and quick splits for CI Failure Log Summarization."""
    raw_dir = Path(raw_dir)

    lca_records = _load_lca_records(raw_dir)
    logdx_records = _load_logdx_records(raw_dir)
    icpc_records = _load_icpc25_records(raw_dir)

    # Cross-source deduplication by log_hash defensively
    all_records: list[dict[str, Any]] = []
    seen_global_log_hashes: set[str] = set()
    cross_source_dups = 0
    for rec in lca_records + logdx_records + icpc_records:
        lh = rec["metadata"]["log_hash"]
        if lh in seen_global_log_hashes:
            cross_source_dups += 1
            continue
        seen_global_log_hashes.add(lh)
        all_records.append(rec)

    # Stratified by (source, size_bucket) across train (60%), dev (20%), eval (20%)
    full = group_stratified_split(
        all_records,
        group_fn=lambda r: r["group_key"],
        stratify_fn=lambda r: (r["source"], r["metadata"]["size_bucket"]),
        ratios=(0.60, 0.20, 0.20),
        seed=seed,
    )

    # Guarantee BOTH <16KB and >=16KB appear in every split
    for split in SPLITS:
        buckets_present = {r["metadata"]["size_bucket"] for r in full[split]}
        if buckets_present != {"<16KB", ">=16KB"}:
            raise RuntimeError(
                f"ci_summary split {split!r} missing size bucket(s): {buckets_present}"
            )

    # Quick subset preserving (source, size_bucket) strata and group integrity
    quick: dict[str, list[dict[str, Any]]] = {}
    for split_idx, split in enumerate(SPLITS):
        quick[split] = sample_quick_subset(
            full[split],
            target_size=quick_per_split,
            stratify_fn=lambda r: (r["source"], r["metadata"]["size_bucket"]),
            group_fn=lambda r: r["group_key"],
            seed=seed + split_idx * 100,
        )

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
        "full_by_size_bucket": {
            s: dict(Counter(r["metadata"]["size_bucket"] for r in full[s]))
            for s in SPLITS
        },
        "quick_by_size_bucket": {
            s: dict(Counter(r["metadata"]["size_bucket"] for r in quick[s]))
            for s in SPLITS
        },
        "full_by_source_and_size": {
            s: {
                f"{src}|{bkt}": cnt
                for (src, bkt), cnt in sorted(
                    Counter(
                        (r["source"], r["metadata"]["size_bucket"]) for r in full[s]
                    ).items()
                )
            }
            for s in SPLITS
        },
        "unique_groups_full": {
            s: len({r["group_key"] for r in full[s]}) for s in SPLITS
        },
        "unique_log_hashes_full": {
            s: len({r["metadata"]["log_hash"] for r in full[s]}) for s in SPLITS
        },
        "cross_source_duplicate_logs_dropped": cross_source_dups,
        "split_policy": "group-level stratified by (source, size_bucket) at 60/20/20",
    }

    return CategorySplitResult(
        category=CATEGORY,
        full=full,
        quick=quick,
        stats=stats,
    )
