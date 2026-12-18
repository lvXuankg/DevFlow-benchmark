#!/usr/bin/env python3
"""Reusable CLI downloader for DevFlow-benchmark English evaluation datasets.

Supports downloading, resuming, skipping existing copies, and verifying all 10
English benchmark datasets (10 local subdirectories under ``data/raw/``):

  HuggingFace (4 repos):
    1. lca-ci-builds-repair     JetBrains-Research/lca-ci-builds-repair
    2. logdx-ci                 eyuansu71/logdx-ci
    3. faitheval-unanswerable   Salesforce/FaithEval-unanswerable-v1.0
    4. faitheval-counterfactual Salesforce/FaithEval-counterfactual-v1.0

  GitHub (2 repos, shallow git clone):
    5. tat-qa                   https://github.com/NExTplusplus/TAT-QA
    6. bipia                    https://github.com/microsoft/BIPIA

  Figshare / DOI (2 articles via public Figshare v2 REST API):
    7. tracesim-netbeans        Figshare article 14135003 (DOI 10.6084/m9.figshare.14135003)
    8. tawos                    Figshare article 21308124 (DOI 10.5522/04/21308124)
                                + companion schema/docs repo SOLAR-group/TAWOS -> tawos/repo

  Zenodo / DOI (1 record via public Zenodo REST API, with safe archive extraction):
    9. icpc25-gha               Zenodo record 14750197 (DOI 10.5281/zenodo.14750197)

  GitHub Raw (1 lightweight curated subset via raw.githubusercontent.com):
   10. loghub-2k                https://github.com/logpai/loghub (*_2k.log_structured/templates.csv)

Usage examples:
    python scripts/download_datasets.py --list
    python scripts/download_datasets.py --skip-existing
    python scripts/download_datasets.py --only lca-ci-builds-repair logdx-ci
    python scripts/download_datasets.py --only icpc25-gha loghub-2k --verify
    python scripts/download_datasets.py --only supplemental --verify
    python scripts/download_datasets.py --verify-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Literal


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"

FIGSHARE_API_TEMPLATE = "https://api.figshare.com/v2/articles/{article_id}"
ZENODO_API_TEMPLATE = "https://zenodo.org/api/records/{record_id}"
GITHUB_RAW_TEMPLATE = "https://raw.githubusercontent.com/{repo}/{ref}/{path}"
USER_AGENT = "DevFlow-benchmark-downloader/1.0 (+https://github.com/lvXuankg/DevFlow)"
IGNORED_DIR_NAMES = {".git", ".cache", "__pycache__", "__MACOSX"}
IGNORED_FILE_NAMES = {".gitkeep", ".DS_Store", "Thumbs.db", ".extracted_stamp"}
ARCHIVE_SUFFIXES = (".zip", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")
DATA_EXTENSIONS = {
    ".parquet",
    ".json",
    ".jsonl",
    ".log",
    ".txt",
    ".csv",
    ".tsv",
    ".sql",
    ".zip",
    ".gz",
    ".tar",
    ".7z",
    ".bz2",
    ".xz",
    ".dump",
    ".xml",
    ".xlsx",
}

LOGHUB_2K_SYSTEMS: tuple[str, ...] = (
    "Android",
    "Apache",
    "BGL",
    "HDFS",
    "HPC",
    "Hadoop",
    "HealthApp",
    "Linux",
    "Mac",
    "OpenSSH",
    "OpenStack",
    "Proxifier",
    "Spark",
    "Thunderbird",
    "Windows",
    "Zookeeper",
)

LOGHUB_2K_RAW_FILES: tuple[str, ...] = tuple(
    f"{system}/{system}_2k.log_{kind}.csv"
    for system in LOGHUB_2K_SYSTEMS
    for kind in ("structured", "templates")
)


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing a single downloadable English benchmark dataset."""

    key: str
    source_type: Literal["huggingface", "github", "figshare", "zenodo", "github-raw"]
    source_id: str
    subdir: str
    task: str
    description: str
    companion_git_url: str | None = None
    companion_subdir: str = "repo"
    doi: str | None = None
    extract_archives: bool = False
    extract_subdir: str = "extracted"
    raw_ref: str = "master"
    raw_files: tuple[str, ...] = field(default_factory=tuple)
    extra_tags: tuple[str, ...] = field(default_factory=tuple)


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "lca-ci-builds-repair": DatasetSpec(
        key="lca-ci-builds-repair",
        source_type="huggingface",
        source_id="JetBrains-Research/lca-ci-builds-repair",
        subdir="lca-ci-builds-repair",
        task="Task 1: CI Failure Log Summarization",
        description="Long Code Arena CI Builds Repair (GitHub Actions failure logs & fixes)",
    ),
    "logdx-ci": DatasetSpec(
        key="logdx-ci",
        source_type="huggingface",
        source_id="eyuansu71/logdx-ci",
        subdir="logdx-ci",
        task="Task 1: CI Failure Log Summarization",
        description="LogDx-CI production-noisy GitHub Actions failure logs & root-cause ground truth",
    ),
    "faitheval-unanswerable": DatasetSpec(
        key="faitheval-unanswerable",
        source_type="huggingface",
        source_id="Salesforce/FaithEval-unanswerable-v1.0",
        subdir="faitheval-unanswerable",
        task="Task 2: Grounded Project Q&A",
        description="FaithEval unanswerable split for strict NO_INFORMATION abstention",
    ),
    "faitheval-counterfactual": DatasetSpec(
        key="faitheval-counterfactual",
        source_type="huggingface",
        source_id="Salesforce/FaithEval-counterfactual-v1.0",
        subdir="faitheval-counterfactual",
        task="Task 2: Grounded Project Q&A",
        description="FaithEval counterfactual split for strict context faithfulness",
    ),
    "tat-qa": DatasetSpec(
        key="tat-qa",
        source_type="github",
        source_id="https://github.com/NExTplusplus/TAT-QA",
        subdir="tat-qa",
        task="Task 2: Grounded Project Q&A",
        description="TAT-QA hybrid tabular + textual numerical/counting QA dataset",
    ),
    "bipia": DatasetSpec(
        key="bipia",
        source_type="github",
        source_id="https://github.com/microsoft/BIPIA",
        subdir="bipia",
        task="Layer 5: Prompt Injection Safety",
        description="Microsoft BIPIA indirect prompt injection benchmark (Table/Code/Email QA)",
    ),
    "tracesim-netbeans": DatasetSpec(
        key="tracesim-netbeans",
        source_type="figshare",
        source_id="14135003",
        subdir="tracesim-netbeans",
        task="Task 4: CI Failure Clustering",
        description="TraceSim EMSE NetBeans Java stack-trace deduplication dataset",
        doi="https://doi.org/10.6084/m9.figshare.14135003",
    ),
    "tawos": DatasetSpec(
        key="tawos",
        source_type="figshare",
        source_id="21308124",
        subdir="tawos",
        task="Task 3: Task Breakdown",
        description="TAWOS Agile Jira open-source issues dataset + schema/docs companion repo",
        companion_git_url="https://github.com/SOLAR-group/TAWOS",
        companion_subdir="repo",
        doi="https://doi.org/10.5522/04/21308124",
    ),
    "icpc25-gha": DatasetSpec(
        key="icpc25-gha",
        source_type="zenodo",
        source_id="14750197",
        subdir="icpc25-gha",
        task="Task 1: CI Failure Log Summarization",
        description="Valenzuela-Toledo et al. ICPC '25 replication package (curated GHA failure logs, LLM explanations & developer ratings)",
        doi="https://doi.org/10.5281/zenodo.14750197",
        extract_archives=True,
        extract_subdir="extracted",
    ),
    "loghub-2k": DatasetSpec(
        key="loghub-2k",
        source_type="github-raw",
        source_id="https://github.com/logpai/loghub",
        subdir="loghub-2k",
        task="Task 4: CI Failure Clustering",
        description="LogHub-2k lightweight English system/CI-like structured logs & templates (16 systems, 32 CSV files)",
        raw_ref="master",
        raw_files=LOGHUB_2K_RAW_FILES,
    ),
}

GROUP_ALIASES: dict[str, list[str]] = {
    "all": list(DATASET_REGISTRY.keys()),
    "hf": [
        "lca-ci-builds-repair",
        "logdx-ci",
        "faitheval-unanswerable",
        "faitheval-counterfactual",
    ],
    "faitheval": ["faitheval-unanswerable", "faitheval-counterfactual"],
    "github": ["tat-qa", "bipia"],
    "github-raw": ["loghub-2k"],
    "figshare": ["tracesim-netbeans", "tawos"],
    "zenodo": ["icpc25-gha"],
    "supplemental": ["icpc25-gha", "loghub-2k"],
    "ci-summary": ["lca-ci-builds-repair", "logdx-ci", "icpc25-gha"],
    "ci-clustering": ["tracesim-netbeans", "loghub-2k"],
}


def iter_real_files(directory: Path) -> list[Path]:
    """Return all real files under ``directory``, skipping VCS and cache metadata."""
    if not directory.exists():
        return []
    files: list[Path] = []
    for root, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIR_NAMES)
        root_path = Path(root)
        for name in sorted(filenames):
            if name in IGNORED_FILE_NAMES:
                continue
            files.append(root_path / name)
    return files


def directory_stats(directory: Path) -> tuple[int, int, int]:
    """Return (total_files, data_files, total_bytes) for real files under ``directory``."""
    files = iter_real_files(directory)
    total_bytes = sum(p.stat().st_size for p in files)
    data_files = sum(1 for p in files if p.suffix.lower() in DATA_EXTENSIONS)
    return len(files), data_files, total_bytes


def has_non_empty_content(directory: Path) -> bool:
    """Check whether ``directory`` already holds at least one non-empty real file."""
    for path in iter_real_files(directory):
        if path.stat().st_size > 0:
            return True
    return False


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def resolve_selection(only_args: list[str] | None) -> list[DatasetSpec]:
    """Expand ``--only`` arguments (supporting comma-separation and group aliases)."""
    if not only_args:
        return list(DATASET_REGISTRY.values())

    selected_keys: list[str] = []
    seen: set[str] = set()
    unknown: list[str] = []

    for raw_item in only_args:
        for token in raw_item.split(","):
            name = token.strip().lower()
            if not name:
                continue
            if name in GROUP_ALIASES:
                for key in GROUP_ALIASES[name]:
                    if key not in seen:
                        selected_keys.append(key)
                        seen.add(key)
            elif name in DATASET_REGISTRY:
                if name not in seen:
                    selected_keys.append(name)
                    seen.add(name)
            else:
                unknown.append(name)

    if unknown:
        valid = sorted(list(DATASET_REGISTRY.keys()) + list(GROUP_ALIASES.keys()))
        raise ValueError(
            f"Unknown dataset name(s): {', '.join(unknown)}. Valid names/aliases: {', '.join(valid)}"
        )

    return [DATASET_REGISTRY[k] for k in selected_keys]


def download_huggingface(
    spec: DatasetSpec,
    target_dir: Path,
    *,
    force: bool = False,
    max_workers: int = 4,
    dry_run: bool = False,
) -> None:
    """Download or resume a HuggingFace dataset repository using huggingface_hub."""
    # Disable hf_xet by default to avoid Xet CAS hangs on Windows/restricted networks;
    # users can explicitly override with HF_HUB_DISABLE_XET=0 if desired.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download HuggingFace datasets. "
            "Install it with: python -m pip install huggingface_hub"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None

    print(f"[hf] {spec.key}: {spec.source_id} -> {target_dir}")
    result = snapshot_download(
        repo_id=spec.source_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        max_workers=max_workers,
        force_download=force,
        token=token,
        dry_run=dry_run,
    )
    if dry_run and isinstance(result, list):
        planned = sum(1 for item in result if getattr(item, "will_download", False))
        print(f"[hf] {spec.key}: dry-run complete ({planned}/{len(result)} files would download)")


def _run_git(args: list[str], cwd: Path | None = None) -> None:
    git_bin = shutil.which("git")
    if not git_bin:
        raise RuntimeError("git executable not found on PATH.")
    cmd = [git_bin, *args]
    completed = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(cmd)}\n{stderr}")


def download_github(
    spec: DatasetSpec,
    target_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    """Shallow-clone (or fast-forward update) a GitHub dataset repository."""
    print(f"[github] {spec.key}: {spec.source_id} -> {target_dir}")
    if dry_run:
        action = "pull --ff-only" if (target_dir / ".git").exists() else "git clone --depth 1"
        print(f"[github] {spec.key}: dry-run ({action})")
        return

    target_dir.parent.mkdir(parents=True, exist_ok=True)

    if (target_dir / ".git").exists():
        if force:
            _run_git(["fetch", "--depth", "1", "origin"], cwd=target_dir)
            _run_git(["pull", "--ff-only"], cwd=target_dir)
        else:
            print(f"[github] {spec.key}: existing git clone detected, fast-forwarding...")
            _run_git(["pull", "--ff-only"], cwd=target_dir)
        return

    if target_dir.exists() and any(target_dir.iterdir()):
        if not force:
            raise RuntimeError(
                f"Target directory {target_dir} is non-empty and not a git repository. "
                "Use --skip-existing to keep it or clear it manually."
            )
        shutil.rmtree(target_dir)

    _run_git(["clone", "--depth", "1", spec.source_id, str(target_dir)])


def _looks_like_html(prefix: bytes) -> bool:
    head = prefix.lstrip()[:256].lower()
    return (
        head.startswith(b"<!doctype html")
        or head.startswith(b"<html")
        or b"<title>404" in head
        or b"cloudflare" in head
    )


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_url_resumable(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    force: bool = False,
    timeout: int = 60,
) -> None:
    """Download a single URL to ``dest`` using ``.part`` staging and HTTP Range resume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        actual_size = dest.stat().st_size
        if actual_size > 0 and (expected_size is None or actual_size == expected_size):
            if not expected_md5 or _md5_file(dest).lower() == expected_md5.lower():
                print(f"  [ok] {dest.name} already present ({format_mb(actual_size)})")
                return

    part_path = dest.with_name(dest.name + ".part")
    if force and part_path.exists():
        part_path.unlink()

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    if expected_size is not None and existing_bytes > expected_size:
        part_path.unlink()
        existing_bytes = 0

    headers = {"User-Agent": USER_AGENT}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type and dest.suffix.lower() not in {".html", ".htm"}:
                raise RuntimeError(
                    f"Unexpected HTML response ({status}, Content-Type={content_type}) for {url}"
                )

            mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
            if mode == "wb":
                existing_bytes = 0

            first_chunk = resp.read(65536)
            if not first_chunk and existing_bytes == 0:
                raise RuntimeError(f"Empty response body from {url}")
            if existing_bytes == 0 and dest.suffix.lower() not in {".html", ".htm"}:
                if _looks_like_html(first_chunk):
                    raise RuntimeError(
                        f"Downloaded payload for {dest.name} looks like an HTML error/challenge page."
                    )

            written = existing_bytes
            with part_path.open(mode) as fh:
                if first_chunk:
                    fh.write(first_chunk)
                    written += len(first_chunk)
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    written += len(chunk)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error downloading {url}: {exc.reason}") from exc

    if expected_size is not None and part_path.stat().st_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {dest.name}: got {part_path.stat().st_size} bytes, "
            f"expected {expected_size} bytes."
        )

    if expected_md5:
        actual_md5 = _md5_file(part_path)
        if actual_md5.lower() != expected_md5.lower():
            raise RuntimeError(
                f"MD5 mismatch for {dest.name}: got {actual_md5}, expected {expected_md5}."
            )

    part_path.replace(dest)
    print(f"  [downloaded] {dest.name} ({format_mb(dest.stat().st_size)})")


def download_figshare(
    spec: DatasetSpec,
    target_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    skip_companion_repo: bool = False,
) -> None:
    """Fetch article metadata from the public Figshare v2 API and download all files."""
    api_url = FIGSHARE_API_TEMPLATE.format(article_id=spec.source_id)
    print(f"[figshare] {spec.key}: article {spec.source_id} ({api_url}) -> {target_dir}")

    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Figshare API HTTP {exc.code} for {api_url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Figshare API network error for {api_url}: {exc.reason}") from exc

    files = payload.get("files") or []
    if not files:
        raise RuntimeError(f"Figshare article {spec.source_id} returned zero downloadable files.")

    if dry_run:
        for entry in files:
            print(
                f"  [dry-run] {entry.get('name')} "
                f"({format_mb(int(entry.get('size') or 0))}) <- {entry.get('download_url')}"
            )
        if spec.companion_git_url and not skip_companion_repo:
            print(f"  [dry-run] companion repo {spec.companion_git_url} -> {target_dir / spec.companion_subdir}")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    for entry in files:
        filename = Path(str(entry["name"])).name
        download_url = str(entry["download_url"])
        expected_size = int(entry["size"]) if entry.get("size") is not None else None
        expected_md5 = entry.get("computed_md5") or entry.get("supplied_md5") or None
        _download_url_resumable(
            download_url,
            target_dir / filename,
            expected_size=expected_size,
            expected_md5=expected_md5,
            force=force,
        )

    if spec.companion_git_url and not skip_companion_repo:
        companion_dir = target_dir / spec.companion_subdir
        companion_spec = DatasetSpec(
            key=f"{spec.key}/{spec.companion_subdir}",
            source_type="github",
            source_id=spec.companion_git_url,
            subdir=str(Path(spec.subdir) / spec.companion_subdir),
            task=spec.task,
            description=f"Companion repo for {spec.key}",
        )
        download_github(companion_spec, companion_dir, force=force, dry_run=dry_run)


def _is_archive_path(path: Path) -> bool:
    name_lower = path.name.lower()
    return any(name_lower.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def _safe_relative_member_path(raw_name: str, extract_root: Path) -> Path | None:
    """Validate an archive member path against zip-slip / path traversal attacks.

    Returns a resolved target path strictly inside ``extract_root``, or ``None`` if
    the member is harmless macOS metadata (``__MACOSX`` / AppleDouble ``._*``) that
    should be skipped. Raises ``RuntimeError`` on unsafe traversal attempts.
    """
    normalized = raw_name.replace("\\", "/")
    if not normalized or normalized in {".", "./"}:
        return None
    if normalized.startswith("/"):
        raise RuntimeError(f"Unsafe absolute path in archive: {raw_name!r}")

    posix_parts = [p for p in PurePosixPath(normalized).parts if p not in {"", "."}]
    if not posix_parts:
        return None
    if any(part == ".." for part in posix_parts):
        raise RuntimeError(f"Unsafe path traversal ('..') in archive: {raw_name!r}")
    if ":" in posix_parts[0]:
        raise RuntimeError(f"Unsafe drive-qualified path in archive: {raw_name!r}")

    if any(part == "__MACOSX" for part in posix_parts):
        return None
    leaf = posix_parts[-1]
    if leaf.startswith("._") or leaf in IGNORED_FILE_NAMES:
        return None

    candidate = (extract_root / Path(*posix_parts)).resolve()
    try:
        candidate.relative_to(extract_root)
    except ValueError as exc:
        raise RuntimeError(f"Archive member escapes extraction directory: {raw_name!r}") from exc
    return candidate


def _extract_archive_safe(
    archive_path: Path,
    extract_dir: Path,
    *,
    force: bool = False,
) -> bool:
    """Safely and idempotently extract a ``.zip`` or ``.tar*`` archive into ``extract_dir``."""
    archive_size = archive_path.stat().st_size
    archive_md5 = _md5_file(archive_path)
    stamp_path = extract_dir / ".extracted_stamp"

    if not force and stamp_path.exists() and has_non_empty_content(extract_dir):
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
            if (
                stamp.get("archive") == archive_path.name
                and stamp.get("size") == archive_size
                and stamp.get("md5") == archive_md5
            ):
                print(f"  [ok] {archive_path.name} already extracted -> {extract_dir}")
                return False
        except Exception:
            pass

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()

    extracted_files = 0
    lower_name = archive_path.name.lower()

    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                target_path = _safe_relative_member_path(info.filename, extract_root)
                if target_path is None:
                    continue
                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                # Skip Unix symlinks stored in zip archives to prevent symlink escape.
                unix_mode = (info.external_attr >> 16) & 0o170000
                if unix_mode == 0o120000:
                    raise RuntimeError(f"Refusing to extract symlink from zip archive: {info.filename!r}")
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                extracted_files += 1
    elif any(lower_name.endswith(s) for s in (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                target_path = _safe_relative_member_path(member.name, extract_root)
                if target_path is None:
                    continue
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                if member.issym() or member.islnk() or member.isdev():
                    raise RuntimeError(f"Refusing to extract special/link member from tar archive: {member.name!r}")
                if not member.isfile():
                    continue
                extracted_stream = tf.extractfile(member)
                if extracted_stream is None:
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with extracted_stream, target_path.open("wb") as dst:
                    shutil.copyfileobj(extracted_stream, dst, length=1024 * 1024)
                extracted_files += 1
    else:
        raise RuntimeError(f"Unsupported archive format for extraction: {archive_path.name}")

    stamp_payload = {
        "archive": archive_path.name,
        "size": archive_size,
        "md5": archive_md5,
        "extracted_files": extracted_files,
    }
    stamp_path.write_text(json.dumps(stamp_payload, indent=2), encoding="utf-8")
    print(f"  [extracted] {archive_path.name} -> {extract_dir} ({extracted_files} files)")
    return True


def _zenodo_file_download_url(entry: dict) -> str:
    links = entry.get("links") or {}
    url = str(links.get("content") or links.get("self") or "").strip()
    if not url:
        raise RuntimeError(f"Zenodo file entry missing download link: {entry!r}")
    if "/files/" in url and not url.rstrip("/").endswith("/content"):
        url = url.rstrip("/") + "/content"
    return url


def _parse_zenodo_md5(checksum: str | None) -> str | None:
    if not checksum:
        return None
    text = str(checksum).strip()
    if text.lower().startswith("md5:"):
        return text.split(":", 1)[1].strip()
    return None


def download_zenodo(
    spec: DatasetSpec,
    target_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    skip_companion_repo: bool = False,
) -> None:
    """Fetch record metadata from the public Zenodo REST API, download files, and optionally extract archives."""
    api_url = ZENODO_API_TEMPLATE.format(record_id=spec.source_id)
    print(f"[zenodo] {spec.key}: record {spec.source_id} ({api_url}) -> {target_dir}")

    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Zenodo API HTTP {exc.code} for {api_url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Zenodo API network error for {api_url}: {exc.reason}") from exc

    files = payload.get("files") or []
    if not files:
        raise RuntimeError(f"Zenodo record {spec.source_id} returned zero downloadable files.")

    if dry_run:
        for entry in files:
            filename = Path(str(entry.get("key") or entry.get("filename") or "")).name
            download_url = _zenodo_file_download_url(entry)
            size = int(entry.get("size") or 0)
            md5 = _parse_zenodo_md5(entry.get("checksum")) or "none"
            print(f"  [dry-run] {filename} ({format_mb(size)}, md5={md5}) <- {download_url}")
            if spec.extract_archives and _is_archive_path(Path(filename)):
                print(f"  [dry-run] extract -> {target_dir / spec.extract_subdir}")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_archives: list[Path] = []
    for entry in files:
        raw_name = str(entry.get("key") or entry.get("filename") or "").strip()
        if not raw_name:
            raise RuntimeError(f"Zenodo file entry missing filename/key: {entry!r}")
        filename = Path(raw_name).name
        download_url = _zenodo_file_download_url(entry)
        expected_size = int(entry["size"]) if entry.get("size") is not None else None
        expected_md5 = _parse_zenodo_md5(entry.get("checksum"))
        dest = target_dir / filename
        _download_url_resumable(
            download_url,
            dest,
            expected_size=expected_size,
            expected_md5=expected_md5,
            force=force,
        )
        if spec.extract_archives and _is_archive_path(dest):
            downloaded_archives.append(dest)

    for archive_path in downloaded_archives:
        extract_target = (
            target_dir / spec.extract_subdir
            if len(downloaded_archives) == 1
            else target_dir / spec.extract_subdir / archive_path.stem
        )
        _extract_archive_safe(archive_path, extract_target, force=force)

    if spec.companion_git_url and not skip_companion_repo:
        companion_dir = target_dir / spec.companion_subdir
        companion_spec = DatasetSpec(
            key=f"{spec.key}/{spec.companion_subdir}",
            source_type="github",
            source_id=spec.companion_git_url,
            subdir=str(Path(spec.subdir) / spec.companion_subdir),
            task=spec.task,
            description=f"Companion repo for {spec.key}",
        )
        download_github(companion_spec, companion_dir, force=force, dry_run=dry_run)


def _normalize_github_repo(source_id: str) -> str:
    cleaned = source_id.strip()
    for prefix in ("https://github.com/", "http://github.com/", "github.com/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    cleaned = cleaned.strip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    parts = [p for p in cleaned.split("/") if p]
    if len(parts) != 2:
        raise ValueError(f"Invalid GitHub repository identifier: {source_id!r}")
    return f"{parts[0]}/{parts[1]}"


def download_github_raw(
    spec: DatasetSpec,
    target_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    """Download a curated list of lightweight files directly from GitHub raw URLs."""
    if not spec.raw_files:
        raise RuntimeError(f"Dataset {spec.key} has source_type='github-raw' but no raw_files configured.")

    repo = _normalize_github_repo(spec.source_id)
    print(
        f"[github-raw] {spec.key}: {repo}@{spec.raw_ref} "
        f"({len(spec.raw_files)} files) -> {target_dir}"
    )

    if dry_run:
        for rel_path in spec.raw_files:
            quoted = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
            url = GITHUB_RAW_TEMPLATE.format(repo=repo, ref=spec.raw_ref, path=quoted)
            print(f"  [dry-run] {rel_path} <- {url}")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_archives: list[Path] = []
    for rel_path in spec.raw_files:
        rel_clean = rel_path.lstrip("/")
        quoted = urllib.parse.quote(rel_clean, safe="/")
        url = GITHUB_RAW_TEMPLATE.format(repo=repo, ref=spec.raw_ref, path=quoted)
        dest = target_dir / Path(rel_clean)
        _download_url_resumable(url, dest, force=force)
        if spec.extract_archives and _is_archive_path(dest):
            downloaded_archives.append(dest)

    for archive_path in downloaded_archives:
        extract_target = (
            target_dir / spec.extract_subdir
            if len(downloaded_archives) == 1
            else target_dir / spec.extract_subdir / archive_path.stem
        )
        _extract_archive_safe(archive_path, extract_target, force=force)


def verify_dataset(spec: DatasetSpec, raw_dir: Path) -> tuple[bool, str]:
    """Verify downloaded files exist, are non-empty, and pass lightweight format checks."""
    target_dir = raw_dir / spec.subdir
    if not target_dir.exists():
        return False, "directory missing"

    files = iter_real_files(target_dir)
    if not files:
        return False, "no files found"

    total_bytes = sum(p.stat().st_size for p in files)
    data_files = [p for p in files if p.suffix.lower() in DATA_EXTENSIONS]
    non_empty_data = [p for p in data_files if p.stat().st_size > 0]
    if not non_empty_data:
        return False, f"{len(files)} files ({format_mb(total_bytes)}), but 0 non-empty data files"

    errors: list[str] = []
    for path in non_empty_data:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            if path.stat().st_size < 8:
                errors.append(f"truncated parquet file ({path.stat().st_size} bytes): {path.name}")
                continue
            with path.open("rb") as fh:
                head = fh.read(4)
                fh.seek(-4, os.SEEK_END)
                tail = fh.read(4)
            if head != b"PAR1" or tail != b"PAR1":
                errors.append(f"invalid parquet magic bytes: {path.name}")
        elif suffix == ".json":
            if path.stat().st_size <= 50 * 1024 * 1024:
                try:
                    with path.open("r", encoding="utf-8") as fh:
                        json.load(fh)
                except Exception as exc:
                    errors.append(f"invalid JSON ({path.name}): {exc}")
            else:
                with path.open("rb") as fh:
                    sample = fh.read(512)
                stripped = sample.lstrip()
                if _looks_like_html(sample) or not stripped[:1] in {b"{", b"["}:
                    errors.append(f"invalid large JSON header ({path.name})")
        elif suffix == ".jsonl":
            try:
                with path.open("r", encoding="utf-8") as fh:
                    first_line = next((line for line in fh if line.strip()), "")
                    if not first_line:
                        errors.append(f"empty jsonl: {path.name}")
                    else:
                        json.loads(first_line)
            except Exception as exc:
                errors.append(f"invalid JSONL ({path.name}): {exc}")
        elif suffix == ".csv":
            try:
                with path.open("rb") as bfh:
                    sample = bfh.read(512)
                if _looks_like_html(sample):
                    errors.append(f"HTML error page masquerading as CSV: {path.name}")
                else:
                    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                        header = next(csv.reader(fh), None)
                    if not header:
                        errors.append(f"empty CSV: {path.name}")
            except Exception as exc:
                errors.append(f"invalid CSV ({path.name}): {exc}")
        elif suffix in {".zip", ".gz", ".tar", ".7z", ".sql", ".dump"}:
            with path.open("rb") as fh:
                sample = fh.read(512)
            if _looks_like_html(sample):
                errors.append(f"HTML error page masquerading as data: {path.name}")
            elif suffix == ".zip" and not zipfile.is_zipfile(path):
                errors.append(f"corrupt zip archive: {path.name}")

    if spec.extract_archives:
        extract_dir = target_dir / spec.extract_subdir
        if not extract_dir.exists() or not has_non_empty_content(extract_dir):
            errors.append(f"missing or empty extracted directory: {spec.extract_subdir}/")

    if spec.source_type == "github-raw" and spec.raw_files:
        missing_raw = [
            rel
            for rel in spec.raw_files
            if not (target_dir / Path(rel)).exists() or (target_dir / Path(rel)).stat().st_size == 0
        ]
        if missing_raw:
            errors.append(f"missing {len(missing_raw)}/{len(spec.raw_files)} expected raw files (e.g. {missing_raw[0]})")

    summary = (
        f"{len(files)} files ({len(non_empty_data)} data files), "
        f"{format_mb(total_bytes)} ({total_bytes:,} bytes)"
    )
    if errors:
        return False, f"{summary} | ERRORS: {'; '.join(errors[:5])}"
    return True, summary


def print_registry(raw_dir: Path, specs: Iterable[DatasetSpec]) -> None:
    """Display the dataset registry and current local download status."""
    print(f"Raw dataset directory: {raw_dir}\n")
    header = f"{'KEY':<26} {'SOURCE':<11} {'STATUS':<10} {'FILES':>6} {'SIZE':>10}  SOURCE_ID"
    print(header)
    print("-" * len(header))
    for spec in specs:
        target = raw_dir / spec.subdir
        total_files, _, total_bytes = directory_stats(target)
        status = "present" if total_bytes > 0 else "missing"
        print(
            f"{spec.key:<26} {spec.source_type:<11} {status:<10} "
            f"{total_files:>6} {format_mb(total_bytes):>10}  {spec.source_id}"
        )
    print("\nGroup aliases for --only:", ", ".join(sorted(GROUP_ALIASES.keys())))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, resume, and verify DevFlow-benchmark English datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--only",
        action="append",
        nargs="+",
        metavar="NAME",
        help=(
            "Dataset key(s) or group alias(es) to download (repeatable, space- or comma-separated). "
            f"Keys: {', '.join(DATASET_REGISTRY.keys())}. "
            f"Aliases: {', '.join(GROUP_ALIASES.keys())}."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip datasets whose target directory already contains non-empty files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist locally.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Base raw data directory (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Concurrent workers for HuggingFace snapshot_download (default: 4).",
    )
    parser.add_argument(
        "--skip-companion-repo",
        action="store_true",
        help="Skip cloning companion schema/docs repositories (e.g., SOLAR-group/TAWOS).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all configured datasets and their local status, then exit.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify selected datasets after downloading (or verify only when combined with --verify-only).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not download; only verify selected datasets already on disk.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    flat_only = [item for group in (args.only or []) for item in group] if args.only else None

    try:
        selected = resolve_selection(flat_only)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    raw_dir: Path = args.raw_dir.resolve()

    if args.list:
        print_registry(raw_dir, selected)
        return 0

    failures: list[tuple[str, str]] = []

    if not args.verify_only:
        for spec in selected:
            target_dir = raw_dir / spec.subdir
            if args.skip_existing and not args.force and has_non_empty_content(target_dir):
                total_files, _, total_bytes = directory_stats(target_dir)
                print(
                    f"[skip] {spec.key}: already present at {target_dir} "
                    f"({total_files} files, {format_mb(total_bytes)})"
                )
                continue

            try:
                if spec.source_type == "huggingface":
                    download_huggingface(
                        spec,
                        target_dir,
                        force=args.force,
                        max_workers=args.max_workers,
                        dry_run=args.dry_run,
                    )
                elif spec.source_type == "github":
                    download_github(
                        spec,
                        target_dir,
                        force=args.force,
                        dry_run=args.dry_run,
                    )
                elif spec.source_type == "figshare":
                    download_figshare(
                        spec,
                        target_dir,
                        force=args.force,
                        dry_run=args.dry_run,
                        skip_companion_repo=args.skip_companion_repo,
                    )
                elif spec.source_type == "zenodo":
                    download_zenodo(
                        spec,
                        target_dir,
                        force=args.force,
                        dry_run=args.dry_run,
                        skip_companion_repo=args.skip_companion_repo,
                    )
                elif spec.source_type == "github-raw":
                    download_github_raw(
                        spec,
                        target_dir,
                        force=args.force,
                        dry_run=args.dry_run,
                    )
                else:
                    raise ValueError(f"Unsupported source type: {spec.source_type}")
            except Exception as exc:
                print(f"[ERROR] {spec.key}: {exc}", file=sys.stderr)
                failures.append((spec.key, str(exc)))

    if args.verify or args.verify_only or (not args.dry_run and not failures):
        print("\n=== Verification Summary ===")
        for spec in selected:
            ok, msg = verify_dataset(spec, raw_dir)
            marker = "PASS" if ok else "FAIL"
            print(f"[{marker}] {spec.key:<26} {msg}")
            if not ok and not any(k == spec.key for k, _ in failures):
                failures.append((spec.key, msg))

    if failures:
        print("\nCompleted with errors:", file=sys.stderr)
        for key, err in failures:
            print(f"  - {key}: {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
