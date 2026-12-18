"""Streaming loader for Task Breakdown (`TAWOS.sql.zip`).

Disk, Memory & Anti-Leakage Guarantees
--------------------------------------
- **Zero disk extraction:** Streams ``TAWOS.sql`` directly from
  ``data/raw/tawos/TAWOS.sql.zip`` (608 MB compressed -> 4.3 GB uncompressed)
  using ``zipfile.ZipFile`` + ``io.TextIOWrapper(..., encoding="utf-8",
  errors="replace")``. Never writes any temporary ``.sql`` file to disk.
- **Fast selective parsing:** Uses a C-accelerated unrolled MySQL ``VALUES``
  tokenizer for ``Project``, ``Issue``, and ``Issue_Link``, plus a targeted
  hierarchy regex on ``Change_Log`` (``Epic Link``, ``Epic Child``, ``Parent``,
  ``Parent Issue`` — where TAWOS stores Jira Epic/Story parent-child links since
  the ``Issue`` table has no ``Parent_ID``/``Epic_ID`` column). Skips all giant
  irrelevant tables (``Comment``, ``Affected_Version``, ``Fix_Version``,
  ``Issue_Component``, ``Sprint``, ``User``, ``Version``, and non-hierarchy
  ``Change_Log`` rows).
- **DevFlow contract alignment:** Keeps English ``Epic``/``Story`` parents with
  3 to 5 valid English child work items (``Task``, ``Sub-task``, ``Technical
  task``, ``Test Task``, plus ``Epic -> Story``), caps ``input`` to <= 4,000
  chars, and formats ``ground_truth["subtasks"]`` to satisfy DevFlow's
  ``TaskBreakdownValidator`` bounds (3..5 subtasks, title 1..100 single-line,
  description 1..500, checklist 1..6 single-line items each 1..120 chars).
- **Strict zero-leakage project split:** Splits strictly by ``project_id``
  (``group_key = f"tawos_project::{project_id}"``) across ``train`` (~70%),
  ``dev`` (~15%), and ``eval`` (~15%) with ``seed=42`` so ZERO ``project_id``s
  are shared across splits.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from src.loaders.common import (
    SPLITS,
    CategorySplitResult,
    ensure_english_text,
    group_stratified_split,
    make_record,
    sample_quick_subset,
    validate_category_result,
)

CATEGORY = "task_breakdown"

MAX_INPUT_CHARS = 4000
MAX_SUBTASK_TITLE_CHARS = 100
MAX_SUBTASK_DESC_CHARS = 500
MAX_CHECKLIST_ITEMS = 6
MAX_CHECKLIST_ITEM_CHARS = 120
MIN_SUBTASKS = 3
MAX_SUBTASKS = 5
MIN_PARENT_DESC_CHARS = 15

VALID_PARENT_TYPES = frozenset({"Epic", "Story"})
VALID_TASK_CHILD_TYPES = frozenset({"Task", "Sub-task", "Technical task", "Test Task"})

# Explicit parent -> child hierarchical link descriptors in TAWOS Issue_Link
_HIER_OUTBOUND_PARENT = frozenset(
    {
        ("Part", "incorporates"),
        ("Child-Issue", "is parent task of"),
        ("Child-Issue", "is a parent of"),
        ("Includes", "includes"),
        ("Containment", "contains"),
        ("Epic Story", "is broken down into"),
        ("Incorporates", "incorporates"),
        ("Container", "contains"),
        ("multi-level hierarchy [GANTT]", "is parent task of"),
    }
)
_HIER_INBOUND_PARENT = frozenset(
    {
        ("Detail", "is detailed by"),
        ("Children", "is parent of"),
    }
)

# Targeted C-speed regex for the 4 hierarchy fields in Change_Log:
# Columns: (ID, Field, From_Value, To_Value, From_String, To_String, Change_Type,
#           Creation_Date, Author_ID, Issue_ID)
_CL_HIER_RE = re.compile(
    r"\((\d+),'(Epic Link|Epic Child|Parent|Parent Issue)',"
    r"(?:NULL|'[^'\\]*(?:\\.[^'\\]*)*'),(?:NULL|'[^'\\]*(?:\\.[^'\\]*)*'),"
    r"(NULL|'[^'\\]*(?:\\.[^'\\]*)*'),(NULL|'[^'\\]*(?:\\.[^'\\]*)*'),"
    r"'[^']*','([^']*)',(?:\d+|NULL),(\d+|NULL)\)"
)

# Unrolled-loop MySQL VALUES tokenizer (handles \', \\, NULL, numbers, multi-row inserts).
_MYSQL_TOKEN_RE = re.compile(
    r"'([^'\\]*(?:\\.[^'\\]*)*)'|NULL|([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([(),])"
)
_MYSQL_UNESC_RE = re.compile(r"\\(.)")
_MYSQL_UNESC_MAP = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "b": "\b", "Z": "\x1a"}

_CONTROL_ALL_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTROL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_WS_RE = re.compile(r"\s+")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[-*+#•]|\d+[.)]|\[\s?[xX]?\s?\])\s+(.+)$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _unescape_cb(match: re.Match[str]) -> str:
    ch = match.group(1)
    return _MYSQL_UNESC_MAP.get(ch, ch)


def unescape_mysql_string(raw: str) -> str:
    """Decode MySQL string escape sequences (``\\'``, ``\\\\``, ``\\n``, etc.)."""
    if "\\" not in raw:
        return raw
    return _MYSQL_UNESC_RE.sub(_unescape_cb, raw)


def parse_mysql_values(
    line: str,
    wanted_cols: frozenset[int] | set[int] | None = None,
) -> Iterator[Any]:
    """Stream-tokenize tuples from a MySQL ``INSERT INTO ... VALUES (...),(...);`` line.

    When ``wanted_cols`` is provided, yields ``dict[int, str | None]`` containing
    only the requested zero-based column indices to avoid allocating unneeded
    strings. Otherwise yields ``list[str | None]`` for every column.
    """
    idx = line.find(" VALUES ")
    if idx < 0:
        return

    row: Any = None
    col = 0
    for match in _MYSQL_TOKEN_RE.finditer(line, idx + 8):
        delim = match.group(3)
        if delim:
            if delim == "(":
                row = {} if wanted_cols is not None else []
                col = 0
            elif delim == ")":
                if row is not None:
                    yield row
                row = None
            continue
        if row is None:
            continue
        if wanted_cols is None or col in wanted_cols:
            sval = match.group(1)
            val = unescape_mysql_string(sval) if sval is not None else match.group(2)
            if wanted_cols is None:
                row.append(val)
            else:
                row[col] = val
        col += 1


def _strip_sql_token(tok: str | None) -> str:
    if not tok or tok == "NULL":
        return ""
    if len(tok) >= 2 and tok[0] == "'" and tok[-1] == "'":
        return unescape_mysql_string(tok[1:-1]).strip()
    return tok.strip()


def _clean_tawos_text(raw: str | None) -> str:
    """Clean TAWOS CSV-double-quoted strings and control characters."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = _CONTROL_KEEP_WS_RE.sub("", text).strip()
    # TAWOS stores Title wrapped in "..." and Description_Text wrapped in ""...""
    while len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    text = re.sub(r'"{2,}', '"', text)
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def _clean_single_line(text: str, max_chars: int) -> str:
    """Normalize text into a DevFlow-valid single-line string within ``max_chars``."""
    cleaned = _CONTROL_ALL_RE.sub(" ", text.replace("\xa0", " "))
    cleaned = _MULTI_WS_RE.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max_chars - 3].rstrip()
    # Try to clip on a word boundary if reasonable
    last_space = clipped.rfind(" ")
    if last_space >= max_chars // 2:
        clipped = clipped[:last_space].rstrip(" ,;:-")
    return clipped + "..."


def _truncate_multiline(text: str, max_chars: int) -> str:
    """Clean multiline text and truncate cleanly to ``<= max_chars``."""
    cleaned = _CONTROL_KEEP_WS_RE.sub("", text.replace("\xa0", " ")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max_chars - 3].rstrip()
    last_space = clipped.rfind(" ")
    if last_space >= max_chars // 2:
        clipped = clipped[:last_space].rstrip(" ,;:-")
    return clipped + "..."


def _extract_checklist(title: str, description: str) -> list[str]:
    """Derive 1..6 concrete single-line checklist items (<= 120 chars each)."""
    items: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str) -> None:
        step = _clean_single_line(candidate, MAX_CHECKLIST_ITEM_CHARS)
        if not step or len(step) < 4:
            return
        key = step.lower()
        if key in seen:
            return
        seen.add(key)
        items.append(step)

    # 1. Prefer explicit markdown / Jira bullet or numbered steps in description
    for raw_line in description.splitlines():
        m = _BULLET_LINE_RE.match(raw_line)
        if m:
            _add(m.group(1))
            if len(items) >= MAX_CHECKLIST_ITEMS:
                return items

    # 2. Fall back to crisp sentences from the subtask description
    if not items:
        for seg in _SENTENCE_SPLIT_RE.split(description):
            seg = seg.strip(" -*#\t")
            if len(seg) < 8:
                continue
            _add(seg)
            if len(items) >= 3:
                break

    # 3. Guarantee at least 1 valid checklist step per DevFlow TaskBreakdownValidator
    if not items:
        fallback = _clean_single_line(
            f"Implement and verify: {title}", MAX_CHECKLIST_ITEM_CHARS
        )
        items.append(fallback or "Implement and verify subtask requirements")

    return items[:MAX_CHECKLIST_ITEMS]


def _build_subtask_dict(title: str, description: str) -> dict[str, Any]:
    norm_title = _clean_single_line(title, MAX_SUBTASK_TITLE_CHARS)
    norm_desc = _truncate_multiline(description, MAX_SUBTASK_DESC_CHARS)
    if not norm_desc:
        norm_desc = norm_title
    checklist = _extract_checklist(norm_title, description)
    return {
        "title": norm_title,
        "description": norm_desc,
        "checklist": checklist,
    }


def _find_sql_member(zf: zipfile.ZipFile) -> str:
    sql_members = [
        info.filename for info in zf.infolist() if info.filename.lower().endswith(".sql")
    ]
    if not sql_members:
        raise FileNotFoundError("No .sql member found inside TAWOS.sql.zip")
    return sql_members[0]


def _stream_tawos_archive(
    zip_path: Path,
) -> tuple[
    dict[str, tuple[str, str]],
    dict[str, tuple[str, str, str, str, str]],
    dict[str, set[str]],
    dict[str, int],
]:
    """Stream-read TAWOS.sql.zip in a single pass with zero disk extraction.

    Returns ``(projects, issues, parent_to_children, stream_counters)``:
    - ``projects``: ``{project_id_str: (project_key, project_name)}``
    - ``issues``: ``{issue_id_str: (issue_key, title, description, issue_type, project_id_str)}``
    - ``parent_to_children``: ``{parent_issue_id_str: set(child_issue_id_str)}``
    """
    projects: dict[str, tuple[str, str]] = {}
    issues: dict[str, tuple[str, str, str, str, str]] = {}
    key_to_id: dict[str, str] = {}

    child_parent_events: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    epic_child_events: dict[str, list[tuple[str, int, str, str]]] = defaultdict(list)
    issue_links_hier: list[tuple[str, str]] = []

    counters: dict[str, int] = {
        "changelog_hierarchy_events": 0,
        "issues_parsed": 0,
        "issue_links_parsed": 0,
        "issue_links_hierarchical": 0,
        "projects_parsed": 0,
    }

    # Verified column indices in TAWOS.sql `Issue` CREATE TABLE:
    # 0=ID, 2=Issue_Key, 4=Title, 5=Description, 6=Description_Text, 8=Type, 28=Project_ID
    wanted_issue_cols = frozenset({0, 2, 4, 5, 6, 8, 28})
    # Verified column indices in TAWOS.sql `Project` CREATE TABLE:
    # 0=ID, 1=Project_Key, 2=Name
    wanted_project_cols = frozenset({0, 1, 2})

    with zipfile.ZipFile(zip_path, "r") as zf:
        sql_member = _find_sql_member(zf)
        with zf.open(sql_member, "r") as raw_stream:
            text_stream = io.TextIOWrapper(
                raw_stream, encoding="utf-8", errors="replace"
            )
            for line in text_stream:
                if line.startswith("INSERT INTO `Change_Log` VALUES "):
                    for match in _CL_HIER_RE.finditer(line):
                        issue_id = match.group(6)
                        if issue_id == "NULL":
                            continue
                        counters["changelog_hierarchy_events"] += 1
                        cl_id = int(match.group(1))
                        fld = match.group(2)
                        dt = match.group(5)
                        if fld in ("Epic Link", "Parent", "Parent Issue"):
                            to_key = _strip_sql_token(match.group(4))
                            child_parent_events[issue_id].append((dt, cl_id, to_key))
                        else:
                            from_key = _strip_sql_token(match.group(3))
                            to_key = _strip_sql_token(match.group(4))
                            epic_child_events[issue_id].append(
                                (dt, cl_id, from_key, to_key)
                            )
                elif line.startswith("INSERT INTO `Issue` VALUES "):
                    for row in parse_mysql_values(line, wanted_cols=wanted_issue_cols):
                        counters["issues_parsed"] += 1
                        iid = row.get(0)
                        if not iid:
                            continue
                        ikey = (row.get(2) or "").strip()
                        title = _clean_tawos_text(row.get(4))
                        desc_txt = _clean_tawos_text(row.get(6))
                        desc_raw = _clean_tawos_text(row.get(5))
                        itype = (row.get(8) or "").strip()
                        proj_id = (row.get(28) or "").strip()
                        issues[iid] = (
                            ikey,
                            title,
                            desc_txt or desc_raw,
                            itype,
                            proj_id,
                        )
                        if ikey:
                            key_to_id[ikey] = iid
                elif line.startswith("INSERT INTO `Issue_Link` VALUES "):
                    # Columns: 0=ID, 1=Issue_ID, 2=Name, 3=Description, 4=Direction, 5=Target_Issue_ID
                    for row in parse_mysql_values(line):
                        counters["issue_links_parsed"] += 1
                        if len(row) < 6:
                            continue
                        src, name, desc, direction, tgt = (
                            row[1],
                            row[2],
                            row[3],
                            row[4],
                            row[5],
                        )
                        if not src or not tgt:
                            continue
                        if direction == "OUTBOUND" and (name, desc) in _HIER_OUTBOUND_PARENT:
                            issue_links_hier.append((src, tgt))
                            counters["issue_links_hierarchical"] += 1
                        elif direction == "INBOUND" and (name, desc) in _HIER_INBOUND_PARENT:
                            issue_links_hier.append((src, tgt))
                            counters["issue_links_hierarchical"] += 1
                elif line.startswith("INSERT INTO `Project` VALUES "):
                    for row in parse_mysql_values(line, wanted_cols=wanted_project_cols):
                        counters["projects_parsed"] += 1
                        pid = row.get(0)
                        if pid:
                            projects[pid] = (
                                (row.get(1) or pid).strip(),
                                _clean_tawos_text(row.get(2)) or (row.get(1) or pid).strip(),
                            )

    # Reconstruct final parent_id -> set(child_id) graph deterministically.
    parent_to_children: dict[str, set[str]] = defaultdict(set)

    # 1. Final Epic Link / Parent / Parent Issue state per child issue
    for child_id, events in child_parent_events.items():
        events.sort()
        final_parent_key = events[-1][2]
        if final_parent_key and final_parent_key in key_to_id:
            parent_id = key_to_id[final_parent_key]
            if parent_id != child_id:
                parent_to_children[parent_id].add(child_id)

    # 2. Final Epic Child membership per epic
    for epic_id, events in epic_child_events.items():
        events.sort()
        active_children: set[str] = set()
        for _dt, _cl_id, from_key, to_key in events:
            if to_key and to_key in key_to_id:
                active_children.add(key_to_id[to_key])
            if from_key and not to_key and from_key in key_to_id:
                active_children.discard(key_to_id[from_key])
        for child_id in active_children:
            if child_id != epic_id:
                parent_to_children[epic_id].add(child_id)

    # 3. Explicit hierarchical Issue_Link edges
    for parent_id, child_id in issue_links_hier:
        if parent_id != child_id and parent_id in issues and child_id in issues:
            parent_to_children[parent_id].add(child_id)

    return projects, issues, parent_to_children, counters


def _is_valid_child_type(parent_type: str, child_type: str) -> bool:
    if child_type in VALID_TASK_CHILD_TYPES:
        return True
    # In Jira Agile workflows (e.g., LSST DM, Hyperledger FAB), Epics decompose
    # directly into Stories as well as Tasks/Sub-tasks; Story -> Story is excluded.
    if parent_type == "Epic" and child_type == "Story":
        return True
    return False


def build_category_splits(
    raw_dir: Path,
    seed: int = 42,
    quick_per_split: int = 60,
) -> CategorySplitResult:
    """Build deterministic, zero-project-leakage full and quick splits for ``task_breakdown``."""
    raw_dir = Path(raw_dir)
    zip_path = raw_dir / "tawos" / "TAWOS.sql.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing TAWOS archive: {zip_path}")

    projects, issues, parent_to_children, stream_counters = _stream_tawos_archive(
        zip_path
    )

    records: list[dict[str, Any]] = []
    filter_counters: Counter[str] = Counter()
    seen_record_ids: set[str] = set()

    for parent_id in sorted(parent_to_children.keys(), key=lambda x: int(x)):
        if parent_id not in issues:
            continue
        parent_key, parent_title, parent_desc, parent_type, proj_id = issues[parent_id]
        if parent_type not in VALID_PARENT_TYPES:
            filter_counters["skipped_parent_type"] += 1
            continue
        if not parent_title or len(parent_desc) < MIN_PARENT_DESC_CHARS:
            filter_counters["skipped_empty_parent"] += 1
            continue
        if not ensure_english_text(f"{parent_title}\n{parent_desc}"):
            filter_counters["skipped_non_english_parent"] += 1
            continue
        if not proj_id or proj_id not in projects:
            filter_counters["skipped_missing_project"] += 1
            continue

        valid_children: list[tuple[str, str, str, str, str]] = []
        for child_id in sorted(parent_to_children[parent_id], key=lambda x: int(x)):
            if child_id not in issues:
                continue
            ckey, ctitle, cdesc, ctype, cproj_id = issues[child_id]
            if cproj_id != proj_id:
                continue
            if not _is_valid_child_type(parent_type, ctype):
                continue
            if not ctitle or not cdesc:
                continue
            if not ensure_english_text(f"{ctitle}\n{cdesc}"):
                continue
            valid_children.append((child_id, ckey, ctitle, cdesc, ctype))

        if not (MIN_SUBTASKS <= len(valid_children) <= MAX_SUBTASKS):
            filter_counters["skipped_subtask_count_out_of_range"] += 1
            continue

        proj_key, proj_name = projects[proj_id]
        combined_input = _truncate_multiline(
            f"{parent_title}\n\n{parent_desc}", MAX_INPUT_CHARS
        )
        if not combined_input:
            continue

        subtasks = [
            _build_subtask_dict(ctitle, cdesc)
            for _cid, _ckey, ctitle, cdesc, _ctype in valid_children
        ]
        ref_keys = [
            ckey or f"ISSUE-{cid}" for cid, ckey, _ct, _cd, _ctype in valid_children
        ]
        child_type_counts = Counter(ctype for _cid, _ckey, _ct, _cd, ctype in valid_children)

        rec_id = f"tawos::{parent_key}" if parent_key else f"tawos::issue_{parent_id}"
        if rec_id in seen_record_ids:
            rec_id = f"{rec_id}::{parent_id}"
        seen_record_ids.add(rec_id)

        records.append(
            make_record(
                record_id=rec_id,
                category=CATEGORY,
                split="train",  # overwritten by group_stratified_split
                source="tawos",
                group_key=f"tawos_project::{proj_id}",
                input_text=combined_input,
                context=None,
                ground_truth={
                    "subtasks": subtasks,
                    "reference_issue_keys": ref_keys,
                },
                metadata={
                    "project_id": int(proj_id),
                    "project_key": proj_key,
                    "project_name": proj_name,
                    "parent_issue_id": int(parent_id),
                    "parent_issue_key": parent_key,
                    "parent_type": parent_type,
                    "subtask_count": len(subtasks),
                    "child_types": sorted(child_type_counts.keys()),
                    "child_type_counts": dict(child_type_counts),
                    "input_chars": len(combined_input),
                },
            )
        )

    # Split strictly by project_id (~70% train / ~15% dev / ~15% eval)
    full = group_stratified_split(
        records,
        group_fn=lambda r: r["group_key"],
        stratify_fn=None,
        ratios=(0.70, 0.15, 0.15),
        seed=seed,
    )

    # Verify ZERO project_id overlap across splits explicitly
    split_project_ids: dict[str, set[int]] = {}
    for split in SPLITS:
        split_project_ids[split] = {r["metadata"]["project_id"] for r in full[split]}
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1 :]:
            overlap = split_project_ids[s1] & split_project_ids[s2]
            if overlap:
                raise ValueError(
                    f"TAWOS project_id leakage between {s1} and {s2}: {sorted(overlap)}"
                )

    # Sample quick subsets strictly within each isolated split (preserving project diversity)
    quick: dict[str, list[dict[str, Any]]] = {}
    for split_idx, split in enumerate(SPLITS):
        quick[split] = sample_quick_subset(
            full[split],
            target_size=quick_per_split,
            stratify_fn=lambda r: r["metadata"]["project_key"],
            group_fn=None,
            seed=seed + (split_idx + 1) * 1009,
        )

    # Aggregate stats ONLY (never raw eval inputs or subtask text)
    split_project_dist: dict[str, dict[str, int]] = {}
    split_parent_types: dict[str, dict[str, int]] = {}
    split_subtask_dist: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_project_dist[split] = dict(
            sorted(
                Counter(r["metadata"]["project_key"] for r in full[split]).items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )
        split_parent_types[split] = dict(
            Counter(r["metadata"]["parent_type"] for r in full[split])
        )
        split_subtask_dist[split] = {
            str(k): v
            for k, v in sorted(
                Counter(r["metadata"]["subtask_count"] for r in full[split]).items()
            )
        }

    stats: dict[str, Any] = {
        "seed": seed,
        "quick_per_split_target": quick_per_split,
        "stream_counters": stream_counters,
        "filter_counters": dict(filter_counters),
        "kept_records": len(records),
        "total_projects_covered": len({r["metadata"]["project_id"] for r in records}),
        "split_counts": {s: len(full[s]) for s in SPLITS},
        "quick_counts": {s: len(quick[s]) for s in SPLITS},
        "split_project_counts": {s: len(split_project_ids[s]) for s in SPLITS},
        "split_project_distribution": split_project_dist,
        "split_parent_types": split_parent_types,
        "split_subtask_count_distribution": split_subtask_dist,
    }

    result = CategorySplitResult(
        category=CATEGORY,
        full=full,
        quick=quick,
        stats=stats,
    )
    stats["validation"] = validate_category_result(result)
    return result
