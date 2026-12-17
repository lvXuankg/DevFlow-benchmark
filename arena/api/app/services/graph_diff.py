"""Pure functions for structured Architecture Graph, Model Config, Prompt, and Code diffs."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any


def _normalize_graph(graph: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(graph, dict):
        return [], []
    nodes = [n for n in graph.get("nodes", []) if isinstance(n, dict) and n.get("id")]
    edges = [e for e in graph.get("edges", []) if isinstance(e, dict) and e.get("source") and e.get("target")]
    return nodes, edges


def _edge_signature(edge: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(edge.get("source", "")),
        str(edge.get("target", "")),
        str(edge.get("label") or ""),
        str(edge.get("condition") or ""),
    )


def _diff_node_fields(node_a: dict[str, Any], node_b: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare semantic fields of two nodes with the same ID (ignoring pure layout position)."""
    changes: list[dict[str, Any]] = []
    for field in ("label", "type", "description"):
        val_a = node_a.get(field)
        val_b = node_b.get(field)
        if val_a != val_b:
            changes.append({"field": field, "before": val_a, "after": val_b})

    cfg_a = node_a.get("config") if isinstance(node_a.get("config"), dict) else {}
    cfg_b = node_b.get("config") if isinstance(node_b.get("config"), dict) else {}
    all_cfg_keys = sorted(set(cfg_a.keys()) | set(cfg_b.keys()))
    for key in all_cfg_keys:
        val_a = cfg_a.get(key)
        val_b = cfg_b.get(key)
        if val_a != val_b:
            changes.append({"field": f"config.{key}", "before": val_a, "after": val_b})

    return changes


def compute_architecture_diff(
    graph_a: dict[str, Any] | None,
    graph_b: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute structured node & edge diff transforming graph_a -> graph_b."""
    nodes_a, edges_a = _normalize_graph(graph_a)
    nodes_b, edges_b = _normalize_graph(graph_b)

    map_a = {str(n["id"]): n for n in nodes_a}
    map_b = {str(n["id"]): n for n in nodes_b}

    added_nodes = [map_b[nid] for nid in map_b if nid not in map_a]
    removed_nodes = [map_a[nid] for nid in map_a if nid not in map_b]

    modified_nodes: list[dict[str, Any]] = []
    for nid, node_b in map_b.items():
        if nid not in map_a:
            continue
        node_a = map_a[nid]
        changes = _diff_node_fields(node_a, node_b)
        if changes:
            modified_nodes.append(
                {
                    "id": nid,
                    "label": node_b.get("label", nid),
                    "type": node_b.get("type", ""),
                    "before": node_a,
                    "after": node_b,
                    "changes": changes,
                }
            )

    edge_map_a = {_edge_signature(e): e for e in edges_a}
    edge_map_b = {_edge_signature(e): e for e in edges_b}

    added_edges = [edge_map_b[sig] for sig in edge_map_b if sig not in edge_map_a]
    removed_edges = [edge_map_a[sig] for sig in edge_map_a if sig not in edge_map_b]

    return {
        "added_nodes": added_nodes,
        "removed_nodes": removed_nodes,
        "modified_nodes": modified_nodes,
        "added_edges": added_edges,
        "removed_edges": removed_edges,
    }


def compute_config_diff(
    config_a: dict[str, Any] | None,
    config_b: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Compute field-by-field diff between two model_config dicts."""
    a = config_a if isinstance(config_a, dict) else {}
    b = config_b if isinstance(config_b, dict) else {}

    canonical = [
        "provider",
        "model",
        "base_url",
        "reasoning_effort",
        "temperature",
        "max_tokens",
    ]
    extra_top_keys = sorted(
        (set(a.keys()) | set(b.keys())) - set(canonical) - {"extra"}
    )

    items: list[dict[str, Any]] = []
    for field in [*canonical, *extra_top_keys]:
        val_a = a.get(field)
        val_b = b.get(field)
        items.append(
            {
                "field": field,
                "a_value": val_a,
                "b_value": val_b,
                "changed": val_a != val_b,
            }
        )

    extra_a = a.get("extra") if isinstance(a.get("extra"), dict) else {}
    extra_b = b.get("extra") if isinstance(b.get("extra"), dict) else {}
    for key in sorted(set(extra_a.keys()) | set(extra_b.keys())):
        val_a = extra_a.get(key)
        val_b = extra_b.get(key)
        items.append(
            {
                "field": f"extra.{key}",
                "a_value": val_a,
                "b_value": val_b,
                "changed": val_a != val_b,
            }
        )

    return items


def compute_prompt_diff(
    prompts_a: dict[str, Any] | None,
    prompts_b: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute structured diff between two prompt dicts."""
    a = prompts_a if isinstance(prompts_a, dict) else {}
    b = prompts_b if isinstance(prompts_b, dict) else {}

    sys_a = a.get("system") or ""
    sys_b = b.get("system") or ""
    usr_a = a.get("user_template") or ""
    usr_b = b.get("user_template") or ""
    fs_a = a.get("few_shot") or []
    fs_b = b.get("few_shot") or []

    return {
        "system_changed": sys_a != sys_b,
        "user_template_changed": usr_a != usr_b,
        "few_shot_changed": fs_a != fs_b,
        "system_a": sys_a,
        "system_b": sys_b,
        "user_template_a": usr_a,
        "user_template_b": usr_b,
    }


def compute_diff_vs_parent(
    parent_submission: dict[str, Any] | None,
    child_submission: dict[str, Any],
) -> dict[str, Any]:
    """Build architecture_diff_vs_parent payload for GET /api/submissions/{id}."""
    if parent_submission is None:
        return {
            "has_parent": False,
            "added_nodes": [],
            "removed_nodes": [],
            "modified_nodes": [],
            "added_edges": [],
            "removed_edges": [],
            "config_changes": [],
            "prompt_changed": False,
        }

    arch_diff = compute_architecture_diff(
        parent_submission.get("architecture_graph"),
        child_submission.get("architecture_graph"),
    )
    cfg_diff = compute_config_diff(
        parent_submission.get("model_config"),
        child_submission.get("model_config"),
    )
    prompt_diff = compute_prompt_diff(
        parent_submission.get("prompts"),
        child_submission.get("prompts"),
    )

    return {
        "has_parent": True,
        **arch_diff,
        "config_changes": [item for item in cfg_diff if item["changed"]],
        "prompt_changed": bool(
            prompt_diff["system_changed"]
            or prompt_diff["user_template_changed"]
            or prompt_diff["few_shot_changed"]
        ),
    }


def _find_submissions_root() -> Path | None:
    """Locate the read-only submissions/ root directory across Docker (/app) and host runs."""
    if Path("/.dockerenv").exists() and Path("/app/submissions").is_dir():
        return Path("/app/submissions").resolve()
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "submissions"
        if candidate.is_dir() and (parent / "src").is_dir():
            return candidate.resolve()
    if Path("/app/submissions").is_dir():
        return Path("/app/submissions").resolve()
    return None


def _safe_read_submission_file(submission_dir: str, filename: str) -> str | None:
    """Safely read a file inside submissions/<subdir> blocking all traversal attempts."""
    raw = (submission_dir or "").strip()
    if not raw or "\x00" in raw:
        return None
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        return None
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        return None
    if parts and parts[0] == "submissions":
        parts = parts[1:]
    if not parts:
        return None
    root = _find_submissions_root()
    if root is None:
        return None
    target = (root.joinpath(*parts) / filename).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    if not target.is_file():
        return None
    try:
        return target.read_text(encoding="utf-8")
    except OSError:
        return None


def resolve_pipeline_source(submission: dict[str, Any] | None) -> tuple[str | None, str]:
    """Return (pipeline_path, pipeline_source) for any submission, including baseline_v0 fallback."""
    if not isinstance(submission, dict):
        return None, ""

    snap = submission.get("code_snapshot") if isinstance(submission.get("code_snapshot"), dict) else {}
    sub_dir = snap.get("submission_dir") if isinstance(snap.get("submission_dir"), str) else None
    path_hint = (
        snap.get("pipeline_path")
        or snap.get("python_plugin")
        or snap.get("plugin")
        or (f"{sub_dir.replace(chr(92), '/').rstrip('/')}/pipeline.py" if sub_dir else None)
    )
    resolved_path = str(path_hint) if path_hint else None

    inline_source = snap.get("pipeline_source")
    if isinstance(inline_source, str) and inline_source:
        return resolved_path, inline_source

    is_v0 = (
        bool(submission.get("is_baseline"))
        or str(submission.get("version_tag") or "").strip().lower() == "v0"
        or "baseline_v0" in str(resolved_path or "").lower()
    )
    if is_v0:
        v0_source = _safe_read_submission_file("submissions/baseline_v0", "plugin.py")
        if v0_source is not None:
            return resolved_path or "submissions/baseline_v0/plugin.py", v0_source

    if sub_dir:
        disk_source = _safe_read_submission_file(sub_dir, "pipeline.py")
        if disk_source is not None:
            return resolved_path or f"{sub_dir.replace(chr(92), '/').rstrip('/')}/pipeline.py", disk_source

    return resolved_path, ""


def _count_unified_diff_lines(diff_lines: list[str]) -> tuple[int, int]:
    added = sum(1 for line in diff_lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_lines if line.startswith("-") and not line.startswith("---"))
    return added, removed


def compute_pipeline_diff(
    sub_a: dict[str, Any] | None,
    sub_b: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute unified diff between pipeline Python sources of submission A and submission B."""
    a_path, a_source = resolve_pipeline_source(sub_a)
    b_path, b_source = resolve_pipeline_source(sub_b)

    slug_a = str((sub_a or {}).get("slug") or "submission_a")
    slug_b = str((sub_b or {}).get("slug") or "submission_b")
    from_label = a_path or f"{slug_a}/pipeline.py"
    to_label = b_path or f"{slug_b}/pipeline.py"

    changed = a_source != b_source
    if changed:
        diff_lines = list(
            difflib.unified_diff(
                a_source.splitlines(),
                b_source.splitlines(),
                fromfile=from_label,
                tofile=to_label,
                lineterm="",
                n=3,
            )
        )
    else:
        diff_lines = []

    added_lines, removed_lines = _count_unified_diff_lines(diff_lines)
    return {
        "changed": changed,
        "a_path": a_path,
        "b_path": b_path,
        "a_source": a_source,
        "b_source": b_source,
        "unified_diff": "\n".join(diff_lines),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
    }


def _canonical_architecture_dict(sub: dict[str, Any] | None) -> dict[str, Any]:
    s = sub if isinstance(sub, dict) else {}
    return {
        "agent_name": s.get("agent_name"),
        "version_tag": s.get("version_tag"),
        "category": s.get("category"),
        "model_config": s.get("model_config") if isinstance(s.get("model_config"), dict) else {},
        "prompts": s.get("prompts") if isinstance(s.get("prompts"), dict) else {},
        "output_schema": s.get("output_schema"),
        "architecture_graph": s.get("architecture_graph")
        if isinstance(s.get("architecture_graph"), dict)
        else {"nodes": [], "edges": []},
    }


def compute_architecture_json_diff(
    sub_a: dict[str, Any] | None,
    sub_b: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute canonical pretty-printed architecture.json unified diff between two submissions."""
    a_json = json.dumps(
        _canonical_architecture_dict(sub_a),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    )
    b_json = json.dumps(
        _canonical_architecture_dict(sub_b),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    )

    slug_a = str((sub_a or {}).get("slug") or "submission_a")
    slug_b = str((sub_b or {}).get("slug") or "submission_b")

    changed = a_json != b_json
    if changed:
        diff_lines = list(
            difflib.unified_diff(
                a_json.splitlines(),
                b_json.splitlines(),
                fromfile=f"{slug_a}/architecture.json",
                tofile=f"{slug_b}/architecture.json",
                lineterm="",
                n=3,
            )
        )
    else:
        diff_lines = []

    added_lines, removed_lines = _count_unified_diff_lines(diff_lines)
    return {
        "changed": changed,
        "a_json": a_json,
        "b_json": b_json,
        "unified_diff": "\n".join(diff_lines),
        "added_lines": added_lines,
        "removed_lines": removed_lines,
    }
