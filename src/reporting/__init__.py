"""Reporting and human calibration utilities for DevFlow-benchmark (T-079)."""

from __future__ import annotations

CATEGORIES: tuple[str, ...] = (
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
)

CATEGORY_LABELS: dict[str, str] = {
    "ci_summary": "CI Summary",
    "project_qa": "Project Q&A",
    "task_breakdown": "Task Breakdown",
    "ci_clustering": "CI Clustering",
    "prompt_injection_safety": "Prompt Injection Safety",
}

__all__ = ["CATEGORIES", "CATEGORY_LABELS"]
