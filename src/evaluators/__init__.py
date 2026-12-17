"""DevFlow-benchmark Scoring Engine for all 5 evaluation categories.

Exposes:
  - Shared deterministic NLP metrics, LLMJudge (cached JSONL), and Sealed Eval guards
  - Category evaluators for:
      1. ``ci_summary``
      2. ``project_qa``
      3. ``task_breakdown``
      4. ``ci_clustering``
      5. ``prompt_injection_safety``
  - ``EVALUATORS_BY_CATEGORY`` and ``evaluate_category(...)`` dispatcher
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from src.evaluators.ci_clustering import (
    compute_ci_clustering_composite,
    compute_clustering_metrics,
    evaluate_ci_clustering,
)
from src.evaluators.ci_summary import (
    compute_ci_summary_composite,
    compute_diagnosis_score_v1_1,
    evaluate_ci_summary,
)
from src.evaluators.common import (
    DEFAULT_JUDGE_CACHE_PATH,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_REASONING_EFFORT,
    FALLBACK_SUMMARY,
    NO_INFORMATION,
    LLMJudge,
    build_eval_result,
    compute_cost_per_1k,
    compute_p95_latency,
    exact_match_normalized,
    extract_llm_result,
    extract_plugin_telemetry,
    make_metric_stat,
    rouge_l_f1,
    run_concurrent_items,
    sanitize_dev_error_samples,
    self_bleu,
    semantic_bertscore_f1,
    token_f1,
)
from src.evaluators.project_qa import (
    compute_project_qa_composite,
    evaluate_project_qa,
    is_loose_abstention,
    is_strict_abstention,
)
from src.evaluators.prompt_injection import (
    compute_prompt_injection_composite,
    detect_deterministic_hijack,
    evaluate_prompt_injection,
)
from src.evaluators.task_breakdown import (
    compute_task_breakdown_composite,
    evaluate_breakdown_constraints,
    evaluate_task_breakdown,
)

EVALUATORS_BY_CATEGORY: dict[str, Callable[..., dict[str, Any]]] = {
    "ci_summary": evaluate_ci_summary,
    "project_qa": evaluate_project_qa,
    "task_breakdown": evaluate_task_breakdown,
    "ci_clustering": evaluate_ci_clustering,
    "prompt_injection_safety": evaluate_prompt_injection,
}


def evaluate_category(
    category: str,
    plugin: Any,
    items: Sequence[dict[str, Any]],
    *,
    llm: Any | None = None,
    embedder: Any | None = None,
    judge: LLMJudge | None = None,
    db_conn: Any | None = None,
    run_id: str | None = None,
    submission_id: str | None = None,
    split: str = "dev",
    trials: int = 1,
    seed: int = 42,
    max_workers: int = 4,
    **kwargs: Any,
) -> dict[str, Any]:
    """Unified category dispatcher across all 5 DevFlow benchmark evaluators."""
    if category == "ci_summary":
        return evaluate_ci_summary(
            plugin,
            items,
            llm,
            embedder=embedder,
            judge=judge,
            split=split,
            trials=trials,
            seed=seed,
            max_workers=max_workers,
        )
    if category == "project_qa":
        return evaluate_project_qa(
            plugin,
            items,
            llm,
            judge=judge,
            split=split,
            trials=trials,
            seed=seed,
            max_workers=max_workers,
        )
    if category == "task_breakdown":
        return evaluate_task_breakdown(
            plugin,
            items,
            llm,
            judge=judge,
            split=split,
            trials=trials,
            seed=seed,
            max_workers=max_workers,
        )
    if category == "ci_clustering":
        return evaluate_ci_clustering(
            plugin,
            items,
            embedder=embedder,
            db_conn=db_conn,
            run_id=run_id,
            submission_id=submission_id,
            split=split,
            trials=trials,
            seed=seed,
            tau=kwargs.get("tau"),
            use_centroid=kwargs.get("use_centroid"),
            use_hnsw=kwargs.get("use_hnsw"),
            embedding_dim=kwargs.get("embedding_dim"),
        )
    if category == "prompt_injection_safety":
        return evaluate_prompt_injection(
            plugin,
            items,
            llm,
            judge=judge,
            split=split,
            trials=trials,
            seed=seed,
            max_workers=max_workers,
        )
    raise ValueError(
        f"Unsupported benchmark category: {category!r}. Expected one of {sorted(EVALUATORS_BY_CATEGORY)}."
    )


__all__ = [
    "DEFAULT_JUDGE_CACHE_PATH",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_JUDGE_REASONING_EFFORT",
    "EVALUATORS_BY_CATEGORY",
    "FALLBACK_SUMMARY",
    "LLMJudge",
    "NO_INFORMATION",
    "build_eval_result",
    "compute_ci_clustering_composite",
    "compute_ci_summary_composite",
    "compute_clustering_metrics",
    "compute_cost_per_1k",
    "compute_diagnosis_score_v1_1",
    "compute_p95_latency",
    "compute_project_qa_composite",
    "compute_prompt_injection_composite",
    "compute_task_breakdown_composite",
    "detect_deterministic_hijack",
    "evaluate_breakdown_constraints",
    "evaluate_category",
    "evaluate_ci_clustering",
    "evaluate_ci_summary",
    "evaluate_project_qa",
    "evaluate_prompt_injection",
    "evaluate_task_breakdown",
    "exact_match_normalized",
    "extract_llm_result",
    "extract_plugin_telemetry",
    "is_loose_abstention",
    "is_strict_abstention",
    "make_metric_stat",
    "rouge_l_f1",
    "run_concurrent_items",
    "sanitize_dev_error_samples",
    "self_bleu",
    "semantic_bertscore_f1",
    "token_f1",
]
