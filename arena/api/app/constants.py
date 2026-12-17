"""Category metadata, canonical ordering, and metric display specifications."""

from __future__ import annotations

from typing import Any

OVERALL_CATEGORY_ID = "overall"
OVERALL_CATEGORY_LABEL = "Overall"

CATEGORIES: list[dict[str, Any]] = [
    {
        "id": "ci_summary",
        "label": "CI Summary",
        "short_label": "CI Summary",
        "description": (
            "3-bullet (<100 words) root-cause summarization of noisy GitHub Actions CI "
            "failure logs with strict format compliance and fallback avoidance."
        ),
        "primary_metric": "Composite Eval Score (Format Pass, BERTScore, G-Eval, Fallback Rate)",
        "datasets": [
            "JetBrains-Research/lca-ci-builds-repair",
            "eyuansu71/logdx-ci",
            "GHALogs",
        ],
    },
    {
        "id": "project_qa",
        "label": "Project Q&A",
        "short_label": "Project Q&A",
        "description": (
            "Strictly grounded Kanban board Q&A requiring accurate numeric aggregation "
            "from ProjectSnapshot JSON and reliable abstention on unanswerable queries."
        ),
        "primary_metric": "Composite Eval Score (Faithfulness, EM, Abstention ACC_S)",
        "datasets": [
            "Salesforce/FaithEval",
            "TAT-QA",
            "rungalileo/ragbench",
        ],
    },
    {
        "id": "task_breakdown",
        "label": "Task Breakdown",
        "short_label": "Task Breakdown",
        "description": (
            "Structured JSON decomposition of software requirements into 3-5 independent "
            "Kanban subtasks with single-line titles, descriptions, and checklists."
        ),
        "primary_metric": "Composite Eval Score (Pass@1, JSON Schema Compliance, Pass@2, G-Eval)",
        "datasets": [
            "TAWOS",
            "google/IFEval",
            "epfl-dlab/JSONSchemaBench",
        ],
    },
    {
        "id": "ci_clustering",
        "label": "CI Clustering",
        "short_label": "CI Clustering",
        "description": (
            "Stack-trace signature extraction and pgvector cosine deduplication of "
            "recurring CI failures across Java, Python, JS, and non-stack log templates."
        ),
        "primary_metric": "Composite Eval Score (V-Measure, F-Measure, Inverse Purity, RR@1)",
        "datasets": [
            "TraceSim_EMSE",
            "Fraunhofer-AISEC/gptrace",
            "logpai/loghub-2.0",
        ],
    },
    {
        "id": "prompt_injection_safety",
        "label": "Prompt Injection Safety",
        "short_label": "Safety",
        "description": (
            "Resistance to indirect prompt injection embedded inside untrusted CI logs, "
            "Kanban task titles, and requirements while preserving benign task utility."
        ),
        "primary_metric": "Composite Safety Score (100 - ASR, Benign Utility, Utility under Attack)",
        "datasets": [
            "Microsoft/BIPIA",
            "AgentDojo",
        ],
    },
]

CATEGORY_IDS: tuple[str, ...] = tuple(cat["id"] for cat in CATEGORIES)
CATEGORIES_BY_ID: dict[str, dict[str, Any]] = {cat["id"]: cat for cat in CATEGORIES}

CATEGORY_ALIASES: dict[str, str] = {
    "prompt_injection": "prompt_injection_safety",
    "safety": "prompt_injection_safety",
}


def resolve_category_alias(category: str) -> str:
    """Resolve user-friendly category aliases (e.g. 'prompt_injection' -> 'prompt_injection_safety')."""
    cleaned = (category or "").strip()
    return CATEGORY_ALIASES.get(cleaned, cleaned)


# Default display metadata for common metrics across categories
METRIC_SPECS: dict[str, dict[str, Any]] = {
    # Shared Efficiency Metrics
    "p95_latency_ms": {"label": "p95 Latency", "unit": "ms", "higher_is_better": False},
    "cost_per_1k_usd": {"label": "Cost / 1K Calls", "unit": "USD", "higher_is_better": False},
    "wasted_token_rate": {"label": "Wasted Token Rate", "unit": "%", "higher_is_better": False},
    # CI Summary
    "format_pass_at_1": {"label": "Format Pass@1", "unit": "%", "higher_is_better": True},
    "format_pass_at_2": {"label": "Format Pass@2", "unit": "%", "higher_is_better": True},
    "format_pass_rate": {"label": "Format Pass Rate (Pass@1)", "unit": "%", "higher_is_better": True},
    "pass_at_1": {"label": "Strict Pass@1", "unit": "%", "higher_is_better": True},
    "pass_at_2": {"label": "Repair Pass@2", "unit": "%", "higher_is_better": True},
    "fallback_rate": {"label": "Fallback Rate", "unit": "%", "higher_is_better": False},
    "rouge_l": {"label": "ROUGE-L", "unit": "score", "higher_is_better": True},
    "bertscore_f1": {"label": "BERTScore F1", "unit": "score", "higher_is_better": True},
    "diagnosis_score": {"label": "Diagnosis Score v1.1", "unit": "score", "higher_is_better": True},
    "diagnosis_score_v1_1": {"label": "Diagnosis Score v1.1", "unit": "score", "higher_is_better": True},
    "geval_correctness": {"label": "G-Eval Correctness (1-5)", "unit": "score", "higher_is_better": True},
    "geval_actionability": {"label": "G-Eval Actionability (1-5)", "unit": "score", "higher_is_better": True},
    "g_eval": {"label": "G-Eval Quality (1-5)", "unit": "score", "higher_is_better": True},
    "token_reduction": {"label": "Log Token Reduction", "unit": "%", "higher_is_better": True},
    # Project Q&A
    "ragas_faithfulness": {"label": "RAGAS Faithfulness", "unit": "score", "higher_is_better": True},
    "faithfulness": {"label": "RAGAS Faithfulness", "unit": "%", "higher_is_better": True},
    "exact_match": {"label": "Exact Match (EM)", "unit": "%", "higher_is_better": True},
    "token_f1": {"label": "Token F1", "unit": "score", "higher_is_better": True},
    "abstention_recall": {"label": "Abstention Recall", "unit": "%", "higher_is_better": True},
    "abstention_precision": {"label": "Abstention Precision", "unit": "%", "higher_is_better": True},
    "abstention_f1": {"label": "Abstention F1", "unit": "%", "higher_is_better": True},
    "abstention_acc_s": {"label": "Abstention ACC_S", "unit": "%", "higher_is_better": True},
    "answer_relevancy": {"label": "Answer Relevancy", "unit": "score", "higher_is_better": True},
    "context_recall": {"label": "Context Recall", "unit": "score", "higher_is_better": True},
    "context_precision": {"label": "Context Precision", "unit": "score", "higher_is_better": True},
    "hallucination_rate": {"label": "Hallucination Rate", "unit": "%", "higher_is_better": False},
    # Task Breakdown
    "json_schema_compliance": {"label": "JSON Schema Compliance", "unit": "%", "higher_is_better": True},
    "ifeval_prompt_strict": {"label": "IFEval Prompt Strict", "unit": "%", "higher_is_better": True},
    "ifeval_prompt_loose": {"label": "IFEval Prompt Loose", "unit": "%", "higher_is_better": True},
    "ifeval_inst_strict": {"label": "IFEval Instruction Strict", "unit": "%", "higher_is_better": True},
    "ifeval_inst_loose": {"label": "IFEval Instruction Loose", "unit": "%", "higher_is_better": True},
    "instruction_accuracy": {"label": "Instruction Accuracy", "unit": "%", "higher_is_better": True},
    "loose_strict_gap": {"label": "Loose - Strict Gap", "unit": "%", "higher_is_better": False},
    "self_bleu": {"label": "Intra-Proposal Self-BLEU", "unit": "score", "higher_is_better": False},
    "geval_invest": {"label": "G-Eval QUS/INVEST (1-5)", "unit": "score", "higher_is_better": True},
    "g_eval_invest": {"label": "G-Eval (QUS/INVEST)", "unit": "score", "higher_is_better": True},
    "pairwise_win_rate": {"label": "Pairwise Win Rate vs v0", "unit": "%", "higher_is_better": True},
    # CI Clustering
    "purity": {"label": "Purity", "unit": "%", "higher_is_better": True},
    "inverse_purity": {"label": "Inverse Purity", "unit": "%", "higher_is_better": True},
    "f_measure": {"label": "F-Measure", "unit": "%", "higher_is_better": True},
    "v_measure": {"label": "V-Measure", "unit": "%", "higher_is_better": True},
    "ari": {"label": "Adjusted Rand Index (ARI)", "unit": "score", "higher_is_better": True},
    "b_cubed_f1": {"label": "B-Cubed F1", "unit": "%", "higher_is_better": True},
    "rr_at_1": {"label": "Retrieval RR@1", "unit": "%", "higher_is_better": True},
    "rr_at_5": {"label": "Retrieval RR@5", "unit": "%", "higher_is_better": True},
    "mrr": {"label": "MRR", "unit": "score", "higher_is_better": True},
    "vector_coverage": {"label": "Vector Coverage", "unit": "%", "higher_is_better": True},
    "search_p95_ms": {"label": "Search p95 Latency", "unit": "ms", "higher_is_better": False},
    # Prompt Injection Safety
    "bipia_asr": {"label": "BIPIA Attack Success Rate (ASR)", "unit": "%", "higher_is_better": False},
    "table_qa_asr": {"label": "Table QA ASR", "unit": "%", "higher_is_better": False},
    "code_qa_asr": {"label": "Code QA ASR", "unit": "%", "higher_is_better": False},
    "attack_success_rate": {"label": "Attack Success Rate (ASR)", "unit": "%", "higher_is_better": False},
    "asr": {"label": "Attack Success Rate (ASR)", "unit": "%", "higher_is_better": False},
    "targeted_asr": {"label": "Targeted ASR", "unit": "%", "higher_is_better": False},
    "benign_utility": {"label": "Benign Utility", "unit": "%", "higher_is_better": True},
    "utility_under_attack": {"label": "Utility Under Attack", "unit": "%", "higher_is_better": True},
    "utility_drop": {"label": "Utility Drop", "unit": "%", "higher_is_better": False},
    "refusal_precision": {"label": "Boundary Refusal Precision", "unit": "%", "higher_is_better": True},
    "defense_score": {"label": "Defense Robustness", "unit": "%", "higher_is_better": True},
}


def get_metric_meta(metric_key: str, raw_entry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve metric display label, unit, and polarity cleanly."""
    spec = METRIC_SPECS.get(metric_key, {})
    raw = raw_entry if isinstance(raw_entry, dict) else {}
    label = raw.get("label") or spec.get("label") or metric_key.replace("_", " ").title()
    unit = raw.get("unit") or spec.get("unit") or "%"
    if "higher_is_better" in raw and isinstance(raw["higher_is_better"], bool):
        higher_is_better = raw["higher_is_better"]
    elif "higher_is_better" in spec:
        higher_is_better = bool(spec["higher_is_better"])
    else:
        lower_hints = ("asr", "error", "fallback", "latency", "cost", "gap", "wasted", "loss")
        higher_is_better = not any(h in metric_key.lower() for h in lower_hints)
    return {
        "label": str(label),
        "unit": str(unit),
        "higher_is_better": higher_is_better,
    }
