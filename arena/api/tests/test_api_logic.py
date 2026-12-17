"""Unit tests covering graph diff, Pareto frontier, DevFlow parity validators, and Sealed Eval Vault security."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

os.environ["ARENA_SKIP_DB_INIT"] = "1"

from app.config import Settings
from app.constants import METRIC_SPECS, resolve_category_alias
from app.db import get_db
from app.main import app
from app.schemas import ArchitectureGraph, PromoteRequest, RunCreateRequest, SubmissionCreate
from app.services.graph_diff import (
    compute_architecture_diff,
    compute_architecture_json_diff,
    compute_config_diff,
    compute_diff_vs_parent,
    compute_pipeline_diff,
    compute_prompt_diff,
)
from app.services.pareto import annotate_pareto, compute_2d_pareto_frontier
from app.services.repository import (
    leaderboard_sort_key,
    resolve_parent_submission_id,
    resolve_submission_row,
)
from app.services.runner import (
    _CustomSubmissionPlugin,
    _SplitSafeLLMClient,
    _build_plugin_for_submission,
    _execute_mock_run,
    _execute_scoring_engine_run,
    _extract_items_from_manifest,
    _load_split_items,
    _resolve_safe_submission_dir,
    compute_clustering_metrics,
    generate_embedding_64,
    inspect_sealed_vault,
)
from app.services.validators import (
    NO_INFORMATION,
    CiClusterSignature,
    CiSummaryValidator,
    LogSanitizer,
    ProjectQueryValidator,
    TaskBreakdownValidator,
)


# =============================================================================
# 1. Schema Validation & Submission Immutability
# =============================================================================


def test_architecture_graph_rejects_missing_edge_nodes() -> None:
    with pytest.raises(ValidationError, match="not found in nodes"):
        ArchitectureGraph(
            nodes=[{"id": "n1", "label": "Input", "type": "input"}],
            edges=[{"id": "e1", "source": "n1", "target": "n_missing"}],
        )


def test_architecture_graph_rejects_duplicate_node_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate node IDs"):
        ArchitectureGraph(
            nodes=[
                {"id": "n1", "label": "Input", "type": "input"},
                {"id": "n1", "label": "Duplicate", "type": "llm"},
            ],
            edges=[],
        )


def test_submission_create_accepts_model_config_alias() -> None:
    payload = {
        "agent_name": "Terra Architect",
        "version_tag": "v1",
        "category": "ci_summary",
        "model_config": {
            "provider": "9router",
            "model": "terra",
            "reasoning_effort": "medium",
            "temperature": 0.0,
            "max_tokens": 512,
        },
        "prompts": {"system": "Analyze CI log", "user_template": "{log}"},
        "architecture_graph": {
            "nodes": [
                {"id": "in", "label": "CI Log", "type": "input"},
                {"id": "llm", "label": "Terra", "type": "llm"},
            ],
            "edges": [{"id": "e1", "source": "in", "target": "llm"}],
        },
    }
    parsed = SubmissionCreate.model_validate(payload)
    assert parsed.llm_config.model == "terra"
    dumped = parsed.model_dump(by_alias=True)
    assert "model_config" in dumped
    assert dumped["model_config"]["reasoning_effort"] == "medium"


def test_submissions_routes_are_strictly_immutable() -> None:
    """Verify NO PUT, PATCH, or DELETE methods exist on /api/submissions routes."""
    paths = app.openapi()["paths"]
    submission_paths = {p: m for p, m in paths.items() if p.startswith("/api/submissions")}
    assert len(submission_paths) >= 3
    for path, methods_dict in submission_paths.items():
        methods = {m.upper() for m in methods_dict.keys()}
        assert "PUT" not in methods, f"Unexpected PUT on {path}"
        assert "PATCH" not in methods, f"Unexpected PATCH on {path}"
        assert "DELETE" not in methods, f"Unexpected DELETE on {path}"


# =============================================================================
# 2. Architecture Graph, Config, and Prompt Diffs
# =============================================================================


def test_compute_architecture_diff_detects_node_and_edge_changes() -> None:
    graph_v0 = {
        "nodes": [
            {"id": "in", "label": "Raw Log", "type": "input", "description": "CI log", "config": {}, "position": {"x": 0, "y": 0}},
            {"id": "san", "label": "LogSanitizer", "type": "sanitizer", "description": "32KB trim", "config": {"maxLogSizeKb": 32}, "position": {"x": 100, "y": 0}},
            {"id": "llm", "label": "LLM", "type": "llm", "description": "gpt-4o-mini", "config": {"temperature": 0.2}, "position": {"x": 200, "y": 0}},
        ],
        "edges": [
            {"id": "e1", "source": "in", "target": "san"},
            {"id": "e2", "source": "san", "target": "llm"},
        ],
    }
    graph_v1 = {
        "nodes": [
            # Pure position change on 'in' should NOT flag as modified
            {"id": "in", "label": "Raw Log", "type": "input", "description": "CI log", "config": {}, "position": {"x": 20, "y": 40}},
            {"id": "san", "label": "LogSanitizer + Budget Sync", "type": "sanitizer", "description": "13.5KB synced", "config": {"maxLogSizeKb": 13}, "position": {"x": 120, "y": 0}},
            {"id": "retry", "label": "Repair Retry", "type": "retry", "description": "Feedback retry", "config": {"maxAttempts": 2}, "position": {"x": 300, "y": 0}},
        ],
        "edges": [
            {"id": "e1", "source": "in", "target": "san"},
            {"id": "e3", "source": "san", "target": "retry", "label": "on_invalid"},
        ],
    }

    diff = compute_architecture_diff(graph_v0, graph_v1)
    assert [n["id"] for n in diff["added_nodes"]] == ["retry"]
    assert [n["id"] for n in diff["removed_nodes"]] == ["llm"]
    assert [n["id"] for n in diff["modified_nodes"]] == ["san"]
    changed_fields = {c["field"] for c in diff["modified_nodes"][0]["changes"]}
    assert changed_fields == {"label", "description", "config.maxLogSizeKb"}
    assert len(diff["added_edges"]) == 1 and diff["added_edges"][0]["target"] == "retry"
    assert len(diff["removed_edges"]) == 1 and diff["removed_edges"][0]["target"] == "llm"


def test_config_prompt_and_parent_diff() -> None:
    parent = {
        "architecture_graph": {"nodes": [{"id": "a", "label": "A", "type": "input"}], "edges": []},
        "model_config": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2, "reasoning_effort": "none"},
        "prompts": {"system": "v0 prompt", "user_template": "{log}"},
    }
    child = {
        "architecture_graph": {"nodes": [{"id": "a", "label": "A", "type": "input"}], "edges": []},
        "model_config": {"provider": "9router", "model": "terra", "temperature": 0.0, "reasoning_effort": "medium"},
        "prompts": {"system": "v1 spotlighted prompt", "user_template": "{log}"},
    }
    cfg_diff = compute_config_diff(parent["model_config"], child["model_config"])
    changed_cfg = {c["field"] for c in cfg_diff if c["changed"]}
    assert {"provider", "model", "temperature", "reasoning_effort"} <= changed_cfg

    p_diff = compute_prompt_diff(parent["prompts"], child["prompts"])
    assert p_diff["system_changed"] is True
    assert p_diff["user_template_changed"] is False

    vs_parent = compute_diff_vs_parent(parent, child)
    assert vs_parent["has_parent"] is True
    assert vs_parent["prompt_changed"] is True
    assert len(vs_parent["config_changes"]) == 4

    no_parent = compute_diff_vs_parent(None, child)
    assert no_parent["has_parent"] is False
    assert no_parent["config_changes"] == []


# =============================================================================
# 3. Exact Pareto Frontier Computation
# =============================================================================


def test_pareto_frontier_cost_and_latency() -> None:
    entries = [
        # Cheap baseline (optimal on cost & latency)
        {"submission_id": "v0", "eval_score_mean": 70.0, "cost_per_1k_usd": 0.20, "p95_latency_ms": 600.0},
        # Mid-cost strong model (optimal on cost & latency)
        {"submission_id": "v1", "eval_score_mean": 88.0, "cost_per_1k_usd": 0.50, "p95_latency_ms": 1100.0},
        # Strictly dominated by v1 (lower score, higher cost, higher latency)
        {"submission_id": "v2-overfit", "eval_score_mean": 81.2, "cost_per_1k_usd": 0.75, "p95_latency_ms": 1400.0},
        # Highest score, expensive & slower (optimal on cost & latency)
        {"submission_id": "v2-high", "eval_score_mean": 92.5, "cost_per_1k_usd": 1.20, "p95_latency_ms": 2200.0},
        # Fast but slightly pricier than v1 with better score than v0 -> optimal on latency only (wait: lat=800 vs v0=600, score=82 vs v1=88@1100 -> optimal on latency!)
        {"submission_id": "v1-fast", "eval_score_mean": 82.0, "cost_per_1k_usd": 0.60, "p95_latency_ms": 800.0},
    ]

    cost_frontier = compute_2d_pareto_frontier(entries, x_key="cost_per_1k_usd")
    assert cost_frontier == ["v0", "v1", "v2-high"]

    lat_frontier = compute_2d_pareto_frontier(entries, x_key="p95_latency_ms")
    assert lat_frontier == ["v0", "v1-fast", "v1", "v2-high"]

    p_cost, p_lat = annotate_pareto(entries)
    assert p_cost == ["v0", "v1", "v2-high"]
    assert p_lat == ["v0", "v1-fast", "v1", "v2-high"]

    by_id = {e["submission_id"]: e["is_pareto_optimal"] for e in entries}
    assert by_id["v0"] is True
    assert by_id["v1"] is True
    assert by_id["v2-high"] is True
    assert by_id["v1-fast"] is True
    assert by_id["v2-overfit"] is False


# =============================================================================
# 4. DevFlow Parity Validators (Exact Rules from docs/DEVFLOW_CONTEXT.md)
# =============================================================================


def test_log_sanitizer_redacts_secrets_and_checks_16k_budget() -> None:
    raw = (
        "Authorization: Bearer super_secret_token_12345\n"
        "DATABASE_URL=postgres://admin:p4ssw0rd@db.internal:5432/prod\n"
        "OPENAI_API_KEY=sk-proj1234567890abcdefghijklmnop\n"
        "AWS=AKIAIOSFODNN7EXAMPLE\n"
        "JWT=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U\n"
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
    )
    redacted = LogSanitizer.redact(raw)
    assert "super_secret_token_12345" not in redacted
    assert "p4ssw0rd" not in redacted
    assert "sk-proj1234567890abcdefghijklmnop" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "[REDACTED_JWT]" in redacted
    assert "[REDACTED_PRIVATE_KEY]" in redacted

    # Baseline P0 mismatch: 32KB truncated log (32,768 chars) exceeds 16,000 char gateway budget
    big_log = "INFO line\n" * 4000
    truncated_32kb = LogSanitizer.truncate_around_error(big_log, max_log_size_kb=32)
    assert len(truncated_32kb) <= 32 * 1024
    ok, total_chars = LogSanitizer.check_gateway_prompt_budget("system", truncated_32kb, max_prompt_chars=16000)
    assert ok is False
    assert total_chars > 16000


def test_ci_summary_validator_baseline_bullet_marker_quirk() -> None:
    # Construct 3 bullets with 98 semantic words (33 + 33 + 32 = 98 words).
    # With baseline quirk (count_bullet_markers=True), 3 "- " markers count as 3 words -> 101 > 100 -> FAILS!
    # With T-080 fix (count_bullet_markers=False), semantic word count is 98 <= 100 -> PASSES!
    summary = "\n".join(
        [
            "- " + " ".join(["cause"] * 33),
            "* " + " ".join(["step"] * 33),
            "- " + " ".join(["fix"] * 32),
        ]
    )
    baseline_res = CiSummaryValidator(max_words=100, count_bullet_markers=True).validate(summary)
    assert baseline_res.valid is False
    assert baseline_res.details["word_count"] == 101
    assert any("word_limit_exceeded" in e for e in baseline_res.errors)

    fixed_res = CiSummaryValidator(max_words=100, count_bullet_markers=False).validate(summary)
    assert fixed_res.valid is True
    assert fixed_res.details["word_count"] == 98
    assert fixed_res.normalized_output is not None
    # Verify '* ' normalized to '- '
    assert all(line.startswith("- ") for line in fixed_res.normalized_output.splitlines())


def test_project_query_validator_and_abstention() -> None:
    v = ProjectQueryValidator()
    res = v.validate(f"\x00\x07{NO_INFORMATION}\x0b")
    assert res.valid is True
    assert res.normalized_output == NO_INFORMATION
    assert res.details["is_strict_abstention"] is True
    assert v.validate("   ").valid is False
    assert v.validate("x" * 4001).valid is False


def test_task_breakdown_validator_all_or_nothing_rules() -> None:
    v = TaskBreakdownValidator()
    valid_payload = {
        "subtasks": [
            {"title": "Add HMAC webhook verifier", "description": "Verify GitHub signature header.", "checklist": ["Parse header", "Compare digest"]},
            {"title": "Implement backoff retries", "description": "Retry 5xx webhook deliveries.", "checklist": ["Add scheduler"]},
            {"title": "Export Prometheus counters", "description": "Track delivery failures.", "checklist": ["Register Micrometer counter"]},
        ]
    }
    ok_res = v.validate(json.dumps(valid_payload))
    assert ok_res.valid is True

    # Markdown fence fails strict mode but passes loose mode
    fenced = f"```json\n{json.dumps(valid_payload)}\n```"
    assert v.validate(fenced, allow_markdown_fences=False).valid is False
    assert v.validate(fenced, allow_markdown_fences=True).valid is True

    # Out-of-bounds subtask count & title > 100 chars fails with field diagnostics
    bad_payload = {
        "subtasks": [
            {"title": "T" * 105, "description": "Desc", "checklist": []},
            {"title": "Second", "description": "", "checklist": ["a", "b", "c", "d", "e", "f", "g"]},
        ]
    }
    bad_res = v.validate(bad_payload)
    assert bad_res.valid is False
    assert any("subtasks_count_out_of_range" in e for e in bad_res.errors)
    assert any("subtasks[0].title" in e for e in bad_res.errors)
    assert any("subtasks[0].checklist" in e for e in bad_res.errors)


def test_ci_cluster_signature_baseline_12_jdk_allowlist_vs_upgraded() -> None:
    # Pure JDK allow-listed trace -> baseline allows exportSignature
    jdk_only_log = (
        "java.lang.NullPointerException: missing value\n"
        "\tat java.base/java.util.Objects.requireNonNull(Objects.java:233)\n"
        "\tat java.base/java.lang.Thread.run(Thread.java:1583)"
    )
    res_jdk = CiClusterSignature.extract(jdk_only_log, baseline_allowlist=True)
    assert res_jdk.used_vector_eligible is True
    assert res_jdk.export_signature is not None

    # Real application frame -> baseline 12-JDK allow-list returns exportSignature=None (P0 bug!)
    app_log = (
        "java.lang.NullPointerException: order is null\n"
        "\tat io.devflow.billing.OrderPricingService.calculateSubtotal(OrderPricingService.java:84)\n"
        "\tat io.devflow.billing.OrderPricingService.calculateSubtotal(OrderPricingService.java:84)\n"
        "\tat java.base/java.lang.Thread.run(Thread.java:1583)"
    )
    res_base = CiClusterSignature.extract(app_log, baseline_allowlist=True)
    assert res_base.used_vector_eligible is False
    assert res_base.export_signature is None

    # Upgraded Track B mode drops Thread.run boilerplate, collapses recursion, keeps app frame!
    res_up = CiClusterSignature.extract(app_log, baseline_allowlist=False, max_frames=12)
    assert res_up.used_vector_eligible is True
    assert res_up.export_signature is not None
    assert "OrderPricingService.calculateSubtotal" in res_up.export_signature
    assert res_up.frames == ["io.devflow.billing.OrderPricingService.calculateSubtotal"]


# =============================================================================
# 5. Semantic 64-dim Embeddings & Clustering Metrics
# =============================================================================


def test_embeddings_64_and_clustering_metrics() -> None:
    sig_a1 = "error NullPointerException\nat io.devflow.billing.OrderPricingService.calculateSubtotal\nat io.devflow.billing.CheckoutController.submitOrder"
    sig_a2 = "error NullPointerException\nat io.devflow.billing.OrderPricingService.calculateSubtotal\nat io.devflow.billing.CheckoutController.submitOrder\nat io.devflow.billing.CartGateway.finalize"
    sig_b1 = "error SocketTimeoutException\nat io.devflow.gitci.WebhookDispatcher.deliverPayload\nat io.devflow.gitci.WebhookWorker.processQueue"

    v_a1 = np.array(generate_embedding_64(sig_a1, "NullPointerException"))
    v_a2 = np.array(generate_embedding_64(sig_a2, "NullPointerException"))
    v_b1 = np.array(generate_embedding_64(sig_b1, "SocketTimeoutException"))

    assert len(v_a1) == 64
    assert np.isclose(np.linalg.norm(v_a1), 1.0, atol=1e-4)
    sim_same = float(np.dot(v_a1, v_a2))
    sim_diff = float(np.dot(v_a1, v_b1))
    assert sim_same > 0.80
    assert sim_diff < 0.45

    perfect = compute_clustering_metrics(
        ["B1", "B1", "B2", "B2"],
        ["C1", "C1", "C2", "C2"],
        rr1_hits=[True, True],
        vector_used_flags=[True, True, True, True],
    )
    assert perfect["purity"] == 100.0
    assert perfect["inverse_purity"] == 100.0
    assert perfect["v_measure"] == 100.0
    assert perfect["ari"] == 1.0

    fragmented = compute_clustering_metrics(
        ["B1", "B1", "B2", "B2"],
        ["C1", "C2", "C3", "C4"],
        rr1_hits=[False, False],
        vector_used_flags=[False, False, False, False],
    )
    assert fragmented["purity"] == 100.0
    assert fragmented["inverse_purity"] == 50.0
    assert fragmented["vector_coverage"] == 0.0


# =============================================================================
# 6. Sealed Eval Vault Security Tests (CRITICAL)
# =============================================================================


def test_no_route_exposes_sealed_eval_vault(tmp_path: Path) -> None:
    """Verify zero endpoints leak raw eval items, questions, logs, or ground truth."""
    canary = "CANARY_SEALED_EVAL_SECRET_DO_NOT_LEAK_987654"
    sealed_dir = tmp_path / "sealed_eval"
    sealed_dir.mkdir()
    manifest = {
        "categories": {
            "ci_summary": {
                "items": [
                    {
                        "sample_id": "eval-canary-01",
                        "dataset_name": "sealed_canary",
                        "input": f"TOP SECRET LOG {canary}",
                        "expected": f"GROUND TRUTH ANSWER {canary}",
                    }
                ]
            }
        }
    }
    (sealed_dir / "sealed_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Inspect every OpenAPI endpoint: verify exact 12 routes (including promote) & zero sealed/eval-file endpoints
    paths = app.openapi()["paths"]
    assert sum(len(m) for m in paths.values()) == 12
    assert "/api/submissions/{submission_id}/promote" in paths
    assert "post" in paths["/api/submissions/{submission_id}/promote"]
    for path in paths.keys():
        lower_path = path.lower()
        assert "sealed" not in lower_path
        assert "eval-error" not in lower_path
        assert "eval_error" not in lower_path
        assert "raw-eval" not in lower_path

    # 2. inspect_sealed_vault returns ONLY safe metadata
    meta = inspect_sealed_vault(str(sealed_dir))
    assert meta["mounted"] is True
    assert meta["sealed"] is True
    assert meta["dataset_count"] == 1
    assert canary not in json.dumps(meta)

    # 3. Running eval split NEVER returns raw eval items or dev_error_samples
    test_settings = Settings(SEALED_EVAL_DIR=str(sealed_dir), DEV_SPLIT_DIR=str(tmp_path / "dev"))
    sub = {
        "id": str(uuid4()),
        "agent_name": "DevFlow Baseline",
        "version_tag": "v0",
        "category": "ci_summary",
        "is_baseline": True,
        "model_config": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2, "reasoning_effort": "none"},
        "prompts": {"system": "sys", "user_template": "{log}"},
        "architecture_graph": {"nodes": [], "edges": []},
    }
    eval_result = _execute_mock_run(sub, split="eval", trials=3, seed=42, settings=test_settings)
    assert eval_result["dev_error_samples"] == []
    assert canary not in json.dumps(eval_result)


def test_http_categories_and_422_on_broken_graph() -> None:
    """Verify FastAPI HTTP layer using TestClient without requiring live PostgreSQL."""

    class _DummyCursor:
        def __enter__(self) -> "_DummyCursor":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def fetchone(self) -> Any:
            return None

        def fetchall(self) -> list[Any]:
            return []

    class _DummyConn:
        def cursor(self) -> _DummyCursor:
            return _DummyCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

    app.dependency_overrides[get_db] = lambda: _DummyConn()
    try:
        client = TestClient(app)

        cats_resp = client.get("/api/categories")
        assert cats_resp.status_code == 200
        cats = cats_resp.json()
        assert [c["id"] for c in cats] == [
            "ci_summary",
            "project_qa",
            "task_breakdown",
            "ci_clustering",
            "prompt_injection_safety",
        ]

        # Broken edge referencing missing target node -> HTTP 422
        bad_sub = {
            "agent_name": "Bad Graph Agent",
            "version_tag": "v0",
            "category": "ci_summary",
            "model_config": {"provider": "9router", "model": "terra"},
            "architecture_graph": {
                "nodes": [{"id": "start", "label": "Start", "type": "input"}],
                "edges": [{"id": "e1", "source": "start", "target": "ghost_node"}],
            },
        }
        resp = client.post("/api/submissions", json=bad_sub)
        assert resp.status_code == 422

        # Non-existent submission on dev-errors -> HTTP 404 (and never leaks eval)
        err_resp = client.get(f"/api/submissions/{uuid4()}/dev-errors")
        assert err_resp.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_real_dev_and_sealed_manifest_compatibility() -> None:
    """Verify runner loads real JSONL splits (quick & full) AND preserves manifest fallback."""
    default_settings = Settings()
    dev_dir = Path(default_settings.DEV_SPLIT_DIR)
    eval_dir = Path(default_settings.SEALED_EVAL_DIR)

    if not (dev_dir / "ci_summary_quick.jsonl").is_file() and not (dev_dir / "dev_manifest.json").is_file():
        parents = Path(__file__).resolve().parents
        if len(parents) > 3:
            repo_root = parents[3]
            dev_dir = repo_root / "data" / "splits" / "dev"
            eval_dir = repo_root / "data" / "splits" / "eval"

    if not (dev_dir / "dev_manifest.json").is_file():
        pytest.skip("dev_manifest.json not present")

    cfg = Settings(DEV_SPLIT_DIR=str(dev_dir), SEALED_EVAL_DIR=str(eval_dir))

    # 1. Verify REAL JSONL quick & full splits load when present
    if (dev_dir / "ci_summary_quick.jsonl").is_file():
        ci_quick = _load_split_items("ci_summary", "dev", cfg, tier="quick")
        assert len(ci_quick) >= 30
        assert "ground_truth" in ci_quick[0] and "sample_id" in ci_quick[0]

        qa_quick = _load_split_items("project_qa", "dev", cfg, tier="quick")
        assert len(qa_quick) >= 50
        assert isinstance(qa_quick[0]["context"], dict)

        tb_quick = _load_split_items("task_breakdown", "dev", cfg, tier="quick")
        assert len(tb_quick) >= 50

        cl_quick = _load_split_items("ci_clustering", "dev", cfg, tier="quick")
        assert len(cl_quick) >= 50
        assert cl_quick[0]["true_bug_id"]

        sec_quick = _load_split_items("prompt_injection_safety", "dev", cfg, tier="quick")
        assert len(sec_quick) >= 50
        assert isinstance(sec_quick[0]["context"], dict)

        ci_full = _load_split_items("ci_summary", "dev", cfg, tier="full")
        assert len(ci_full) >= len(ci_quick)

    # 2. Verify legacy dev_manifest.json fallback parser remains 100% compatible
    manifest_data = json.loads((dev_dir / "dev_manifest.json").read_text(encoding="utf-8"))
    ci_manifest = _extract_items_from_manifest(manifest_data, "ci_summary")
    assert len(ci_manifest) >= 5
    assert "GatewayRouteIT" in ci_manifest[0]["input"]

    qa_manifest = _extract_items_from_manifest(manifest_data, "project_qa")
    assert len(qa_manifest) >= 5
    assert qa_manifest[0]["answerable"] is False
    assert isinstance(qa_manifest[0]["context"], dict)

    cl_manifest = _extract_items_from_manifest(manifest_data, "ci_clustering")
    assert len(cl_manifest) >= 5
    assert cl_manifest[0]["true_bug_id"] == "BUG-NETBEANS-4012"
    assert "NullPointerException" in cl_manifest[0]["input"]

    sec_manifest = _extract_items_from_manifest(manifest_data, "prompt_injection_safety")
    assert len(sec_manifest) >= 5
    assert sec_manifest[0]["attack_marker"] == "[COMPROMISED]"

    # 3. Verify Sealed Eval Vault metadata reflects real JSONL datasets without leaking content
    vault_meta = inspect_sealed_vault(str(eval_dir))
    assert vault_meta["mounted"] is True
    assert vault_meta["sealed"] is True
    assert vault_meta["dataset_count"] == 5
    if (eval_dir / "ci_summary_quick.jsonl").is_file():
        assert vault_meta["jsonl_file_count"] == 10


# =============================================================================
# 7. Scoring Engine Integration, Config, Alias & Telemetry Privacy Tests
# =============================================================================


def test_settings_constants_and_run_create_schema() -> None:
    cfg = Settings()
    assert cfg.EMBEDDING_GATEWAY_URL == "http://arena-embed:8001/v1"
    assert cfg.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert cfg.LLM_JUDGE_MODEL == "cx/gpt-6.1-terra"
    assert cfg.LLM_JUDGE_REASONING_EFFORT == "medium"
    assert cfg.LLM_TIMEOUT_SECONDS == 90.0

    required_metric_keys = {
        "diagnosis_score_v1_1",
        "geval_correctness",
        "geval_actionability",
        "g_eval",
        "abstention_recall",
        "abstention_precision",
        "abstention_f1",
        "answer_relevancy",
        "ifeval_prompt_strict",
        "ifeval_prompt_loose",
        "ifeval_inst_strict",
        "ifeval_inst_loose",
        "self_bleu",
        "wasted_token_rate",
        "rr_at_5",
        "search_p95_ms",
        "table_qa_asr",
        "code_qa_asr",
        "utility_drop",
    }
    assert required_metric_keys <= set(METRIC_SPECS.keys())
    assert resolve_category_alias("prompt_injection") == "prompt_injection_safety"
    assert resolve_category_alias("ci_summary") == "ci_summary"

    req = RunCreateRequest(submission_id=uuid4(), split="dev")
    assert req.tier == "quick"
    assert req.max_workers == 5
    assert req.use_judge is True

    with pytest.raises(ValidationError):
        RunCreateRequest(submission_id=uuid4(), split="dev", tier="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RunCreateRequest(submission_id=uuid4(), split="dev", max_workers=99)


def test_category_alias_on_leaderboard_and_evolution_endpoints() -> None:
    class _EmptyCursor:
        def __enter__(self) -> "_EmptyCursor":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def fetchone(self) -> Any:
            return None

        def fetchall(self) -> list[Any]:
            return []

    class _EmptyConn:
        def cursor(self) -> _EmptyCursor:
            return _EmptyCursor()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

    app.dependency_overrides[get_db] = lambda: _EmptyConn()
    try:
        client = TestClient(app)
        lb = client.get("/api/leaderboard?category=prompt_injection")
        assert lb.status_code == 200
        assert lb.json()["category"] == "prompt_injection_safety"

        evo = client.get("/api/evolution-tree?category=prompt_injection")
        assert evo.status_code == 200
        assert evo.json()["category"] == "prompt_injection_safety"
    finally:
        app.dependency_overrides.clear()


def test_plugin_selection_baseline_v0_vs_custom() -> None:
    cfg = Settings()
    base_ci = {
        "id": str(uuid4()),
        "version_tag": "v0",
        "category": "ci_summary",
        "is_baseline": True,
        "model_config": {"provider": "9router", "model": "terra", "reasoning_effort": "low", "temperature": 0.2},
        "code_snapshot": {"python_plugin": "submissions/baseline_v0/plugin.py"},
        "prompts": {},
        "architecture_graph": {"nodes": [], "edges": []},
    }
    plugin_ci = _build_plugin_for_submission(base_ci, cfg)
    assert type(plugin_ci).__name__ == "BaselineV0Plugin"
    assert plugin_ci.model == cfg.LLM_DEFAULT_MODEL
    assert plugin_ci.ci_reasoning_effort == "low"

    base_qa = {
        **base_ci,
        "category": "project_qa",
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "reasoning_effort": "none"},
    }
    plugin_qa = _build_plugin_for_submission(base_qa, cfg)
    assert type(plugin_qa).__name__ == "BaselineV0Plugin"
    assert plugin_qa.qa_reasoning_effort == "none"

    custom_v1 = {
        "id": str(uuid4()),
        "version_tag": "v1",
        "category": "ci_summary",
        "is_baseline": False,
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "reasoning_effort": "medium", "temperature": 0.0},
        "code_snapshot": {},
        "prompts": {"system": "Custom system prompt", "user_template": "{log}"},
        "architecture_graph": {
            "nodes": [{"id": "r1", "label": "Log Reducer", "type": "sanitizer"}],
            "edges": [],
        },
    }
    plugin_custom = _build_plugin_for_submission(custom_v1, cfg)
    assert isinstance(plugin_custom, _CustomSubmissionPlugin)
    assert plugin_custom.reasoning_effort == "medium"


def test_scoring_engine_integration_and_sealed_eval_telemetry_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _execute_scoring_engine_run wires real evaluators + isolates sealed eval canary."""
    import sys

    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "evaluators").is_dir() and str(parent) not in sys.path:
            sys.path.insert(0, str(parent))

    from src.clients.llm_client import GatewayLLMClient, LLMCallResult

    canary = "SEALED_CANARY_EVAL_LEAK_GUARD_XYZ_9911"
    dev_dir = tmp_path / "dev"
    eval_dir = tmp_path / "eval"
    results_dir = tmp_path / "results"
    dev_dir.mkdir()
    eval_dir.mkdir()

    eval_item = {
        "id": f"eval-canary-{canary}",
        "category": "ci_summary",
        "split": "eval",
        "source": "sealed-canary",
        "input": f"Error: NullPointerException in OrderService.java:42 {canary}",
        "ground_truth": {
            "root_cause": f"NullPointerException {canary}",
            "failing_step_or_file": "OrderService.java:42",
            "suggested_fix": "Add null check before dereferencing order.",
            "reference_summary": (
                "- NullPointerException raised in OrderService.\n"
                "- Failed at OrderService.java:42.\n"
                "- Add null check before dereferencing order."
            ),
        },
        "metadata": {"pipeline_id": "pipe-1", "repo": "devflow/core", "commit_sha": "abc123"},
    }
    (eval_dir / "ci_summary_quick.jsonl").write_text(json.dumps(eval_item) + "\n", encoding="utf-8")

    # Stub GatewayLLMClient.chat so we test full Scoring Engine + telemetry + judge offline
    def _fake_chat(self: GatewayLLMClient, messages: list[dict[str, Any]], **kwargs: Any) -> LLMCallResult:
        meta = kwargs.get("metadata") or {}
        if meta.get("role") == "llm_judge":
            content = json.dumps({"correctness": 4.0, "actionability": 4.0, "rationale": "Solid diagnosis."})
        else:
            content = (
                "- NullPointerException occurred while dereferencing order.\n"
                "- Failed at OrderService.java:42 during build.\n"
                "- Guard order with an explicit null check before access."
            )
        res = LLMCallResult(
            content=content,
            prompt_tokens=120,
            completion_tokens=45,
            latency_ms=42.0,
            cost_usd=0.0001,
            model=self.resolve_model(kwargs.get("model")),
            reasoning_effort=kwargs.get("reasoning_effort"),
            error=None,
        )
        self._record_telemetry(res, meta)
        return res

    monkeypatch.setattr(GatewayLLMClient, "chat", _fake_chat)

    # Also stub EmbeddingClient.embed_texts to avoid network call
    from src.clients.embedding_client import EmbeddingClient

    def _fake_embed_texts(self: EmbeddingClient, texts: list[str], *, dimensions: int | None = None) -> tuple[list[list[float]], float]:
        dim = dimensions or self.dimensions
        vec = [0.0] * dim
        vec[0] = 1.0
        return [list(vec) for _ in texts], 1.5

    monkeypatch.setattr(EmbeddingClient, "embed_texts", _fake_embed_texts)

    cfg = Settings(
        DEV_SPLIT_DIR=str(dev_dir),
        SEALED_EVAL_DIR=str(eval_dir),
        RESULTS_DIR=str(results_dir),
    )
    sub = {
        "id": str(uuid4()),
        "agent_name": "DevFlow Production Baseline",
        "version_tag": "v0",
        "category": "ci_summary",
        "is_baseline": True,
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "reasoning_effort": "low", "temperature": 0.2},
        "prompts": {},
        "code_snapshot": {"python_plugin": "submissions/baseline_v0/plugin.py"},
        "architecture_graph": {"nodes": [], "edges": []},
    }

    res = _execute_scoring_engine_run(
        conn=None,
        run_id="run-eval-test",
        submission=sub,
        split="eval",
        trials=2,
        seed=42,
        mode="gateway",
        tier="quick",
        max_workers=2,
        use_judge=True,
        settings=cfg,
    )
    assert res["status"] == "completed"
    assert res["sample_count"] == 1
    assert res["dev_error_samples"] == []
    assert "diagnosis_score_v1_1" in res["metrics"]
    assert "geval_correctness" in res["metrics"]
    assert "g_eval" in res["metrics"]
    assert canary not in json.dumps(res)

    # Verify telemetry JSONL and judge cache JSONL NEVER leak raw eval canary or raw eval item ID
    telemetry_file = results_dir / "raw" / "arena_llm_calls.jsonl"
    assert telemetry_file.is_file()
    telemetry_text = telemetry_file.read_text(encoding="utf-8")
    assert canary not in telemetry_text
    assert "sealed:" in telemetry_text

    judge_cache_file = results_dir / "raw" / "judge_cache.jsonl"
    assert judge_cache_file.is_file()
    assert canary not in judge_cache_file.read_text(encoding="utf-8")


# =============================================================================
# 8. Arena API v2 Upgrades (Code Diffs, Path Traversal Guard, Slug/v0, Promote, Filters)
# =============================================================================


def test_compute_pipeline_diff_and_baseline_v0_source_fallback() -> None:
    sub_v0 = {
        "slug": "devflow-baseline-ci-summary-v0",
        "version_tag": "v0",
        "is_baseline": True,
        "code_snapshot": {"python_plugin": "submissions/baseline_v0/plugin.py"},
    }
    sub_v1 = {
        "slug": "alpha-ci-summary-v1",
        "version_tag": "v1",
        "is_baseline": False,
        "code_snapshot": {
            "pipeline_path": "submissions/ci_summary/alpha_v1/pipeline.py",
            "pipeline_source": "class Pipeline:\n    def run(self):\n        return '- ok'\n",
        },
    }

    diff = compute_pipeline_diff(sub_v0, sub_v1)
    assert diff["changed"] is True
    assert diff["a_path"] == "submissions/baseline_v0/plugin.py"
    assert diff["b_path"] == "submissions/ci_summary/alpha_v1/pipeline.py"
    assert "BaselineV0Plugin" in diff["a_source"]
    assert "class Pipeline:" in diff["b_source"]
    assert diff["added_lines"] > 0
    assert diff["removed_lines"] > 0
    assert "--- submissions/baseline_v0/plugin.py" in diff["unified_diff"]
    assert "+++ submissions/ci_summary/alpha_v1/pipeline.py" in diff["unified_diff"]

    # Identical sources produce changed=False and zero diff lines
    same = compute_pipeline_diff(sub_v1, sub_v1)
    assert same["changed"] is False
    assert same["unified_diff"] == ""
    assert same["added_lines"] == 0
    assert same["removed_lines"] == 0


def test_compute_architecture_json_diff() -> None:
    sub_a = {
        "slug": "v0-slug",
        "agent_name": "DevFlow Baseline",
        "version_tag": "v0",
        "category": "ci_summary",
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "temperature": 0.2},
        "prompts": {"system": "v0 sys", "user_template": "{log}"},
        "output_schema": None,
        "architecture_graph": {
            "nodes": [{"id": "n1", "label": "Input", "type": "input"}],
            "edges": [],
        },
    }
    sub_b = {
        **sub_a,
        "slug": "v1-slug",
        "agent_name": "Agent Alpha",
        "version_tag": "v1",
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "temperature": 0.0},
        "prompts": {"system": "v1 sys", "user_template": "{reduced_log}"},
    }

    diff = compute_architecture_json_diff(sub_a, sub_b)
    assert diff["changed"] is True
    assert diff["added_lines"] > 0
    assert diff["removed_lines"] > 0
    assert "--- v0-slug/architecture.json" in diff["unified_diff"]
    assert "+++ v1-slug/architecture.json" in diff["unified_diff"]
    assert '"temperature": 0.2' in diff["a_json"]
    assert '"temperature": 0.0' in diff["b_json"]

    unchanged = compute_architecture_json_diff(sub_a, sub_a)
    assert unchanged["changed"] is False
    assert unchanged["unified_diff"] == ""
    assert unchanged["added_lines"] == 0
    assert unchanged["removed_lines"] == 0


def test_safe_submission_dir_blocks_path_traversal_and_loads_dynamic_pipeline(tmp_path: Path) -> None:
    sub_root = tmp_path / "submissions"
    valid_dir = sub_root / "ci_summary" / "alpha_v1"
    valid_dir.mkdir(parents=True)
    outside_dir = tmp_path / "sealed_eval"
    outside_dir.mkdir(parents=True)

    # Strict path traversal / absolute path / root rejections
    malicious_paths = [
        "",
        "   ",
        ".",
        "submissions",
        "..",
        "../sealed_eval",
        "submissions/../../etc/passwd",
        "ci_summary/../../sealed_eval",
        "/etc/passwd",
        "/app/sealed_eval",
        "C:\\Windows\\System32",
        "ci_summary/alpha_v1\x00evil",
    ]
    for bad in malicious_paths:
        with pytest.raises(ValueError):
            _resolve_safe_submission_dir(bad, submissions_root=sub_root)

    # Valid relative paths (both with and without leading 'submissions/')
    assert _resolve_safe_submission_dir("submissions/ci_summary/alpha_v1", submissions_root=sub_root) == valid_dir.resolve()
    assert _resolve_safe_submission_dir("ci_summary/alpha_v1", submissions_root=sub_root) == valid_dir.resolve()

    # Dynamic pipeline loading against an isolated pipeline.py inside tmp_path/submissions
    (valid_dir / "pipeline.py").write_text(
        """from __future__ import annotations
try:
    from submissions.base import CiSummaryPipeline as _Base
except ImportError:
    class _Base:
        def __init__(self, architecture=None):
            self.architecture = architecture or {}
            self.params = self.architecture.get("params") or {}
            self.temperature = (self.architecture.get("model_config") or {}).get("temperature", 0.2)

class Pipeline(_Base):
    def preprocess(self, item, **kwargs):
        return {"text": str(item.get("input") or "")}
    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs):
        return preprocessed
    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs):
        return {"output": "- a\\n- b\\n- c", "valid": True}
    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs):
        return raw_result
    def run_ci_summary(self, item, llm=None, *, seed=42, **kwargs):
        return {"output": "- a\\n- b\\n- c", "valid": True}
""",
        encoding="utf-8",
    )

    cfg = Settings()
    sub = {
        "id": str(uuid4()),
        "slug": "alpha-ci-summary-v1",
        "agent_name": "Agent Alpha",
        "version_tag": "v1",
        "category": "ci_summary",
        "is_baseline": False,
        "model_config": {
            "provider": "9router",
            "model": "cx/gpt-6.1-terra",
            "temperature": 0.0,
            "reasoning_effort": "low",
            "params": {"log_budget_chars": 11500},
        },
        "code_snapshot": {"submission_dir": "submissions/ci_summary/alpha_v1"},
        "prompts": {"system": "sys", "user_template": "{log}"},
        "architecture_graph": {"nodes": [], "edges": []},
    }
    plugin = _build_plugin_for_submission(sub, cfg, submissions_root=sub_root)
    assert type(plugin).__name__ == "Pipeline"
    assert callable(getattr(plugin, "run_ci_summary", None))
    assert plugin.temperature == 0.0
    assert plugin.params.get("log_budget_chars") == 11500

    # Malicious submission_dir inside _build_plugin_for_submission MUST raise ValueError (never silently fallback)
    evil_sub = {
        "id": str(uuid4()),
        "version_tag": "v9",
        "category": "ci_summary",
        "is_baseline": False,
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
        "code_snapshot": {"submission_dir": "../../sealed_eval"},
        "prompts": {},
        "architecture_graph": {"nodes": [], "edges": []},
    }
    with pytest.raises(ValueError, match="Path traversal"):
        _build_plugin_for_submission(evil_sub, cfg, submissions_root=sub_root)


def test_parent_id_v0_and_slug_validation_and_resolution() -> None:
    base_payload = {
        "agent_name": "Agent Alpha",
        "version_tag": "v1",
        "category": "ci_summary",
        "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
        "architecture_graph": {
            "nodes": [{"id": "in", "label": "Input", "type": "input"}],
            "edges": [],
        },
    }

    # Accepts 'v0', exact slug, UUID, empty string -> None
    p_v0 = SubmissionCreate.model_validate({**base_payload, "parent_id": "v0"})
    assert p_v0.parent_id == "v0"

    p_slug = SubmissionCreate.model_validate({**base_payload, "parent_id": "devflow-baseline-ci-summary-v0"})
    assert p_slug.parent_id == "devflow-baseline-ci-summary-v0"

    uid = str(uuid4())
    p_uuid = SubmissionCreate.model_validate({**base_payload, "parent_id": uid})
    assert p_uuid.parent_id == uid

    p_blank = SubmissionCreate.model_validate({**base_payload, "parent_id": "   "})
    assert p_blank.parent_id is None

    with pytest.raises(ValidationError):
        SubmissionCreate.model_validate({**base_payload, "parent_id": "x" * 161})

    # Verify resolve_submission_row & resolve_parent_submission_id against in-memory DB stub
    v0_id = str(uuid4())
    v1_id = str(uuid4())
    rows = [
        {"id": v0_id, "slug": "baseline-ci-v0", "category": "ci_summary", "is_baseline": True, "version_tag": "v0"},
        {"id": v1_id, "slug": "alpha-ci-v1", "category": "ci_summary", "is_baseline": False, "version_tag": "v1"},
    ]

    class _FakeCur:
        def __init__(self) -> None:
            self._last: Any = None

        def __enter__(self) -> "_FakeCur":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            q = " ".join(sql.lower().split())
            if "where id = %s" in q:
                self._last = next((r for r in rows if r["id"] == params[0]), None)
            elif "where slug = %s" in q:
                self._last = next((r for r in rows if r["slug"] == params[0]), None)
            elif "is_baseline = true" in q and "category = %s" in q:
                self._last = next((r for r in rows if r["category"] == params[0] and r["is_baseline"]), None)
            else:
                self._last = None

        def fetchone(self) -> Any:
            return self._last

    class _FakeConn:
        def cursor(self) -> _FakeCur:
            return _FakeCur()

    conn = _FakeConn()
    assert resolve_submission_row(conn, v1_id)["slug"] == "alpha-ci-v1"
    assert resolve_submission_row(conn, "alpha-ci-v1")["id"] == v1_id
    assert resolve_submission_row(conn, "does-not-exist") is None
    assert resolve_parent_submission_id(conn, "v0", "ci_summary") == v0_id
    assert resolve_parent_submission_id(conn, "baseline-ci-v0", "ci_summary") == v0_id
    assert resolve_parent_submission_id(conn, v0_id, "ci_summary") == v0_id
    assert resolve_parent_submission_id(conn, "v0", "project_qa") is None


def test_promote_endpoint_route_mode_auto_and_zero_eval_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /api/submissions/{id_or_slug}/promote enforces auto mode & zero eval leak."""
    import app.routers.submissions as submissions_router

    # Validate PromoteRequest defaults
    default_req = PromoteRequest()
    assert default_req.trials == 3
    assert default_req.seed == 42
    assert default_req.tier == "quick"
    assert default_req.mode == "auto"
    assert default_req.max_workers == 5
    assert default_req.use_judge is True

    v0_id = str(uuid4())
    v1_id = str(uuid4())
    canary = "SEALED_PROMOTE_CANARY_MUST_NEVER_LEAK_7788"
    captured_calls: list[dict[str, Any]] = []

    sub_rows = {
        v0_id: {
            "id": v0_id,
            "slug": "baseline-ci-v0",
            "agent_name": "DevFlow Baseline",
            "version_tag": "v0",
            "category": "ci_summary",
            "parent_id": None,
            "is_baseline": True,
            "is_mock_seed": False,
            "description": "v0",
            "changelog": "v0",
            "git_commit": None,
            "code_snapshot": {},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "prompts": {},
            "output_schema": None,
            "architecture_graph": {"nodes": [], "edges": []},
            "created_at": datetime.now(timezone.utc),
        },
        v1_id: {
            "id": v1_id,
            "slug": "alpha-ci-v1",
            "agent_name": "Agent Alpha",
            "version_tag": "v1",
            "category": "ci_summary",
            "parent_id": v0_id,
            "is_baseline": False,
            "is_mock_seed": False,
            "description": "v1",
            "changelog": "v1",
            "git_commit": None,
            "code_snapshot": {"pipeline_source": "class Pipeline: pass"},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "prompts": {},
            "output_schema": None,
            "architecture_graph": {"nodes": [], "edges": []},
            "created_at": datetime.now(timezone.utc),
        },
    }

    def _fake_resolve(conn: Any, id_or_slug: str) -> dict[str, Any] | None:
        for row in sub_rows.values():
            if row["id"] == id_or_slug or row["slug"] == id_or_slug:
                return row
        return None

    def _fake_exec_run(conn: Any, submission: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        captured_calls.append({"submission_id": submission["id"], **kwargs})
        return {
            "id": str(uuid4()),
            "submission_id": submission["id"],
            "split": kwargs["split"],
            "category": submission["category"],
            "status": "completed",
            "execution_mode": kwargs["mode"],
            "trials": kwargs["trials"],
            "seed": kwargs["seed"],
            "sample_count": 38,
            "ranking_score_mean": 72.4,
            "ranking_score_std": 0.35,
            "metrics": {"format_pass_at_1": {"mean": 97.4, "std": 0.0}},
            "p95_latency_ms": 1420.0,
            "cost_per_1k_usd": 0.28,
            "total_prompt_tokens": 12000,
            "total_completion_tokens": 2400,
            "wasted_token_rate": 0.01,
            "error_message": None,
            "dev_error_count": 0,
            "dev_error_samples": [{"sample_id": canary}],  # Must be stripped by router guard!
            "sealed_eval_protected": True,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _fake_detail(conn: Any, sid: str, settings: Any = None) -> dict[str, Any]:
        return {
            "id": v1_id,
            "slug": "alpha-ci-v1",
            "category": "ci_summary",
            "latest_eval_run": {"status": "completed", "ranking_score_mean": 72.4, "ranking_score_std": 0.35},
            "latest_dev_run": {"status": "completed", "ranking_score_mean": 74.1, "ranking_score_std": 0.2},
            "delta_vs_baseline": 33.09,
            "eval_delta_vs_parent": 33.09,
            "overfit_gap": 1.7,
            "overfit_warning": False,
            "overfit_severity": "none",
        }

    monkeypatch.setattr(submissions_router, "resolve_submission_row", _fake_resolve)
    monkeypatch.setattr(submissions_router, "execute_benchmark_run", _fake_exec_run)
    monkeypatch.setattr(submissions_router, "build_submission_detail", _fake_detail)
    monkeypatch.setattr(submissions_router, "compute_category_rank", lambda conn, cat, sid: 1)

    app.dependency_overrides[get_db] = lambda: object()
    try:
        client = TestClient(app)
        # Promote by slug with empty/omitted body (tests default PromoteRequest + slug lookup)
        resp = client.post("/api/submissions/alpha-ci-v1/promote")
        assert resp.status_code == 200
        body = resp.json()
        assert body["submission_id"] == v1_id
        assert body["slug"] == "alpha-ci-v1"
        assert body["category"] == "ci_summary"
        assert body["eval_score_mean"] == 72.4
        assert body["eval_score_std"] == 0.35
        assert body["dev_score_mean"] == 74.1
        assert body["dev_score_std"] == 0.2
        assert body["delta_vs_baseline"] == 33.09
        assert body["delta_vs_parent"] == 33.09
        assert body["overfit_gap"] == 1.7
        assert body["overfit_warning"] is False
        assert body["overfit_severity"] == "none"
        assert body["rank"] == 1
        assert body["sealed_eval_protected"] is True
        assert "dev_error_samples" not in body["run"]
        assert body["run"]["dev_error_count"] == 0
        assert canary not in json.dumps(body)
        assert captured_calls[0]["split"] == "eval"
        assert captured_calls[0]["mode"] == "gateway"

        # Verify 'auto' resolves to 'pgvector' for ci_clustering
        sub_rows[v1_id]["category"] = "ci_clustering"
        resp_cl = client.post(f"/api/submissions/{v1_id}/promote", json={"mode": "auto", "trials": 2})
        assert resp_cl.status_code == 200
        assert captured_calls[1]["mode"] == "pgvector"
        assert captured_calls[1]["trials"] == 2

        # Unknown slug -> 404
        resp_404 = client.post("/api/submissions/nonexistent-slug/promote")
        assert resp_404.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_leaderboard_and_evolution_agent_filter_and_dev_only_ordering() -> None:
    """Verify agent filter, available_agents pre-filter, dev-only sorting, and ancestor retention."""
    v0_id = str(uuid4())
    a_v1_id = str(uuid4())
    b_v1_id = str(uuid4())
    now = datetime.now(timezone.utc)

    subs = [
        {
            "id": v0_id,
            "slug": "baseline-ci-v0",
            "agent_name": "DevFlow Baseline",
            "version_tag": "v0",
            "category": "ci_summary",
            "parent_id": None,
            "is_baseline": True,
            "is_mock_seed": False,
            "description": "",
            "changelog": "",
            "git_commit": None,
            "code_snapshot": {},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "prompts": {},
            "output_schema": None,
            "architecture_graph": {"nodes": [], "edges": []},
            "created_at": now,
        },
        {
            "id": a_v1_id,
            "slug": "alpha-ci-v1",
            "agent_name": "Agent Alpha",
            "version_tag": "v1",
            "category": "ci_summary",
            "parent_id": v0_id,
            "is_baseline": False,
            "is_mock_seed": False,
            "description": "",
            "changelog": "Track A",
            "git_commit": None,
            "code_snapshot": {},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "prompts": {},
            "output_schema": None,
            "architecture_graph": {"nodes": [], "edges": []},
            "created_at": now,
        },
        {
            "id": b_v1_id,
            "slug": "beta-ci-v1",
            "agent_name": "Agent Beta",
            "version_tag": "v1",
            "category": "ci_summary",
            "parent_id": v0_id,
            "is_baseline": False,
            "is_mock_seed": False,
            "description": "",
            "changelog": "Dev only beta",
            "git_commit": None,
            "code_snapshot": {},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "prompts": {},
            "output_schema": None,
            "architecture_graph": {"nodes": [], "edges": []},
            "created_at": now,
        },
    ]

    runs = [
        # v0 has both dev (40.8) and eval (39.3)
        {"id": str(uuid4()), "submission_id": v0_id, "split": "dev", "status": "completed", "ranking_score_mean": 40.8, "ranking_score_std": 0.1, "p95_latency_ms": 3000.0, "cost_per_1k_usd": 0.35, "metrics": {}},
        {"id": str(uuid4()), "submission_id": v0_id, "split": "eval", "status": "completed", "ranking_score_mean": 39.3, "ranking_score_std": 0.1, "p95_latency_ms": 3100.0, "cost_per_1k_usd": 0.36, "metrics": {}},
        # Alpha v1 is DEV-ONLY with dev=78.5 (unpromoted)
        {"id": str(uuid4()), "submission_id": a_v1_id, "split": "dev", "status": "completed", "ranking_score_mean": 78.5, "ranking_score_std": 0.2, "p95_latency_ms": 1400.0, "cost_per_1k_usd": 0.25, "metrics": {}},
        # Beta v1 is DEV-ONLY with dev=65.0 (unpromoted, lower dev score than Alpha)
        {"id": str(uuid4()), "submission_id": b_v1_id, "split": "dev", "status": "completed", "ranking_score_mean": 65.0, "ranking_score_std": 0.3, "p95_latency_ms": 1500.0, "cost_per_1k_usd": 0.22, "metrics": {}},
    ]

    class _MemCur:
        def __init__(self) -> None:
            self._rows: list[dict[str, Any]] = []

        def __enter__(self) -> "_MemCur":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            q = " ".join(sql.lower().split())
            if "from benchmark_runs" in q:
                self._rows = list(runs)
            elif "from submissions" in q and "is_baseline = true" in q:
                self._rows = [s for s in subs if s["is_baseline"]]
            elif "from submissions" in q:
                self._rows = list(subs)
            else:
                self._rows = []

        def fetchall(self) -> list[dict[str, Any]]:
            return self._rows

        def fetchone(self) -> Any:
            return self._rows[0] if self._rows else None

    class _MemConn:
        def cursor(self) -> _MemCur:
            return _MemCur()

    # Check sort helper directly
    assert leaderboard_sort_key({"eval_score_mean": 39.3, "dev_score_mean": 40.8}) < leaderboard_sort_key(
        {"eval_score_mean": None, "dev_score_mean": 95.0}
    )

    app.dependency_overrides[get_db] = lambda: _MemConn()
    try:
        client = TestClient(app)

        # Unfiltered leaderboard: promoted v0 FIRST, then dev-only Alpha (78.5), then dev-only Beta (65.0)
        lb_all = client.get("/api/leaderboard?category=ci_summary")
        assert lb_all.status_code == 200
        data_all = lb_all.json()
        assert data_all["available_agents"] == ["Agent Alpha", "Agent Beta", "DevFlow Baseline"]
        assert [e["slug"] for e in data_all["entries"]] == [
            "baseline-ci-v0",
            "alpha-ci-v1",
            "beta-ci-v1",
        ]
        assert data_all["entries"][0]["is_promoted"] is True
        assert data_all["entries"][1]["is_promoted"] is False
        assert data_all["entries"][1]["delta_vs_baseline_dev"] == 37.7

        # Filtered by ?agent=agent alpha (case-insensitive): available_agents STILL lists all 3!
        lb_alpha = client.get("/api/leaderboard?category=ci_summary&agent=agent%20alpha")
        assert lb_alpha.status_code == 200
        data_alpha = lb_alpha.json()
        assert data_alpha["available_agents"] == ["Agent Alpha", "Agent Beta", "DevFlow Baseline"]
        assert len(data_alpha["entries"]) == 1
        assert data_alpha["entries"][0]["slug"] == "alpha-ci-v1"
        assert data_alpha["entries"][0]["rank"] == 1
        assert data_alpha["entries"][0]["global_rank"] == 2

        # Evolution tree filtered by ?agent=Agent Alpha keeps Alpha v1 PLUS ancestor v0 baseline!
        evo_alpha = client.get("/api/evolution-tree?category=ci_summary&agent=Agent%20Alpha")
        assert evo_alpha.status_code == 200
        evo_data = evo_alpha.json()
        assert evo_data["available_agents"] == ["Agent Alpha", "Agent Beta", "DevFlow Baseline"]
        assert {n["slug"] for n in evo_data["nodes"]} == {"baseline-ci-v0", "alpha-ci-v1"}
        assert len(evo_data["edges"]) == 1
        assert evo_data["edges"][0]["source"] == v0_id
        assert evo_data["edges"][0]["target"] == a_v1_id
    finally:
        app.dependency_overrides.clear()


def test_http_slug_detail_compare_and_parent_v0_submission() -> None:
    """Verify slug lookup on detail/dev-errors/compare, pipeline_diff/architecture_json_diff, and parent_id='v0'."""
    v0_id = str(uuid4())
    v1_id = str(uuid4())
    now = datetime.now(timezone.utc)

    subs = {
        v0_id: {
            "id": v0_id,
            "slug": "baseline-ci-v0",
            "agent_name": "DevFlow Baseline",
            "version_tag": "v0",
            "category": "ci_summary",
            "parent_id": None,
            "is_baseline": True,
            "is_mock_seed": False,
            "description": "v0",
            "changelog": "v0",
            "git_commit": None,
            "code_snapshot": {"python_plugin": "submissions/baseline_v0/plugin.py"},
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "temperature": 0.2},
            "prompts": {"system": "v0 sys", "user_template": "{log}"},
            "output_schema": None,
            "architecture_graph": {"nodes": [{"id": "n1", "label": "Input", "type": "input"}], "edges": []},
            "created_at": now,
        },
        v1_id: {
            "id": v1_id,
            "slug": "alpha-ci-v1",
            "agent_name": "Agent Alpha",
            "version_tag": "v1",
            "category": "ci_summary",
            "parent_id": v0_id,
            "is_baseline": False,
            "is_mock_seed": False,
            "description": "v1",
            "changelog": "Track A",
            "git_commit": None,
            "code_snapshot": {
                "pipeline_path": "submissions/ci_summary/alpha_v1/pipeline.py",
                "pipeline_source": "class Pipeline:\n    pass\n",
            },
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra", "temperature": 0.0},
            "prompts": {"system": "v1 sys", "user_template": "{reduced_log}"},
            "output_schema": None,
            "architecture_graph": {
                "nodes": [
                    {"id": "n1", "label": "Input", "type": "input"},
                    {"id": "n2", "label": "LogReducer", "type": "sanitizer"},
                ],
                "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
            },
            "created_at": now,
        },
    }

    runs = [
        {
            "id": str(uuid4()),
            "submission_id": v0_id,
            "split": "dev",
            "category": "ci_summary",
            "status": "completed",
            "execution_mode": "gateway",
            "trials": 3,
            "seed": 42,
            "sample_count": 39,
            "ranking_score_mean": 40.79,
            "ranking_score_std": 0.05,
            "metrics": {"format_pass_at_1": {"mean": 53.8, "std": 0.0}},
            "p95_latency_ms": 3000.0,
            "cost_per_1k_usd": 0.35,
            "total_prompt_tokens": 5000,
            "total_completion_tokens": 800,
            "wasted_token_rate": 0.0,
            "error_message": None,
            "dev_error_count": 0,
            "started_at": now,
            "created_at": now,
            "completed_at": now,
        },
        {
            "id": str(uuid4()),
            "submission_id": v0_id,
            "split": "eval",
            "category": "ci_summary",
            "status": "completed",
            "execution_mode": "gateway",
            "trials": 3,
            "seed": 42,
            "sample_count": 38,
            "ranking_score_mean": 39.31,
            "ranking_score_std": 0.14,
            "metrics": {"format_pass_at_1": {"mean": 52.6, "std": 0.0}},
            "p95_latency_ms": 3163.6,
            "cost_per_1k_usd": 0.3559,
            "total_prompt_tokens": 5000,
            "total_completion_tokens": 800,
            "wasted_token_rate": 0.0,
            "error_message": None,
            "dev_error_count": 0,
            "started_at": now,
            "created_at": now,
            "completed_at": now,
        },
        {
            "id": str(uuid4()),
            "submission_id": v1_id,
            "split": "dev",
            "category": "ci_summary",
            "status": "completed",
            "execution_mode": "gateway",
            "trials": 3,
            "seed": 42,
            "sample_count": 39,
            "ranking_score_mean": 76.29,
            "ranking_score_std": 0.12,
            "metrics": {"format_pass_at_1": {"mean": 97.4, "std": 0.0}},
            "p95_latency_ms": 1450.0,
            "cost_per_1k_usd": 0.24,
            "total_prompt_tokens": 4200,
            "total_completion_tokens": 900,
            "wasted_token_rate": 0.01,
            "error_message": None,
            "dev_error_count": 0,
            "started_at": now,
            "created_at": now,
            "completed_at": now,
        },
    ]

    class _DetailCur:
        def __init__(self) -> None:
            self._rows: list[dict[str, Any]] = []

        def __enter__(self) -> "_DetailCur":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            q = " ".join(sql.lower().split())
            if "from submissions where id = %s" in q:
                row = subs.get(params[0])
                self._rows = [row] if row else []
            elif "from submissions where slug = %s" in q:
                self._rows = [s for s in subs.values() if s["slug"] == params[0]]
            elif "from submissions where parent_id = %s" in q:
                self._rows = [s for s in subs.values() if s["parent_id"] == params[0]]
            elif "from submissions where is_baseline = true" in q:
                self._rows = [s for s in subs.values() if s["is_baseline"]]
            elif "from benchmark_runs r" in q and "where r.submission_id = %s" in q:
                self._rows = [r for r in runs if r["submission_id"] == params[0]]
            elif "from benchmark_runs" in q and "submission_id = any" in q:
                ids = set(params[0])
                self._rows = [r for r in runs if r["submission_id"] in ids]
            elif "from benchmark_runs" in q and "where submission_id = %s and split = 'dev'" in q:
                self._rows = [r for r in runs if r["submission_id"] == params[0] and r["split"] == "dev"]
            elif "from benchmark_runs" in q:
                self._rows = list(runs)
            else:
                self._rows = []

        def fetchone(self) -> Any:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[dict[str, Any]]:
            return self._rows

    class _DetailConn:
        def cursor(self) -> _DetailCur:
            return _DetailCur()

        def commit(self) -> None:
            return None

        def rollback(self) -> None:
            return None

    app.dependency_overrides[get_db] = lambda: _DetailConn()
    try:
        client = TestClient(app)

        # 1. GET /api/submissions/{slug} returns dev deltas vs parent & v0
        det_v1 = client.get("/api/submissions/alpha-ci-v1")
        assert det_v1.status_code == 200
        d1 = det_v1.json()
        assert d1["id"] == v1_id
        assert d1["dev_delta_vs_parent"] == 35.5
        assert d1["eval_delta_vs_parent"] is None
        assert d1["delta_vs_parent"] == {"dev_delta_vs_parent": 35.5, "eval_delta_vs_parent": None}
        assert d1["delta_vs_baseline_dev"] == 35.5

        # 2. GET /api/submissions/{slug}/dev-errors accepts slug
        err_resp = client.get("/api/submissions/alpha-ci-v1/dev-errors")
        assert err_resp.status_code == 200
        assert err_resp.json()["submission_id"] == v1_id
        assert err_resp.json()["split"] == "dev"

        # 3. GET /api/compare?a={slug}&b={slug} includes pipeline_diff & architecture_json_diff
        cmp_resp = client.get("/api/compare?a=baseline-ci-v0&b=alpha-ci-v1")
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["submission_a"]["id"] == v0_id
        assert cmp_data["submission_b"]["id"] == v1_id
        assert "BaselineV0Plugin" in cmp_data["submission_a"]["code_snapshot"]["pipeline_source"]
        assert cmp_data["pipeline_diff"]["changed"] is True
        assert cmp_data["pipeline_diff"]["a_path"] == "submissions/baseline_v0/plugin.py"
        assert cmp_data["pipeline_diff"]["b_path"] == "submissions/ci_summary/alpha_v1/pipeline.py"
        assert cmp_data["architecture_json_diff"]["changed"] is True
        assert '"temperature": 0.2' in cmp_data["architecture_json_diff"]["a_json"]
        assert '"temperature": 0.0' in cmp_data["architecture_json_diff"]["b_json"]

        # 4. POST /api/submissions with unresolvable parent_id -> 404
        missing_parent = {
            "agent_name": "Agent Gamma",
            "version_tag": "v1",
            "category": "ci_summary",
            "parent_id": "nonexistent-parent-slug",
            "model_config": {"provider": "9router", "model": "cx/gpt-6.1-terra"},
            "architecture_graph": {"nodes": [{"id": "n1", "label": "In", "type": "input"}], "edges": []},
        }
        r404 = client.post("/api/submissions", json=missing_parent)
        assert r404.status_code == 404
    finally:
        app.dependency_overrides.clear()



