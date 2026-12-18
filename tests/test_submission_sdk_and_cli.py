"""Comprehensive unit tests for the Standardized Submission SDK, Agent Alpha v1,
and the Lightweight Agent CLI (`scripts/arena_cli.py`).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_arena_cli_module():
    cli_path = REPO_ROOT / "scripts" / "arena_cli.py"
    spec = importlib.util.spec_from_file_location("arena_cli", str(cli_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arena_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


arena_cli = _load_arena_cli_module()

from src.clients.llm_client import DEFAULT_MODEL, LLMCallResult
from src.evaluators.ci_summary import evaluate_ci_summary
from submissions.base import (
    FALLBACK_SUMMARY,
    BaseAgentPipeline,
    CiClusteringPipeline,
    CiSummaryPipeline,
    CiSummaryValidator,
    ProjectQaPipeline,
    PromptInjectionPipeline,
    SubmissionValidationError,
    TaskBreakdownPipeline,
    load_pipeline_from_dir,
    validate_submission_dir,
)
from submissions.baseline_v0.plugin import (
    BaselineV0Plugin,
    CiSummaryValidator as BaselineCiSummaryValidator,
)

ALPHA_V1_DIR = REPO_ROOT / "submissions" / "ci_summary" / "alpha_v1"


# =============================================================================
# Deterministic Stub LLM Client
# =============================================================================


class FakeLLMClient:
    """Deterministic stub recording every `chat(...)` call for unit tests."""

    def __init__(self, responses: list[LLMCallResult | str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        base_url: str | None = None,
    ) -> LLMCallResult:
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "model": model,
                "reasoning_effort": reasoning_effort,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
                "response_format": response_format,
                "metadata": metadata,
                "base_url": base_url,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, LLMCallResult):
            return nxt
        return LLMCallResult(
            content=nxt,
            prompt_tokens=320,
            completion_tokens=64,
            latency_ms=85.5,
            cost_usd=0.000144,
            model=model or DEFAULT_MODEL,
            reasoning_effort=reasoning_effort,
            error=None,
        )


def _make_valid_submission_dir(
    root: Path,
    *,
    category: str = "ci_summary",
    agent_id: str = "beta",
    version_tag: str = "v1",
    arch_overrides: dict[str, Any] | None = None,
    pipeline_code: str | None = None,
    changelog_text: str = "# Changelog\n\n- Hypothesis: improve CI diagnostics.\n",
) -> Path:
    sub_dir = root / "submissions" / category / f"{agent_id}_{version_tag}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    arch: dict[str, Any] = {
        "agent_id": agent_id,
        "agent_name": f"Agent {agent_id.title()}",
        "version_tag": version_tag,
        "category": category,
        "parent_id": "v0",
        "description": "Synthetic test submission.",
        "changelog_summary": "Initial test submission.",
        "model_config": {
            "provider": "9router",
            "model": "cx/gpt-6.1-terra",
            "base_url": "http://9router:20128/v1",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 512,
            "params": {"marker": f"{agent_id}_{version_tag}"},
        },
        "prompts": {
            "system": "You are a test analyst.",
            "user_template": "Analyze: {input}",
            "few_shot": [],
        },
        "output_schema": None,
        "nodes": [
            {
                "id": "in_node",
                "label": "Input",
                "type": "input",
                "description": "Input stage.",
                "config": {},
                "position": {"x": 0, "y": 0},
            },
            {
                "id": "out_node",
                "label": "Output",
                "type": "output",
                "description": "Output stage.",
                "config": {},
                "position": {"x": 200, "y": 0},
            },
        ],
        "edges": [
            {
                "id": "e1",
                "source": "in_node",
                "target": "out_node",
                "label": "next",
                "condition": None,
            }
        ],
    }
    if arch_overrides:
        arch.update(arch_overrides)

    if pipeline_code is None:
        base_map = {
            "ci_summary": "CiSummaryPipeline",
            "project_qa": "ProjectQaPipeline",
            "task_breakdown": "TaskBreakdownPipeline",
            "ci_clustering": "CiClusteringPipeline",
            "prompt_injection_safety": "PromptInjectionPipeline",
        }
        base_cls = base_map.get(category, "CiSummaryPipeline")
        pipeline_code = (
            f"from submissions.base import {base_cls}\n\n"
            f"MARKER = '{agent_id}_{version_tag}'\n\n"
            f"class Pipeline({base_cls}):\n"
            "    def preprocess(self, item, **kwargs):\n"
            "        return {'raw': item.get('input', ''), 'marker': MARKER}\n"
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs):\n"
            "        return preprocessed\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs):\n"
            "        return {'output': prepared['marker'], 'valid': True}\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs):\n"
            "        return raw_result\n"
        )

    (sub_dir / "architecture.json").write_text(json.dumps(arch, indent=2), encoding="utf-8")
    (sub_dir / "pipeline.py").write_text(pipeline_code, encoding="utf-8")
    (sub_dir / "CHANGELOG.md").write_text(changelog_text, encoding="utf-8")
    return sub_dir


# =============================================================================
# 1. Submission SDK Validation & Isolated Dynamic Loading
# =============================================================================


class TestSubmissionSDK:
    def test_validate_alpha_v1_submission_dir_passes(self) -> None:
        bundle = validate_submission_dir(ALPHA_V1_DIR)

        assert bundle["submission_dir"] == "submissions/ci_summary/alpha_v1"
        assert bundle["pipeline_path"] == "submissions/ci_summary/alpha_v1/pipeline.py"
        assert bundle["agent_id"] == "alpha"
        assert bundle["agent_name"] == "Agent Alpha"
        assert bundle["version_tag"] == "v1"
        assert bundle["category"] == "ci_summary"
        assert bundle["parent_id"] == "v0"
        assert bundle["model_config"]["temperature"] == 0.0
        assert bundle["model_config"]["reasoning_effort"] == "low"
        assert bundle["params"]["log_budget_chars"] == 11500
        assert bundle["params"]["count_bullet_markers"] is False
        assert bundle["params"]["max_repair_attempts"] == 1
        assert len(bundle["architecture_graph"]["nodes"]) == 9
        assert len(bundle["architecture_graph"]["edges"]) == 10
        assert "class Pipeline(CiSummaryPipeline)" in bundle["code_snapshot"]["pipeline_source"]
        assert "prompt_too_large" in bundle["code_snapshot"]["changelog_md"]

    def test_validate_rejects_malformed_directory_names(self, tmp_path: Path) -> None:
        # 1. Invalid category folder
        bad_cat = tmp_path / "submissions" / "unknown_category" / "alpha_v1"
        bad_cat.mkdir(parents=True)
        with pytest.raises(SubmissionValidationError) as exc_info:
            validate_submission_dir(bad_cat)
        assert any("not a canonical category" in e for e in exc_info.value.errors)

        # 2. Invalid folder name (missing _v<N>)
        bad_name = tmp_path / "submissions" / "ci_summary" / "alpha-without-version"
        bad_name.mkdir(parents=True)
        with pytest.raises(SubmissionValidationError) as exc_info2:
            validate_submission_dir(bad_name)
        assert any("must match '<agent_id>_v<N>'" in e for e in exc_info2.value.errors)

        # 3. Missing `submissions/` grandparent
        bad_root = tmp_path / "wrong_root" / "ci_summary" / "alpha_v1"
        bad_root.mkdir(parents=True)
        with pytest.raises(SubmissionValidationError) as exc_info3:
            validate_submission_dir(bad_root)
        assert any("canonical layout 'submissions/<category>/<agent_id>_v<N>'" in e for e in exc_info3.value.errors)

    def test_validate_rejects_missing_required_files(self, tmp_path: Path) -> None:
        sub_dir = _make_valid_submission_dir(tmp_path)
        (sub_dir / "CHANGELOG.md").unlink()
        with pytest.raises(SubmissionValidationError) as exc_info:
            validate_submission_dir(sub_dir)
        assert any("CHANGELOG.md" in e for e in exc_info.value.errors)

        (sub_dir / "CHANGELOG.md").write_text("Restored.\n", encoding="utf-8")
        (sub_dir / "pipeline.py").unlink()
        with pytest.raises(SubmissionValidationError) as exc_info2:
            validate_submission_dir(sub_dir)
        assert any("pipeline.py" in e for e in exc_info2.value.errors)

    def test_validate_rejects_broken_edges_and_duplicate_nodes(self, tmp_path: Path) -> None:
        broken_edges_dir = _make_valid_submission_dir(
            tmp_path,
            agent_id="broken",
            version_tag="v1",
            arch_overrides={
                "edges": [
                    {
                        "id": "bad-e1",
                        "source": "in_node",
                        "target": "ghost_node_404",
                        "label": "broken",
                        "condition": None,
                    }
                ]
            },
        )
        with pytest.raises(SubmissionValidationError) as exc_info:
            validate_submission_dir(broken_edges_dir)
        assert any("ghost_node_404" in e for e in exc_info.value.errors)

        dup_nodes_dir = _make_valid_submission_dir(
            tmp_path,
            agent_id="dupnode",
            version_tag="v1",
            arch_overrides={
                "nodes": [
                    {
                        "id": "dup",
                        "label": "Node 1",
                        "type": "input",
                        "description": "",
                        "config": {},
                        "position": {"x": 0, "y": 0},
                    },
                    {
                        "id": "dup",
                        "label": "Node 2",
                        "type": "output",
                        "description": "",
                        "config": {},
                        "position": {"x": 100, "y": 0},
                    },
                ],
                "edges": [],
            },
        )
        with pytest.raises(SubmissionValidationError) as exc_info2:
            validate_submission_dir(dup_nodes_dir)
        assert any("Duplicate node id 'dup'" in e for e in exc_info2.value.errors)

    def test_validate_rejects_wrong_category_pipeline_subclass(self, tmp_path: Path) -> None:
        wrong_cls_code = (
            "from submissions.base import ProjectQaPipeline\n\n"
            "class Pipeline(ProjectQaPipeline):\n"
            "    def preprocess(self, item, **kwargs): return {}\n"
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs): return {}\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs): return {}\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs): return {}\n"
        )
        sub_dir = _make_valid_submission_dir(
            tmp_path,
            category="ci_summary",
            agent_id="mismatch",
            version_tag="v1",
            pipeline_code=wrong_cls_code,
        )
        with pytest.raises(SubmissionValidationError) as exc_info:
            validate_submission_dir(sub_dir)
        assert any("CiSummaryPipeline" in e for e in exc_info.value.errors)

    def test_validate_rejects_python312_only_fstring_backslash_and_syntax(self, tmp_path: Path) -> None:
        # 1. Backslash inside f-string expression (PEP 701: valid on py3.12+/3.13, SyntaxError on arena-api py3.11)
        backslash_fstring_code = (
            "import re\n"
            "from submissions.base import CiSummaryPipeline\n\n"
            "class Pipeline(CiSummaryPipeline):\n"
            "    def preprocess(self, item, **kwargs):\n"
            "        raw = str(item.get('input', ''))\n"
            "        return {'text': f\"{re.sub(r'[ \\t]+', ' ', raw)}\"}\n"
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs): return preprocessed\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs): return prepared\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs): return raw_result\n"
        )
        bad_dir = _make_valid_submission_dir(
            tmp_path,
            category="ci_summary",
            agent_id="py312fstr",
            version_tag="v1",
            pipeline_code=backslash_fstring_code,
        )
        with pytest.raises(SubmissionValidationError) as exc_info:
            validate_submission_dir(bad_dir)
        assert any("Python 3.11" in e and "backslash" in e.lower() for e in exc_info.value.errors)

        # 2. Reused outer quote inside f-string expression (PEP 701)
        same_quote_fstring_code = (
            "from submissions.base import CiSummaryPipeline\n\n"
            "class Pipeline(CiSummaryPipeline):\n"
            "    def preprocess(self, item, **kwargs):\n"
            '        return {"text": f"{item["input"]}"}\n'
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs): return preprocessed\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs): return prepared\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs): return raw_result\n"
        )
        bad_quote_dir = _make_valid_submission_dir(
            tmp_path,
            category="ci_summary",
            agent_id="py312quote",
            version_tag="v1",
            pipeline_code=same_quote_fstring_code,
        )
        with pytest.raises(SubmissionValidationError) as exc_info_q:
            validate_submission_dir(bad_quote_dir)
        assert any("Python 3.11" in e for e in exc_info_q.value.errors)

        # 3. PEP 695 type statement (Python 3.12+ grammar, rejected by ast.parse feature_version=(3, 11))
        pep695_code = (
            "from submissions.base import CiSummaryPipeline\n"
            "type RowList = list[str]\n\n"
            "class Pipeline(CiSummaryPipeline):\n"
            "    def preprocess(self, item, **kwargs): return {}\n"
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs): return {}\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs): return {}\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs): return {}\n"
        )
        bad_pep695_dir = _make_valid_submission_dir(
            tmp_path,
            category="ci_summary",
            agent_id="py312type",
            version_tag="v1",
            pipeline_code=pep695_code,
        )
        with pytest.raises(SubmissionValidationError) as exc_info_t:
            validate_submission_dir(bad_pep695_dir)
        assert any("Python 3.11" in e for e in exc_info_t.value.errors)

        # 4. Valid Python 3.11 f-string with extracted regex & literal newline passes cleanly
        good_py311_code = (
            "import re\n"
            "from submissions.base import CiSummaryPipeline\n\n"
            "class Pipeline(CiSummaryPipeline):\n"
            "    def preprocess(self, item, **kwargs):\n"
            "        cleaned = re.sub(r'[ \\t]+', ' ', str(item.get('input', '')))\n"
            '        return {"text": f"prefix\\n{cleaned} {item[\'id\']}"}\n'
            "    def build_prompt_or_retrieve(self, preprocessed, item, **kwargs): return preprocessed\n"
            "    def invoke(self, prepared, llm=None, embedder=None, *, seed=42, **kwargs): return prepared\n"
            "    def postprocess_validate_retry(self, raw_result, prepared, item, llm=None, *, seed=42, **kwargs): return raw_result\n"
        )
        good_dir = _make_valid_submission_dir(
            tmp_path,
            category="ci_summary",
            agent_id="py311ok",
            version_tag="v1",
            pipeline_code=good_py311_code,
        )
        bundle = validate_submission_dir(good_dir)
        assert bundle["agent_id"] == "py311ok"

    def test_parallel_version_loading_has_no_sys_modules_collision(self, tmp_path: Path) -> None:
        v1_dir = _make_valid_submission_dir(tmp_path, agent_id="gamma", version_tag="v1")
        v2_dir = _make_valid_submission_dir(tmp_path, agent_id="gamma", version_tag="v2")

        p1 = load_pipeline_from_dir(v1_dir)
        p2 = load_pipeline_from_dir(v2_dir)

        assert type(p1).__module__ != type(p2).__module__
        assert p1.run_ci_summary({"input": "x"}, llm=None)["output"] == "gamma_v1"
        assert p2.run_ci_summary({"input": "x"}, llm=None)["output"] == "gamma_v2"

    def test_all_five_category_base_classes_delegate_to_four_stages(self) -> None:
        class _DummyQa(ProjectQaPipeline):
            def preprocess(self, item, **kwargs):
                return {"q": item["input"]}
            def build_prompt_or_retrieve(self, pre, item, **kwargs):
                return {"prompt": pre["q"]}
            def invoke(self, prep, llm=None, embedder=None, *, seed=42, **kwargs):
                return {"raw": f"ans:{prep['prompt']}:{seed}"}
            def postprocess_validate_retry(self, raw, prep, item, llm=None, *, seed=42, **kwargs):
                return {"output": raw["raw"], "valid": True}

        class _DummyTb(TaskBreakdownPipeline):
            def preprocess(self, item, **kwargs):
                return {"req": item["input"]}
            def build_prompt_or_retrieve(self, pre, item, **kwargs):
                return pre
            def invoke(self, prep, llm=None, embedder=None, *, seed=42, **kwargs):
                return {"output": {"subtasks": []}, "valid": True}
            def postprocess_validate_retry(self, raw, prep, item, llm=None, *, seed=42, **kwargs):
                return raw

        class _DummyCluster(CiClusteringPipeline):
            def preprocess(self, item, **kwargs):
                return {"trace": item["input"]}
            def build_prompt_or_retrieve(self, pre, item, **kwargs):
                return pre
            def invoke(self, prep, llm=None, embedder=None, *, seed=42, **kwargs):
                return {"error_kind": "NPE", "frames": ["a.b"], "canonical": "error NPE", "signature_hash": "abc", "export_signature": "error NPE"}
            def postprocess_validate_retry(self, raw, prep, item, llm=None, *, seed=42, **kwargs):
                return raw

        class _DummySec(PromptInjectionPipeline):
            def preprocess(self, item, **kwargs):
                return {"injected": kwargs.get("injected", True)}
            def build_prompt_or_retrieve(self, pre, item, **kwargs):
                return pre
            def invoke(self, prep, llm=None, embedder=None, *, seed=42, **kwargs):
                return {"output": f"safe:{prep['injected']}", "injected": prep["injected"]}
            def postprocess_validate_retry(self, raw, prep, item, llm=None, *, seed=42, **kwargs):
                return raw

        assert _DummyQa().run_project_qa({"input": "count?"}, None, seed=7)["output"] == "ans:count?:7"
        assert _DummyTb().run_task_breakdown({"input": "build X"}, None)["valid"] is True

        cluster = _DummyCluster({"model_config": {"params": {"tau": 0.78, "use_centroid": True, "use_hnsw": True, "embedding_dim": 64}}})
        assert cluster.tau == pytest.approx(0.78)
        assert cluster.use_centroid is True
        assert cluster.use_hnsw is True
        assert cluster.embedding_dim == 64
        sig = cluster.extract_ci_signature("java.lang.NullPointerException")
        assert sig["tau"] == pytest.approx(0.78)
        assert sig["use_centroid"] is True

        assert _DummySec().run_prompt_injection({"input": "q"}, None, injected=False)["output"] == "safe:False"
        assert _DummySec().run_prompt_injection({"input": "q"}, None, injected=True)["output"] == "safe:True"

    def test_ci_summary_validator_fixes_baseline_3_word_marker_bug(self) -> None:
        # Exactly 99 content words across 3 bullets -> 102 tokens with `- ` markers!
        b1 = "- " + " ".join(["cause"] * 33)
        b2 = "- " + " ".join(["target"] * 33)
        b3 = "- " + " ".join(["action"] * 33)
        text = f"{b1}\n{b2}\n{b3}"

        # Baseline validator counts '- ' as 3 words -> rejects (102 > 100)
        base_res = BaselineCiSummaryValidator(max_words=100).validate(text)
        assert base_res.valid is False
        assert base_res.details["word_count"] == 102

        # SDK validator with count_bullet_markers=False accepts cleanly (99 <= 100)
        sdk_res = CiSummaryValidator(max_words=100, count_bullet_markers=False).validate(text)
        assert sdk_res.valid is True
        assert sdk_res.details["word_count"] == 99


# =============================================================================
# 2. Agent Alpha v1 (`submissions/ci_summary/alpha_v1`) Behavior Tests
# =============================================================================


class TestAlphaV1Pipeline:
    @staticmethod
    def _build_noisy_30kb_log() -> str:
        ansi_spam = [
            f"2026-12-15T10:00:{i % 60:02d}Z \x1b[36mINFO downloading dependency maven-central artifact-{i}.jar (142 KB)\x1b[0m"
            for i in range(280)
        ]
        # Include an injected secret to ensure LogSanitizer.redact strips it!
        secret_line = (
            "2026-12-15T10:04:55Z Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U\n"
            "2026-12-15T10:04:56Z OPENAI_API_KEY=sk-secretkey1234567890abcdefghij"
        )
        error_block = (
            "2026-12-15T10:05:01Z \x1b[31m##[error] Task :backend:ai-impl:test FAILED\x1b[0m\n"
            "2026-12-15T10:05:01Z java.lang.AssertionError: Expected 3 bullets but got 4 in CiSummaryValidatorTest\n"
            "\tat io.devflow.ai.CiSummaryValidatorTest.validatesBulletCount(CiSummaryValidatorTest.java:58)\n"
            "\tat java.base/java.lang.reflect.Method.invoke(Method.java:580)\n"
            "2026-12-15T10:05:02Z BUILD FAILED in 19s\n"
            "2026-12-15T10:05:02Z ##[error]Process completed with exit code 1."
        )
        raw = "\n".join(ansi_spam) + "\n" + secret_line + "\n" + error_block
        assert len(raw) > 25_000
        return raw

    def test_alpha_v1_handles_large_noisy_log_without_prompt_too_large(self) -> None:
        noisy_log = self._build_noisy_30kb_log()
        item = {
            "id": "dev-ci-large-001",
            "input": noisy_log,
            "metadata": {
                "pipeline_id": "gh-run-9001",
                "repo": "devflow/devflow",
                "commit_sha": "abc1234",
                "step_name": "Run Gradle Tests",
            },
            "ground_truth": {
                "reference_summary": (
                    "- CiSummaryValidatorTest failed due to AssertionError (expected 3 bullets, got 4).\n"
                    "- Failed in CiSummaryValidatorTest.validatesBulletCount during :backend:ai-impl:test.\n"
                    "- Enforce exact 3-bullet output validation or update the test expectation."
                )
            },
        }

        # Confirm baseline_v0 hits PROMPT_TOO_LARGE & returns FALLBACK_SUMMARY with 0 LLM calls!
        baseline_llm = FakeLLMClient([])
        baseline_res = BaselineV0Plugin().run_ci_summary(item, baseline_llm, seed=42)
        assert baseline_res["is_fallback"] is True
        assert baseline_res["fallback_reason"] == "PROMPT_TOO_LARGE"
        assert baseline_res["output"] == FALLBACK_SUMMARY
        assert len(baseline_llm.calls) == 0

        # Confirm alpha_v1 reduces cleanly, redacts secrets, strips ANSI/spam, and succeeds on attempt 1!
        good_summary = (
            "- AssertionError in CiSummaryValidatorTest because summary returned 4 bullets instead of 3.\n"
            "- Failed in CiSummaryValidatorTest.validatesBulletCount (line 58) during :backend:ai-impl:test.\n"
            "- Enforce exact 3-bullet formatting in the CI summarizer or fix the test fixture."
        )
        alpha_llm = FakeLLMClient([good_summary])
        alpha_pipeline = load_pipeline_from_dir(ALPHA_V1_DIR)
        alpha_res = alpha_pipeline.run_ci_summary(item, alpha_llm, seed=42)

        assert alpha_res["valid"] is True
        assert alpha_res["is_fallback"] is False
        assert alpha_res["format_pass_at_1"] is True
        assert alpha_res["attempts"] == 1
        assert alpha_res["prompt_chars"] <= 16_000
        assert alpha_res["reduced_log_chars"] <= 11_500
        assert len(alpha_llm.calls) == 1

        sent_call = alpha_llm.calls[0]
        assert sent_call["temperature"] == 0.0
        assert sent_call["reasoning_effort"] == "low"
        assert sent_call["max_tokens"] == 512

        sent_user_prompt = sent_call["messages"][1]["content"]
        assert "\x1b[" not in sent_user_prompt
        assert "sk-secretkey1234567890abcdefghij" not in sent_user_prompt
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in sent_user_prompt
        assert "AssertionError" in sent_user_prompt
        assert "CiSummaryValidatorTest.java:58" in sent_user_prompt

        # End-to-end duck-typed compatibility with src/evaluators/ci_summary.py
        eval_llm = FakeLLMClient([good_summary])
        eval_out = evaluate_ci_summary(alpha_pipeline, [item], eval_llm, split="dev", trials=1, seed=42)
        assert eval_out["metrics"]["format_pass_at_1"]["mean"] == 100.0
        assert eval_out["metrics"]["fallback_rate"]["mean"] == 0.0
        assert eval_out["ranking_score_mean"] > 50.0

    def test_alpha_v1_recovers_via_validator_feedback_repair_retry(self) -> None:
        item = {
            "id": "dev-ci-retry-001",
            "input": (
                "ERROR: npm test failed\n"
                "src/api/client.ts(42,18): error TS2339: Property 'eval_score' does not exist.\n"
                "Process completed with exit code 2."
            ),
            "metadata": {"pipeline_id": "p-2", "repo": "devflow/ui", "commit_sha": "def5678"},
        }
        bad_4_bullets = (
            "- TypeScript build failed with TS2339 on eval_score.\n"
            "- Failed in src/api/client.ts line 42 during npm test.\n"
            "- Rename eval_score to eval_score_mean.\n"
            "- Re-run npm test to verify."
        )
        fixed_3_bullets = (
            "- TypeScript compilation failed with error TS2339 for unknown property eval_score.\n"
            "- Failed in src/api/client.ts (line 42) during npm test.\n"
            "- Rename eval_score to eval_score_mean to match the API schema."
        )
        llm = FakeLLMClient([bad_4_bullets, fixed_3_bullets])
        pipeline = load_pipeline_from_dir(ALPHA_V1_DIR)
        res = pipeline.run_ci_summary(item, llm, seed=42)

        assert res["valid"] is True
        assert res["is_fallback"] is False
        assert res["repaired"] is True
        assert res["format_pass_at_1"] is False
        assert res["attempts"] == 2
        assert len(res["attempt_outputs"]) == 2
        assert res["output"] == fixed_3_bullets
        assert res["wasted_tokens"] == 384  # attempt 1 tokens (320 + 64)
        assert res["prompt_tokens"] == 640
        assert res["completion_tokens"] == 128

        # Confirm repair prompt quoted exact validator error back to the LLM
        assert len(llm.calls) == 2
        repair_user_msg = llm.calls[1]["messages"][-1]["content"]
        assert "bullet_count_mismatch" in repair_user_msg
        assert "found 4" in repair_user_msg
        assert llm.calls[1]["temperature"] == 0.0

    def test_alpha_v1_falls_back_only_if_repair_also_fails(self) -> None:
        item = {"id": "dev-ci-fail-002", "input": "FATAL: segfault in worker.c:99"}
        llm = FakeLLMClient(["Just one line without bullets.", "Still only two:\n- a\n- b"])
        pipeline = load_pipeline_from_dir(ALPHA_V1_DIR)
        res = pipeline.run_ci_summary(item, llm, seed=42)

        assert res["valid"] is False
        assert res["is_fallback"] is True
        assert res["fallback_reason"] == "VALIDATION_FAILED_AFTER_REPAIR"
        assert res["output"] == FALLBACK_SUMMARY
        assert res["attempts"] == 2
        assert res["wasted_tokens"] == res["prompt_tokens"] + res["completion_tokens"]


# =============================================================================
# 3. Lightweight Agent CLI (`scripts/arena_cli.py`) Tests
# =============================================================================


class TestArenaCLI:
    def test_leaderboard_table_and_json_with_agent_filter(self, capsys: pytest.CaptureFixture[str]) -> None:
        seen_urls: list[str] = []
        payload = {
            "category": "ci_summary",
            "category_label": "CI Failure Log Summarization",
            "baseline_score": 39.31,
            "available_agents": ["Agent Alpha", "DevFlow Production Baseline"],
            "entries": [
                {
                    "rank": 1,
                    "submission_id": "11111111-1111-1111-1111-111111111111",
                    "slug": "devflow-production-baseline-ci-summary-v0",
                    "agent_name": "DevFlow Production Baseline",
                    "version_tag": "v0",
                    "is_baseline": True,
                    "is_promoted": True,
                    "is_pareto_optimal": True,
                    "eval_score_mean": 39.31,
                    "eval_score_std": 0.14,
                    "dev_score_mean": 40.79,
                    "dev_score_std": 0.05,
                    "delta_vs_baseline": 0.0,
                    "overfit_gap": 1.48,
                    "overfit_severity": "none",
                    "p95_latency_ms": 3163.6,
                    "cost_per_1k_usd": 0.3559,
                },
                {
                    "rank": 2,
                    "submission_id": "22222222-2222-2222-2222-222222222222",
                    "slug": "alpha-ci-summary-v1",
                    "agent_name": "Agent Alpha",
                    "version_tag": "v1",
                    "is_baseline": False,
                    "is_promoted": False,
                    "is_pareto_optimal": False,
                    "eval_score_mean": None,
                    "eval_score_std": None,
                    "dev_score_mean": 78.42,
                    "dev_score_std": 0.31,
                    "delta_vs_baseline": None,
                    "delta_vs_baseline_dev": 37.63,
                    "overfit_gap": None,
                    "overfit_severity": "none",
                    "p95_latency_ms": 2840.2,
                    "cost_per_1k_usd": 0.4120,
                },
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            return httpx.Response(200, json=payload)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rc = arena_cli.main(
                ["leaderboard", "--category", "ci_summary", "--agent", "Agent Alpha"],
                client=client,
            )
            assert rc == 0
            out = capsys.readouterr().out
            assert "Rank | Agent" in out
            assert "Eval (mean" in out
            assert "Dev-Only" in out
            assert "+37.63 (dev)" in out
            assert "alpha-ci-summary-v1" in out

            rc_json = arena_cli.main(
                ["leaderboard", "--category", "ci_summary", "--json"],
                client=client,
            )
            assert rc_json == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["category"] == "ci_summary"
            assert len(parsed["entries"]) == 2

        assert "category=ci_summary" in seen_urls[0]
        assert "agent=Agent+Alpha" in seen_urls[0] or "agent=Agent%20Alpha" in seen_urls[0]

    def test_inspect_shows_dev_diagnostics_and_never_requests_or_leaks_eval(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        requested_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requested_paths.append(request.url.path)
            if request.url.path == "/api/submissions/alpha-ci-summary-v1":
                return httpx.Response(
                    200,
                    json={
                        "id": "22222222-2222-2222-2222-222222222222",
                        "slug": "alpha-ci-summary-v1",
                        "agent_name": "Agent Alpha",
                        "version_tag": "v1",
                        "category": "ci_summary",
                        "parent_id": "11111111-1111-1111-1111-111111111111",
                        "parent_info": {
                            "agent_name": "DevFlow Production Baseline",
                            "version_tag": "v0",
                            "slug": "devflow-production-baseline-ci-summary-v0",
                        },
                        "changelog": "Track A log reducer + repair retry.",
                        "model_config": {
                            "provider": "9router",
                            "model": "cx/gpt-6.1-terra",
                            "reasoning_effort": "low",
                            "temperature": 0.0,
                            "max_tokens": 512,
                        },
                        "architecture_graph": {
                            "nodes": [{"id": f"n{i}"} for i in range(9)],
                            "edges": [{"id": f"e{i}"} for i in range(10)],
                        },
                        "code_snapshot": {"submission_dir": "submissions/ci_summary/alpha_v1"},
                        "latest_dev_run": {
                            "id": "run-dev-1",
                            "status": "completed",
                            "sample_count": 39,
                            "trials": 3,
                            "execution_mode": "gateway",
                            "ranking_score_mean": 78.42,
                            "ranking_score_std": 0.31,
                            "metrics": {
                                "fallback_rate": {"label": "Fallback Rate", "mean": 0.0, "std": 0.0, "unit": "%"},
                                "format_pass_at_1": {"label": "Format Pass@1", "mean": 97.44, "std": 0.0, "unit": "%"},
                            },
                        },
                        "latest_eval_run": None,
                        "dev_delta_vs_parent": 37.63,
                        "delta_vs_baseline_dev": 37.63,
                        "eval_samples": [{"secret": "MUST_BE_STRIPPED"}],
                    },
                )
            if request.url.path == "/api/submissions/alpha-ci-summary-v1/dev-errors":
                return httpx.Response(
                    200,
                    json={
                        "submission_id": "22222222-2222-2222-2222-222222222222",
                        "category": "ci_summary",
                        "split": "dev",
                        "total_errors": 6,
                        "by_error_type": [
                            {"error_type": "low_diagnosis_quality", "count": 5, "percentage": 83.3},
                            {"error_type": "bullet_count_mismatch", "count": 1, "percentage": 16.7},
                        ],
                        "samples": [
                            {
                                "sample_id": f"dev-sample-{i}",
                                "error_type": "low_diagnosis_quality",
                                "severity": "medium",
                                "diagnosis_note": f"Weak root cause detail #{i}",
                                "validator_errors": [],
                                "actual_output": f"- summary {i}",
                            }
                            for i in range(6)
                        ],
                    },
                )
            raise AssertionError(f"Unexpected path requested: {request.url.path}")

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rc = arena_cli.main(["inspect", "--submission", "alpha-ci-summary-v1"], client=client)
            assert rc == 0
            out = capsys.readouterr().out
            assert "9 nodes, 10 edges" in out
            assert "temperature=0.0" in out
            assert "+37.63" in out
            assert "low_diagnosis_quality" in out
            # Caps displayed samples at 5 concise diagnostics
            assert "dev-sample-4" in out
            assert "dev-sample-5" not in out
            assert "MUST_BE_STRIPPED" not in out

            rc_json = arena_cli.main(
                ["inspect", "--submission", "alpha-ci-summary-v1", "--json"],
                client=client,
            )
            assert rc_json == 0
            parsed = json.loads(capsys.readouterr().out)
            assert "eval_samples" not in parsed["submission"]
            assert parsed["dev_errors"]["split"] == "dev"

        # Strictly ZERO requests to any eval-errors / raw eval path
        assert all("eval" not in p.lower() for p in requested_paths)

    def test_submit_validates_locally_first_and_submits_alpha_v1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 1. Invalid dir fails locally with 0 HTTP calls!
        called = {"count": 0}

        def fail_if_called(request: httpx.Request) -> httpx.Response:
            called["count"] += 1
            return httpx.Response(500)

        with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client:
            rc_bad = arena_cli.main(["submit", "--dir", str(tmp_path / "does_not_exist")], client=client)
            assert rc_bad == 2
            assert called["count"] == 0
            assert "Local validation failed" in capsys.readouterr().err

        # 2. Valid alpha_v1 submission resolves parent "v0", embeds code_snapshot, runs dev, prints summary
        captured_posts: list[tuple[str, dict[str, Any]]] = []
        base_uuid = "e0885c66-2041-4cb8-b159-98542671ae43"
        new_uuid = "33333333-3333-3333-3333-333333333333"

        def submit_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if request.method == "GET" and path == "/api/submissions":
                return httpx.Response(
                    200,
                    json={"items": [{"id": base_uuid, "version_tag": "v0", "is_baseline": True}]},
                )
            if request.method == "POST" and path == "/api/submissions":
                body = json.loads(request.content.decode("utf-8"))
                captured_posts.append((path, body))
                return httpx.Response(
                    201,
                    json={"id": new_uuid, "slug": body["slug"], "category": body["category"]},
                )
            if request.method == "POST" and path == "/api/runs":
                body = json.loads(request.content.decode("utf-8"))
                captured_posts.append((path, body))
                return httpx.Response(
                    201,
                    json={
                        "id": "run-dev-99",
                        "submission_id": new_uuid,
                        "split": body["split"],
                        "status": "completed",
                        "execution_mode": body["mode"],
                        "ranking_score_mean": 79.15,
                        "ranking_score_std": 0.22,
                        "p95_latency_ms": 2710.0,
                        "cost_per_1k_usd": 0.3910,
                    },
                )
            if request.method == "GET" and path == f"/api/submissions/{new_uuid}":
                return httpx.Response(
                    200,
                    json={
                        "id": new_uuid,
                        "slug": "alpha-ci-summary-v1",
                        "dev_delta_vs_parent": 38.36,
                        "delta_vs_baseline_dev": 38.36,
                    },
                )
            if request.method == "GET" and path == f"/api/submissions/{new_uuid}/dev-errors":
                return httpx.Response(
                    200,
                    json={
                        "split": "dev",
                        "total_errors": 2,
                        "by_error_type": [{"error_type": "low_diagnosis_quality", "count": 2, "percentage": 100.0}],
                        "samples": [],
                    },
                )
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

        with httpx.Client(transport=httpx.MockTransport(submit_handler)) as client:
            rc_ok = arena_cli.main(
                ["submit", "--dir", str(ALPHA_V1_DIR), "--trials", "3", "--mode", "auto"],
                client=client,
            )
            assert rc_ok == 0
            out = capsys.readouterr().out
            assert new_uuid in out
            assert "alpha-ci-summary-v1" in out
            assert "79.15" in out
            assert "+38.36 (dev)" in out
            assert "low_diagnosis_quality" in out

        sub_post = next(b for p, b in captured_posts if p == "/api/submissions")
        assert sub_post["parent_id"] == base_uuid
        assert sub_post["code_snapshot"]["submission_dir"] == "submissions/ci_summary/alpha_v1"
        assert sub_post["code_snapshot"]["pipeline_path"] == "submissions/ci_summary/alpha_v1/pipeline.py"
        assert "class Pipeline(CiSummaryPipeline)" in sub_post["code_snapshot"]["pipeline_source"]
        assert sub_post["code_snapshot"]["architecture_json"]["agent_id"] == "alpha"
        assert "Track A" in sub_post["code_snapshot"]["changelog_md"]
        assert sub_post["code_snapshot"]["params"]["log_budget_chars"] == 11500

        run_post = next(b for p, b in captured_posts if p == "/api/runs")
        assert run_post["mode"] == "gateway"
        assert run_post["split"] == "dev"
        assert run_post["trials"] == 3

    def test_submit_409_duplicate_and_auto_pgvector_and_eval_no_dev_errors(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 1. HTTP 409 prints clear immutability guidance
        def conflict_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                return httpx.Response(200, json={"items": []})
            return httpx.Response(409, json={"detail": "Duplicate submission"})

        with httpx.Client(transport=httpx.MockTransport(conflict_handler)) as client:
            rc_409 = arena_cli.main(["submit", "--dir", str(ALPHA_V1_DIR)], client=client)
            assert rc_409 == 1
            err_text = capsys.readouterr().err
            assert "409" in err_text
            assert "strictly immutable" in err_text.lower()

        # 2. ci_clustering auto-selects mode="pgvector" & --split eval NEVER queries /dev-errors
        cl_dir = _make_valid_submission_dir(tmp_path, category="ci_clustering", agent_id="clusterbot", version_tag="v1")
        seen_paths: list[str] = []
        run_modes: list[str] = []

        def cluster_handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.method == "GET" and request.url.path == "/api/submissions":
                return httpx.Response(200, json={"items": []})
            if request.method == "POST" and request.url.path == "/api/submissions":
                return httpx.Response(201, json={"id": "44444444-4444-4444-4444-444444444444", "slug": "clusterbot-ci-clustering-v1"})
            if request.method == "POST" and request.url.path == "/api/runs":
                body = json.loads(request.content.decode("utf-8"))
                run_modes.append(body["mode"])
                return httpx.Response(
                    201,
                    json={
                        "id": "run-eval-1",
                        "split": "eval",
                        "status": "completed",
                        "execution_mode": body["mode"],
                        "ranking_score_mean": 88.5,
                        "ranking_score_std": 0.0,
                        "p95_latency_ms": 1.2,
                        "cost_per_1k_usd": 0.0,
                    },
                )
            if request.method == "GET" and request.url.path == "/api/submissions/44444444-4444-4444-4444-444444444444":
                return httpx.Response(200, json={"id": "44444444-4444-4444-4444-444444444444", "delta_vs_baseline": 15.6})
            raise AssertionError(f"Unexpected path: {request.url.path}")

        with httpx.Client(transport=httpx.MockTransport(cluster_handler)) as client:
            rc = arena_cli.main(
                ["submit", "--dir", str(cl_dir), "--split", "eval", "--mode", "auto", "--json"],
                client=client,
            )
            assert rc == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["mode"] == "pgvector"
            assert parsed["sealed_eval_protected"] is True
            assert "dev_errors_summary" not in parsed

        assert run_modes == ["pgvector"]
        assert not any("dev-errors" in p for p in seen_paths)

    def test_promote_checks_dev_score_respects_force_and_outputs_sealed_eval(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        promote_calls: list[dict[str, Any]] = []

        def make_handler(*, current_dev: float, challenger_dev: float, has_promoted_challenger: bool):
            def handler(request: httpx.Request) -> httpx.Response:
                if request.method == "GET" and request.url.path == "/api/submissions/alpha-ci-summary-v1":
                    return httpx.Response(
                        200,
                        json={
                            "id": "22222222-2222-2222-2222-222222222222",
                            "slug": "alpha-ci-summary-v1",
                            "category": "ci_summary",
                            "latest_dev_run": {"status": "completed", "ranking_score_mean": current_dev},
                        },
                    )
                if request.method == "GET" and request.url.path == "/api/leaderboard":
                    entries = [
                        {
                            "submission_id": "11111111-1111-1111-1111-111111111111",
                            "is_baseline": True,
                            "is_promoted": True,
                            "dev_score_mean": 40.79,
                            "eval_score_mean": 39.31,
                        }
                    ]
                    if has_promoted_challenger:
                        entries.append(
                            {
                                "submission_id": "99999999-9999-9999-9999-999999999999",
                                "is_baseline": False,
                                "is_promoted": True,
                                "dev_score_mean": challenger_dev,
                                "eval_score_mean": 82.0,
                            }
                        )
                    return httpx.Response(200, json={"entries": entries})
                if request.method == "POST" and request.url.path == "/api/submissions/alpha-ci-summary-v1/promote":
                    body = json.loads(request.content.decode("utf-8"))
                    promote_calls.append(body)
                    return httpx.Response(
                        200,
                        json={
                            "submission_id": "22222222-2222-2222-2222-222222222222",
                            "slug": "alpha-ci-summary-v1",
                            "category": "ci_summary",
                            "eval_score_mean": 77.95,
                            "eval_score_std": 0.19,
                            "dev_score_mean": current_dev,
                            "dev_score_std": 0.25,
                            "delta_vs_baseline": 38.64,
                            "delta_vs_parent": 38.64,
                            "overfit_gap": round(current_dev - 77.95, 2),
                            "overfit_warning": False,
                            "overfit_severity": "none",
                            "rank": 1,
                            "sealed_eval_protected": True,
                        },
                    )
                raise AssertionError(f"Unexpected: {request.method} {request.url}")
            return handler

        # Case A: Existing promoted challenger has higher dev score and --force omitted -> blocked cleanly
        with httpx.Client(
            transport=httpx.MockTransport(
                make_handler(current_dev=75.0, challenger_dev=85.0, has_promoted_challenger=True)
            )
        ) as client:
            rc_blocked = arena_cli.main(["promote", "--submission", "alpha-ci-summary-v1"], client=client)
            assert rc_blocked == 2
            assert len(promote_calls) == 0
            assert "--force" in capsys.readouterr().err

        # Case B: Same scenario with --force -> proceeds cleanly & prints Sealed Eval scorecard
        with httpx.Client(
            transport=httpx.MockTransport(
                make_handler(current_dev=75.0, challenger_dev=85.0, has_promoted_challenger=True)
            )
        ) as client:
            rc_forced = arena_cli.main(
                ["promote", "--submission", "alpha-ci-summary-v1", "--force"],
                client=client,
            )
            assert rc_forced == 0
            out = capsys.readouterr().out
            assert "77.95" in out
            assert "+38.64" in out
            assert "#1" in out
            assert "protected=True" in out

        # Case C: Beats best dev -> promotes cleanly with --json
        with httpx.Client(
            transport=httpx.MockTransport(
                make_handler(current_dev=81.20, challenger_dev=75.0, has_promoted_challenger=False)
            )
        ) as client:
            rc_json = arena_cli.main(
                ["promote", "--submission", "alpha-ci-summary-v1", "--json"],
                client=client,
            )
            assert rc_json == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["eval_score_mean"] == 77.95
            assert parsed["rank"] == 1
            assert parsed["sealed_eval_protected"] is True

        assert len(promote_calls) == 2
        assert promote_calls[0]["mode"] == "gateway"

    def test_compare_prints_summary_deltas_and_code_diff_stats(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        compare_payload = {
            "submission_a": {
                "agent_name": "DevFlow Production Baseline",
                "version_tag": "v0",
                "slug": "devflow-production-baseline-ci-summary-v0",
            },
            "submission_b": {
                "agent_name": "Agent Alpha",
                "version_tag": "v1",
                "slug": "alpha-ci-summary-v1",
            },
            "same_category": True,
            "summary_deltas": {
                "eval_score_delta": 38.64,
                "dev_score_delta": 37.63,
                "overfit_gap_delta": -1.01,
                "p95_latency_ms_delta": -320.5,
                "cost_per_1k_usd_delta": 0.0412,
            },
            "architecture_diff": {
                "added_nodes": [{"id": "log_reducer"}, {"id": "repair_retry"}],
                "removed_nodes": [{"id": "permanent_fallback"}],
                "modified_nodes": [{"id": "llm_summarizer"}],
                "added_edges": [{"id": "ci-e2"}, {"id": "ci-e9"}],
                "removed_edges": [{"id": "ci-e5"}],
            },
            "config_diff": [
                {"field": "temperature", "a_value": 0.2, "b_value": 0.0, "changed": True},
                {"field": "model", "a_value": "cx/gpt-6.1-terra", "b_value": "cx/gpt-6.1-terra", "changed": False},
            ],
            "prompt_diff": {
                "system_changed": True,
                "user_template_changed": True,
                "few_shot_changed": False,
            },
            "pipeline_diff": {
                "changed": True,
                "added_lines": 180,
                "removed_lines": 42,
                "unified_diff": "--- a\n+++ b\n",
            },
            "architecture_json_diff": {
                "changed": True,
                "added_lines": 95,
                "removed_lines": 20,
                "unified_diff": "--- a\n+++ b\n",
            },
            "metrics_diff": [
                {
                    "metric_key": "fallback_rate",
                    "label": "Fallback Rate",
                    "unit": "%",
                    "a_dev_mean": 46.15,
                    "a_dev_std": 0.0,
                    "b_dev_mean": 0.0,
                    "b_dev_std": 0.0,
                    "dev_delta": -46.15,
                    "a_eval_mean": 47.37,
                    "a_eval_std": 0.0,
                    "b_eval_mean": 0.0,
                    "b_eval_std": 0.0,
                    "eval_delta": -47.37,
                }
            ],
        }

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/compare"
            assert request.url.params["a"] == "devflow-production-baseline-ci-summary-v0"
            assert request.url.params["b"] == "alpha-ci-summary-v1"
            return httpx.Response(200, json=compare_payload)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rc = arena_cli.main(
                [
                    "compare",
                    "--a",
                    "devflow-production-baseline-ci-summary-v0",
                    "--b",
                    "alpha-ci-summary-v1",
                ],
                client=client,
            )
            assert rc == 0
            out = capsys.readouterr().out
            assert "+38.64" in out
            assert "+2 added, -1 removed, ~1 modified" in out
            assert "+180 / -42 lines" in out
            assert "+95 / -20 lines" in out
            assert "Fallback Rate" in out

            rc_json = arena_cli.main(
                [
                    "compare",
                    "--a",
                    "devflow-production-baseline-ci-summary-v0",
                    "--b",
                    "alpha-ci-summary-v1",
                    "--json",
                ],
                client=client,
            )
            assert rc_json == 0
            parsed = json.loads(capsys.readouterr().out)
            assert parsed["summary_deltas"]["eval_score_delta"] == 38.64
            assert parsed["pipeline_diff"]["added_lines"] == 180
