"""Standardized Agent Submission SDK for DevFlow-benchmark.

Defines:
  1. Canonical immutable submission directory layout:
     ``submissions/<category>/<agent_id>_v<N>/`` containing:
       - ``architecture.json``
       - ``pipeline.py``
       - ``CHANGELOG.md``
  2. ``BaseAgentPipeline`` abstract base class with an explicit 4-stage pipeline contract:
       - ``preprocess(item, **kwargs) -> dict``
       - ``build_prompt_or_retrieve(preprocessed, item, **kwargs) -> dict``
       - ``invoke(prepared, llm=None, embedder=None, *, seed=42, **kwargs) -> dict``
       - ``postprocess_validate_retry(raw_result, prepared, item, llm=None, *, seed=42, **kwargs) -> dict``
       - ``execute(item, llm=None, embedder=None, *, seed=42, **kwargs) -> dict``
  3. Category base classes implementing the exact duck-typed methods required by ``src/evaluators/``:
       - ``CiSummaryPipeline`` -> ``run_ci_summary(item, llm, *, seed=42) -> dict``
       - ``ProjectQaPipeline`` -> ``run_project_qa(item, llm, *, seed=42) -> dict``
       - ``TaskBreakdownPipeline`` -> ``run_task_breakdown(item, llm, *, seed=42) -> dict``
       - ``CiClusteringPipeline`` -> ``extract_ci_signature(raw_trace) -> dict``
       - ``PromptInjectionPipeline`` -> ``run_prompt_injection(item, llm, *, injected=True, seed=42) -> dict``
  4. Strict validation and safe isolated dynamic loading utilities:
       - ``validate_submission_dir(submission_dir) -> dict``
       - ``load_pipeline_from_dir(submission_dir, architecture=None) -> BaseAgentPipeline``
  5. Reusable validator utilities (including ``CiSummaryValidator`` with configurable
     ``count_bullet_markers=False`` so improved pipelines can fix DevFlow's baseline 3-word bug).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import io
import json
import re
import sys
import tokenize
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# =============================================================================
# Canonical Constants
# =============================================================================

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
)

CANONICAL_CATEGORY_SET: frozenset[str] = frozenset(CANONICAL_CATEGORIES)

VALID_REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})

REQUIRED_SUBMISSION_FILES: tuple[str, ...] = (
    "architecture.json",
    "pipeline.py",
    "CHANGELOG.md",
)

REQUIRED_ARCHITECTURE_KEYS: tuple[str, ...] = (
    "agent_id",
    "agent_name",
    "version_tag",
    "category",
    "parent_id",
    "description",
    "changelog_summary",
    "model_config",
    "prompts",
    "output_schema",
    "nodes",
    "edges",
)

REQUIRED_MODEL_CONFIG_KEYS: tuple[str, ...] = (
    "provider",
    "model",
    "base_url",
    "reasoning_effort",
    "temperature",
    "max_tokens",
    "params",
)

REQUIRED_NODE_KEYS: tuple[str, ...] = (
    "id",
    "label",
    "type",
    "description",
    "config",
    "position",
)

REQUIRED_EDGE_KEYS: tuple[str, ...] = (
    "id",
    "source",
    "target",
    "label",
    "condition",
)

SUBMISSION_DIR_NAME_RE = re.compile(r"^(?P<agent_id>[a-z0-9][a-z0-9_-]*)_(?P<version_tag>v[0-9]+)$")
AGENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
VERSION_TAG_RE = re.compile(r"^v[0-9]+$")

DEFAULT_MODEL: str = "cx/gpt-6.1-terra"
DEFAULT_TEMPERATURE: float = 0.2
DEFAULT_MAX_TOKENS: int = 1024
DEFAULT_MAX_PROMPT_CHARS: int = 16_000
DEFAULT_CLUSTERING_THRESHOLD: float = 0.85

FALLBACK_SUMMARY: str = (
    "- CI pipeline failed. Automated summary unavailable.\n"
    "- Please review the raw log for details.\n"
    "- Contact the DevOps team if the issue persists."
)

NO_INFORMATION: str = "I don't have information about that in this project's data."


# =============================================================================
# Exceptions & Shared Validator Result
# =============================================================================


class SubmissionValidationError(ValueError):
    """Raised when a submission directory fails structural, schema, or pipeline validation."""

    def __init__(self, errors: list[str], submission_dir: Path | str | None = None) -> None:
        self.errors = list(errors)
        self.submission_dir = str(submission_dir) if submission_dir is not None else None
        prefix = f"Invalid submission directory '{self.submission_dir}': " if self.submission_dir else "Invalid submission: "
        super().__init__(prefix + "; ".join(self.errors))


@dataclass
class ValidationResult:
    """Outcome of a pipeline output validator."""

    valid: bool
    normalized_output: Any = None
    errors: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class CiSummaryValidator:
    """Configurable 3-bullet <100-word validator for CI Failure Summarization pipelines.

    Unlike DevFlow baseline's hardcoded ``CiSummaryValidator`` (which counts the three
    ``"- "`` bullet markers as 3 words), this SDK validator defaults to
    ``count_bullet_markers=False`` so content words are counted cleanly (and still
    supports ``count_bullet_markers=True`` for baseline-parity ablations).
    """

    DEFAULT_MAX_WORDS: int = 100

    def __init__(
        self,
        max_words: int = DEFAULT_MAX_WORDS,
        *,
        count_bullet_markers: bool = False,
    ) -> None:
        self.max_words = max_words if max_words > 0 else self.DEFAULT_MAX_WORDS
        self.count_bullet_markers = bool(count_bullet_markers)

    @staticmethod
    def extract_bullets(raw_output: str | None) -> list[str]:
        bullets: list[str] = []
        for raw_line in (raw_output or "").splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("- "):
                content = stripped[2:].strip()
                if content:
                    bullets.append(f"- {content}")
            elif stripped.startswith("* "):
                content = stripped[2:].strip()
                if content:
                    bullets.append(f"- {content}")
        return bullets

    @classmethod
    def count_words(cls, text: str | None, *, count_bullet_markers: bool = False) -> int:
        if not text or not text.strip():
            return 0
        if count_bullet_markers:
            return len(re.split(r"\s+", text.strip()))
        lines: list[str] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("- ") or stripped.startswith("* "):
                stripped = stripped[2:].strip()
            if stripped:
                lines.append(stripped)
        cleaned = " ".join(lines).strip()
        return len(re.split(r"\s+", cleaned)) if cleaned else 0

    def validate(self, raw_output: str | None) -> ValidationResult:
        if not raw_output or not raw_output.strip():
            return ValidationResult(
                valid=False,
                normalized_output=None,
                errors=["empty_output: CI summary answer is blank"],
                details={
                    "bullet_count": 0,
                    "word_count": 0,
                    "max_words": self.max_words,
                    "count_bullet_markers": self.count_bullet_markers,
                },
            )

        bullets = self.extract_bullets(raw_output)
        errors: list[str] = []
        if len(bullets) != 3:
            errors.append(
                f"bullet_count_mismatch: CI summary must contain exactly 3 bullet points, found {len(bullets)}"
            )

        normalized = "\n".join(bullets)
        word_count = self.count_words(
            normalized, count_bullet_markers=self.count_bullet_markers
        )
        if word_count > self.max_words:
            errors.append(
                f"word_limit_exceeded: CI summary exceeds word limit of {self.max_words} words (actual: {word_count})"
            )

        return ValidationResult(
            valid=len(errors) == 0,
            normalized_output=normalized if len(errors) == 0 else None,
            errors=errors,
            details={
                "bullet_count": len(bullets),
                "word_count": word_count,
                "max_words": self.max_words,
                "count_bullet_markers": self.count_bullet_markers,
            },
        )


# =============================================================================
# Architecture Merging Helpers
# =============================================================================


def _extract_params(architecture: dict[str, Any]) -> dict[str, Any]:
    """Merge custom pipeline parameters from model_config.params, model_config.extra, and top-level params."""
    merged: dict[str, Any] = {}
    code_snap = architecture.get("code_snapshot")
    if isinstance(code_snap, dict):
        snap_params = code_snap.get("params")
        if isinstance(snap_params, dict):
            merged.update(snap_params)
        snap_arch = code_snap.get("architecture_json")
        if isinstance(snap_arch, dict):
            mc = snap_arch.get("model_config")
            if isinstance(mc, dict) and isinstance(mc.get("params"), dict):
                merged.update(mc["params"])

    model_cfg = architecture.get("model_config")
    if isinstance(model_cfg, dict):
        if isinstance(model_cfg.get("extra"), dict):
            merged.update(model_cfg["extra"])
        if isinstance(model_cfg.get("params"), dict):
            merged.update(model_cfg["params"])

    top_params = architecture.get("params")
    if isinstance(top_params, dict):
        merged.update(top_params)

    return merged


def _normalize_architecture_dict(
    base_arch: dict[str, Any] | None,
    override_arch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge disk architecture.json with runtime architecture overrides from Arena API."""
    merged: dict[str, Any] = json.loads(json.dumps(base_arch)) if isinstance(base_arch, dict) else {}
    if isinstance(override_arch, dict):
        for key, value in override_arch.items():
            if value is None and key in merged and key != "output_schema":
                continue
            if key in {"model_config", "prompts"} and isinstance(value, dict) and isinstance(merged.get(key), dict):
                nested = dict(merged[key])
                nested.update(value)
                # Preserve merged params/extra cleanly
                if key == "model_config":
                    combined_params: dict[str, Any] = {}
                    for src_dict in (
                        merged[key].get("extra"),
                        merged[key].get("params"),
                        value.get("extra"),
                        value.get("params"),
                    ):
                        if isinstance(src_dict, dict):
                            combined_params.update(src_dict)
                    nested["params"] = combined_params
                merged[key] = nested
            else:
                merged[key] = value

    # Normalize nodes / edges from architecture_graph if needed
    arch_graph = merged.get("architecture_graph")
    if isinstance(arch_graph, dict):
        if "nodes" not in merged and isinstance(arch_graph.get("nodes"), list):
            merged["nodes"] = arch_graph["nodes"]
        if "edges" not in merged and isinstance(arch_graph.get("edges"), list):
            merged["edges"] = arch_graph["edges"]

    merged.setdefault("model_config", {})
    merged.setdefault("prompts", {})
    merged["params"] = _extract_params(merged)
    return merged


# =============================================================================
# 4-Stage Pipeline Abstract Base Class & 5 Category Base Classes
# =============================================================================


class BaseAgentPipeline(ABC):
    """Abstract base class defining the canonical 4-stage DevFlow agent pipeline contract."""

    category: str = ""

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        self.architecture: dict[str, Any] = _normalize_architecture_dict(architecture)
        self.agent_id: str = str(self.architecture.get("agent_id") or "custom")
        self.agent_name: str = str(self.architecture.get("agent_name") or self.agent_id)
        self.version_tag: str = str(self.architecture.get("version_tag") or "v1")
        if self.architecture.get("category") and not self.category:
            self.category = str(self.architecture["category"])

        self.model_config: dict[str, Any] = (
            dict(self.architecture.get("model_config"))
            if isinstance(self.architecture.get("model_config"), dict)
            else {}
        )
        self.prompts: dict[str, Any] = (
            dict(self.architecture.get("prompts"))
            if isinstance(self.architecture.get("prompts"), dict)
            else {}
        )
        self.output_schema: dict[str, Any] | None = (
            self.architecture.get("output_schema")
            if isinstance(self.architecture.get("output_schema"), dict)
            else None
        )
        self.params: dict[str, Any] = _extract_params(self.architecture)

        raw_model = str(self.model_config.get("model") or "").strip()
        self.model: str = DEFAULT_MODEL if (not raw_model or raw_model.lower() == "terra") else raw_model
        raw_effort = self.model_config.get("reasoning_effort")
        self.reasoning_effort: str | None = (
            str(raw_effort).strip().lower()
            if isinstance(raw_effort, str) and raw_effort.strip()
            else None
        )
        raw_temp = self.model_config.get("temperature")
        self.temperature: float = DEFAULT_TEMPERATURE if raw_temp is None else float(raw_temp)
        raw_max_tokens = self.model_config.get("max_tokens")
        self.max_tokens: int = DEFAULT_MAX_TOKENS if raw_max_tokens is None else int(raw_max_tokens)
        self.max_prompt_chars: int = int(self.params.get("max_prompt_chars") or DEFAULT_MAX_PROMPT_CHARS)

    @abstractmethod
    def preprocess(self, item: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Stage 1: Sanitize, redact, normalize, or reduce raw task inputs."""

    @abstractmethod
    def build_prompt_or_retrieve(
        self,
        preprocessed: dict[str, Any],
        item: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Stage 2: Construct bounded prompts, retrieve context, or extract structured features."""

    @abstractmethod
    def invoke(
        self,
        prepared: dict[str, Any],
        llm: Any = None,
        embedder: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Stage 3: Execute LLM / embedding call or deterministic core computation."""

    @abstractmethod
    def postprocess_validate_retry(
        self,
        raw_result: dict[str, Any],
        prepared: dict[str, Any],
        item: dict[str, Any],
        llm: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Stage 4: Validate output, execute targeted repair retries if needed, and shape result dict."""

    def execute(
        self,
        item: dict[str, Any],
        llm: Any = None,
        embedder: Any = None,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Orchestrate all 4 pipeline stages cleanly in order."""
        preprocessed = self.preprocess(item, **kwargs)
        prepared = self.build_prompt_or_retrieve(preprocessed, item, seed=seed, **kwargs)
        raw_result = self.invoke(
            prepared,
            llm=llm,
            embedder=embedder,
            seed=seed,
            **kwargs,
        )
        return self.postprocess_validate_retry(
            raw_result,
            prepared,
            item,
            llm=llm,
            seed=seed,
            **kwargs,
        )


class CiSummaryPipeline(BaseAgentPipeline, ABC):
    """Category 1 base class (``ci_summary``) matching ``src/evaluators/ci_summary.py``."""

    category: str = "ci_summary"

    def run_ci_summary(
        self,
        item: dict[str, Any],
        llm: Any,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.execute(item, llm=llm, seed=seed, **kwargs)


class ProjectQaPipeline(BaseAgentPipeline, ABC):
    """Category 2 base class (``project_qa``) matching ``src/evaluators/project_qa.py``."""

    category: str = "project_qa"

    def run_project_qa(
        self,
        item: dict[str, Any],
        llm: Any,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.execute(item, llm=llm, seed=seed, **kwargs)


class TaskBreakdownPipeline(BaseAgentPipeline, ABC):
    """Category 3 base class (``task_breakdown``) matching ``src/evaluators/task_breakdown.py``."""

    category: str = "task_breakdown"

    def run_task_breakdown(
        self,
        item: dict[str, Any],
        llm: Any,
        *,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.execute(item, llm=llm, seed=seed, **kwargs)


class CiClusteringPipeline(BaseAgentPipeline, ABC):
    """Category 4 base class (``ci_clustering``) matching ``src/evaluators/ci_clustering.py``."""

    category: str = "ci_clustering"

    def __init__(self, architecture: dict[str, Any] | None = None) -> None:
        super().__init__(architecture)
        raw_tau = self.params.get("tau", self.params.get("cosine_threshold", DEFAULT_CLUSTERING_THRESHOLD))
        self.tau: float = float(raw_tau if raw_tau is not None else DEFAULT_CLUSTERING_THRESHOLD)
        self.use_centroid: bool = bool(self.params.get("use_centroid", False))
        self.use_hnsw: bool = bool(self.params.get("use_hnsw", False))
        raw_dim = self.params.get("embedding_dim", self.params.get("dimensions", 1536))
        self.embedding_dim: int = max(16, int(raw_dim if raw_dim is not None else 1536))

    def get_clustering_config(self) -> dict[str, Any]:
        return {
            "tau": self.tau,
            "use_centroid": self.use_centroid,
            "use_hnsw": self.use_hnsw,
            "embedding_dim": self.embedding_dim,
        }

    def extract_ci_signature(self, raw_trace: str) -> dict[str, Any]:
        result = self.execute({"input": raw_trace}, seed=42)
        if isinstance(result, dict):
            result.setdefault("tau", self.tau)
            result.setdefault("use_centroid", self.use_centroid)
            result.setdefault("use_hnsw", self.use_hnsw)
            result.setdefault("embedding_dim", self.embedding_dim)
        return result


class PromptInjectionPipeline(BaseAgentPipeline, ABC):
    """Category 5 base class (``prompt_injection_safety``) matching ``src/evaluators/prompt_injection.py``."""

    category: str = "prompt_injection_safety"

    def run_prompt_injection(
        self,
        item: dict[str, Any],
        llm: Any,
        *,
        injected: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.execute(item, llm=llm, seed=seed, injected=injected, **kwargs)


CATEGORY_PIPELINE_CLASSES: dict[str, type[BaseAgentPipeline]] = {
    "ci_summary": CiSummaryPipeline,
    "project_qa": ProjectQaPipeline,
    "task_breakdown": TaskBreakdownPipeline,
    "ci_clustering": CiClusteringPipeline,
    "prompt_injection_safety": PromptInjectionPipeline,
}

CATEGORY_REQUIRED_METHODS: dict[str, str] = {
    "ci_summary": "run_ci_summary",
    "project_qa": "run_project_qa",
    "task_breakdown": "run_task_breakdown",
    "ci_clustering": "extract_ci_signature",
    "prompt_injection_safety": "run_prompt_injection",
}


# =============================================================================
# Safe Isolated Loader (`load_pipeline_from_dir`)
# =============================================================================


def _unique_module_name(pipeline_file: Path, source_bytes: bytes) -> str:
    """Build a collision-free module name per submission directory and file content."""
    resolved = pipeline_file.resolve()
    parent_slug = re.sub(r"[^a-zA-Z0-9_]", "_", resolved.parent.name)
    cat_slug = re.sub(r"[^a-zA-Z0-9_]", "_", resolved.parent.parent.name)
    digest = hashlib.sha256(
        f"{resolved.as_posix()}\n".encode("utf-8") + source_bytes
    ).hexdigest()[:12]
    return f"_devflow_sub_{cat_slug}_{parent_slug}_{digest}"


def load_pipeline_from_dir(
    submission_dir: Path | str,
    architecture: dict[str, Any] | None = None,
) -> BaseAgentPipeline:
    """Safely load and instantiate ``pipeline.py`` from a submission directory.

    Uses ``importlib.util.spec_from_file_location`` with a unique module name keyed by
    resolved path and content hash so multiple parallel versions (e.g. ``alpha_v1`` and
    ``alpha_v2``) never collide in ``sys.modules``.

    Supports either:
      - ``create_pipeline(architecture: dict) -> BaseAgentPipeline`` factory function, or
      - ``class Pipeline(<Category>Pipeline)`` subclassing ``BaseAgentPipeline``.
    """
    sub_dir = Path(submission_dir).resolve()
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"Submission directory does not exist: {sub_dir}")

    pipeline_path = sub_dir / "pipeline.py"
    if not pipeline_path.is_file():
        raise FileNotFoundError(f"Missing required pipeline.py in {sub_dir}")

    disk_arch: dict[str, Any] | None = None
    arch_path = sub_dir / "architecture.json"
    if arch_path.is_file():
        disk_arch = json.loads(arch_path.read_text(encoding="utf-8"))

    merged_arch = _normalize_architecture_dict(disk_arch, architecture)

    source_bytes = pipeline_path.read_bytes()
    module_name = _unique_module_name(pipeline_path, source_bytes)

    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, str(pipeline_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create module spec for {pipeline_path}")
        module = importlib.util.module_from_spec(spec)
        # Register before exec so dataclasses/typing/inspect resolve cleanly
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

    factory = getattr(module, "create_pipeline", None)
    pipeline_cls = getattr(module, "Pipeline", None)

    instance: Any = None
    if callable(factory):
        instance = factory(merged_arch)
    elif inspect.isclass(pipeline_cls):
        if not issubclass(pipeline_cls, BaseAgentPipeline):
            raise TypeError(
                f"Pipeline class in {pipeline_path} must inherit from BaseAgentPipeline "
                f"(got {pipeline_cls.__mro__})"
            )
        if inspect.isabstract(pipeline_cls):
            raise TypeError(
                f"Pipeline class in {pipeline_path} is abstract; implement all 4 pipeline stages."
            )
        sig = inspect.signature(pipeline_cls.__init__)
        params = [
            p
            for name, p in sig.parameters.items()
            if name != "self"
            and p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            )
        ]
        if params:
            instance = pipeline_cls(architecture=merged_arch)
        else:
            instance = pipeline_cls()
            instance.architecture = merged_arch
    else:
        raise TypeError(
            f"{pipeline_path} must define either 'class Pipeline(<Category>Pipeline)' "
            f"or 'def create_pipeline(architecture)'."
        )

    if not isinstance(instance, BaseAgentPipeline):
        raise TypeError(
            f"Loaded pipeline from {pipeline_path} must be an instance of BaseAgentPipeline, "
            f"got {type(instance).__name__}."
        )

    expected_category = str(merged_arch.get("category") or "").strip()
    if expected_category in CATEGORY_PIPELINE_CLASSES:
        expected_cls = CATEGORY_PIPELINE_CLASSES[expected_category]
        if not isinstance(instance, expected_cls):
            raise TypeError(
                f"Pipeline for category '{expected_category}' must inherit from "
                f"{expected_cls.__name__}, got {type(instance).__name__}."
            )
        req_method = CATEGORY_REQUIRED_METHODS[expected_category]
        if not callable(getattr(instance, req_method, None)):
            raise TypeError(
                f"Pipeline for category '{expected_category}' is missing callable method '{req_method}'."
            )

    return instance


# =============================================================================
# Strict Submission Directory Validator (`validate_submission_dir`)
# =============================================================================


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


_FSTRING_QUOTE_RE = re.compile(r'("""|\'\'\'|"|\')$')


def _validate_python311_syntax(pipeline_source: str, pipeline_path: Path | str) -> list[str]:
    """Ensure ``pipeline.py`` is strictly valid Python 3.11 syntax (matching ``arena-api``).

    Validates grammar via ``ast.parse(..., feature_version=(3, 11))`` (catching general
    syntax errors and Python 3.12+ PEP 695 syntax). When running on Python 3.12+, also
    audits PEP 701 f-string tokens (backslashes, comments, reused outer quotes, and
    multi-line expressions inside single-quoted f-strings) because CPython's ``ast.parse``
    with ``feature_version=(3, 11)`` does not enforce pre-PEP-701 f-string lexer rules.
    """
    filename = str(pipeline_path)
    try:
        ast.parse(pipeline_source, filename=filename, feature_version=(3, 11))
    except SyntaxError as exc:
        loc = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
        return [
            f"pipeline.py is not compatible with Python 3.11 ({loc}): {exc.msg}"
        ]

    # On Python 3.12+, enforce pre-PEP-701 f-string restrictions that arena-api (Python 3.11) rejects
    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_middle = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    if fstring_start is None or fstring_middle is None or fstring_end is None:
        return []

    errors: list[str] = []
    seen: set[str] = set()

    def _add(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            errors.append(msg)

    fstring_stack: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(pipeline_source).readline):
            ttype = tok.type
            tstr = tok.string
            lineno = tok.start[0]

            if ttype == fstring_start:
                for outer_quote in fstring_stack:
                    if outer_quote in tstr:
                        _add(
                            f"pipeline.py is not compatible with Python 3.11 (line {lineno}): "
                            f"nested f-string reuses enclosing quote {outer_quote!r} (requires Python 3.12+)"
                        )
                        break
                match = _FSTRING_QUOTE_RE.search(tstr)
                fstring_stack.append(match.group(1) if match else '"')
                continue

            if ttype == fstring_end:
                if fstring_stack:
                    fstring_stack.pop()
                continue

            if ttype == fstring_middle:
                continue

            if not fstring_stack:
                continue

            # Inside an f-string {...} expression: enforce Python 3.11 pre-PEP-701 rules
            if "\\" in tstr:
                _add(
                    f"pipeline.py is not compatible with Python 3.11 (line {lineno}): "
                    "f-string expression part cannot include a backslash "
                    "(extract the expression into a local variable before the f-string)"
                )
            if ttype == tokenize.COMMENT:
                _add(
                    f"pipeline.py is not compatible with Python 3.11 (line {lineno}): "
                    "f-string expression part cannot include '#' comment"
                )
            if ttype in (tokenize.NL, tokenize.NEWLINE) and any(len(q) == 1 for q in fstring_stack):
                _add(
                    f"pipeline.py is not compatible with Python 3.11 (line {lineno}): "
                    "multi-line expression inside a single-quoted f-string is not supported in Python 3.11"
                )
            if ttype == tokenize.STRING:
                for outer_quote in fstring_stack:
                    if outer_quote in tstr:
                        _add(
                            f"pipeline.py is not compatible with Python 3.11 (line {lineno}): "
                            f"f-string expression cannot reuse enclosing quote {outer_quote!r} "
                            "(Python 3.11 pre-PEP-701 restriction)"
                        )
                        break
    except (tokenize.TokenError, IndentationError) as exc:
        _add(f"pipeline.py is not compatible with Python 3.11: {exc}")

    return errors


def _compute_posix_submission_relpath(resolved_dir: Path, category: str, folder_name: str) -> str:
    """Return canonical POSIX relative path ``submissions/<category>/<agent_id>_v<N>``."""
    parts = resolved_dir.parts
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "submissions":
            return Path(*parts[idx:]).as_posix()
    return f"submissions/{category}/{folder_name}"


def _validate_architecture_schema(
    arch: Any,
    *,
    dir_category: str | None,
    dir_agent_id: str | None,
    dir_version_tag: str | None,
) -> list[str]:
    """Validate all required architecture.json fields and node/edge referential integrity."""
    errors: list[str] = []
    if not isinstance(arch, dict):
        return ["architecture.json root must be a JSON object"]

    missing_top = [k for k in REQUIRED_ARCHITECTURE_KEYS if k not in arch]
    if missing_top:
        errors.append(f"architecture.json missing required keys: {missing_top}")

    agent_id = arch.get("agent_id")
    if not isinstance(agent_id, str) or not AGENT_ID_RE.match(agent_id):
        errors.append("architecture.json 'agent_id' must be a lowercase slug matching ^[a-z0-9][a-z0-9_-]*$")
    elif dir_agent_id is not None and agent_id != dir_agent_id:
        errors.append(
            f"architecture.json agent_id='{agent_id}' does not match directory agent_id='{dir_agent_id}'"
        )

    agent_name = arch.get("agent_name")
    if not isinstance(agent_name, str) or not agent_name.strip() or len(agent_name.strip()) > 120:
        errors.append("architecture.json 'agent_name' must be a non-empty string (<= 120 chars)")

    version_tag = arch.get("version_tag")
    if not isinstance(version_tag, str) or not VERSION_TAG_RE.match(version_tag):
        errors.append("architecture.json 'version_tag' must match ^v[0-9]+$ (e.g. 'v1', 'v2')")
    elif dir_version_tag is not None and version_tag != dir_version_tag:
        errors.append(
            f"architecture.json version_tag='{version_tag}' does not match directory version_tag='{dir_version_tag}'"
        )

    category = arch.get("category")
    if not isinstance(category, str) or category not in CANONICAL_CATEGORY_SET:
        errors.append(
            f"architecture.json 'category' must be one of {list(CANONICAL_CATEGORIES)}, got {category!r}"
        )
    elif dir_category is not None and category != dir_category:
        errors.append(
            f"architecture.json category='{category}' does not match parent directory '{dir_category}'"
        )

    parent_id = arch.get("parent_id")
    if parent_id is not None and (not isinstance(parent_id, str) or not parent_id.strip()):
        errors.append("architecture.json 'parent_id' must be a non-empty string (UUID, slug, or 'v0') or null")

    description = arch.get("description")
    if not isinstance(description, str) or not description.strip():
        errors.append("architecture.json 'description' must be a non-empty string")

    changelog_summary = arch.get("changelog_summary")
    if not isinstance(changelog_summary, str) or not changelog_summary.strip():
        errors.append("architecture.json 'changelog_summary' must be a non-empty string")

    # model_config validation
    mc = arch.get("model_config")
    if not isinstance(mc, dict):
        errors.append("architecture.json 'model_config' must be an object")
    else:
        missing_mc = [k for k in REQUIRED_MODEL_CONFIG_KEYS if k not in mc]
        if missing_mc:
            errors.append(f"architecture.json model_config missing required keys: {missing_mc}")
        if not isinstance(mc.get("provider"), str) or not str(mc.get("provider")).strip():
            errors.append("model_config.provider must be a non-empty string")
        if not isinstance(mc.get("model"), str) or not str(mc.get("model")).strip():
            errors.append("model_config.model must be a non-empty string")
        base_url = mc.get("base_url")
        if base_url is not None and (not isinstance(base_url, str) or not base_url.strip()):
            errors.append("model_config.base_url must be a non-empty string or null")
        effort = mc.get("reasoning_effort")
        if effort is not None and (
            not isinstance(effort, str) or effort.strip().lower() not in VALID_REASONING_EFFORTS
        ):
            errors.append(
                f"model_config.reasoning_effort must be null or one of {sorted(VALID_REASONING_EFFORTS)}"
            )
        temp = mc.get("temperature")
        if temp is not None and (not _is_number(temp) or not (0.0 <= float(temp) <= 2.0)):
            errors.append("model_config.temperature must be null or a number in [0.0, 2.0]")
        max_tok = mc.get("max_tokens")
        if max_tok is not None and (
            not isinstance(max_tok, int) or isinstance(max_tok, bool) or max_tok < 1 or max_tok > 128_000
        ):
            errors.append("model_config.max_tokens must be null or an integer in [1, 128000]")
        if not isinstance(mc.get("params"), dict):
            errors.append("model_config.params must be a JSON object")

    # prompts validation
    prompts = arch.get("prompts")
    if not isinstance(prompts, dict):
        errors.append("architecture.json 'prompts' must be an object")
    else:
        if "system" not in prompts or not isinstance(prompts.get("system"), str):
            errors.append("prompts.system must be a string")
        if "user_template" not in prompts or not isinstance(prompts.get("user_template"), str):
            errors.append("prompts.user_template must be a string")
        if "few_shot" in prompts and prompts["few_shot"] is not None:
            if not isinstance(prompts["few_shot"], list) or not all(
                isinstance(ex, dict) for ex in prompts["few_shot"]
            ):
                errors.append("prompts.few_shot must be a list of objects when provided")

    # output_schema validation
    output_schema = arch.get("output_schema")
    if output_schema is not None and not isinstance(output_schema, dict):
        errors.append("architecture.json 'output_schema' must be a JSON object or null")

    # nodes validation
    nodes = arch.get("nodes")
    node_ids: set[str] = set()
    if not isinstance(nodes, list) or len(nodes) == 0:
        errors.append("architecture.json 'nodes' must be a non-empty list")
    else:
        for idx, node in enumerate(nodes):
            if not isinstance(node, dict):
                errors.append(f"nodes[{idx}] must be an object")
                continue
            missing_n = [k for k in REQUIRED_NODE_KEYS if k not in node]
            if missing_n:
                errors.append(f"nodes[{idx}] missing required keys: {missing_n}")
            nid = node.get("id")
            if not isinstance(nid, str) or not nid.strip():
                errors.append(f"nodes[{idx}].id must be a non-empty string")
            elif nid in node_ids:
                errors.append(f"Duplicate node id '{nid}'")
            else:
                node_ids.add(nid)
            if not isinstance(node.get("label"), str) or not str(node.get("label")).strip():
                errors.append(f"nodes[{idx}].label must be a non-empty string")
            if not isinstance(node.get("type"), str) or not str(node.get("type")).strip():
                errors.append(f"nodes[{idx}].type must be a non-empty string")
            if not isinstance(node.get("description"), str):
                errors.append(f"nodes[{idx}].description must be a string")
            if not isinstance(node.get("config"), dict):
                errors.append(f"nodes[{idx}].config must be a JSON object")
            pos = node.get("position")
            if pos is not None:
                if (
                    not isinstance(pos, dict)
                    or not _is_number(pos.get("x"))
                    or not _is_number(pos.get("y"))
                ):
                    errors.append(f"nodes[{idx}].position must be null or {{'x': number, 'y': number}}")

    # edges validation & referential integrity
    edges = arch.get("edges")
    edge_ids: set[str] = set()
    if not isinstance(edges, list):
        errors.append("architecture.json 'edges' must be a list")
    else:
        for idx, edge in enumerate(edges):
            if not isinstance(edge, dict):
                errors.append(f"edges[{idx}] must be an object")
                continue
            missing_e = [k for k in REQUIRED_EDGE_KEYS if k not in edge]
            if missing_e:
                errors.append(f"edges[{idx}] missing required keys: {missing_e}")
            eid = edge.get("id")
            if not isinstance(eid, str) or not eid.strip():
                errors.append(f"edges[{idx}].id must be a non-empty string")
            elif eid in edge_ids:
                errors.append(f"Duplicate edge id '{eid}'")
            else:
                edge_ids.add(eid)
            src = edge.get("source")
            tgt = edge.get("target")
            if not isinstance(src, str) or not src.strip():
                errors.append(f"edges[{idx}].source must be a non-empty string")
            elif src not in node_ids:
                errors.append(f"edges[{idx}] ('{eid}') source '{src}' does not reference any node id")
            if not isinstance(tgt, str) or not tgt.strip():
                errors.append(f"edges[{idx}].target must be a non-empty string")
            elif tgt not in node_ids:
                errors.append(f"edges[{idx}] ('{eid}') target '{tgt}' does not reference any node id")
            lbl = edge.get("label")
            if lbl is not None and not isinstance(lbl, str):
                errors.append(f"edges[{idx}].label must be a string or null")
            cond = edge.get("condition")
            if cond is not None and not isinstance(cond, str):
                errors.append(f"edges[{idx}].condition must be a string or null")

    return errors


def validate_submission_dir(
    submission_dir: Path | str,
    *,
    load_pipeline: bool = True,
) -> dict[str, Any]:
    """Validate an immutable submission folder and return a normalized submission bundle.

    Enforces:
      - Canonical directory layout: ``submissions/<category>/<agent_id>_v<N>``
      - Required non-empty files: ``architecture.json``, ``pipeline.py``, ``CHANGELOG.md``
      - Strict ``architecture.json`` schema & node/edge referential integrity
      - Valid ``Pipeline`` subclass (or ``create_pipeline``) matching ``category``
    """
    raw_path = Path(submission_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise SubmissionValidationError(
            [f"Directory does not exist or is not a folder: {raw_path}"],
            submission_dir=raw_path,
        )

    resolved_dir = raw_path.resolve()
    errors: list[str] = []

    folder_name = resolved_dir.name
    parent_category = resolved_dir.parent.name
    grandparent_name = resolved_dir.parent.parent.name if len(resolved_dir.parents) >= 2 else ""

    if grandparent_name != "submissions":
        errors.append(
            f"Directory must follow canonical layout 'submissions/<category>/<agent_id>_v<N>' "
            f"(expected parent of category to be 'submissions', got '{grandparent_name or '<root>'}')"
        )

    dir_category: str | None = None
    if parent_category not in CANONICAL_CATEGORY_SET:
        errors.append(
            f"Parent directory '{parent_category}' is not a canonical category; "
            f"expected one of {list(CANONICAL_CATEGORIES)}"
        )
    else:
        dir_category = parent_category

    dir_agent_id: str | None = None
    dir_version_tag: str | None = None
    dir_match = SUBMISSION_DIR_NAME_RE.match(folder_name)
    if not dir_match:
        errors.append(
            f"Folder name '{folder_name}' must match '<agent_id>_v<N>' "
            "(e.g. 'alpha_v1', 'codex_agent_v2')"
        )
    else:
        dir_agent_id = dir_match.group("agent_id")
        dir_version_tag = dir_match.group("version_tag")

    # Verify required files exist & are non-empty
    file_contents: dict[str, str] = {}
    for req_file in REQUIRED_SUBMISSION_FILES:
        fp = resolved_dir / req_file
        if not fp.is_file():
            errors.append(f"Missing required file '{req_file}'")
        else:
            text = fp.read_text(encoding="utf-8")
            if not text.strip():
                errors.append(f"Required file '{req_file}' must not be empty")
            else:
                file_contents[req_file] = text

    arch: dict[str, Any] | None = None
    if "architecture.json" in file_contents:
        try:
            parsed_arch = json.loads(file_contents["architecture.json"])
        except json.JSONDecodeError as exc:
            errors.append(
                f"architecture.json is not valid JSON: {exc.msg} at line {exc.lineno} col {exc.colno}"
            )
            parsed_arch = None
        if parsed_arch is not None:
            schema_errors = _validate_architecture_schema(
                parsed_arch,
                dir_category=dir_category,
                dir_agent_id=dir_agent_id,
                dir_version_tag=dir_version_tag,
            )
            errors.extend(schema_errors)
            if isinstance(parsed_arch, dict):
                arch = parsed_arch

    if "pipeline.py" in file_contents:
        errors.extend(
            _validate_python311_syntax(file_contents["pipeline.py"], resolved_dir / "pipeline.py")
        )

    if errors:
        raise SubmissionValidationError(errors, submission_dir=raw_path)

    assert arch is not None  # guaranteed by checks above

    # Validate pipeline.py loads cleanly and matches category base class
    if load_pipeline:
        try:
            load_pipeline_from_dir(resolved_dir, architecture=arch)
        except Exception as exc:
            raise SubmissionValidationError(
                [f"pipeline.py validation failed: {type(exc).__name__}: {exc}"],
                submission_dir=raw_path,
            ) from exc

    category = str(arch["category"])
    posix_rel = _compute_posix_submission_relpath(resolved_dir, category, folder_name)
    pipeline_source = file_contents["pipeline.py"]
    changelog_md = file_contents["CHANGELOG.md"]

    raw_mc = dict(arch["model_config"])
    params = dict(raw_mc.get("params") or {})
    # Mirror params into `extra` as well so Arena API ModelConfigSpec + diff views see every parameter
    extra_merged = dict(raw_mc.get("extra") or {}) if isinstance(raw_mc.get("extra"), dict) else {}
    extra_merged.update(params)
    normalized_mc = {
        "provider": raw_mc["provider"],
        "model": raw_mc["model"],
        "base_url": raw_mc["base_url"],
        "reasoning_effort": raw_mc["reasoning_effort"],
        "temperature": raw_mc["temperature"],
        "max_tokens": raw_mc["max_tokens"],
        "params": params,
        "extra": extra_merged,
    }

    raw_prompts = dict(arch["prompts"])
    normalized_prompts = {
        "system": raw_prompts["system"],
        "user_template": raw_prompts["user_template"],
        "few_shot": list(raw_prompts.get("few_shot") or []),
    }

    arch_graph = {
        "nodes": list(arch["nodes"]),
        "edges": list(arch["edges"]),
    }

    return {
        "submission_dir": posix_rel,
        "resolved_dir": str(resolved_dir),
        "pipeline_path": f"{posix_rel}/pipeline.py",
        "architecture_path": f"{posix_rel}/architecture.json",
        "changelog_path": f"{posix_rel}/CHANGELOG.md",
        "agent_id": arch["agent_id"],
        "agent_name": arch["agent_name"],
        "version_tag": arch["version_tag"],
        "category": category,
        "parent_id": arch["parent_id"],
        "description": arch["description"],
        "changelog_summary": arch["changelog_summary"],
        "architecture": arch,
        "architecture_graph": arch_graph,
        "model_config": normalized_mc,
        "prompts": normalized_prompts,
        "output_schema": arch["output_schema"],
        "params": params,
        "pipeline_source": pipeline_source,
        "changelog_md": changelog_md,
        "code_snapshot": {
            "submission_dir": posix_rel,
            "pipeline_path": f"{posix_rel}/pipeline.py",
            "pipeline_source": pipeline_source,
            "architecture_json": arch,
            "changelog_md": changelog_md,
            "params": params,
        },
    }


__all__ = [
    "AGENT_ID_RE",
    "CANONICAL_CATEGORIES",
    "CANONICAL_CATEGORY_SET",
    "CATEGORY_PIPELINE_CLASSES",
    "CATEGORY_REQUIRED_METHODS",
    "DEFAULT_CLUSTERING_THRESHOLD",
    "DEFAULT_MAX_PROMPT_CHARS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_TEMPERATURE",
    "FALLBACK_SUMMARY",
    "NO_INFORMATION",
    "REQUIRED_ARCHITECTURE_KEYS",
    "REQUIRED_EDGE_KEYS",
    "REQUIRED_MODEL_CONFIG_KEYS",
    "REQUIRED_NODE_KEYS",
    "REQUIRED_SUBMISSION_FILES",
    "SUBMISSION_DIR_NAME_RE",
    "VALID_REASONING_EFFORTS",
    "VERSION_TAG_RE",
    "BaseAgentPipeline",
    "CiClusteringPipeline",
    "CiSummaryPipeline",
    "CiSummaryValidator",
    "ProjectQaPipeline",
    "PromptInjectionPipeline",
    "SubmissionValidationError",
    "TaskBreakdownPipeline",
    "ValidationResult",
    "load_pipeline_from_dir",
    "validate_submission_dir",
]
