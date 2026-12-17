"""Strict Pydantic v2 request and response schemas for DevFlow Benchmark Arena."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CategoryLiteral = Literal[
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
]
LeaderboardCategoryLiteral = Literal[
    "overall",
    "ci_summary",
    "project_qa",
    "task_breakdown",
    "ci_clustering",
    "prompt_injection_safety",
]
SplitLiteral = Literal["dev", "eval"]
TierLiteral = Literal["quick", "full"]
ExecutionModeLiteral = Literal["mock", "gateway", "pgvector"]
PromoteModeLiteral = Literal["auto", "gateway", "pgvector"]
OverfitSeverityLiteral = Literal["none", "warn", "high"]


class NodePosition(BaseModel):
    x: float = 0.0
    y: float = 0.0


class GraphNode(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(..., min_length=1, max_length=128)
    label: str = Field(..., min_length=1, max_length=200)
    type: str = Field(..., min_length=1, max_length=64)
    description: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    position: NodePosition | None = None


class GraphEdge(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    source: str = Field(..., min_length=1, max_length=128)
    target: str = Field(..., min_length=1, max_length=128)
    label: str | None = None
    condition: str | None = None

    @model_validator(mode="after")
    def ensure_edge_id(self) -> "GraphEdge":
        if not self.id:
            suffix = f":{self.label}" if self.label else ""
            self.id = f"{self.source}->{self.target}{suffix}"
        return self


class ArchitectureGraph(BaseModel):
    """DAG / processing graph for an agent submission with strict referential integrity."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_edges_reference_existing_nodes(self) -> "ArchitectureGraph":
        node_ids: set[str] = set()
        duplicate_ids: list[str] = []
        for node in self.nodes:
            if node.id in node_ids:
                duplicate_ids.append(node.id)
            node_ids.add(node.id)
        if duplicate_ids:
            raise ValueError(
                f"architecture_graph contains duplicate node IDs: {sorted(set(duplicate_ids))}"
            )

        missing_refs: list[str] = []
        for edge in self.edges:
            if edge.source not in node_ids:
                missing_refs.append(f"edge '{edge.id}' source '{edge.source}' not found in nodes")
            if edge.target not in node_ids:
                missing_refs.append(f"edge '{edge.id}' target '{edge.target}' not found in nodes")

        if missing_refs:
            raise ValueError("Invalid architecture_graph edges: " + "; ".join(missing_refs))
        return self


class ModelConfigSpec(BaseModel):
    """LLM or embedding provider configuration."""

    model_config = ConfigDict(extra="allow")

    provider: str = Field(default="9router", min_length=1, max_length=64)
    model: str = Field(default="terra", min_length=1, max_length=128)
    base_url: str | None = None
    reasoning_effort: str | None = "none"
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=1024, ge=1, le=128000)
    extra: dict[str, Any] = Field(default_factory=dict)


class PromptsSpec(BaseModel):
    """Prompt templates associated with a submission."""

    model_config = ConfigDict(extra="allow")

    system: str = ""
    user_template: str = ""
    few_shot: list[dict[str, Any]] = Field(default_factory=list)


class SubmissionCreate(BaseModel):
    """Payload for creating a new immutable agent submission."""

    model_config = ConfigDict(populate_by_name=True)

    slug: str | None = Field(default=None, min_length=1, max_length=160)
    agent_name: str = Field(..., min_length=1, max_length=120)
    version_tag: str = Field(..., min_length=1, max_length=64)
    category: CategoryLiteral
    parent_id: str | UUID | None = None
    is_baseline: bool = False
    is_mock_seed: bool = False
    description: str = ""
    changelog: str = ""
    git_commit: str | None = Field(default=None, max_length=64)
    code_snapshot: dict[str, Any] = Field(default_factory=dict)
    llm_config: ModelConfigSpec = Field(
        ...,
        validation_alias="model_config",
        serialization_alias="model_config",
    )
    prompts: PromptsSpec = Field(default_factory=PromptsSpec)
    output_schema: dict[str, Any] | None = None
    architecture_graph: ArchitectureGraph

    @field_validator("parent_id", mode="before")
    @classmethod
    def normalize_parent_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, UUID):
            return str(value)
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return None
            if len(cleaned) > 160:
                raise ValueError("parent_id must be at most 160 characters")
            return cleaned
        raise ValueError("parent_id must be a UUID, submission slug, 'v0', or null")


class PromoteRequest(BaseModel):
    """Payload for promoting a submission to the Sealed Eval Vault."""

    trials: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    tier: TierLiteral = "quick"
    mode: PromoteModeLiteral = "auto"
    max_workers: int = Field(default=5, ge=1, le=12)
    use_judge: bool = True


class RunCreateRequest(BaseModel):
    """Payload for triggering a benchmark run against dev or sealed eval split."""

    submission_id: UUID
    split: SplitLiteral
    trials: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    mode: ExecutionModeLiteral = "mock"
    tier: TierLiteral = "quick"
    max_workers: int = Field(default=5, ge=1, le=12)
    use_judge: bool = True


# Backwards-compatible alias
RunCreate = RunCreateRequest


class HealthPgvector(BaseModel):
    installed: bool
    version: str | None = None


class HealthNineRouter(BaseModel):
    url: str
    reachable: bool
    authenticated: bool = False
    status_code: int | None = None
    default_model: str | None = None
    default_model_available: bool = False
    model_count: int | None = None


class HealthEmbeddingGateway(BaseModel):
    url: str
    reachable: bool
    ready: bool = False
    status_code: int | None = None
    model: str | None = None
    native_dim: int | None = None


class HealthSealedVault(BaseModel):
    mounted: bool
    read_only: bool
    dataset_count: int
    jsonl_file_count: int = 0
    sealed: bool = True


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: HealthPgvector
    nine_router: HealthNineRouter
    embedding_gateway: HealthEmbeddingGateway
    sealed_eval_vault: HealthSealedVault


class CategoryInfo(BaseModel):
    id: str
    label: str
    short_label: str
    description: str
    primary_metric: str
    datasets: list[str]


class RunResponse(BaseModel):
    """Aggregate benchmark run record (strictly zero raw eval samples)."""

    id: str
    submission_id: str
    split: SplitLiteral
    category: CategoryLiteral
    status: str
    execution_mode: str
    trials: int
    seed: int
    sample_count: int
    ranking_score_mean: float
    ranking_score_std: float
    metrics: dict[str, Any]
    p95_latency_ms: float
    cost_per_1k_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    wasted_token_rate: float
    error_message: str | None = None
    dev_error_count: int = 0
    sealed_eval_protected: bool = True
    started_at: datetime | str | None = None
    created_at: datetime | str
    completed_at: datetime | str | None = None
