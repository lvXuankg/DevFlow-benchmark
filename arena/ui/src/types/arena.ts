export type CategoryId =
  | 'overall'
  | 'ci_summary'
  | 'project_qa'
  | 'task_breakdown'
  | 'ci_clustering'
  | 'prompt_injection_safety';

export type TaskCategoryId = Exclude<CategoryId, 'overall'>;

export type OverfitSeverity = 'none' | 'warn' | 'high';

export type RunSplit = 'dev' | 'eval';
export type RunTier = 'quick' | 'full';
export type ExecutionMode = 'mock' | 'gateway' | 'pgvector';
export type PromoteMode = 'auto' | 'gateway' | 'pgvector';

export interface HealthResponse {
  status: string;
  database: string | boolean;
  pgvector: {
    installed: boolean;
    version: string | null;
  };
  nine_router: {
    url: string;
    reachable: boolean;
    authenticated?: boolean;
    status_code: number | null;
    default_model?: string | null;
    default_model_available?: boolean;
    model_count?: number | null;
  };
  sealed_eval_vault: {
    mounted: boolean;
    read_only: boolean;
    dataset_count: number;
    sealed: boolean;
  };
}

export interface CategoryInfo {
  id: string;
  label: string;
  short_label: string;
  description: string;
  primary_metric: string;
  datasets: string[];
}

export interface ArchNodePosition {
  x: number;
  y: number;
}

export interface ArchNode {
  id: string;
  label: string;
  type: string;
  description?: string;
  config?: Record<string, unknown>;
  position?: ArchNodePosition | null;
}

export interface ArchEdge {
  id?: string;
  source: string;
  target: string;
  label?: string | null;
  condition?: string | null;
}

export interface ArchitectureGraph {
  nodes: ArchNode[];
  edges: ArchEdge[];
}

export interface ModifiedNodeFieldChange {
  field?: string;
  before?: unknown;
  after?: unknown;
  a_value?: unknown;
  b_value?: unknown;
}

export interface ModifiedNodeDiff {
  id: string;
  label?: string;
  type?: string;
  before?: ArchNode | Record<string, unknown>;
  after?: ArchNode | Record<string, unknown>;
  changes?: Record<string, { before?: unknown; after?: unknown } | unknown> | ModifiedNodeFieldChange[];
}

export interface ArchitectureDiff {
  has_parent?: boolean;
  added_nodes: Array<ArchNode | string>;
  removed_nodes: Array<ArchNode | string>;
  modified_nodes: Array<ModifiedNodeDiff | string>;
  added_edges: Array<ArchEdge | string>;
  removed_edges: Array<ArchEdge | string>;
  config_changes?: unknown;
  prompt_changed?: boolean;
}

export interface ModelConfig {
  provider?: string;
  model?: string;
  base_url?: string | null;
  reasoning_effort?: string | null;
  temperature?: number | null;
  max_tokens?: number | null;
  extra?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface PromptsConfig {
  system?: string | null;
  user_template?: string | null;
  few_shot?: unknown;
  [key: string]: unknown;
}

export interface SubmissionRef {
  id: string;
  agent_name: string;
  version_tag: string;
  slug?: string;
  category?: string;
}

export interface BenchmarkRun {
  id: string;
  submission_id: string;
  split: RunSplit;
  category?: string;
  status: string;
  execution_mode?: string;
  trials: number;
  seed: number;
  sample_count?: number;
  ranking_score_mean: number | null;
  ranking_score_std: number | null;
  metrics?: Record<string, unknown>;
  p95_latency_ms: number | null;
  cost_per_1k_usd: number | null;
  total_prompt_tokens?: number | null;
  total_completion_tokens?: number | null;
  wasted_token_rate?: number | null;
  dev_error_count?: number | null;
  sealed_eval_protected?: boolean;
  error_message?: string | null;
  created_at: string;
  completed_at?: string | null;
}

export interface DevVsEvalMetric {
  metric_key: string;
  label: string;
  unit: string;
  higher_is_better: boolean;
  dev_mean: number | null;
  dev_std: number | null;
  eval_mean: number | null;
  eval_std: number | null;
  gap_dev_minus_eval: number | null;
  delta_vs_baseline: number | null;
}

export interface CodeSnapshot {
  submission_dir?: string | null;
  pipeline_path?: string | null;
  pipeline_source?: string | null;
  architecture_json?: Record<string, unknown> | string | null;
  changelog_md?: string | null;
  params?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface SubmissionDetail {
  id: string;
  slug: string;
  agent_name: string;
  version_tag: string;
  category: string;
  parent_id: string | null;
  parent_info: SubmissionRef | null;
  children: SubmissionRef[];
  is_baseline: boolean;
  is_mock_seed: boolean;
  description: string;
  changelog: string;
  git_commit: string | null;
  code_snapshot: CodeSnapshot | null;
  model_config: ModelConfig;
  prompts: PromptsConfig;
  output_schema: Record<string, unknown> | null;
  architecture_graph: ArchitectureGraph;
  architecture_diff_vs_parent: ArchitectureDiff | null;
  latest_eval_run: BenchmarkRun | null;
  latest_dev_run: BenchmarkRun | null;
  runs: BenchmarkRun[];
  dev_vs_eval_comparison: DevVsEvalMetric[];
  delta_vs_baseline: number | null;
  delta_vs_baseline_dev?: number | null;
  dev_delta_vs_parent?: number | null;
  eval_delta_vs_parent?: number | null;
  overfit_gap: number | null;
  overfit_warning: boolean;
  overfit_severity: OverfitSeverity | string;
  created_at: string;
}

export interface LeaderboardEntry {
  rank: number;
  global_rank?: number;
  submission_id: string;
  slug: string;
  agent_name: string;
  version_tag: string;
  category: string;
  parent_id: string | null;
  is_baseline: boolean;
  is_mock_seed: boolean;
  is_promoted?: boolean;
  model: string;
  provider: string;
  reasoning_effort: string | null;
  temperature: number | null;
  eval_score_mean: number | null;
  eval_score_std: number | null;
  dev_score_mean: number | null;
  dev_score_std: number | null;
  delta_vs_baseline: number | null;
  delta_vs_baseline_dev?: number | null;
  overfit_gap: number | null;
  overfit_warning: boolean;
  overfit_severity: OverfitSeverity | string;
  p95_latency_ms: number | null;
  cost_per_1k_usd: number | null;
  is_pareto_optimal: boolean;
  categories_covered?: string[] | number;
  category_scores?: Record<string, number | null>;
  key_metrics?: Record<string, number | string | null>;
  latest_eval_run_id: string | null;
  latest_dev_run_id: string | null;
  created_at: string;
}

export interface LeaderboardResponse {
  category: string;
  category_label: string;
  baseline_score: number | null;
  overfit_warning_threshold: number;
  available_agents?: string[];
  entries: LeaderboardEntry[];
  pareto_frontier_cost: string[];
  pareto_frontier_latency: string[];
}

export interface DevErrorTypeCount {
  error_type: string;
  count: number;
  percentage: number;
}

export interface DevSeverityCount {
  severity: string;
  count: number;
}

export interface ValidatorRuleFailure {
  rule: string;
  count: number;
}

export interface DevErrorSample {
  id: string;
  sample_id: string;
  dataset_name: string;
  error_type: string;
  severity: string;
  input_preview: string;
  expected_output: string | null;
  actual_output: string | null;
  validator_errors: string[];
  metrics_snapshot: Record<string, unknown>;
  diagnosis_note: string;
  created_at: string;
}

export interface DevErrorsResponse {
  submission_id: string;
  category: string;
  split: 'dev';
  latest_dev_run_id: string | null;
  total_errors: number;
  by_error_type: DevErrorTypeCount[];
  by_severity: DevSeverityCount[];
  validator_rule_failures: ValidatorRuleFailure[];
  samples: DevErrorSample[];
}

export interface ConfigDiffItem {
  field: string;
  a_value: unknown;
  b_value: unknown;
  changed: boolean;
}

export interface PromptDiff {
  system_changed: boolean;
  user_template_changed: boolean;
  system_a: string | null;
  system_b: string | null;
  user_template_a: string | null;
  user_template_b: string | null;
}

export interface MetricDiffItem {
  metric_key: string;
  label: string;
  unit: string;
  higher_is_better: boolean;
  a_eval_mean: number | null;
  a_eval_std: number | null;
  b_eval_mean: number | null;
  b_eval_std: number | null;
  eval_delta: number | null;
  a_dev_mean: number | null;
  a_dev_std: number | null;
  b_dev_mean: number | null;
  b_dev_std: number | null;
  dev_delta: number | null;
}

export interface CompareSummaryDeltas {
  eval_score_delta: number | null;
  dev_score_delta: number | null;
  overfit_gap_delta: number | null;
  p95_latency_ms_delta: number | null;
  cost_per_1k_usd_delta: number | null;
}

export interface PipelineDiff {
  changed: boolean;
  a_path: string | null;
  b_path: string | null;
  a_source: string;
  b_source: string;
  unified_diff: string;
  added_lines: number;
  removed_lines: number;
}

export interface ArchitectureJsonDiff {
  changed: boolean;
  a_json: string;
  b_json: string;
  unified_diff: string;
  added_lines: number;
  removed_lines: number;
}

export interface CompareResponse {
  submission_a: SubmissionDetail;
  submission_b: SubmissionDetail;
  same_category: boolean;
  architecture_diff: ArchitectureDiff;
  config_diff: ConfigDiffItem[];
  prompt_diff: PromptDiff;
  pipeline_diff?: PipelineDiff | null;
  architecture_json_diff?: ArchitectureJsonDiff | null;
  metrics_diff: MetricDiffItem[];
  summary_deltas: CompareSummaryDeltas;
}

export interface EvolutionNode {
  id: string;
  slug: string;
  agent_name: string;
  version_tag: string;
  category: string;
  parent_id: string | null;
  is_baseline: boolean;
  is_mock_seed: boolean;
  is_promoted?: boolean;
  model: string;
  reasoning_effort: string | null;
  eval_score_mean: number | null;
  eval_score_std: number | null;
  dev_score_mean: number | null;
  dev_score_std: number | null;
  delta_vs_baseline: number | null;
  delta_vs_baseline_dev?: number | null;
  delta_vs_parent: number | null;
  delta_dev_vs_parent?: number | null;
  overfit_gap: number | null;
  overfit_warning: boolean;
  overfit_severity: OverfitSeverity | string;
  p95_latency_ms: number | null;
  cost_per_1k_usd: number | null;
  changelog: string;
  created_at: string;
}

export interface EvolutionEdge {
  source: string;
  target: string;
  delta_eval: number | null;
  delta_dev?: number | null;
}

export interface EvolutionTreeResponse {
  category: string;
  available_agents?: string[];
  nodes: EvolutionNode[];
  edges: EvolutionEdge[];
}

export interface TriggerRunPayload {
  submission_id: string;
  split: RunSplit;
  trials: number;
  seed: number;
  mode: ExecutionMode;
  tier?: RunTier;
  max_workers?: number;
  use_judge?: boolean;
}

export interface PromoteSubmissionPayload {
  trials?: number;
  seed?: number;
  tier?: RunTier;
  mode?: PromoteMode;
  max_workers?: number;
  use_judge?: boolean;
}

export interface PromoteSubmissionResponse {
  submission_id: string;
  slug: string;
  category: string;
  run: BenchmarkRun;
  eval_score_mean: number | null;
  eval_score_std: number | null;
  dev_score_mean: number | null;
  dev_score_std: number | null;
  delta_vs_baseline: number | null;
  delta_vs_parent: number | null;
  overfit_gap: number | null;
  overfit_warning: boolean;
  overfit_severity: OverfitSeverity | string;
  rank: number | null;
  sealed_eval_protected: boolean;
}

export interface CreateSubmissionPayload {
  slug?: string;
  agent_name: string;
  version_tag: string;
  category: TaskCategoryId;
  parent_id?: string | null;
  is_baseline?: boolean;
  description: string;
  changelog: string;
  git_commit?: string | null;
  code_snapshot?: Record<string, unknown>;
  model_config: ModelConfig;
  prompts: PromptsConfig;
  output_schema?: Record<string, unknown> | null;
  architecture_graph: ArchitectureGraph;
}
