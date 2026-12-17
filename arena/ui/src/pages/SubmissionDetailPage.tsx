import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Code2,
  Copy,
  DollarSign,
  FileCode2,
  FileText,
  FileWarning,
  FlaskConical,
  GitBranch,
  GitCommit,
  GitCompareArrows,
  History,
  Lock,
  Play,
  Plus,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { ArchitectureGraphViewer } from '../components/ArchitectureGraphViewer';
import {
  BaselineBadge,
  CategoryBadge,
  DeltaText,
  ModelChip,
  OverfitBadge,
  ReasoningChip,
  SeedBadge,
  SeverityBadge,
  VersionBadge,
} from '../components/Badges';
import { CreateSubmissionModal } from '../components/CreateSubmissionModal';
import { EmptyState, ErrorBanner, LoadingPanel } from '../components/StateViews';
import { WrappedAxisTick } from '../components/WrappedAxisTick';
import type {
  BenchmarkRun,
  DevErrorSample,
  DevErrorsResponse,
  ExecutionMode,
  RunSplit,
  RunTier,
  SubmissionDetail,
} from '../types/arena';
import {
  detectMetricScale,
  formatCost,
  formatDateTime,
  formatDelta,
  formatLatencyMs,
  formatMeanStd,
  formatMetricGap,
  formatMetricMeanStd,
  formatMetricValue,
  getMetricPrecision,
  getMetricScaleBadge,
  isFiniteNumber,
  normalizeMetricTo100,
  stringifyCompact,
  type MetricScale,
} from '../utils/format';

type PromptTab =
  | 'system'
  | 'user_template'
  | 'pipeline'
  | 'changelog'
  | 'few_shot'
  | 'output_schema'
  | 'code_snapshot';

interface RunToast {
  type: 'success' | 'error';
  title: string;
  detail: string;
}

export const SubmissionDetailPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [detail, setDetail] = useState<SubmissionDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [devErrors, setDevErrors] = useState<DevErrorsResponse | null>(null);
  const [devErrorsLoading, setDevErrorsLoading] = useState(false);
  const [errorTypeFilter, setErrorTypeFilter] = useState('');
  const [severityFilter, setSeverityFilter] = useState('');
  const [expandedSampleIds, setExpandedSampleIds] = useState<Record<string, boolean>>({});

  const [showArchDiff, setShowArchDiff] = useState(false);
  const [activePromptTab, setActivePromptTab] = useState<PromptTab>('system');
  const [copiedTab, setCopiedTab] = useState<string | null>(null);

  // Run Benchmark Controls
  const [runSplit, setRunSplit] = useState<RunSplit>('eval');
  const [runMode, setRunMode] = useState<ExecutionMode>('gateway');
  const [runTier, setRunTier] = useState<RunTier>('quick');
  const [runTrials, setRunTrials] = useState<number>(3);
  const [runSeed, setRunSeed] = useState<number>(42);
  const [running, setRunning] = useState(false);
  const [promoting, setPromoting] = useState(false);
  const [toast, setToast] = useState<RunToast | null>(null);

  const [createBranchOpen, setCreateBranchOpen] = useState(false);

  const loadDetail = useCallback(async () => {
    if (!id) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.getSubmission(id);
      setDetail(res);
      if (res.category === 'ci_clustering') {
        setRunMode('pgvector');
      } else {
        setRunMode('gateway');
      }
      if (res.architecture_diff_vs_parent?.has_parent) {
        setShowArchDiff(true);
      } else {
        setShowArchDiff(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load submission');
    } finally {
      setLoading(false);
    }
  }, [id]);

  const loadDevErrors = useCallback(async () => {
    if (!id) return;
    setDevErrorsLoading(true);
    try {
      const res = await api.getDevErrors(id, {
        error_type: errorTypeFilter || undefined,
        severity: severityFilter || undefined,
      });
      setDevErrors(res);
    } catch {
      setDevErrors(null);
    } finally {
      setDevErrorsLoading(false);
    }
  }, [id, errorTypeFilter, severityFilter]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  useEffect(() => {
    loadDevErrors();
  }, [loadDevErrors]);

  const handleRunBenchmark = async () => {
    if (!detail) return;
    setRunning(true);
    setToast(null);
    try {
      const run: BenchmarkRun = await api.triggerRun({
        submission_id: detail.id,
        split: runSplit,
        mode: runMode,
        trials: runTrials,
        seed: runSeed,
        tier: runTier,
      });
      const scoreText = formatMeanStd(run.ranking_score_mean, run.ranking_score_std);
      setToast({
        type: run.status === 'failed' ? 'error' : 'success',
        title:
          run.status === 'failed'
            ? `${runSplit.toUpperCase()} run (${runMode}) reported failure`
            : `${runSplit.toUpperCase()} benchmark completed (${runMode}, N=${run.trials})`,
        detail:
          run.status === 'failed'
            ? run.error_message || 'Check 9router gateway sign-in or server logs.'
            : `Score: ${scoreText} · p95: ${formatLatencyMs(run.p95_latency_ms)} · Cost/1K: ${formatCost(
                run.cost_per_1k_usd
              )}${run.split === 'eval' ? ' · Sealed Eval Vault protected' : ''}`,
      });
      await Promise.all([loadDetail(), loadDevErrors()]);
    } catch (err) {
      setToast({
        type: 'error',
        title: 'Benchmark execution failed',
        detail: err instanceof Error ? err.message : 'Unexpected API error',
      });
    } finally {
      setRunning(false);
    }
  };

  const handlePromoteToEval = async () => {
    if (!detail) return;
    setPromoting(true);
    setToast(null);
    try {
      const res = await api.promoteSubmission(detail.id, {
        trials: runTrials,
        seed: runSeed,
        tier: runTier,
        mode: detail.category === 'ci_clustering' ? 'pgvector' : 'auto',
        max_workers: 5,
        use_judge: true,
      });
      const evalScoreText = formatMeanStd(res.eval_score_mean, res.eval_score_std);
      const rankPart = isFiniteNumber(res.rank) ? ` · Rank #${res.rank}` : '';
      const deltaBasePart = isFiniteNumber(res.delta_vs_baseline)
        ? ` · Δv0: ${formatDelta(res.delta_vs_baseline)}`
        : '';
      const deltaParentPart = isFiniteNumber(res.delta_vs_parent)
        ? ` · Δparent: ${formatDelta(res.delta_vs_parent)}`
        : '';
      const gapPart = isFiniteNumber(res.overfit_gap)
        ? ` · Gap: ${res.overfit_gap > 0 ? '+' : ''}${res.overfit_gap.toFixed(1)}`
        : '';
      setToast({
        type: res.run?.status === 'failed' ? 'error' : 'success',
        title:
          res.run?.status === 'failed'
            ? 'Sealed Eval promotion reported failure'
            : `Promoted to Sealed Eval (${res.run?.execution_mode ?? 'auto'}, N=${
                res.run?.trials ?? runTrials
              })`,
        detail:
          res.run?.status === 'failed'
            ? res.run?.error_message || 'Check 9router gateway sign-in or server logs.'
            : `Eval: ${evalScoreText}${deltaBasePart}${deltaParentPart}${gapPart}${rankPart} · Sealed Eval Vault protected`,
      });
      await Promise.all([loadDetail(), loadDevErrors()]);
    } catch (err) {
      setToast({
        type: 'error',
        title: 'Promote to Sealed Eval failed',
        detail: err instanceof Error ? err.message : 'Unexpected API error',
      });
    } finally {
      setPromoting(false);
    }
  };

  const pipelineSource = useMemo(() => {
    const raw = detail?.code_snapshot?.pipeline_source;
    return typeof raw === 'string' && raw.trim().length > 0 ? raw : null;
  }, [detail]);

  const pipelinePath = useMemo(() => {
    const snap = detail?.code_snapshot;
    if (typeof snap?.pipeline_path === 'string' && snap.pipeline_path.trim()) {
      return snap.pipeline_path;
    }
    if (typeof snap?.submission_dir === 'string' && snap.submission_dir.trim()) {
      return `${snap.submission_dir.replace(/\/+$/, '')}/pipeline.py`;
    }
    return null;
  }, [detail]);

  const changelogMarkdown = useMemo(() => {
    const snapMd = detail?.code_snapshot?.changelog_md;
    if (typeof snapMd === 'string' && snapMd.trim().length > 0) {
      return snapMd;
    }
    return detail?.changelog || '';
  }, [detail]);

  const activePromptContent = useMemo(() => {
    if (!detail) return '';
    if (activePromptTab === 'system') {
      return detail.prompts?.system || '// No system prompt configured';
    }
    if (activePromptTab === 'user_template') {
      return detail.prompts?.user_template || '// No user template configured';
    }
    if (activePromptTab === 'pipeline') {
      return (
        pipelineSource ||
        '# No pipeline.py source stored in code_snapshot for this submission.'
      );
    }
    if (activePromptTab === 'changelog') {
      return changelogMarkdown || '// No CHANGELOG.md recorded for this submission.';
    }
    if (activePromptTab === 'few_shot') {
      if (!detail.prompts?.few_shot) return '// No few-shot examples configured';
      return typeof detail.prompts.few_shot === 'string'
        ? detail.prompts.few_shot
        : JSON.stringify(detail.prompts.few_shot, null, 2);
    }
    if (activePromptTab === 'output_schema') {
      return detail.output_schema
        ? JSON.stringify(detail.output_schema, null, 2)
        : '// No JSON output schema enforced';
    }
    return detail.code_snapshot && Object.keys(detail.code_snapshot).length > 0
      ? JSON.stringify(detail.code_snapshot, null, 2)
      : '// No code snapshot attached';
  }, [detail, activePromptTab, pipelineSource, changelogMarkdown]);

  const handleCopyPrompt = async () => {
    try {
      await navigator.clipboard.writeText(activePromptContent);
      setCopiedTab(activePromptTab);
      window.setTimeout(() => setCopiedTab(null), 1600);
    } catch {
      // ignore clipboard errors
    }
  };

  const chartData = useMemo(() => {
    if (!detail?.dev_vs_eval_comparison) return [];
    return detail.dev_vs_eval_comparison
      .filter((m) => {
        if (!isFiniteNumber(m.dev_mean) && !isFiniteNumber(m.eval_mean)) return false;
        const unitLower = (m.unit || '').toLowerCase();
        // Exclude unbounded efficiency metrics (ms / USD) from 0-100% quality chart;
        // they remain visible with native units in the table & KPI cards.
        return unitLower !== 'ms' && unitLower !== 'usd' && unitLower !== '$';
      })
      .map((m) => {
        const scale = detectMetricScale(m.metric_key, m.label, m.unit, [m.dev_mean, m.eval_mean]);
        const devNorm = normalizeMetricTo100(m.dev_mean, scale) ?? 0;
        const evalNorm = normalizeMetricTo100(m.eval_mean, scale) ?? 0;
        return {
          name: m.label,
          fullLabel: m.label,
          metricKey: m.metric_key,
          unit: m.unit,
          scale,
          higherIsBetter: m.higher_is_better,
          devNorm,
          evalNorm,
          devNative: formatMetricMeanStd(m.dev_mean, m.dev_std, scale, m.unit),
          evalNative: formatMetricMeanStd(m.eval_mean, m.eval_std, scale, m.unit),
          gapNative: formatMetricGap(m.gap_dev_minus_eval, scale),
          delta: m.delta_vs_baseline,
        };
      });
  }, [detail]);

  const toggleSampleExpand = (sampleId: string) => {
    setExpandedSampleIds((prev) => ({ ...prev, [sampleId]: !prev[sampleId] }));
  };

  if (loading && !detail) {
    return <LoadingPanel label="Loading submission architecture, metrics, and error traces..." rows={8} />;
  }

  if (error || !detail) {
    return (
      <div className="space-y-4">
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-indigo-600"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Leaderboard
        </Link>
        <ErrorBanner
          title="Submission not available"
          message={error || 'Submission record could not be loaded.'}
          onRetry={loadDetail}
        />
      </div>
    );
  }

  const evalRun = detail.latest_eval_run;
  const devRun = detail.latest_dev_run;
  const hasParent = Boolean(detail.parent_id && detail.parent_info);
  const isDevOnly = !evalRun && Boolean(devRun);

  const hasEvalParentDelta = isFiniteNumber(detail.eval_delta_vs_parent);
  const hasDevParentDelta = isFiniteNumber(detail.dev_delta_vs_parent);
  const parentDeltaValue = hasEvalParentDelta
    ? detail.eval_delta_vs_parent
    : hasDevParentDelta
    ? detail.dev_delta_vs_parent
    : null;
  const parentDeltaSplit = hasEvalParentDelta ? 'eval' : hasDevParentDelta ? 'dev' : null;

  return (
    <div className="space-y-6 pb-12">
      {/* Breadcrumb & Header Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 text-slate-500">
          <Link to="/" className="inline-flex items-center gap-1 hover:text-indigo-600 font-medium">
            <ArrowLeft className="h-3.5 w-3.5" />
            Leaderboard
          </Link>
          <span>/</span>
          <Link
            to={`/?category=${encodeURIComponent(detail.category)}`}
            className="hover:text-indigo-600"
          >
            {detail.category}
          </Link>
          <span>/</span>
          <span className="font-mono text-slate-700">{detail.slug}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {Boolean(devRun) && (
            <button
              type="button"
              disabled={promoting || running}
              onClick={() => void handlePromoteToEval()}
              title={
                isDevOnly
                  ? 'Run sealed Eval benchmark inside the read-only Eval Vault and publish official leaderboard rank'
                  : 'Re-run sealed Eval promotion with current trial/tier settings'
              }
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors disabled:opacity-60 ${
                isDevOnly
                  ? 'bg-emerald-600 text-white shadow-sm hover:bg-emerald-700 ring-2 ring-emerald-500/20'
                  : 'border border-emerald-300 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
              }`}
            >
              {promoting ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  <span>Promoting to Sealed Eval...</span>
                </>
              ) : (
                <>
                  <ShieldCheck className="h-3.5 w-3.5" />
                  <span>Promote to Sealed Eval</span>
                </>
              )}
            </button>
          )}
          <button
            type="button"
            onClick={() => setCreateBranchOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Plus className="h-3.5 w-3.5 text-indigo-600" />
            Branch New Version
          </button>
          {hasParent && (
            <Link
              to={`/compare?a=${encodeURIComponent(detail.parent_id!)}&b=${encodeURIComponent(
                detail.id
              )}`}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700"
            >
              <GitCompareArrows className="h-3.5 w-3.5" />
              Compare with Parent ({detail.parent_info?.version_tag})
            </Link>
          )}
        </div>
      </div>

      {/* Toast Notification for Run Execution */}
      {toast && (
        <div
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-xs shadow-sm ${
            toast.type === 'success'
              ? 'border-emerald-200 bg-emerald-50 text-emerald-900'
              : 'border-rose-200 bg-rose-50 text-rose-900'
          }`}
        >
          <div className="flex items-start gap-2.5">
            {toast.type === 'success' ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            )}
            <div>
              <div className="font-semibold">{toast.title}</div>
              <div className="mt-0.5 font-mono text-[11px] opacity-90">{toast.detail}</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setToast(null)}
            className="text-xs font-medium opacity-70 hover:opacity-100"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Hero Header Card + Run Benchmark Action Bar */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card">
        <div className="flex flex-col gap-5 xl:flex-row xl:items-start xl:justify-between">
          <div className="space-y-2.5 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-2xl font-bold tracking-tight text-slate-900">
                {detail.agent_name}
              </h1>
              <VersionBadge version={detail.version_tag} isBaseline={detail.is_baseline} />
              <CategoryBadge category={detail.category} />
              {detail.is_baseline && <BaselineBadge />}
              {detail.is_mock_seed && <SeedBadge />}
              {isDevOnly && (
                <span
                  title="Evaluated on dev split only — promote to run Sealed Eval"
                  className="inline-flex items-center gap-1 rounded-md bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-200"
                >
                  <FlaskConical className="h-3 w-3 text-amber-600" />
                  Dev-Only
                </span>
              )}
              {isFiniteNumber(parentDeltaValue) && (
                <span
                  title={
                    hasEvalParentDelta && hasDevParentDelta
                      ? `Eval Δ vs Parent: ${formatDelta(
                          detail.eval_delta_vs_parent
                        )} · Dev Δ vs Parent: ${formatDelta(detail.dev_delta_vs_parent)}`
                      : `Delta vs parent (${parentDeltaSplit})`
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-inset ring-slate-200"
                >
                  <span>Δ vs Parent</span>
                  <DeltaText value={parentDeltaValue} className="text-[11px]" />
                  {parentDeltaSplit && (
                    <span className="font-mono text-[10px] text-slate-400">
                      ({parentDeltaSplit})
                    </span>
                  )}
                </span>
              )}
            </div>

            {detail.description && (
              <p className="text-sm text-slate-600 leading-relaxed">{detail.description}</p>
            )}

            {detail.changelog && (
              <div className="inline-flex items-start gap-2 rounded-lg bg-slate-50 px-3 py-1.5 text-xs text-slate-700 ring-1 ring-inset ring-slate-200">
                <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-500" />
                <span>
                  <span className="font-semibold text-slate-800">Changelog:</span>{' '}
                  {detail.changelog}
                </span>
              </div>
            )}

            {/* Metadata & Lineage Row */}
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-1 text-xs text-slate-500">
              {detail.git_commit && (
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-600">
                  <GitCommit className="h-3.5 w-3.5 text-slate-400" />
                  {detail.git_commit.slice(0, 12)}
                </span>
              )}

              <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                <Clock className="h-3.5 w-3.5 text-slate-400" />
                {formatDateTime(detail.created_at)}
              </span>

              {hasParent && detail.parent_info ? (
                <span className="inline-flex items-center gap-1.5">
                  <GitBranch className="h-3.5 w-3.5 text-slate-400" />
                  <span>Parent:</span>
                  <Link
                    to={`/submissions/${detail.parent_info.id}`}
                    className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 hover:bg-indigo-50"
                  >
                    {detail.parent_info.agent_name} {detail.parent_info.version_tag}
                  </Link>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-600">
                  <GitBranch className="h-3 w-3 text-slate-400" />
                  {detail.is_baseline ? 'Anchor Root (No Parent)' : 'Root Submission'}
                </span>
              )}

              {detail.children && detail.children.length > 0 && (
                <span className="inline-flex flex-wrap items-center gap-1.5">
                  <span>Children:</span>
                  {detail.children.map((child) => (
                    <Link
                      key={child.id}
                      to={`/submissions/${child.id}`}
                      className="rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-inset ring-indigo-200 hover:bg-indigo-100"
                    >
                      {child.agent_name} {child.version_tag}
                    </Link>
                  ))}
                </span>
              )}
            </div>
          </div>

          {/* Run Benchmark Action Panel */}
          <div className="w-full xl:w-[468px] shrink-0 rounded-xl border border-slate-200 bg-slate-50/80 p-3.5">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-xs font-semibold text-slate-800">Run Benchmark Trial</span>
              <span className="inline-flex items-center gap-1 font-mono text-[10px] text-violet-700 whitespace-nowrap">
                <Lock className="h-3 w-3" />
                Immutable Run Log
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
              <div>
                <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-1">
                  Split
                </label>
                <select
                  value={runSplit}
                  onChange={(e) => setRunSplit(e.target.value as RunSplit)}
                  className="w-full whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-800"
                >
                  <option value="eval">eval</option>
                  <option value="dev">dev</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-1">
                  Mode
                </label>
                <select
                  value={runMode}
                  onChange={(e) => setRunMode(e.target.value as ExecutionMode)}
                  className="w-full whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-800"
                >
                  <option value="gateway">gateway</option>
                  <option value="pgvector">pgvector</option>
                  <option value="mock">mock</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-1">
                  Tier
                </label>
                <select
                  value={runTier}
                  onChange={(e) => setRunTier(e.target.value as 'quick' | 'full')}
                  className="w-full whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-800"
                >
                  <option value="quick">quick</option>
                  <option value="full">full</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-1">
                  Trials
                </label>
                <select
                  value={runTrials}
                  onChange={(e) => setRunTrials(Number(e.target.value))}
                  className="w-full whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-800"
                >
                  <option value={1}>N = 1</option>
                  <option value={3}>N = 3</option>
                  <option value={5}>N = 5</option>
                </select>
              </div>
              <div>
                <label className="block text-[10px] font-semibold uppercase text-slate-500 mb-1">
                  Seed
                </label>
                <input
                  type="number"
                  value={runSeed}
                  onChange={(e) => setRunSeed(Number(e.target.value) || 42)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-800"
                />
              </div>
            </div>

            <button
              type="button"
              disabled={running || promoting}
              onClick={handleRunBenchmark}
              className="mt-3 flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-indigo-600 disabled:opacity-60"
            >
              {running ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  <span>Executing {runSplit.toUpperCase()} ({runMode})...</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-current" />
                  <span>
                    Run {runSplit.toUpperCase()} Benchmark ({runMode}, N={runTrials})
                  </span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* KPI Metrics Strip */}
        <div className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-3 lg:grid-cols-6">
          <div className="rounded-lg bg-indigo-50/50 p-3 ring-1 ring-inset ring-indigo-100">
            <div className="text-[11px] font-medium text-indigo-700">Eval Ranking Score</div>
            {isDevOnly ? (
              <div className="mt-1.5 flex items-center gap-1.5">
                <span className="inline-flex items-center gap-1 rounded-md bg-amber-50 px-2 py-0.5 text-xs font-semibold text-amber-800 ring-1 ring-inset ring-amber-200">
                  <FlaskConical className="h-3 w-3 text-amber-600" />
                  Dev-Only
                </span>
              </div>
            ) : (
              <div className="mt-1 font-mono text-lg font-bold text-slate-900 tabular-nums">
                {formatMeanStd(evalRun?.ranking_score_mean, evalRun?.ranking_score_std)}
              </div>
            )}
          </div>

          <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/80">
            <div className="text-[11px] font-medium text-slate-500">Dev Score</div>
            <div className="mt-1 font-mono text-lg font-bold text-slate-800 tabular-nums">
              {formatMeanStd(devRun?.ranking_score_mean, devRun?.ranking_score_std)}
            </div>
          </div>

          <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/80">
            <div className="text-[11px] font-medium text-slate-500">Δ vs Baseline v0</div>
            <div className="mt-1 font-mono text-lg font-bold tabular-nums">
              {detail.is_baseline ? (
                <span className="text-slate-400">0.0</span>
              ) : isFiniteNumber(detail.delta_vs_baseline) ? (
                <DeltaText value={detail.delta_vs_baseline} />
              ) : isFiniteNumber(detail.delta_vs_baseline_dev) ? (
                <span className="inline-flex items-baseline gap-1">
                  <DeltaText value={detail.delta_vs_baseline_dev} />
                  <span className="font-sans text-[10px] font-medium text-slate-400">(dev)</span>
                </span>
              ) : (
                <DeltaText value={null} />
              )}
            </div>
            {isFiniteNumber(parentDeltaValue) && (
              <div className="mt-0.5 flex items-center gap-1 text-[10px] text-slate-500">
                <span>vs Parent:</span>
                <DeltaText value={parentDeltaValue} className="text-[10px]" />
                {parentDeltaSplit && <span className="font-mono text-slate-400">({parentDeltaSplit})</span>}
              </div>
            )}
          </div>

          <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/80">
            <div className="text-[11px] font-medium text-slate-500">Overfit Gap (dev−eval)</div>
            <div className="mt-1.5">
              <OverfitBadge
                gap={detail.overfit_gap}
                warning={detail.overfit_warning}
                severity={detail.overfit_severity}
              />
            </div>
          </div>

          <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/80">
            <div className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
              <Clock className="h-3 w-3" />
              p95 Latency
            </div>
            <div className="mt-1 font-mono text-lg font-bold text-slate-800 tabular-nums">
              {formatLatencyMs(evalRun?.p95_latency_ms ?? devRun?.p95_latency_ms)}
            </div>
          </div>

          <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/80">
            <div className="flex items-center gap-1 text-[11px] font-medium text-slate-500">
              <DollarSign className="h-3 w-3" />
              Cost / 1K
            </div>
            <div className="mt-1 font-mono text-lg font-bold text-slate-800 tabular-nums">
              {formatCost(evalRun?.cost_per_1k_usd ?? devRun?.cost_per_1k_usd)}
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Architecture & Processing Flow Graph */}
      <ArchitectureGraphViewer
        graph={detail.architecture_graph}
        diff={detail.architecture_diff_vs_parent}
        showDiff={showArchDiff}
        onToggleDiff={setShowArchDiff}
        diffLabel={
          detail.parent_info
            ? `Diff vs Parent (${detail.parent_info.version_tag})`
            : 'Diff vs Parent'
        }
        subtitle="Inspect individual pipeline stages, validator gates, retry loops, and structural changes from the parent version."
      />

      {/* Model Configuration, Prompts & Output Schema Panel */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Model Config */}
        <div className="lg:col-span-4 rounded-xl border border-slate-200 bg-white p-5 shadow-card flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-slate-900">Model Configuration</h2>
            <ReasoningChip effort={detail.model_config?.reasoning_effort} />
          </div>

          <div className="mb-3">
            <ModelChip
              model={detail.model_config?.model}
              provider={detail.model_config?.provider}
            />
          </div>

          <dl className="divide-y divide-slate-100 rounded-lg border border-slate-200 bg-slate-50/70 text-xs">
            {[
              ['Provider', detail.model_config?.provider ?? '—'],
              ['Model', detail.model_config?.model ?? '—'],
              ['Reasoning Effort', detail.model_config?.reasoning_effort ?? 'none'],
              [
                'Temperature',
                isFiniteNumber(detail.model_config?.temperature)
                  ? String(detail.model_config.temperature)
                  : '—',
              ],
              [
                'Max Tokens',
                isFiniteNumber(detail.model_config?.max_tokens)
                  ? detail.model_config.max_tokens.toLocaleString()
                  : '—',
              ],
              ['Gateway Base URL', detail.model_config?.base_url ?? 'default'],
            ].map(([label, val]) => (
              <div key={label} className="flex items-center justify-between gap-2 px-3 py-2">
                <dt className="text-slate-500 font-medium">{label}</dt>
                <dd className="font-mono text-[11px] font-semibold text-slate-800 text-right break-all tabular-nums">
                  {val}
                </dd>
              </div>
            ))}
          </dl>

          {detail.model_config?.extra &&
            Object.keys(detail.model_config.extra).length > 0 && (
              <div className="mt-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                  Extra Parameters
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 font-mono text-[11px] text-slate-700 overflow-x-auto">
                  <pre className="whitespace-pre-wrap break-all">
                    {JSON.stringify(detail.model_config.extra, null, 2)}
                  </pre>
                </div>
              </div>
            )}
        </div>

        {/* Right: Tabbed Prompt, Schema & Code Viewer */}
        <div className="lg:col-span-8 rounded-xl border border-slate-200 bg-white shadow-card flex flex-col overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  ['system', 'System Prompt'],
                  ['user_template', 'User Template'],
                  ['pipeline', 'Pipeline (pipeline.py)'],
                  ['changelog', 'CHANGELOG.md'],
                  ['few_shot', 'Few-Shot'],
                  ['output_schema', 'Output Schema'],
                  ['code_snapshot', 'Code Snapshot'],
                ] as Array<[PromptTab, string]>
              ).map(([tabKey, label]) => (
                <button
                  key={tabKey}
                  type="button"
                  onClick={() => setActivePromptTab(tabKey)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    activePromptTab === tabKey
                      ? 'bg-slate-900 text-white shadow-sm'
                      : 'text-slate-600 hover:bg-slate-200/70 hover:text-slate-900'
                  }`}
                >
                  {tabKey === 'pipeline' && <FileCode2 className="h-3 w-3 opacity-80" />}
                  {tabKey === 'changelog' && <FileText className="h-3 w-3 opacity-80" />}
                  <span>{label}</span>
                  {tabKey === 'pipeline' && pipelineSource && (
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        activePromptTab === 'pipeline' ? 'bg-emerald-400' : 'bg-emerald-500'
                      }`}
                    />
                  )}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              {detail.architecture_diff_vs_parent?.prompt_changed && (
                <span className="rounded-md bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                  Changed vs Parent
                </span>
              )}
              <button
                type="button"
                onClick={handleCopyPrompt}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"
              >
                {copiedTab === activePromptTab ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>

          {activePromptTab === 'pipeline' && pipelinePath && (
            <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900 px-4 py-1.5 font-mono text-[11px] text-slate-300">
              <span className="truncate">{pipelinePath}</span>
              <span className="shrink-0 text-[10px] text-slate-500">
                {pipelineSource ? `${pipelineSource.split(/\r?\n/).length} lines` : 'not attached'}
              </span>
            </div>
          )}

          <div className="flex-1 bg-slate-950 p-4 overflow-auto max-h-[380px]">
            <pre className="font-mono text-xs leading-relaxed text-slate-100 whitespace-pre-wrap break-words">
              {activePromptContent}
            </pre>
          </div>
        </div>
      </div>

      {/* Dev vs Eval Metrics Comparison */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-card space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Dev vs Eval Metrics Comparison (mean ± std)
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Side-by-side comparison across deterministic contract metrics, semantic grounding, and
              efficiency indicators.
            </p>
          </div>

          {/* Sealed Eval Vault Isolation Banner */}
          <div className="flex items-center gap-2 rounded-lg border border-violet-200 bg-violet-50/80 px-3 py-2 text-xs text-violet-900">
            <Lock className="h-4 w-4 shrink-0 text-violet-600" />
            <span>
              <strong>Sealed Eval Vault:</strong> Eval scores are computed inside the read-only
              vault; raw eval samples are never exposed.
            </span>
          </div>
        </div>

        {chartData.length > 0 && (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
              <span>
                Normalized 0–100% scale (hover for native units; 0–1 scores ×100, 1–5 ratings ×20)
              </span>
            </div>
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 20, left: 4, bottom: 14 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                  <XAxis
                    dataKey="name"
                    interval={0}
                    height={52}
                    tick={<WrappedAxisTick maxCharsPerLine={15} />}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v: number) => `${v}%`}
                    tick={{
                      fontSize: 11,
                      fill: '#64748B',
                      fontFamily: 'JetBrains Mono, monospace',
                    }}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(99, 102, 241, 0.06)' }}
                    content={({ active, payload }) => {
                      if (!active || !payload || payload.length === 0) return null;
                      const row = payload[0]?.payload as {
                        fullLabel: string;
                        scale: MetricScale;
                        devNative: string;
                        evalNative: string;
                        gapNative: string;
                      };
                      if (!row) return null;
                      return (
                        <div className="rounded-xl border border-slate-200 bg-white/95 p-3 shadow-lg backdrop-blur text-xs">
                          <div className="flex items-center justify-between gap-3 mb-2">
                            <span className="font-semibold text-slate-900">{row.fullLabel}</span>
                            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                              {getMetricScaleBadge(row.scale)}
                            </span>
                          </div>
                          <div className="space-y-1 font-mono text-[11px] tabular-nums">
                            <div className="flex items-center justify-between gap-4">
                              <span className="text-sky-600 font-sans font-medium">Dev Split</span>
                              <span className="font-semibold text-slate-800">{row.devNative}</span>
                            </div>
                            <div className="flex items-center justify-between gap-4">
                              <span className="text-indigo-600 font-sans font-medium">
                                Sealed Eval
                              </span>
                              <span className="font-semibold text-slate-900">{row.evalNative}</span>
                            </div>
                            <div className="flex items-center justify-between gap-4 border-t border-slate-100 pt-1">
                              <span className="text-slate-500 font-sans">Gap (dev − eval)</span>
                              <span className="text-slate-700">{row.gapNative}</span>
                            </div>
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '4px' }} />
                  <Bar
                    dataKey="devNorm"
                    name="Dev Split (normalized %)"
                    fill="#0EA5E9"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                  <Bar
                    dataKey="evalNorm"
                    name="Sealed Eval (normalized %)"
                    fill="#4F46E5"
                    radius={[4, 4, 0, 0]}
                    maxBarSize={36}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        <div className="overflow-x-auto rounded-lg border border-slate-200">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <th className="px-3.5 py-2.5">Metric</th>
                <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Dev (mean ± std)</th>
                <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Eval (mean ± std)</th>
                <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Gap (dev − eval)</th>
                <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Δ vs Baseline v0</th>
                <th className="px-3.5 py-2.5 text-center whitespace-nowrap">Direction</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {detail.dev_vs_eval_comparison.map((m) => {
                const scale = detectMetricScale(m.metric_key, m.label, m.unit, [
                  m.dev_mean,
                  m.eval_mean,
                ]);
                const digits = getMetricPrecision(scale);
                return (
                  <tr key={m.metric_key} className="hover:bg-slate-50/80">
                    <td className="px-3.5 py-2.5">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-slate-900">{m.label}</span>
                        <span className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[9px] text-slate-500">
                          {getMetricScaleBadge(scale)}
                        </span>
                      </div>
                      <div className="font-mono text-[10px] text-slate-400">{m.metric_key}</div>
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono text-slate-700 tabular-nums whitespace-nowrap">
                      {formatMetricMeanStd(m.dev_mean, m.dev_std, scale, m.unit)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono font-semibold text-slate-900 tabular-nums whitespace-nowrap">
                      {formatMetricMeanStd(m.eval_mean, m.eval_std, scale, m.unit)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-mono tabular-nums whitespace-nowrap">
                      {isFiniteNumber(m.gap_dev_minus_eval) ? (
                        <span
                          className={
                            m.higher_is_better &&
                            ((scale === 'percent' && m.gap_dev_minus_eval > 5) ||
                              (scale === 'unit_interval' && m.gap_dev_minus_eval > 0.05) ||
                              (scale === 'likert_5' && m.gap_dev_minus_eval > 0.25))
                              ? 'font-semibold text-amber-700'
                              : 'text-slate-600'
                          }
                        >
                          {formatMetricGap(m.gap_dev_minus_eval, scale)}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 text-right whitespace-nowrap">
                      <DeltaText
                        value={m.delta_vs_baseline}
                        higherIsBetter={m.higher_is_better}
                        unit={scale === 'percent' ? '%' : ''}
                        digits={digits}
                      />
                    </td>
                    <td className="px-3.5 py-2.5 text-center font-mono text-[10px] text-slate-500 whitespace-nowrap">
                      {m.higher_is_better ? '↑ higher' : '↓ lower'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Dev Error Analysis Panel */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-card space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <FileWarning className="h-4 w-4 text-rose-600" />
              <h2 className="text-base font-semibold text-slate-900">
                Dev Split Error Analysis
              </h2>
              <span className="rounded-md bg-sky-50 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-sky-700 ring-1 ring-inset ring-sky-200">
                DEV ONLY
              </span>
              {devErrors && (
                <span className="rounded-full bg-rose-50 px-2 py-0.5 font-mono text-xs font-semibold text-rose-700 tabular-nums">
                  {devErrors.total_errors} failure{devErrors.total_errors === 1 ? '' : 's'}
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Diagnostic failure traces captured exclusively on the development split to guide
              architecture and prompt iteration without eval leakage.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={errorTypeFilter}
              onChange={(e) => setErrorTypeFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
            >
              <option value="">All Error Types</option>
              {(devErrors?.by_error_type ?? []).map((et) => (
                <option key={et.error_type} value={et.error_type}>
                  {et.error_type} ({et.count})
                </option>
              ))}
            </select>

            <select
              value={severityFilter}
              onChange={(e) => setSeverityFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-700"
            >
              <option value="">All Severities</option>
              <option value="critical">Critical</option>
              <option value="high">High</option>
              <option value="medium">Medium</option>
              <option value="low">Low</option>
            </select>

            {(errorTypeFilter || severityFilter) && (
              <button
                type="button"
                onClick={() => {
                  setErrorTypeFilter('');
                  setSeverityFilter('');
                }}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                Reset
              </button>
            )}
          </div>
        </div>

        {/* Distribution Summaries */}
        {devErrors && devErrors.total_errors > 0 && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {/* By Error Type */}
            <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
                By Error Type
              </div>
              <div className="space-y-2">
                {devErrors.by_error_type.map((item) => (
                  <button
                    key={item.error_type}
                    type="button"
                    onClick={() =>
                      setErrorTypeFilter((prev) =>
                        prev === item.error_type ? '' : item.error_type
                      )
                    }
                    className={`w-full text-left rounded p-1 transition-colors ${
                      errorTypeFilter === item.error_type ? 'bg-indigo-50' : 'hover:bg-white'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className="font-mono text-[11px] font-medium text-slate-800 truncate">
                        {item.error_type}
                      </span>
                      <span className="font-mono text-[11px] text-slate-600 tabular-nums shrink-0 ml-2">
                        {item.count} ({item.percentage.toFixed(0)}%)
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className="h-full rounded-full bg-rose-500"
                        style={{ width: `${Math.min(100, Math.max(4, item.percentage))}%` }}
                      />
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* By Severity */}
            <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
                By Severity
              </div>
              <div className="flex flex-wrap gap-2">
                {devErrors.by_severity.map((s) => (
                  <button
                    key={s.severity}
                    type="button"
                    onClick={() =>
                      setSeverityFilter((prev) => (prev === s.severity ? '' : s.severity))
                    }
                    className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs transition-colors ${
                      severityFilter === s.severity
                        ? 'border-indigo-400 bg-indigo-50'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                    }`}
                  >
                    <SeverityBadge severity={s.severity} />
                    <span className="font-mono font-bold text-slate-800 tabular-nums">
                      {s.count}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Validator Rule Failures */}
            <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
                Validator Rule Failures
              </div>
              {devErrors.validator_rule_failures.length === 0 ? (
                <div className="text-xs text-slate-400">No rule violations recorded.</div>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {devErrors.validator_rule_failures.map((rf) => (
                    <span
                      key={rf.rule}
                      className="inline-flex items-center gap-1.5 rounded-md bg-white px-2 py-1 font-mono text-[11px] text-slate-700 ring-1 ring-inset ring-slate-200"
                    >
                      <ShieldAlert className="h-3 w-3 text-amber-600" />
                      <span>{rf.rule}</span>
                      <span className="rounded bg-slate-100 px-1 font-semibold text-slate-900 tabular-nums">
                        {rf.count}
                      </span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Expandable Samples List */}
        {devErrorsLoading ? (
          <LoadingPanel label="Loading dev error traces..." rows={3} />
        ) : !devErrors || devErrors.samples.length === 0 ? (
          <EmptyState
            title="No dev failure samples matching filter"
            description="Run a dev benchmark or clear active error filters to inspect categorized diagnostic traces."
          />
        ) : (
          <div className="space-y-2.5">
            {devErrors.samples.map((sample: DevErrorSample) => {
              const isOpen = Boolean(expandedSampleIds[sample.id]);
              return (
                <div
                  key={sample.id}
                  className="rounded-xl border border-slate-200 bg-white overflow-hidden"
                >
                  <button
                    type="button"
                    onClick={() => toggleSampleExpand(sample.id)}
                    className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left hover:bg-slate-50 transition-colors"
                  >
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      {isOpen ? (
                        <ChevronDown className="h-4 w-4 text-slate-400 shrink-0" />
                      ) : (
                        <ChevronRight className="h-4 w-4 text-slate-400 shrink-0" />
                      )}
                      <SeverityBadge severity={sample.severity} />
                      <span className="rounded bg-rose-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-rose-700 ring-1 ring-inset ring-rose-200">
                        {sample.error_type}
                      </span>
                      <span className="font-mono text-xs font-semibold text-slate-800">
                        {sample.sample_id}
                      </span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                        {sample.dataset_name}
                      </span>
                      {sample.diagnosis_note && (
                        <span className="truncate text-xs text-slate-500 max-w-md">
                          — {sample.diagnosis_note}
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      {(sample.validator_errors ?? []).slice(0, 2).map((ve, i) => (
                        <span
                          key={i}
                          className="hidden md:inline-flex rounded bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] text-amber-800 ring-1 ring-inset ring-amber-200"
                        >
                          {ve}
                        </span>
                      ))}
                    </div>
                  </button>

                  {isOpen && (
                    <div className="border-t border-slate-200 bg-slate-50/60 p-4 space-y-3 text-xs">
                      {sample.diagnosis_note && (
                        <div className="rounded-lg border border-indigo-200 bg-indigo-50/70 px-3 py-2 text-indigo-950">
                          <span className="font-semibold">Diagnosis: </span>
                          {sample.diagnosis_note}
                        </div>
                      )}

                      {sample.validator_errors && sample.validator_errors.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-[11px] font-semibold text-slate-600">
                            Validator Errors:
                          </span>
                          {sample.validator_errors.map((ve, idx) => (
                            <span
                              key={idx}
                              className="rounded-md bg-rose-100 px-2 py-0.5 font-mono text-[11px] font-medium text-rose-800"
                            >
                              {ve}
                            </span>
                          ))}
                        </div>
                      )}

                      <div>
                        <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                          Input Preview
                        </div>
                        <pre className="rounded-lg border border-slate-200 bg-white p-3 font-mono text-[11px] text-slate-700 whitespace-pre-wrap break-words max-h-40 overflow-auto">
                          {sample.input_preview}
                        </pre>
                      </div>

                      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                        <div>
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-700 mb-1">
                            Expected Output
                          </div>
                          <pre className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3 font-mono text-[11px] text-slate-800 whitespace-pre-wrap break-words max-h-48 overflow-auto">
                            {sample.expected_output || '—'}
                          </pre>
                        </div>
                        <div>
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-rose-700 mb-1">
                            Actual Output
                          </div>
                          <pre className="rounded-lg border border-rose-200 bg-rose-50/40 p-3 font-mono text-[11px] text-slate-800 whitespace-pre-wrap break-words max-h-48 overflow-auto">
                            {sample.actual_output || '—'}
                          </pre>
                        </div>
                      </div>

                      {sample.metrics_snapshot &&
                        Object.keys(sample.metrics_snapshot).length > 0 && (
                          <div className="flex flex-wrap items-center gap-2 pt-1">
                            <span className="text-[11px] font-semibold text-slate-500">
                              Sample Metrics:
                            </span>
                            {Object.entries(sample.metrics_snapshot).map(([k, v]) => (
                              <span
                                key={k}
                                className="rounded bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700 ring-1 ring-inset ring-slate-200"
                              >
                                {k}:{' '}
                                <strong>
                                  {typeof v === 'number'
                                    ? formatMetricValue(v)
                                    : stringifyCompact(v)}
                                </strong>
                              </span>
                            ))}
                          </div>
                        )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Immutable Run History */}
      {detail.runs && detail.runs.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-card">
          <div className="flex items-center gap-2 mb-3">
            <History className="h-4 w-4 text-slate-500" />
            <h2 className="text-sm font-semibold text-slate-900">
              Benchmark Run History ({detail.runs.length})
            </h2>
          </div>

          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="px-3 py-2">Split</th>
                  <th className="px-3 py-2">Mode</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Trials / Seed</th>
                  <th className="px-3 py-2 text-right">Score (mean ± std)</th>
                  <th className="px-3 py-2 text-right">p95 Latency</th>
                  <th className="px-3 py-2 text-right">Cost / 1K</th>
                  <th className="px-3 py-2 text-right">Executed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {detail.runs.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                          r.split === 'eval'
                            ? 'bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-200'
                            : 'bg-sky-50 text-sky-700 ring-1 ring-inset ring-sky-200'
                        }`}
                      >
                        {r.split === 'eval' && <Lock className="h-2.5 w-2.5" />}
                        {r.split}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-slate-700">
                      <span className="inline-flex items-center gap-1">
                        <Code2 className="h-3 w-3 text-slate-400" />
                        {r.execution_mode ?? 'mock'}
                      </span>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                          r.status === 'completed'
                            ? 'bg-emerald-50 text-emerald-700'
                            : r.status === 'failed'
                            ? 'bg-rose-50 text-rose-700'
                            : 'bg-amber-50 text-amber-700'
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-slate-600">
                      N={r.trials} · seed={r.seed}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-slate-900">
                      {formatMeanStd(r.ranking_score_mean, r.ranking_score_std)}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-600">
                      {formatLatencyMs(r.p95_latency_ms)}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-600">
                      {formatCost(r.cost_per_1k_usd)}
                    </td>
                    <td className="px-3 py-2 text-right font-sans text-[11px] text-slate-500">
                      {formatDateTime(r.created_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <CreateSubmissionModal
        open={createBranchOpen}
        onClose={() => setCreateBranchOpen(false)}
        parentSubmission={detail}
        onCreated={(created) => {
          navigate(`/submissions/${created.id}`);
        }}
      />
    </div>
  );
};
