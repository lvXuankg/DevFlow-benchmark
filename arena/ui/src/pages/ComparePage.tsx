import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeftRight,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  FileCode2,
  FileJson,
  FlaskConical,
  GitCompareArrows,
  Info,
  Lock,
  Network,
  SlidersHorizontal,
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
import { CategoryBadge, DeltaText, VersionBadge } from '../components/Badges';
import { CodeDiffViewer } from '../components/CodeDiffViewer';
import { EmptyState, ErrorBanner, LoadingPanel } from '../components/StateViews';
import { WrappedAxisTick } from '../components/WrappedAxisTick';
import type {
  ArchitectureJsonDiff,
  CompareResponse,
  EvolutionNode,
  PipelineDiff,
  SubmissionDetail,
} from '../types/arena';
import { computeLineDiff, normalizeArchDiff } from '../utils/diff';
import {
  detectMetricScale,
  formatCost,
  formatDelta,
  formatLatencyMs,
  formatMeanStd,
  formatMetricMeanStd,
  getCategoryLabel,
  getMetricPrecision,
  getMetricScaleBadge,
  isFiniteNumber,
  normalizeMetricTo100,
  stringifyCompact,
  type MetricScale,
} from '../utils/format';

type WorkbenchTab = 'architecture' | 'pipeline' | 'prompt_config';

function buildFallbackArchJson(sub: SubmissionDetail): string {
  const fromSnap = sub.code_snapshot?.architecture_json;
  if (typeof fromSnap === 'string' && fromSnap.trim().length > 0) {
    return fromSnap;
  }
  if (fromSnap && typeof fromSnap === 'object') {
    return JSON.stringify(fromSnap, null, 2);
  }
  return JSON.stringify(
    {
      agent_name: sub.agent_name,
      version_tag: sub.version_tag,
      category: sub.category,
      model_config: sub.model_config,
      prompts: sub.prompts,
      output_schema: sub.output_schema,
      architecture_graph: sub.architecture_graph,
    },
    null,
    2
  );
}

function countLineDiffDelta(textA: string, textB: string): { added: number; removed: number } {
  if (textA === textB) return { added: 0, removed: 0 };
  const rows = computeLineDiff(textA, textB);
  let added = 0;
  let removed = 0;
  for (const r of rows) {
    if (r.type === 'added') added++;
    else if (r.type === 'removed') removed++;
  }
  return { added, removed };
}

export const ComparePage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();

  const paramA = searchParams.get('a') || '';
  const paramB = searchParams.get('b') || '';

  const [options, setOptions] = useState<EvolutionNode[]>([]);
  const [optionsLoading, setOptionsLoading] = useState(true);

  const [compare, setCompare] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [activeWorkbenchTab, setActiveWorkbenchTab] = useState<WorkbenchTab>('architecture');
  const [showChangedConfigOnly, setShowChangedConfigOnly] = useState(false);
  const [promptTab, setPromptTab] = useState<'system' | 'user_template'>('system');
  const [showArchOverlay, setShowArchOverlay] = useState(true);
  const [archJsonExpanded, setArchJsonExpanded] = useState(true);

  // Fetch selectable submissions once
  useEffect(() => {
    setOptionsLoading(true);
    api
      .listAllSubmissionOptions()
      .then((nodes) => {
        setOptions(nodes);
        // Auto-pick a clean same-category parent -> child pair if URL params are empty.
        // Do NOT auto-pick cross-category baselines when only single v0 baselines exist per category.
        if (!paramA && !paramB && nodes.length >= 2) {
          const child = nodes.find(
            (n) => n.parent_id && nodes.some((p) => p.id === n.parent_id)
          );
          if (child && child.parent_id) {
            setSearchParams({ a: child.parent_id, b: child.id }, { replace: true });
          } else {
            const byCategory = new Map<string, EvolutionNode[]>();
            for (const n of nodes) {
              const bucket = byCategory.get(n.category) ?? [];
              bucket.push(n);
              byCategory.set(n.category, bucket);
            }
            const sameCatPair = Array.from(byCategory.values()).find((list) => list.length >= 2);
            if (sameCatPair) {
              setSearchParams({ a: sameCatPair[0].id, b: sameCatPair[1].id }, { replace: true });
            }
          }
        }
      })
      .catch(() => {
        setOptions([]);
      })
      .finally(() => setOptionsLoading(false));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const loadComparison = useCallback(async () => {
    if (!paramA || !paramB) {
      setCompare(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.getCompare(paramA, paramB);
      setCompare(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to compare submissions');
    } finally {
      setLoading(false);
    }
  }, [paramA, paramB]);

  useEffect(() => {
    void loadComparison();
  }, [loadComparison]);

  const groupedOptions = useMemo(() => {
    const map = new Map<string, EvolutionNode[]>();
    for (const o of options) {
      const list = map.get(o.category) ?? [];
      list.push(o);
      map.set(o.category, list);
    }
    return Array.from(map.entries());
  }, [options]);

  const handleChangeA = (newA: string) => {
    const next: Record<string, string> = {};
    if (newA) next.a = newA;
    if (paramB) next.b = paramB;
    setSearchParams(next);
  };

  const handleChangeB = (newB: string) => {
    const next: Record<string, string> = {};
    if (paramA) next.a = paramA;
    if (newB) next.b = newB;
    setSearchParams(next);
  };

  const handleSwap = () => {
    if (!paramA && !paramB) return;
    setSearchParams({ a: paramB, b: paramA });
  };

  const promptTextA =
    promptTab === 'system'
      ? compare?.prompt_diff?.system_a ?? ''
      : compare?.prompt_diff?.user_template_a ?? '';
  const promptTextB =
    promptTab === 'system'
      ? compare?.prompt_diff?.system_b ?? ''
      : compare?.prompt_diff?.user_template_b ?? '';

  const visibleConfigRows = useMemo(() => {
    if (!compare?.config_diff) return [];
    return showChangedConfigOnly
      ? compare.config_diff.filter((c) => c.changed)
      : compare.config_diff;
  }, [compare, showChangedConfigOnly]);

  const resolvedPipelineDiff = useMemo<PipelineDiff | null>(() => {
    if (!compare) return null;
    if (compare.pipeline_diff) return compare.pipeline_diff;
    const aSource =
      typeof compare.submission_a.code_snapshot?.pipeline_source === 'string'
        ? compare.submission_a.code_snapshot.pipeline_source
        : '';
    const bSource =
      typeof compare.submission_b.code_snapshot?.pipeline_source === 'string'
        ? compare.submission_b.code_snapshot.pipeline_source
        : '';
    const aPath =
      typeof compare.submission_a.code_snapshot?.pipeline_path === 'string'
        ? compare.submission_a.code_snapshot.pipeline_path
        : null;
    const bPath =
      typeof compare.submission_b.code_snapshot?.pipeline_path === 'string'
        ? compare.submission_b.code_snapshot.pipeline_path
        : null;
    const { added, removed } = countLineDiffDelta(aSource, bSource);
    return {
      changed: aSource !== bSource,
      a_path: aPath,
      b_path: bPath,
      a_source: aSource,
      b_source: bSource,
      unified_diff: '',
      added_lines: added,
      removed_lines: removed,
    };
  }, [compare]);

  const resolvedArchJsonDiff = useMemo<ArchitectureJsonDiff | null>(() => {
    if (!compare) return null;
    if (compare.architecture_json_diff) return compare.architecture_json_diff;
    const aJson = buildFallbackArchJson(compare.submission_a);
    const bJson = buildFallbackArchJson(compare.submission_b);
    const { added, removed } = countLineDiffDelta(aJson, bJson);
    return {
      changed: aJson !== bJson,
      a_json: aJson,
      b_json: bJson,
      unified_diff: '',
      added_lines: added,
      removed_lines: removed,
    };
  }, [compare]);

  const workbenchBadges = useMemo(() => {
    if (!compare) {
      return {
        graphChanges: 0,
        archJsonAdded: 0,
        archJsonRemoved: 0,
        archJsonChanged: false,
        pipelineAdded: 0,
        pipelineRemoved: 0,
        pipelineChanged: false,
        configChangedCount: 0,
        promptChangedCount: 0,
        promptConfigTotal: 0,
      };
    }
    const norm = normalizeArchDiff(compare.architecture_diff);
    const graphChanges =
      norm.counts.addedNodes +
      norm.counts.removedNodes +
      norm.counts.modifiedNodes +
      norm.counts.addedEdges +
      norm.counts.removedEdges;
    const archJsonAdded = resolvedArchJsonDiff?.added_lines ?? 0;
    const archJsonRemoved = resolvedArchJsonDiff?.removed_lines ?? 0;
    const archJsonChanged = Boolean(resolvedArchJsonDiff?.changed);

    const pipelineAdded = resolvedPipelineDiff?.added_lines ?? 0;
    const pipelineRemoved = resolvedPipelineDiff?.removed_lines ?? 0;
    const pipelineChanged = Boolean(resolvedPipelineDiff?.changed);

    const configChangedCount = (compare.config_diff ?? []).filter((c) => c.changed).length;
    const promptChangedCount =
      (compare.prompt_diff?.system_changed ? 1 : 0) +
      (compare.prompt_diff?.user_template_changed ? 1 : 0);

    return {
      graphChanges,
      archJsonAdded,
      archJsonRemoved,
      archJsonChanged,
      pipelineAdded,
      pipelineRemoved,
      pipelineChanged,
      configChangedCount,
      promptChangedCount,
      promptConfigTotal: configChangedCount + promptChangedCount,
    };
  }, [compare, resolvedArchJsonDiff, resolvedPipelineDiff]);

  const evalChartData = useMemo(() => {
    if (!compare?.metrics_diff) return [];
    return compare.metrics_diff
      .filter((m) => {
        if (!isFiniteNumber(m.a_eval_mean) && !isFiniteNumber(m.b_eval_mean)) return false;
        const unitLower = (m.unit || '').toLowerCase();
        return unitLower !== 'ms' && unitLower !== 'usd' && unitLower !== '$';
      })
      .map((m) => {
        const scale = detectMetricScale(m.metric_key, m.label, m.unit, [
          m.a_eval_mean,
          m.b_eval_mean,
          m.a_dev_mean,
          m.b_dev_mean,
        ]);
        const digits = getMetricPrecision(scale);
        return {
          name: m.label,
          fullLabel: m.label,
          scale,
          ANorm: normalizeMetricTo100(m.a_eval_mean, scale) ?? 0,
          BNorm: normalizeMetricTo100(m.b_eval_mean, scale) ?? 0,
          aNative: formatMetricMeanStd(m.a_eval_mean, m.a_eval_std, scale, m.unit),
          bNative: formatMetricMeanStd(m.b_eval_mean, m.b_eval_std, scale, m.unit),
          deltaNative: formatDelta(m.eval_delta, digits, scale === 'percent' ? '%' : ''),
        };
      });
  }, [compare]);

  const formatOptionScore = (o: EvolutionNode): string => {
    if (isFiniteNumber(o.eval_score_mean)) return `Eval: ${o.eval_score_mean.toFixed(1)}`;
    if (isFiniteNumber(o.dev_score_mean)) return `Dev: ${o.dev_score_mean.toFixed(1)} (dev-only)`;
    return 'No runs';
  };

  const hasMissingPipelineA = Boolean(
    resolvedPipelineDiff && !resolvedPipelineDiff.a_source && resolvedPipelineDiff.b_source
  );
  const hasMissingPipelineB = Boolean(
    resolvedPipelineDiff && resolvedPipelineDiff.a_source && !resolvedPipelineDiff.b_source
  );
  const hasMissingBothPipelines = Boolean(
    resolvedPipelineDiff &&
      !resolvedPipelineDiff.a_source &&
      !resolvedPipelineDiff.b_source &&
      !resolvedPipelineDiff.unified_diff
  );

  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2">
          <GitCompareArrows className="h-5 w-5 text-indigo-600" />
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Version-to-Version Comparison
          </h1>
        </div>
        <p className="mt-1 text-sm text-slate-600">
          Inspect exact architecture topology &amp; JSON diffs, executable{' '}
          <span className="font-mono text-xs text-slate-800">pipeline.py</span> changes, prompt
          edits, and sealed Eval vs Dev metric deltas between any two immutable submissions.
        </p>
      </div>

      {/* Selector Bar */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_auto_1fr] md:items-end">
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Submission A (Reference)
              </label>
              {compare?.submission_a && (
                <Link
                  to={`/submissions/${compare.submission_a.id}`}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-800"
                >
                  Open Detail
                  <ExternalLink className="h-3 w-3" />
                </Link>
              )}
            </div>
            <select
              value={paramA}
              disabled={optionsLoading}
              onChange={(e) => handleChangeA(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              <option value="">Select Submission A...</option>
              {groupedOptions.map(([cat, list]) => (
                <optgroup key={cat} label={getCategoryLabel(cat)}>
                  {list.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.agent_name} {o.version_tag} ({o.model}, {formatOptionScore(o)})
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>

          <div className="flex justify-center">
            <button
              type="button"
              onClick={handleSwap}
              title="Swap A and B"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-300 bg-slate-50 text-slate-600 transition-colors hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
            >
              <ArrowLeftRight className="h-4 w-4" />
            </button>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
                Submission B (Candidate)
              </label>
              {compare?.submission_b && (
                <Link
                  to={`/submissions/${compare.submission_b.id}`}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-800"
                >
                  Open Detail
                  <ExternalLink className="h-3 w-3" />
                </Link>
              )}
            </div>
            <select
              value={paramB}
              disabled={optionsLoading}
              onChange={(e) => handleChangeB(e.target.value)}
              className="w-full rounded-lg border border-indigo-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              <option value="">Select Submission B...</option>
              {groupedOptions.map(([cat, list]) => (
                <optgroup key={cat} label={getCategoryLabel(cat)}>
                  {list.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.agent_name} {o.version_tag} ({o.model}, {formatOptionScore(o)})
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Main Comparison Body */}
      {!optionsLoading && options.length < 2 ? (
        <EmptyState
          title="At least 2 submissions are required to compare"
          description="Only a single submission is registered right now. Branch a v1 candidate from the Anchor Baseline (v0) to inspect architecture, pipeline code, prompt, and metric deltas."
        />
      ) : !paramA || !paramB ? (
        <EmptyState
          title={
            groupedOptions.every(([, list]) => list.length < 2)
              ? 'Only Anchor Baseline (v0) exists per category'
              : 'Select two submissions to compare'
          }
          description={
            groupedOptions.every(([, list]) => list.length < 2)
              ? 'Each benchmark category currently has only its Anchor Baseline (v0). Register a v1 candidate to compare same-category deltas, or manually select two submissions above.'
              : 'Choose a reference submission (A) and a candidate submission (B) above, or select 2 rows from the Leaderboard or Evolution Tree.'
          }
        />
      ) : loading && !compare ? (
        <LoadingPanel label="Computing architecture, pipeline, prompt, config, and metric diffs..." rows={6} />
      ) : error ? (
        <ErrorBanner title="Comparison failed" message={error} onRetry={() => void loadComparison()} />
      ) : !compare ? null : (
        <>
          {/* Cross-Category Warning */}
          {!compare.same_category && (
            <div className="flex items-center gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>
                <strong>Cross-category comparison:</strong> Submission A is{' '}
                <strong className="font-mono">{compare.submission_a.category}</strong> and
                Submission B is{' '}
                <strong className="font-mono">{compare.submission_b.category}</strong>. Metric keys
                may only partially overlap.
              </span>
            </div>
          )}

          {/* Identity Strip */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {[
              { label: 'Reference (A)', sub: compare.submission_a, accent: 'border-slate-200' },
              {
                label: 'Candidate (B)',
                sub: compare.submission_b,
                accent: 'border-indigo-200 bg-indigo-50/20',
              },
            ].map(({ label, sub, accent }) => {
              const isDevOnly = !sub.latest_eval_run && Boolean(sub.latest_dev_run);
              return (
                <div
                  key={label}
                  className={`rounded-xl border bg-white p-4 shadow-card ${accent}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      {label}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {isDevOnly && (
                        <span className="inline-flex items-center gap-1 rounded-md bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-200">
                          <FlaskConical className="h-2.5 w-2.5 text-amber-600" />
                          Dev-Only
                        </span>
                      )}
                      <CategoryBadge category={sub.category} />
                    </div>
                  </div>
                  <div className="mt-1.5 flex flex-wrap items-center gap-2">
                    <span className="text-base font-bold text-slate-900">{sub.agent_name}</span>
                    <VersionBadge version={sub.version_tag} isBaseline={sub.is_baseline} />
                    <span className="font-mono text-xs text-slate-500">
                      {sub.model_config?.model} · effort:{sub.model_config?.reasoning_effort ?? 'none'}
                    </span>
                  </div>
                  {sub.changelog && (
                    <p className="mt-1.5 text-xs text-slate-600 line-clamp-2">{sub.changelog}</p>
                  )}
                </div>
              );
            })}
          </div>

          {/* 5 Summary Delta Cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
              <div className="text-xs font-medium text-slate-500">Eval Score Δ (B − A)</div>
              <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums">
                <DeltaText value={compare.summary_deltas.eval_score_delta} higherIsBetter />
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                {formatMeanStd(
                  compare.submission_a.latest_eval_run?.ranking_score_mean,
                  null
                )}{' '}
                →{' '}
                {formatMeanStd(
                  compare.submission_b.latest_eval_run?.ranking_score_mean,
                  null
                )}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
              <div className="text-xs font-medium text-slate-500">Dev Score Δ (B − A)</div>
              <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums">
                <DeltaText value={compare.summary_deltas.dev_score_delta} higherIsBetter />
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                {formatMeanStd(
                  compare.submission_a.latest_dev_run?.ranking_score_mean,
                  null
                )}{' '}
                →{' '}
                {formatMeanStd(
                  compare.submission_b.latest_dev_run?.ranking_score_mean,
                  null
                )}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
              <div className="text-xs font-medium text-slate-500">Overfit Gap Δ</div>
              <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums">
                <DeltaText
                  value={compare.summary_deltas.overfit_gap_delta}
                  higherIsBetter={false}
                />
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                {isFiniteNumber(compare.submission_a.overfit_gap)
                  ? compare.submission_a.overfit_gap.toFixed(1)
                  : '—'}{' '}
                →{' '}
                {isFiniteNumber(compare.submission_b.overfit_gap)
                  ? compare.submission_b.overfit_gap.toFixed(1)
                  : '—'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
              <div className="text-xs font-medium text-slate-500">p95 Latency Δ</div>
              <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums">
                <DeltaText
                  value={compare.summary_deltas.p95_latency_ms_delta}
                  higherIsBetter={false}
                  unit="ms"
                  digits={0}
                />
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                {formatLatencyMs(
                  compare.submission_a.latest_eval_run?.p95_latency_ms ??
                    compare.submission_a.latest_dev_run?.p95_latency_ms
                )}{' '}
                →{' '}
                {formatLatencyMs(
                  compare.submission_b.latest_eval_run?.p95_latency_ms ??
                    compare.submission_b.latest_dev_run?.p95_latency_ms
                )}
              </div>
            </div>

            <div className="col-span-2 sm:col-span-1 rounded-xl border border-slate-200 bg-white p-4 shadow-card">
              <div className="text-xs font-medium text-slate-500">Cost / 1K Δ</div>
              <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums">
                <DeltaText
                  value={compare.summary_deltas.cost_per_1k_usd_delta}
                  higherIsBetter={false}
                  unit="usd"
                />
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
                {formatCost(
                  compare.submission_a.latest_eval_run?.cost_per_1k_usd ??
                    compare.submission_a.latest_dev_run?.cost_per_1k_usd
                )}{' '}
                →{' '}
                {formatCost(
                  compare.submission_b.latest_eval_run?.cost_per_1k_usd ??
                    compare.submission_b.latest_dev_run?.cost_per_1k_usd
                )}
              </div>
            </div>
          </div>

          {/* 3-Tab Diff Workbench */}
          <div className="space-y-4">
            <div className="rounded-xl border border-slate-200 bg-white p-2 shadow-card">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5" role="tablist">
                  {/* Tab 1: Architecture Graph & architecture.json */}
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeWorkbenchTab === 'architecture'}
                    onClick={() => setActiveWorkbenchTab('architecture')}
                    title={`${workbenchBadges.graphChanges} graph diffs · +${workbenchBadges.archJsonAdded}/-${workbenchBadges.archJsonRemoved} JSON lines`}
                    className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                      activeWorkbenchTab === 'architecture'
                        ? 'bg-slate-900 text-white shadow-sm'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <Network className="h-3.5 w-3.5" />
                    <span>Architecture &amp; architecture.json</span>
                    <span
                      className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-bold tabular-nums ${
                        activeWorkbenchTab === 'architecture'
                          ? workbenchBadges.graphChanges > 0 || workbenchBadges.archJsonChanged
                            ? 'bg-amber-400/25 text-amber-200'
                            : 'bg-slate-700 text-slate-300'
                          : workbenchBadges.graphChanges > 0 || workbenchBadges.archJsonChanged
                          ? 'bg-amber-100 text-amber-800'
                          : 'bg-slate-100 text-slate-500'
                      }`}
                    >
                      {workbenchBadges.graphChanges > 0
                        ? `${workbenchBadges.graphChanges} graph`
                        : workbenchBadges.archJsonChanged
                        ? `+${workbenchBadges.archJsonAdded}/-${workbenchBadges.archJsonRemoved}`
                        : '0'}
                    </span>
                  </button>

                  {/* Tab 2: Pipeline Code Diff (pipeline.py) */}
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeWorkbenchTab === 'pipeline'}
                    onClick={() => setActiveWorkbenchTab('pipeline')}
                    title={`pipeline.py diff: +${workbenchBadges.pipelineAdded} added, -${workbenchBadges.pipelineRemoved} removed`}
                    className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                      activeWorkbenchTab === 'pipeline'
                        ? 'bg-slate-900 text-white shadow-sm'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <FileCode2 className="h-3.5 w-3.5" />
                    <span>Pipeline Code (pipeline.py)</span>
                    <span
                      className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-bold tabular-nums ${
                        activeWorkbenchTab === 'pipeline'
                          ? workbenchBadges.pipelineChanged
                            ? 'bg-emerald-400/25 text-emerald-200'
                            : 'bg-slate-700 text-slate-300'
                          : workbenchBadges.pipelineChanged
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-slate-100 text-slate-500'
                      }`}
                    >
                      {workbenchBadges.pipelineChanged
                        ? `+${workbenchBadges.pipelineAdded}/-${workbenchBadges.pipelineRemoved}`
                        : '0'}
                    </span>
                  </button>

                  {/* Tab 3: Prompt & Model Config Diff */}
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeWorkbenchTab === 'prompt_config'}
                    onClick={() => setActiveWorkbenchTab('prompt_config')}
                    title={`${workbenchBadges.configChangedCount} config fields changed · ${workbenchBadges.promptChangedCount} prompts changed`}
                    className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                      activeWorkbenchTab === 'prompt_config'
                        ? 'bg-slate-900 text-white shadow-sm'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span>Prompt &amp; Model Config</span>
                    <span
                      className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-bold tabular-nums ${
                        activeWorkbenchTab === 'prompt_config'
                          ? workbenchBadges.promptConfigTotal > 0
                            ? 'bg-indigo-400/30 text-indigo-200'
                            : 'bg-slate-700 text-slate-300'
                          : workbenchBadges.promptConfigTotal > 0
                          ? 'bg-indigo-100 text-indigo-800'
                          : 'bg-slate-100 text-slate-500'
                      }`}
                    >
                      {workbenchBadges.promptConfigTotal}
                    </span>
                  </button>
                </div>

                <span className="hidden lg:inline-flex items-center gap-1.5 px-2 font-mono text-[11px] text-slate-400">
                  {compare.submission_a.version_tag} → {compare.submission_b.version_tag}
                </span>
              </div>
            </div>

            {/* Tab 1 Content: Architecture Graph + architecture.json Diff */}
            {activeWorkbenchTab === 'architecture' && (
              <div className="space-y-4">
                <ArchitectureGraphViewer
                  graph={compare.submission_b.architecture_graph}
                  diff={{ ...compare.architecture_diff, has_parent: true }}
                  showDiff={showArchOverlay}
                  onToggleDiff={setShowArchOverlay}
                  diffLabel="Diff Overlay (B vs A)"
                  title={`Architecture Graph Diff — ${compare.submission_b.agent_name} ${compare.submission_b.version_tag} vs ${compare.submission_a.agent_name} ${compare.submission_a.version_tag}`}
                  subtitle="Green nodes/edges were added in B, amber nodes were modified, and dashed rose ghost nodes were removed from A."
                />

                {/* Collapsible architecture.json Diff */}
                {resolvedArchJsonDiff && (
                  <div className="space-y-2">
                    <button
                      type="button"
                      onClick={() => setArchJsonExpanded((v) => !v)}
                      className="flex w-full items-center justify-between rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-left shadow-card transition-colors hover:bg-slate-50"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        {archJsonExpanded ? (
                          <ChevronDown className="h-4 w-4 text-slate-500" />
                        ) : (
                          <ChevronRight className="h-4 w-4 text-slate-500" />
                        )}
                        <FileJson className="h-4 w-4 text-indigo-600" />
                        <span className="text-xs font-semibold text-slate-900">
                          Raw architecture.json Diff
                        </span>
                        {resolvedArchJsonDiff.changed ? (
                          <span className="inline-flex items-center gap-1 font-mono text-[11px] tabular-nums">
                            <span className="rounded-full bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
                              +{resolvedArchJsonDiff.added_lines}
                            </span>
                            <span className="rounded-full bg-rose-50 px-2 py-0.5 font-semibold text-rose-700 ring-1 ring-inset ring-rose-200">
                              -{resolvedArchJsonDiff.removed_lines}
                            </span>
                          </span>
                        ) : (
                          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-500">
                            Identical
                          </span>
                        )}
                      </div>
                      <span className="text-[11px] font-medium text-indigo-600">
                        {archJsonExpanded ? 'Collapse JSON Diff' : 'Expand JSON Diff'}
                      </span>
                    </button>

                    {archJsonExpanded && (
                      <CodeDiffViewer
                        title="architecture.json"
                        language="json"
                        aLabel={`A (${compare.submission_a.agent_name} ${compare.submission_a.version_tag})`}
                        bLabel={`B (${compare.submission_b.agent_name} ${compare.submission_b.version_tag})`}
                        aPath={`${compare.submission_a.slug}/architecture.json`}
                        bPath={`${compare.submission_b.slug}/architecture.json`}
                        aText={resolvedArchJsonDiff.a_json}
                        bText={resolvedArchJsonDiff.b_json}
                        unifiedDiff={resolvedArchJsonDiff.unified_diff}
                        addedLines={resolvedArchJsonDiff.added_lines}
                        removedLines={resolvedArchJsonDiff.removed_lines}
                        changed={resolvedArchJsonDiff.changed}
                        maxHeightClass="max-h-[440px]"
                      />
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Tab 2 Content: Pipeline Code Diff (pipeline.py) */}
            {activeWorkbenchTab === 'pipeline' && resolvedPipelineDiff && (
              <div className="space-y-3">
                {(hasMissingBothPipelines || hasMissingPipelineA || hasMissingPipelineB) && (
                  <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
                    <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    <div>
                      {hasMissingBothPipelines ? (
                        <span>
                          Neither submission includes a stored{' '}
                          <span className="font-mono font-semibold">pipeline_source</span> snapshot.
                          Submit agent packages via{' '}
                          <span className="font-mono font-semibold">arena_cli.py submit</span> to
                          record full <span className="font-mono">pipeline.py</span> diffs.
                        </span>
                      ) : hasMissingPipelineA ? (
                        <span>
                          Reference Submission A (
                          <strong>
                            {compare.submission_a.agent_name} {compare.submission_a.version_tag}
                          </strong>
                          ) has no stored <span className="font-mono">pipeline_source</span>.
                          Showing all lines from Submission B as additions.
                        </span>
                      ) : (
                        <span>
                          Candidate Submission B (
                          <strong>
                            {compare.submission_b.agent_name} {compare.submission_b.version_tag}
                          </strong>
                          ) has no stored <span className="font-mono">pipeline_source</span>.
                          Showing lines from Submission A as removals.
                        </span>
                      )}
                    </div>
                  </div>
                )}

                <CodeDiffViewer
                  title="pipeline.py"
                  language="python"
                  aLabel={`A (${compare.submission_a.agent_name} ${compare.submission_a.version_tag})`}
                  bLabel={`B (${compare.submission_b.agent_name} ${compare.submission_b.version_tag})`}
                  aPath={resolvedPipelineDiff.a_path || `${compare.submission_a.slug}/pipeline.py`}
                  bPath={resolvedPipelineDiff.b_path || `${compare.submission_b.slug}/pipeline.py`}
                  aText={resolvedPipelineDiff.a_source}
                  bText={resolvedPipelineDiff.b_source}
                  unifiedDiff={resolvedPipelineDiff.unified_diff}
                  addedLines={resolvedPipelineDiff.added_lines}
                  removedLines={resolvedPipelineDiff.removed_lines}
                  changed={resolvedPipelineDiff.changed}
                  maxHeightClass="max-h-[560px]"
                  emptyMessage="No pipeline.py source stored for either submission."
                />
              </div>
            )}

            {/* Tab 3 Content: Model Config Diff & Prompt Diff */}
            {activeWorkbenchTab === 'prompt_config' && (
              <div className="space-y-4">
                {/* Model Config Diff Table */}
                <div className="rounded-xl border border-slate-200 bg-white shadow-card overflow-hidden">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
                    <div className="flex items-center gap-2">
                      <h2 className="text-sm font-semibold text-slate-900">
                        Model Configuration Diff
                      </h2>
                      <span className="rounded-full bg-amber-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-800 tabular-nums">
                        {workbenchBadges.configChangedCount} changed
                      </span>
                    </div>
                    <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={showChangedConfigOnly}
                        onChange={(e) => setShowChangedConfigOnly(e.target.checked)}
                        className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                      />
                      <span>Show changed fields only</span>
                    </label>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50/50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                          <th className="px-4 py-2.5">Config Field</th>
                          <th className="px-4 py-2.5">
                            A ({compare.submission_a.agent_name} {compare.submission_a.version_tag})
                          </th>
                          <th className="px-4 py-2.5">
                            B ({compare.submission_b.agent_name} {compare.submission_b.version_tag})
                          </th>
                          <th className="w-24 px-4 py-2.5 text-center">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono">
                        {visibleConfigRows.length === 0 ? (
                          <tr>
                            <td
                              colSpan={4}
                              className="px-4 py-5 text-center font-sans text-xs text-slate-400"
                            >
                              No modified configuration fields between A and B.
                            </td>
                          </tr>
                        ) : (
                          visibleConfigRows.map((row) => (
                            <tr
                              key={row.field}
                              className={row.changed ? 'bg-amber-50/40' : 'hover:bg-slate-50'}
                            >
                              <td className="px-4 py-2.5 font-semibold text-slate-800">
                                {row.field}
                              </td>
                              <td className="px-4 py-2.5 text-slate-600 break-all">
                                {stringifyCompact(row.a_value)}
                              </td>
                              <td
                                className={`px-4 py-2.5 break-all ${
                                  row.changed ? 'font-semibold text-indigo-800' : 'text-slate-600'
                                }`}
                              >
                                {stringifyCompact(row.b_value)}
                              </td>
                              <td className="px-4 py-2.5 text-center">
                                {row.changed ? (
                                  <span className="rounded bg-amber-100 px-1.5 py-0.5 font-sans text-[10px] font-semibold uppercase text-amber-800">
                                    Changed
                                  </span>
                                ) : (
                                  <span className="rounded bg-slate-100 px-1.5 py-0.5 font-sans text-[10px] font-medium text-slate-500">
                                    Same
                                  </span>
                                )}
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Prompt Diff via Reusable CodeDiffViewer */}
                <CodeDiffViewer
                  title="Prompt Diff"
                  language="text"
                  aLabel={`Submission A (${compare.submission_a.version_tag})`}
                  bLabel={`Submission B (${compare.submission_b.version_tag})`}
                  aText={promptTextA}
                  bText={promptTextB}
                  changed={
                    promptTab === 'system'
                      ? compare.prompt_diff.system_changed
                      : compare.prompt_diff.user_template_changed
                  }
                  maxHeightClass="max-h-[420px]"
                  emptyMessage={`Both ${
                    promptTab === 'system' ? 'system prompts' : 'user templates'
                  } are empty.`}
                  headerExtra={
                    <div className="inline-flex rounded-lg bg-slate-200/70 p-0.5">
                      <button
                        type="button"
                        onClick={() => setPromptTab('system')}
                        className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium ${
                          promptTab === 'system'
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        System Prompt
                        {compare.prompt_diff.system_changed && (
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={() => setPromptTab('user_template')}
                        className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium ${
                          promptTab === 'user_template'
                            ? 'bg-white text-slate-900 shadow-sm'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        User Template
                        {compare.prompt_diff.user_template_changed && (
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                        )}
                      </button>
                    </div>
                  }
                />
              </div>
            )}
          </div>

          {/* Metric-by-Metric Dev & Eval Comparison */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-card space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Metric-by-Metric Comparison (Eval &amp; Dev · mean ± std)
                </h2>
                <p className="mt-0.5 text-xs text-slate-500">
                  Deltas computed as <span className="font-mono">B − A</span>. Green indicates
                  improvement according to each metric&apos;s direction.
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-violet-50 px-2.5 py-1 text-[11px] font-medium text-violet-800 ring-1 ring-inset ring-violet-200">
                <Lock className="h-3 w-3" />
                Sealed Eval Aggregates Only
              </span>
            </div>

            {evalChartData.length > 0 && (
              <div className="space-y-2">
                <div className="text-[11px] text-slate-500">
                  Normalized 0–100% scale (hover for native units; 0–1 scores ×100, 1–5 ratings ×20)
                </div>
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={evalChartData}
                      margin={{ top: 10, right: 20, left: 4, bottom: 14 }}
                    >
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
                            aNative: string;
                            bNative: string;
                            deltaNative: string;
                          };
                          if (!row) return null;
                          return (
                            <div className="rounded-xl border border-slate-200 bg-white/95 p-3 shadow-lg backdrop-blur text-xs">
                              <div className="flex items-center justify-between gap-3 mb-2">
                                <span className="font-semibold text-slate-900">
                                  {row.fullLabel}
                                </span>
                                <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                                  {getMetricScaleBadge(row.scale)}
                                </span>
                              </div>
                              <div className="space-y-1 font-mono text-[11px] tabular-nums">
                                <div className="flex items-center justify-between gap-4">
                                  <span className="text-slate-500 font-sans">
                                    A ({compare.submission_a.version_tag})
                                  </span>
                                  <span className="text-slate-800">{row.aNative}</span>
                                </div>
                                <div className="flex items-center justify-between gap-4">
                                  <span className="text-indigo-600 font-sans font-medium">
                                    B ({compare.submission_b.version_tag})
                                  </span>
                                  <span className="font-semibold text-slate-900">
                                    {row.bNative}
                                  </span>
                                </div>
                                <div className="flex items-center justify-between gap-4 border-t border-slate-100 pt-1">
                                  <span className="text-slate-500 font-sans">Eval Δ (B − A)</span>
                                  <span className="font-semibold text-indigo-700">
                                    {row.deltaNative}
                                  </span>
                                </div>
                              </div>
                            </div>
                          );
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '4px' }} />
                      <Bar
                        dataKey="ANorm"
                        name={`A: ${compare.submission_a.agent_name} ${compare.submission_a.version_tag}`}
                        fill="#94A3B8"
                        radius={[4, 4, 0, 0]}
                        maxBarSize={36}
                      />
                      <Bar
                        dataKey="BNorm"
                        name={`B: ${compare.submission_b.agent_name} ${compare.submission_b.version_tag}`}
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
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">A Eval</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">B Eval</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap bg-indigo-50/40 text-indigo-800">
                      Eval Δ
                    </th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">A Dev</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">B Dev</th>
                    <th className="px-3.5 py-2.5 text-right whitespace-nowrap">Dev Δ</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {compare.metrics_diff.map((m) => {
                    const scale = detectMetricScale(m.metric_key, m.label, m.unit, [
                      m.a_eval_mean,
                      m.b_eval_mean,
                      m.a_dev_mean,
                      m.b_dev_mean,
                    ]);
                    const digits = getMetricPrecision(scale);
                    const deltaUnit = scale === 'percent' ? '%' : '';
                    return (
                      <tr key={m.metric_key} className="hover:bg-slate-50/80">
                        <td className="px-3.5 py-2.5">
                          <div className="flex items-center gap-1.5">
                            <span className="font-semibold text-slate-900">{m.label}</span>
                            <span className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[9px] text-slate-500">
                              {getMetricScaleBadge(scale)}
                            </span>
                          </div>
                          <div className="font-mono text-[10px] text-slate-400">
                            {m.metric_key} ({m.higher_is_better ? '↑' : '↓'})
                          </div>
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono text-slate-600 tabular-nums whitespace-nowrap">
                          {formatMetricMeanStd(m.a_eval_mean, m.a_eval_std, scale, m.unit)}
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono font-semibold text-slate-900 tabular-nums whitespace-nowrap">
                          {formatMetricMeanStd(m.b_eval_mean, m.b_eval_std, scale, m.unit)}
                        </td>
                        <td className="px-3.5 py-2.5 text-right bg-indigo-50/20 whitespace-nowrap">
                          <DeltaText
                            value={m.eval_delta}
                            higherIsBetter={m.higher_is_better}
                            unit={deltaUnit}
                            digits={digits}
                          />
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono text-slate-500 tabular-nums whitespace-nowrap">
                          {formatMetricMeanStd(m.a_dev_mean, m.a_dev_std, scale, m.unit)}
                        </td>
                        <td className="px-3.5 py-2.5 text-right font-mono text-slate-700 tabular-nums whitespace-nowrap">
                          {formatMetricMeanStd(m.b_dev_mean, m.b_dev_std, scale, m.unit)}
                        </td>
                        <td className="px-3.5 py-2.5 text-right whitespace-nowrap">
                          <DeltaText
                            value={m.dev_delta}
                            higherIsBetter={m.higher_is_better}
                            unit={deltaUnit}
                            digits={digits}
                          />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
