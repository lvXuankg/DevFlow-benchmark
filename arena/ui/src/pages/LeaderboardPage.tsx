import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  Award,
  Check,
  FlaskConical,
  GitCompareArrows,
  Layers,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  TrendingUp,
  Trophy,
  Users,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import {
  BaselineBadge,
  CategoryBadge,
  DeltaText,
  ModelChip,
  OverfitBadge,
  ParetoBadge,
  ReasoningChip,
  SeedBadge,
  VersionBadge,
} from '../components/Badges';
import { CreateSubmissionModal } from '../components/CreateSubmissionModal';
import { ParetoChart } from '../components/ParetoChart';
import { EmptyState, ErrorBanner, LoadingPanel } from '../components/StateViews';
import type {
  CategoryInfo,
  LeaderboardEntry,
  LeaderboardResponse,
  TaskCategoryId,
} from '../types/arena';
import {
  DEFAULT_CATEGORIES,
  formatCost,
  formatDelta,
  formatLatencyMs,
  formatMeanStd,
  getCategoryShortLabel,
  isFiniteNumber,
} from '../utils/format';

type RefreshIntervalMs = 0 | 5000 | 10000 | 30000;

const REFRESH_OPTIONS: Array<{ label: string; value: RefreshIntervalMs }> = [
  { label: 'Off', value: 0 },
  { label: '5s', value: 5000 },
  { label: '10s', value: 10000 },
  { label: '30s', value: 30000 },
];

function formatClockTime(d: Date | null): string {
  if (!d) return '—';
  return d.toLocaleTimeString('en-GB', {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export const LeaderboardPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  const rawCategory = searchParams.get('category') || 'overall';
  const activeCategory =
    rawCategory === 'prompt_injection' || rawCategory === 'safety'
      ? 'prompt_injection_safety'
      : rawCategory;
  const activeAgent = (searchParams.get('agent') || '').trim();

  const [categories, setCategories] = useState<CategoryInfo[]>(DEFAULT_CATEGORIES);
  const [data, setData] = useState<LeaderboardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [refreshIntervalMs, setRefreshIntervalMs] = useState<RefreshIntervalMs>(10000);
  const [error, setError] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [paretoOnly, setParetoOnly] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [createOpen, setCreateOpen] = useState(false);

  const requestSeqRef = useRef(0);
  const inFlightRef = useRef(false);

  useEffect(() => {
    api
      .getCategories()
      .then((res) => {
        if (Array.isArray(res) && res.length > 0) {
          setCategories(res);
        }
      })
      .catch(() => {
        // Fallback to DEFAULT_CATEGORIES silently
      });
  }, []);

  const loadLeaderboard = useCallback(
    async (opts?: { silent?: boolean }) => {
      const silent = Boolean(opts?.silent);
      if (silent && inFlightRef.current) return;

      const reqId = ++requestSeqRef.current;
      inFlightRef.current = true;
      setIsRefreshing(true);
      if (!silent) {
        setLoading(true);
        setError(null);
      }

      try {
        const res = await api.getLeaderboard(activeCategory, activeAgent || undefined);
        if (reqId !== requestSeqRef.current) return;
        setData(res);
        setLastUpdated(new Date());
        setError(null);
      } catch (err) {
        if (reqId !== requestSeqRef.current) return;
        if (!silent) {
          setError(err instanceof Error ? err.message : 'Failed to load leaderboard');
        }
      } finally {
        inFlightRef.current = false;
        if (reqId === requestSeqRef.current) {
          setLoading(false);
          setIsRefreshing(false);
        }
      }
    },
    [activeCategory, activeAgent]
  );

  // Initial load & reload on category or agent param change
  useEffect(() => {
    void loadLeaderboard({ silent: false });
  }, [loadLeaderboard]);

  // Clear compare checkboxes only when switching category (never during silent auto-refresh)
  useEffect(() => {
    setSelectedIds([]);
  }, [activeCategory]);

  // Live Multi-Agent Race Mode silent background polling
  useEffect(() => {
    if (refreshIntervalMs <= 0) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'hidden') {
        void loadLeaderboard({ silent: true });
      }
    }, refreshIntervalMs);
    return () => window.clearInterval(timer);
  }, [refreshIntervalMs, loadLeaderboard]);

  const updateUrlParams = (cat: string, agent: string) => {
    const next: Record<string, string> = {};
    if (cat && cat !== 'overall') next.category = cat;
    if (agent && agent !== 'all') next.agent = agent;
    setSearchParams(next);
  };

  const handleTabChange = (cat: string) => {
    updateUrlParams(cat, activeAgent);
  };

  const handleAgentChange = (agent: string) => {
    updateUrlParams(activeCategory, agent);
  };

  const toggleSelect = (submissionId: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(submissionId)) {
        return prev.filter((id) => id !== submissionId);
      }
      if (prev.length >= 2) {
        return [prev[1], submissionId];
      }
      return [...prev, submissionId];
    });
  };

  const entries = data?.entries ?? [];

  const availableAgents = useMemo(() => {
    const set = new Set<string>();
    if (Array.isArray(data?.available_agents) && data.available_agents.length > 0) {
      data.available_agents.forEach((a) => {
        if (a) set.add(a);
      });
    } else {
      entries.forEach((e) => {
        if (e.agent_name) set.add(e.agent_name);
      });
    }
    if (activeAgent) {
      set.add(activeAgent);
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [data?.available_agents, entries, activeAgent]);

  const filteredEntries = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return entries.filter((e) => {
      if (paretoOnly && !e.is_pareto_optimal) return false;
      if (!q) return true;
      return (
        e.agent_name.toLowerCase().includes(q) ||
        e.version_tag.toLowerCase().includes(q) ||
        (e.model ?? '').toLowerCase().includes(q) ||
        (e.provider ?? '').toLowerCase().includes(q) ||
        e.slug.toLowerCase().includes(q)
      );
    });
  }, [entries, paretoOnly, searchQuery]);

  const kpis = useMemo(() => {
    if (entries.length === 0) {
      return {
        bestEntry: null as LeaderboardEntry | null,
        bestDeltaEntry: null as LeaderboardEntry | null,
        totalVersions: 0,
        devOnlyCount: 0,
        overfitCount: 0,
        paretoCount: 0,
      };
    }

    let bestEntry: LeaderboardEntry | null = null;
    let bestDeltaEntry: LeaderboardEntry | null = null;
    let devOnlyCount = 0;
    let overfitCount = 0;
    let paretoCount = 0;

    for (const e of entries) {
      const isDevOnly = !isFiniteNumber(e.eval_score_mean) || e.is_promoted === false;
      if (isDevOnly) devOnlyCount++;
      if (
        isFiniteNumber(e.eval_score_mean) &&
        (!bestEntry || (bestEntry.eval_score_mean ?? -Infinity) < e.eval_score_mean)
      ) {
        bestEntry = e;
      }
      if (
        isFiniteNumber(e.delta_vs_baseline) &&
        (!bestDeltaEntry ||
          (bestDeltaEntry.delta_vs_baseline ?? -Infinity) < e.delta_vs_baseline)
      ) {
        bestDeltaEntry = e;
      }
      if (e.overfit_warning) overfitCount++;
      if (e.is_pareto_optimal) paretoCount++;
    }

    return {
      bestEntry,
      bestDeltaEntry,
      totalVersions: entries.length,
      devOnlyCount,
      overfitCount,
      paretoCount,
    };
  }, [entries]);

  const activeCategoryMeta = useMemo(
    () => categories.find((c) => c.id === activeCategory) ?? null,
    [categories, activeCategory]
  );

  const selectedEntries = useMemo(
    () =>
      selectedIds
        .map((id) => entries.find((e) => e.submission_id === id))
        .filter((e): e is LeaderboardEntry => Boolean(e)),
    [selectedIds, entries]
  );

  const isLive = refreshIntervalMs > 0;

  return (
    <div className="space-y-6 pb-16">
      {/* Page Title & Action Row */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Agent Benchmark Leaderboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Ranked strictly by sealed <span className="font-semibold text-slate-800">Eval</span>{' '}
            performance (<span className="font-mono text-xs">mean ± std</span>, N=3 trials) with
            baseline delta, overfit auditing, and cost/latency Pareto frontier.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Live Auto-Refresh Widget */}
          <div className="inline-flex flex-wrap items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs shadow-sm">
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
              <span className="relative flex h-2 w-2">
                {isLive && (
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                )}
                <span
                  className={`relative inline-flex h-2 w-2 rounded-full ${
                    isLive ? 'bg-emerald-500' : 'bg-slate-300'
                  }`}
                />
              </span>
              <span className="text-[11px] font-semibold">
                {isLive ? 'Live' : 'Paused'}
              </span>
            </span>

            <div
              className="inline-flex rounded-md bg-slate-100 p-0.5"
              role="group"
              aria-label="Auto-refresh interval"
            >
              {REFRESH_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setRefreshIntervalMs(opt.value)}
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
                    refreshIntervalMs === opt.value
                      ? 'bg-slate-900 text-white shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <span
              className="hidden sm:inline font-mono text-[10px] text-slate-400 tabular-nums"
              title="Last synchronized time"
            >
              Updated {formatClockTime(lastUpdated)}
            </span>

            <button
              type="button"
              onClick={() => void loadLeaderboard({ silent: true })}
              disabled={isRefreshing}
              title="Refresh leaderboard now"
              aria-label="Refresh leaderboard now"
              className="inline-flex h-6 w-6 items-center justify-center rounded-md border border-slate-200 bg-slate-50 text-slate-600 transition-colors hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-60"
            >
              <RefreshCw className={`h-3 w-3 ${isRefreshing ? 'animate-spin text-indigo-600' : ''}`} />
            </button>
          </div>

          <Link
            to={
              activeAgent
                ? `/evolution?${new URLSearchParams({
                    ...(activeCategory !== 'overall' ? { category: activeCategory } : {}),
                    agent: activeAgent,
                  }).toString()}`
                : activeCategory !== 'overall'
                ? `/evolution?category=${encodeURIComponent(activeCategory)}`
                : '/evolution'
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 shadow-sm transition-colors hover:bg-slate-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
            Evolution Tree
          </Link>
          <button
            type="button"
            onClick={() => setCreateOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-indigo-700"
          >
            <Plus className="h-3.5 w-3.5" />
            New Submission
          </button>
        </div>
      </div>

      {/* Category Tabs */}
      <div className="rounded-xl border border-slate-200 bg-white p-2 shadow-card">
        <div className="flex flex-wrap items-center gap-1.5" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeCategory === 'overall'}
            onClick={() => handleTabChange('overall')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
              activeCategory === 'overall'
                ? 'bg-slate-900 text-white shadow-sm'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Overall</span>
          </button>

          {categories.map((cat) => {
            const isActive = activeCategory === cat.id;
            return (
              <button
                key={cat.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => handleTabChange(cat.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                  isActive
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <span>{cat.label}</span>
              </button>
            );
          })}
        </div>

        {/* Category Description & Datasets Strip */}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 px-2 pt-2 text-xs text-slate-500">
          {activeCategoryMeta ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium text-slate-700">
                  {activeCategoryMeta.description}
                </span>
                <span className="text-slate-300">·</span>
                <span className="font-mono text-[11px] text-indigo-700">
                  {activeCategoryMeta.primary_metric}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-1">
                {activeCategoryMeta.datasets.map((ds) => (
                  <span
                    key={ds}
                    className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 ring-1 ring-inset ring-slate-200"
                  >
                    {ds}
                  </span>
                ))}
              </div>
            </>
          ) : (
            <div className="flex flex-wrap items-center justify-between w-full gap-2">
              <span>
                Composite ranking aggregated across all 5 DevFlow AI task categories (English-only
                benchmarks).
              </span>
              <span className="font-mono text-[11px] text-slate-400">
                Overfit warning threshold: dev − eval &gt;{' '}
                {data?.overfit_warning_threshold ?? 5.0} pts
              </span>
            </div>
          )}
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Best Eval Score</span>
            <Trophy className="h-4 w-4 text-amber-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {isFiniteNumber(kpis.bestEntry?.eval_score_mean)
              ? kpis.bestEntry!.eval_score_mean.toFixed(1)
              : '—'}
          </div>
          <div className="mt-1 truncate text-[11px] text-slate-500">
            {kpis.bestEntry
              ? `${kpis.bestEntry.agent_name} ${kpis.bestEntry.version_tag}`
              : 'No promoted eval runs'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Best Δ vs Baseline v0</span>
            <TrendingUp className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight tabular-nums">
            <DeltaText value={kpis.bestDeltaEntry?.delta_vs_baseline} />
          </div>
          <div className="mt-1 truncate font-mono text-[11px] text-slate-500 tabular-nums">
            {isFiniteNumber(data?.baseline_score)
              ? `Baseline v0: ${data!.baseline_score.toFixed(1)}`
              : 'Reference baseline'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-card">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Total Versions</span>
            <Layers className="h-4 w-4 text-indigo-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
            {kpis.totalVersions}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {kpis.devOnlyCount > 0
              ? `${kpis.totalVersions - kpis.devOnlyCount} promoted · ${kpis.devOnlyCount} dev-only`
              : 'Immutable evaluated versions'}
          </div>
        </div>

        <div
          className={`rounded-xl border p-4 shadow-card ${
            kpis.overfitCount > 0
              ? 'border-amber-200 bg-amber-50/40'
              : 'border-slate-200 bg-white'
          }`}
        >
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Overfit Warnings</span>
            <AlertTriangle
              className={`h-4 w-4 ${
                kpis.overfitCount > 0 ? 'text-amber-600' : 'text-slate-400'
              }`}
            />
          </div>
          <div
            className={`mt-2 font-mono text-2xl font-bold tracking-tight tabular-nums ${
              kpis.overfitCount > 0 ? 'text-amber-700' : 'text-slate-900'
            }`}
          >
            {kpis.overfitCount}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Gap &gt; {data?.overfit_warning_threshold ?? 5.0} pts (dev − eval)
          </div>
        </div>

        <div className="col-span-2 sm:col-span-1 rounded-xl border border-emerald-200/80 bg-emerald-50/30 p-4 shadow-card">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600">
            <span>Pareto Optimal</span>
            <Award className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-emerald-700 tabular-nums">
            {kpis.paretoCount}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Non-dominated cost/latency
          </div>
        </div>
      </div>

      {/* Main Content */}
      {loading && !data ? (
        <LoadingPanel label="Loading leaderboard rankings..." rows={6} />
      ) : error && !data ? (
        <ErrorBanner
          title="Failed to fetch leaderboard"
          message={error}
          onRetry={() => void loadLeaderboard({ silent: false })}
        />
      ) : (
        <>
          {/* Leaderboard Table Card */}
          <div className="rounded-xl border border-slate-200 bg-white shadow-card overflow-hidden">
            {/* Search & Filter Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  {data?.category_label || 'Leaderboard'} Rankings
                </h2>
                <span className="rounded-full bg-slate-200/70 px-2 py-0.5 font-mono text-[11px] text-slate-600 tabular-nums">
                  {filteredEntries.length} / {entries.length}
                </span>
                {activeAgent && (
                  <button
                    type="button"
                    onClick={() => handleAgentChange('')}
                    className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200 hover:bg-indigo-100"
                    title="Clear agent filter"
                  >
                    <span>Agent: {activeAgent}</span>
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Agent Filter Dropdown */}
                <div className="relative inline-flex items-center">
                  <Users className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
                  <select
                    aria-label="Filter by agent"
                    value={activeAgent}
                    onChange={(e) => handleAgentChange(e.target.value)}
                    className={`rounded-lg border py-1.5 pl-8 pr-7 text-xs font-medium focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 ${
                      activeAgent
                        ? 'border-indigo-300 bg-indigo-50/50 text-indigo-900'
                        : 'border-slate-300 bg-white text-slate-700'
                    }`}
                  >
                    <option value="">All Agents</option>
                    {availableAgents.map((agentName) => (
                      <option key={agentName} value={agentName}>
                        {agentName}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter agent, version, model..."
                    className="w-52 rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => setParetoOnly((p) => !p)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium ring-1 ring-inset transition-colors ${
                    paretoOnly
                      ? 'bg-emerald-50 text-emerald-800 ring-emerald-300'
                      : 'bg-white text-slate-600 ring-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <Award className="h-3.5 w-3.5" />
                  <span>Pareto Only</span>
                </button>
              </div>
            </div>

            {filteredEntries.length === 0 ? (
              <div className="p-6">
                <EmptyState
                  title={
                    activeAgent || searchQuery || paretoOnly
                      ? 'No submissions match active filters'
                      : 'No submissions ranked in this category'
                  }
                  description={
                    activeAgent || searchQuery || paretoOnly
                      ? 'Try clearing the agent filter, search query, or Pareto toggle to view all ranked versions.'
                      : 'Register an immutable agent submission or trigger a benchmark run to populate rankings.'
                  }
                  action={
                    activeAgent || searchQuery || paretoOnly ? (
                      <button
                        type="button"
                        onClick={() => {
                          handleAgentChange('');
                          setSearchQuery('');
                          setParetoOnly(false);
                        }}
                        className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-600"
                      >
                        Reset Filters
                      </button>
                    ) : undefined
                  }
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50/50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      <th
                        className="w-10 px-2.5 py-2.5 text-center whitespace-nowrap"
                        title="Select up to 2 versions to compare"
                      >
                        Cmp
                      </th>
                      <th className="w-14 px-2.5 py-2.5 whitespace-nowrap">Rank</th>
                      <th className="min-w-[215px] px-3 py-2.5">Agent &amp; Version</th>
                      <th className="min-w-[165px] px-2.5 py-2.5">Model &amp; Effort</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">Eval Score</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">Dev Score</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">Δ vs Baseline</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">Overfit Gap</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">p95 Latency</th>
                      <th className="px-2.5 py-2.5 text-right whitespace-nowrap">Cost / 1K</th>
                      <th className="w-18 px-2.5 py-2.5 text-right whitespace-nowrap">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-sm">
                    {filteredEntries.map((entry) => {
                      const isChecked = selectedIds.includes(entry.submission_id);
                      const isDevOnly =
                        !isFiniteNumber(entry.eval_score_mean) || entry.is_promoted === false;
                      const rankStyle = isDevOnly
                        ? 'bg-slate-50 text-slate-400 ring-slate-200'
                        : entry.rank === 1
                        ? 'bg-amber-100 text-amber-900 ring-amber-300'
                        : entry.rank === 2
                        ? 'bg-slate-200/80 text-slate-800 ring-slate-300'
                        : entry.rank === 3
                        ? 'bg-orange-100 text-orange-900 ring-orange-200'
                        : 'bg-slate-50 text-slate-600 ring-slate-200';

                      const categoryScorePairs =
                        activeCategory === 'overall' && entry.category_scores
                          ? Object.entries(entry.category_scores)
                          : [];

                      return (
                        <tr
                          key={entry.submission_id}
                          onClick={() => navigate(`/submissions/${entry.submission_id}`)}
                          className={`group cursor-pointer transition-colors ${
                            isChecked
                              ? 'bg-indigo-50/60 hover:bg-indigo-50/90'
                              : entry.is_baseline
                              ? 'bg-slate-50/50 hover:bg-slate-100/70'
                              : 'hover:bg-slate-50'
                          }`}
                        >
                          <td
                            className="px-3 py-3 text-center"
                            onClick={(e) => {
                              e.stopPropagation();
                              toggleSelect(entry.submission_id);
                            }}
                          >
                            <button
                              type="button"
                              aria-label={`Select ${entry.agent_name} ${entry.version_tag} for comparison`}
                              className={`inline-flex h-4 w-4 items-center justify-center rounded border transition-colors ${
                                isChecked
                                  ? 'border-indigo-600 bg-indigo-600 text-white'
                                  : 'border-slate-300 bg-white hover:border-indigo-400'
                              }`}
                            >
                              {isChecked && <Check className="h-3 w-3 stroke-[3]" />}
                            </button>
                          </td>

                          <td className="px-3 py-3">
                            <span
                              className={`inline-flex min-w-[30px] items-center justify-center rounded-md px-1.5 py-0.5 font-mono text-xs font-bold ring-1 ring-inset tabular-nums ${rankStyle}`}
                            >
                              {isDevOnly ? '—' : `#${entry.rank}`}
                            </span>
                          </td>

                          <td className="px-3 py-3">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-semibold text-slate-900 group-hover:text-indigo-700 transition-colors">
                                {entry.agent_name}
                              </span>
                              <VersionBadge
                                version={entry.version_tag}
                                isBaseline={entry.is_baseline}
                              />
                              {entry.is_baseline && <BaselineBadge />}
                              {entry.is_pareto_optimal && <ParetoBadge />}
                              {entry.is_mock_seed && <SeedBadge />}
                            </div>

                            {categoryScorePairs.length > 0 ? (
                              <div className="mt-1.5 flex flex-wrap items-center gap-1">
                                {categoryScorePairs.map(([cat, sc]) => (
                                  <span
                                    key={cat}
                                    className="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 tabular-nums"
                                  >
                                    <span className="font-sans text-slate-500">
                                      {getCategoryShortLabel(cat)}:
                                    </span>
                                    <span className="font-semibold text-slate-800">
                                      {isFiniteNumber(sc) ? sc.toFixed(1) : '—'}
                                    </span>
                                  </span>
                                ))}
                              </div>
                            ) : (
                              activeCategory === 'overall' &&
                              entry.category &&
                              entry.category !== 'overall' && (
                                <div className="mt-1">
                                  <CategoryBadge category={entry.category} />
                                </div>
                              )
                            )}
                          </td>

                          <td className="px-3 py-3">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <ModelChip model={entry.model} provider={entry.provider} />
                              <ReasoningChip effort={entry.reasoning_effort} compact />
                            </div>
                          </td>

                          <td className="px-2.5 py-3 text-right whitespace-nowrap">
                            {isDevOnly ? (
                              <div className="flex flex-col items-end gap-0.5">
                                <span
                                  title="Tested on dev split only — not yet promoted to Sealed Eval"
                                  className="inline-flex items-center gap-1 rounded-md bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-200/90"
                                >
                                  <FlaskConical className="h-3 w-3 text-amber-600" />
                                  Dev-Only
                                </span>
                                <span className="text-[10px] text-slate-400">Unpromoted</span>
                              </div>
                            ) : (
                              <>
                                <div className="font-mono text-sm font-bold text-slate-900 tabular-nums whitespace-nowrap">
                                  {formatMeanStd(entry.eval_score_mean, entry.eval_score_std)}
                                </div>
                                {isFiniteNumber(entry.eval_score_mean) && (
                                  <div className="mt-1 ml-auto h-1 w-20 overflow-hidden rounded-full bg-slate-100">
                                    <div
                                      className={`h-full rounded-full ${
                                        entry.is_pareto_optimal ? 'bg-emerald-500' : 'bg-indigo-500'
                                      }`}
                                      style={{
                                        width: `${Math.max(4, Math.min(100, entry.eval_score_mean))}%`,
                                      }}
                                    />
                                  </div>
                                )}
                              </>
                            )}
                          </td>

                          <td className="px-2.5 py-3 text-right font-mono text-xs text-slate-600 tabular-nums whitespace-nowrap">
                            {formatMeanStd(entry.dev_score_mean, entry.dev_score_std)}
                          </td>

                          <td className="px-2.5 py-3 text-right text-xs whitespace-nowrap">
                            {entry.is_baseline ? (
                              <span className="font-mono text-slate-400 tabular-nums whitespace-nowrap">
                                0.0 (ref)
                              </span>
                            ) : isFiniteNumber(entry.delta_vs_baseline) ? (
                              <DeltaText
                                value={entry.delta_vs_baseline}
                                className="whitespace-nowrap"
                              />
                            ) : isFiniteNumber(entry.delta_vs_baseline_dev) ? (
                              <span
                                title="Delta vs Baseline v0 on dev split (unpromoted)"
                                className="inline-flex items-baseline gap-1 whitespace-nowrap"
                              >
                                <DeltaText value={entry.delta_vs_baseline_dev} />
                                <span className="font-sans text-[10px] text-slate-400">(dev)</span>
                              </span>
                            ) : (
                              <DeltaText value={null} className="whitespace-nowrap" />
                            )}
                          </td>

                          <td className="px-2.5 py-3 text-right whitespace-nowrap">
                            <OverfitBadge
                              gap={entry.overfit_gap}
                              warning={entry.overfit_warning}
                              severity={entry.overfit_severity}
                            />
                          </td>

                          <td className="px-2.5 py-3 text-right font-mono text-xs text-slate-700 tabular-nums whitespace-nowrap">
                            {formatLatencyMs(entry.p95_latency_ms)}
                          </td>

                          <td className="px-2.5 py-3 text-right font-mono text-xs text-slate-700 tabular-nums whitespace-nowrap">
                            {formatCost(entry.cost_per_1k_usd)}
                          </td>

                          <td className="px-2.5 py-3 text-right whitespace-nowrap">
                            <Link
                              to={`/submissions/${entry.submission_id}`}
                              onClick={(e) => e.stopPropagation()}
                              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-semibold text-indigo-600 transition-colors hover:bg-indigo-50 hover:text-indigo-800"
                            >
                              <span>Detail</span>
                              <ArrowRight className="h-3 w-3" />
                            </Link>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Pareto Frontier Chart */}
          {entries.length > 0 && (
            <ParetoChart
              entries={entries}
              paretoCostIds={data?.pareto_frontier_cost ?? []}
              paretoLatencyIds={data?.pareto_frontier_latency ?? []}
              baselineScore={data?.baseline_score}
              onSelectSubmission={(id) => navigate(`/submissions/${id}`)}
            />
          )}
        </>
      )}

      {/* Sticky Compare Selection Bar */}
      {selectedEntries.length > 0 && (
        <div className="fixed bottom-5 left-1/2 z-40 -translate-x-1/2">
          <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-slate-700 bg-slate-900/95 px-4 py-2.5 text-white shadow-2xl backdrop-blur">
            <div className="flex items-center gap-2 text-xs">
              <GitCompareArrows className="h-4 w-4 text-indigo-400" />
              {selectedEntries.map((s, i) => (
                <React.Fragment key={s.submission_id}>
                  <span className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 font-medium text-slate-100 ring-1 ring-inset ring-slate-700">
                    <span>{s.agent_name}</span>
                    <span className="font-mono text-indigo-300">{s.version_tag}</span>
                    <span className="font-mono text-[10px] text-emerald-300">
                      {formatDelta(s.delta_vs_baseline ?? s.delta_vs_baseline_dev)}
                    </span>
                  </span>
                  {i === 0 && selectedEntries.length === 2 && (
                    <span className="text-slate-400 font-semibold">vs</span>
                  )}
                </React.Fragment>
              ))}
              {selectedEntries.length === 1 && (
                <span className="text-slate-400">
                  {entries.length < 2
                    ? 'Register a v1 branch to compare against baseline v0'
                    : 'Select 1 more version to compare'}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              {selectedEntries.length === 2 && (
                <button
                  type="button"
                  onClick={() =>
                    navigate(
                      `/compare?a=${encodeURIComponent(
                        selectedEntries[0].submission_id
                      )}&b=${encodeURIComponent(selectedEntries[1].submission_id)}`
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-indigo-400"
                >
                  <span>Compare Selected (2)</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => setSelectedIds([])}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                title="Clear selection"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      <CreateSubmissionModal
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        defaultCategory={
          activeCategory === 'overall' ? 'ci_summary' : (activeCategory as TaskCategoryId)
        }
        onCreated={(created) => {
          navigate(`/submissions/${created.id}`);
        }}
      />
    </div>
  );
};
