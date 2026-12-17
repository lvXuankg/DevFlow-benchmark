import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  Clock,
  DollarSign,
  FlaskConical,
  GitBranch,
  GitCompareArrows,
  Layers,
  RefreshCw,
  Sparkles,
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
  ReasoningChip,
  SeedBadge,
  VersionBadge,
} from '../components/Badges';
import { EmptyState, ErrorBanner, LoadingPanel } from '../components/StateViews';
import type {
  CategoryInfo,
  EvolutionEdge,
  EvolutionNode,
  EvolutionTreeResponse,
} from '../types/arena';
import {
  DEFAULT_CATEGORIES,
  formatCost,
  formatDateTime,
  formatDelta,
  formatLatencyMs,
  formatMeanStd,
  getCategoryLabel,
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

const CARD_W = 232;
const CARD_H = 124;
const COL_GAP = 68;
const ROW_GAP = 24;
const PAD_X = 18;
const PAD_Y = 22;

interface LayoutNode {
  node: EvolutionNode;
  depth: number;
  x: number;
  y: number;
}

interface LayoutEdge {
  source: LayoutNode;
  target: LayoutNode;
  deltaEval: number | null;
  deltaDev: number | null;
}

function layoutCategoryTree(
  nodes: EvolutionNode[],
  edges: EvolutionEdge[]
): {
  positioned: LayoutNode[];
  links: LayoutEdge[];
  width: number;
  height: number;
} {
  const byId = new Map<string, EvolutionNode>();
  nodes.forEach((n) => byId.set(n.id, n));

  const childrenMap = new Map<string, string[]>();
  const deltaByEdge = new Map<string, number | null>();
  const deltaDevByEdge = new Map<string, number | null>();

  for (const e of edges) {
    if (!byId.has(e.source) || !byId.has(e.target)) continue;
    deltaByEdge.set(`${e.source}->${e.target}`, e.delta_eval);
    if (e.delta_dev !== undefined) {
      deltaDevByEdge.set(`${e.source}->${e.target}`, e.delta_dev ?? null);
    }
  }

  const roots: string[] = [];
  for (const n of nodes) {
    if (n.parent_id && byId.has(n.parent_id) && n.parent_id !== n.id) {
      const list = childrenMap.get(n.parent_id) ?? [];
      list.push(n.id);
      childrenMap.set(n.parent_id, list);
    } else {
      roots.push(n.id);
    }
  }

  // Deterministic ordering: baseline first, then by version_tag / agent_name
  const sortIds = (ids: string[]) =>
    ids.sort((a, b) => {
      const na = byId.get(a)!;
      const nb = byId.get(b)!;
      if (na.is_baseline !== nb.is_baseline) return na.is_baseline ? -1 : 1;
      const byVer = na.version_tag.localeCompare(nb.version_tag);
      if (byVer !== 0) return byVer;
      return na.agent_name.localeCompare(nb.agent_name);
    });

  sortIds(roots);
  for (const [, ch] of childrenMap.entries()) {
    sortIds(ch);
  }

  // Leaf-slot vertical allocation to prevent any branch overlap
  const visited = new Set<string>();
  const placed = new Map<string, LayoutNode>();
  let nextSlot = 0;
  let maxDepth = 0;

  const placeSubtree = (id: string, depth: number): number => {
    visited.add(id);
    maxDepth = Math.max(maxDepth, depth);
    const children = (childrenMap.get(id) ?? []).filter((cid) => !visited.has(cid));

    let centerY: number;
    if (children.length === 0) {
      centerY = PAD_Y + nextSlot * (CARD_H + ROW_GAP);
      nextSlot += 1;
    } else {
      const childYs = children.map((cid) => placeSubtree(cid, depth + 1));
      centerY = (childYs[0] + childYs[childYs.length - 1]) / 2;
    }

    placed.set(id, {
      node: byId.get(id)!,
      depth,
      x: PAD_X + depth * (CARD_W + COL_GAP),
      y: centerY,
    });

    return centerY;
  };

  for (const r of roots) {
    if (!visited.has(r)) {
      placeSubtree(r, 0);
    }
  }
  // Safety net for any cycle/orphan
  for (const n of nodes) {
    if (!visited.has(n.id)) {
      placeSubtree(n.id, 0);
    }
  }

  const positioned = Array.from(placed.values());
  const links: LayoutEdge[] = [];

  for (const p of positioned) {
    const pid = p.node.parent_id;
    if (pid && placed.has(pid)) {
      const src = placed.get(pid)!;
      const edgeDelta =
        deltaByEdge.get(`${pid}->${p.node.id}`) ?? p.node.delta_vs_parent ?? null;
      const computedDevDelta =
        isFiniteNumber(p.node.dev_score_mean) && isFiniteNumber(src.node.dev_score_mean)
          ? p.node.dev_score_mean - src.node.dev_score_mean
          : null;
      const deltaDev =
        deltaDevByEdge.get(`${pid}->${p.node.id}`) ??
        p.node.delta_dev_vs_parent ??
        computedDevDelta;
      links.push({
        source: src,
        target: p,
        deltaEval: edgeDelta,
        deltaDev,
      });
    }
  }

  const maxY = positioned.reduce((acc, p) => Math.max(acc, p.y + CARD_H), CARD_H);
  const width = Math.max(520, PAD_X * 2 + (maxDepth + 1) * CARD_W + maxDepth * COL_GAP);
  const height = Math.max(176, maxY + PAD_Y);

  return { positioned, links, width, height };
}

interface CategoryTreeCanvasProps {
  category: string;
  nodes: EvolutionNode[];
  edges: EvolutionEdge[];
  focusedId: string | null;
  selectedForCompare: string[];
  onFocus: (node: EvolutionNode) => void;
  onToggleCompare: (nodeId: string) => void;
}

const CategoryTreeCanvas: React.FC<CategoryTreeCanvasProps> = ({
  category,
  nodes,
  edges,
  focusedId,
  selectedForCompare,
  onFocus,
  onToggleCompare,
}) => {
  const rawId = useId();
  const markerId = `evo-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  const { positioned, links, width, height } = useMemo(
    () => layoutCategoryTree(nodes, edges),
    [nodes, edges]
  );

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-card overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <CategoryBadge category={category} />
          <h3 className="text-sm font-semibold text-slate-900">{getCategoryLabel(category)}</h3>
          <span className="rounded bg-slate-200/70 px-1.5 py-0.5 font-mono text-[11px] text-slate-600 tabular-nums">
            {nodes.length} version{nodes.length === 1 ? '' : 's'}
          </span>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          v0 Baseline → iterative improvements
        </span>
      </div>

      <div
        className="overflow-x-auto"
        style={{
          backgroundImage:
            'radial-gradient(circle, rgba(148, 163, 184, 0.25) 1px, transparent 1px)',
          backgroundSize: '18px 18px',
          backgroundColor: '#FAFCFF',
        }}
      >
        <div style={{ width, height, position: 'relative' }}>
          {/* SVG Connectors */}
          <svg
            width={width}
            height={height}
            className="pointer-events-none absolute inset-0 overflow-visible"
          >
            <defs>
              <marker
                id={`${markerId}-pos`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#059669" />
              </marker>
              <marker
                id={`${markerId}-neg`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#E11D48" />
              </marker>
              <marker
                id={`${markerId}-dev`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#D97706" />
              </marker>
              <marker
                id={`${markerId}-neu`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#94A3B8" />
              </marker>
            </defs>

            {links.map((lk) => {
              const x1 = lk.source.x + CARD_W;
              const y1 = lk.source.y + CARD_H / 2;
              const x2 = lk.target.x;
              const y2 = lk.target.y + CARD_H / 2;
              const dx = Math.max(26, (x2 - x1) * 0.45);
              const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

              const hasEvalDelta = isFiniteNumber(lk.deltaEval);
              const hasDevFallback = !hasEvalDelta && isFiniteNumber(lk.deltaDev);

              const isPos = hasEvalDelta && lk.deltaEval! > 0.05;
              const isNeg = hasEvalDelta && lk.deltaEval! < -0.05;
              const stroke = isPos
                ? '#059669'
                : isNeg
                ? '#E11D48'
                : hasDevFallback
                ? '#D97706'
                : '#94A3B8';
              const marker = isPos
                ? `url(#${markerId}-pos)`
                : isNeg
                ? `url(#${markerId}-neg)`
                : hasDevFallback
                ? `url(#${markerId}-dev)`
                : `url(#${markerId}-neu)`;

              const midX = (x1 + x2) / 2;
              const midY = (y1 + y2) / 2;
              const labelText = hasEvalDelta
                ? `${lk.deltaEval! > 0 ? '+' : ''}${lk.deltaEval!.toFixed(1)}`
                : hasDevFallback
                ? `${lk.deltaDev! > 0 ? '+' : ''}${lk.deltaDev!.toFixed(1)}d`
                : 'Δ —';

              const pillWidth = hasDevFallback ? 56 : 50;

              return (
                <g key={`${lk.source.node.id}-${lk.target.node.id}`}>
                  <path
                    d={d}
                    fill="none"
                    stroke={stroke}
                    strokeWidth={2}
                    strokeDasharray={hasDevFallback ? '5 3' : undefined}
                    markerEnd={marker}
                  />
                  <g transform={`translate(${midX}, ${midY})`}>
                    <rect
                      x={-pillWidth / 2}
                      y={-10}
                      width={pillWidth}
                      height={20}
                      rx={10}
                      fill={
                        isPos
                          ? '#ECFDF5'
                          : isNeg
                          ? '#FFF1F2'
                          : hasDevFallback
                          ? '#FFFBEB'
                          : '#FFFFFF'
                      }
                      stroke={
                        isPos
                          ? '#6EE7B7'
                          : isNeg
                          ? '#FDA4AF'
                          : hasDevFallback
                          ? '#FCD34D'
                          : '#CBD5E1'
                      }
                      strokeWidth={1.25}
                    />
                    <text
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize="10.5"
                      fontWeight="700"
                      fontFamily="JetBrains Mono, monospace"
                      fill={
                        isPos
                          ? '#047857'
                          : isNeg
                          ? '#BE123C'
                          : hasDevFallback
                          ? '#B45309'
                          : '#475569'
                      }
                    >
                      {labelText}
                    </text>
                  </g>
                </g>
              );
            })}
          </svg>

          {/* Node Cards */}
          {positioned.map((p) => {
            const n = p.node;
            const isFocused = focusedId === n.id;
            const isCompareSelected = selectedForCompare.includes(n.id);
            const isDevOnly = !isFiniteNumber(n.eval_score_mean);

            let cardStyle = isDevOnly
              ? 'border-amber-200/90 bg-amber-50/20 hover:border-amber-400'
              : 'border-slate-200 bg-white hover:border-indigo-300';
            if (n.overfit_warning) {
              cardStyle =
                n.overfit_severity === 'high'
                  ? 'border-rose-300 bg-rose-50/30 hover:border-rose-400'
                  : 'border-amber-300 bg-amber-50/30 hover:border-amber-400';
            }
            if (isFocused) {
              cardStyle += ' ring-2 ring-indigo-500 border-indigo-500 shadow-md';
            }

            return (
              <div
                key={n.id}
                onClick={() => onFocus(n)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onFocus(n);
                  }
                }}
                style={{
                  position: 'absolute',
                  left: p.x,
                  top: p.y,
                  width: CARD_W,
                  height: CARD_H,
                }}
                className={`flex flex-col justify-between rounded-xl border p-2.5 shadow-sm cursor-pointer transition-all ${cardStyle}`}
              >
                {/* Header */}
                <div className="flex items-start justify-between gap-1.5">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1 min-w-0">
                      <span className="truncate text-xs font-bold text-slate-900">
                        {n.agent_name}
                      </span>
                      <span className="shrink-0">
                        <VersionBadge version={n.version_tag} isBaseline={n.is_baseline} />
                      </span>
                    </div>
                    <div className="mt-1 flex items-center gap-1 min-w-0 overflow-hidden">
                      <span className="min-w-0 truncate">
                        <ModelChip model={n.model} />
                      </span>
                      <span className="shrink-0">
                        <ReasoningChip effort={n.reasoning_effort} compact />
                      </span>
                    </div>
                  </div>

                  {n.overfit_warning ? (
                    <span
                      title={`Overfit warning: gap ${formatDelta(n.overfit_gap)}`}
                      className={`shrink-0 rounded-md p-1 ${
                        n.overfit_severity === 'high'
                          ? 'bg-rose-100 text-rose-600'
                          : 'bg-amber-100 text-amber-600'
                      }`}
                    >
                      <AlertTriangle className="h-3.5 w-3.5" />
                    </span>
                  ) : isDevOnly ? (
                    <span
                      title="Dev-Only — not yet promoted to Sealed Eval"
                      className="shrink-0 rounded-md bg-amber-100/90 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wide text-amber-800 ring-1 ring-inset ring-amber-300/70"
                    >
                      Dev
                    </span>
                  ) : null}
                </div>

                {/* Bottom Metrics + Actions */}
                <div className="flex items-end justify-between gap-2 border-t border-slate-100 pt-2">
                  <div>
                    <div className="text-[10px] text-slate-400">
                      {isDevOnly ? 'Dev Score' : 'Eval Score'}
                    </div>
                    <div className="flex items-baseline gap-1.5 font-mono tabular-nums">
                      {isDevOnly ? (
                        <>
                          <span className="text-sm font-bold text-amber-900">
                            {isFiniteNumber(n.dev_score_mean) ? n.dev_score_mean.toFixed(1) : '—'}
                          </span>
                          <span className="font-sans text-[9px] font-semibold text-amber-700">
                            dev-only
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="text-sm font-bold text-slate-900">
                            {isFiniteNumber(n.eval_score_mean) ? n.eval_score_mean.toFixed(1) : '—'}
                          </span>
                          {!n.is_baseline && isFiniteNumber(n.delta_vs_baseline) && (
                            <DeltaText value={n.delta_vs_baseline} className="text-[11px]" />
                          )}
                          {n.is_baseline && (
                            <span className="text-[10px] text-slate-400">baseline</span>
                          )}
                        </>
                      )}
                    </div>
                  </div>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleCompare(n.id);
                      }}
                      className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-semibold ring-1 ring-inset transition-colors ${
                        isCompareSelected
                          ? 'bg-indigo-600 text-white ring-indigo-600'
                          : 'bg-white text-slate-600 ring-slate-200 hover:bg-slate-50'
                      }`}
                    >
                      {isCompareSelected && <Check className="h-2.5 w-2.5" />}
                      Compare
                    </button>
                    <Link
                      to={`/submissions/${n.id}`}
                      onClick={(e) => e.stopPropagation()}
                      className="inline-flex items-center rounded-md bg-slate-100 px-2 py-1 text-[10px] font-semibold text-slate-700 hover:bg-indigo-50 hover:text-indigo-700"
                    >
                      Detail →
                    </Link>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export const EvolutionTreePage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();

  const rawCategory = searchParams.get('category') || 'overall';
  const activeCategory =
    rawCategory === 'prompt_injection' || rawCategory === 'safety'
      ? 'prompt_injection_safety'
      : rawCategory;
  const activeAgent = (searchParams.get('agent') || '').trim();

  const [categories, setCategories] = useState<CategoryInfo[]>(DEFAULT_CATEGORIES);
  const [tree, setTree] = useState<EvolutionTreeResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [refreshIntervalMs, setRefreshIntervalMs] = useState<RefreshIntervalMs>(10000);
  const [error, setError] = useState<string | null>(null);

  const [focusedNode, setFocusedNode] = useState<EvolutionNode | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  const requestSeqRef = useRef(0);
  const inFlightRef = useRef(false);

  useEffect(() => {
    api
      .getCategories()
      .then((res) => {
        if (Array.isArray(res) && res.length > 0) setCategories(res);
      })
      .catch(() => {});
  }, []);

  const loadTree = useCallback(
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
        const res = await api.getEvolutionTree(activeCategory, activeAgent || undefined);
        if (reqId !== requestSeqRef.current) return;
        setTree(res);
        setLastUpdated(new Date());
        setError(null);
        if (res.nodes.length > 0) {
          setFocusedNode((prev) => {
            if (prev) {
              const refreshed = res.nodes.find((n) => n.id === prev.id);
              if (refreshed) return refreshed;
            }
            return res.nodes[0];
          });
        } else {
          setFocusedNode(null);
        }
      } catch (err) {
        if (reqId !== requestSeqRef.current) return;
        if (!silent) {
          setError(err instanceof Error ? err.message : 'Failed to load evolution tree');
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

  useEffect(() => {
    void loadTree({ silent: false });
  }, [loadTree]);

  // Silent Auto-Refresh for live multi-agent tree watching
  useEffect(() => {
    if (refreshIntervalMs <= 0) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'hidden') {
        void loadTree({ silent: true });
      }
    }, refreshIntervalMs);
    return () => window.clearInterval(timer);
  }, [refreshIntervalMs, loadTree]);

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

  const toggleCompare = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const availableAgents = useMemo(() => {
    const set = new Set<string>();
    if (Array.isArray(tree?.available_agents) && tree.available_agents.length > 0) {
      tree.available_agents.forEach((a) => {
        if (a) set.add(a);
      });
    } else if (tree?.nodes) {
      tree.nodes.forEach((n) => {
        if (n.agent_name) set.add(n.agent_name);
      });
    }
    if (activeAgent) {
      set.add(activeAgent);
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [tree, activeAgent]);

  const groupedByCategory = useMemo(() => {
    if (!tree) return [];
    const map = new Map<string, EvolutionNode[]>();
    for (const n of tree.nodes) {
      const list = map.get(n.category) ?? [];
      list.push(n);
      map.set(n.category, list);
    }

    const order = DEFAULT_CATEGORIES.map((c) => c.id);
    const entries = Array.from(map.entries()).sort((a, b) => {
      const ia = order.indexOf(a[0]);
      const ib = order.indexOf(b[0]);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    return entries.map(([cat, catNodes]) => {
      const idSet = new Set(catNodes.map((n) => n.id));
      const catEdges = tree.edges.filter((e) => idSet.has(e.source) && idSet.has(e.target));
      return { category: cat, nodes: catNodes, edges: catEdges };
    });
  }, [tree]);

  const selectedNodes = useMemo(
    () =>
      selectedIds
        .map((id) => tree?.nodes.find((n) => n.id === id))
        .filter((n): n is EvolutionNode => Boolean(n)),
    [selectedIds, tree]
  );

  const isLive = refreshIntervalMs > 0;
  const focusedIsDevOnly = Boolean(focusedNode && !isFiniteNumber(focusedNode.eval_score_mean));

  return (
    <div className="space-y-6 pb-16">
      {/* Header + Live Auto-Refresh Widget */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <GitBranch className="h-5 w-5 text-indigo-600" />
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              Agent Evolution Tree
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Immutable lineage from DevFlow Baseline <span className="font-mono text-xs">v0</span>{' '}
            through architectural, prompt, and reasoning iterations. Edge badges show{' '}
            <span className="font-mono text-xs font-semibold text-emerald-700">Δ vs Parent</span>.
          </p>
        </div>

        {/* Live Auto-Refresh Control Bar */}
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
            <span className="text-[11px] font-semibold">{isLive ? 'Live' : 'Paused'}</span>
          </span>

          <div
            className="inline-flex rounded-md bg-slate-100 p-0.5"
            role="group"
            aria-label="Evolution tree auto-refresh interval"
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
            onClick={() => void loadTree({ silent: true })}
            disabled={isRefreshing}
            title="Refresh evolution tree now"
            aria-label="Refresh evolution tree now"
            className="inline-flex h-6 w-6 items-center justify-center rounded-md border border-slate-200 bg-slate-50 text-slate-600 transition-colors hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-60"
          >
            <RefreshCw className={`h-3 w-3 ${isRefreshing ? 'animate-spin text-indigo-600' : ''}`} />
          </button>
        </div>
      </div>

      {/* Category & Agent Filter Strip */}
      <div className="rounded-xl border border-slate-200 bg-white p-2 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => handleTabChange('overall')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                activeCategory === 'overall'
                  ? 'bg-slate-900 text-white shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              All Categories
            </button>
            {categories.map((cat) => (
              <button
                key={cat.id}
                type="button"
                onClick={() => handleTabChange(cat.id)}
                className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-all ${
                  activeCategory === cat.id
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                {cat.label}
              </button>
            ))}
          </div>

          {/* Agent Filter Dropdown */}
          <div className="flex items-center gap-2 px-1">
            {activeAgent && (
              <button
                type="button"
                onClick={() => handleAgentChange('')}
                className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-1 text-[11px] font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200 hover:bg-indigo-100"
                title="Clear agent filter"
              >
                <span>{activeAgent}</span>
                <X className="h-3 w-3" />
              </button>
            )}
            <div className="relative inline-flex items-center">
              <Users className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
              <select
                aria-label="Filter evolution tree by agent"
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
          </div>
        </div>
      </div>

      {loading && !tree ? (
        <LoadingPanel label="Loading version lineage graph..." rows={5} />
      ) : error && !tree ? (
        <ErrorBanner
          title="Could not load evolution tree"
          message={error}
          onRetry={() => void loadTree({ silent: false })}
        />
      ) : groupedByCategory.length === 0 ? (
        <EmptyState
          title={
            activeAgent
              ? `No evolution versions found for "${activeAgent}"`
              : 'No agent versions found'
          }
          description={
            activeAgent
              ? 'Switch back to All Agents or select another category to view full lineage trees.'
              : 'Create immutable submissions with parent_id links to visualize iterative gains.'
          }
          action={
            activeAgent ? (
              <button
                type="button"
                onClick={() => handleAgentChange('')}
                className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-600"
              >
                Show All Agents
              </button>
            ) : undefined
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_308px] xl:grid-cols-[minmax(0,1fr)_328px] items-start">
          {/* Left: Evolution Canvases */}
          <div className="min-w-0 space-y-5">
            {groupedByCategory.map((group) => (
              <CategoryTreeCanvas
                key={group.category}
                category={group.category}
                nodes={group.nodes}
                edges={group.edges}
                focusedId={focusedNode?.id ?? null}
                selectedForCompare={selectedIds}
                onFocus={setFocusedNode}
                onToggleCompare={toggleCompare}
              />
            ))}
          </div>

          {/* Right: Sticky Focused Node Inspector */}
          <aside className="lg:sticky lg:top-28 rounded-xl border border-slate-200 bg-white p-4 shadow-card space-y-3.5">
            {focusedNode ? (
              <>
                <div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <CategoryBadge category={focusedNode.category} />
                    <VersionBadge
                      version={focusedNode.version_tag}
                      isBaseline={focusedNode.is_baseline}
                    />
                    {focusedNode.is_baseline && <BaselineBadge />}
                    {focusedNode.is_mock_seed && <SeedBadge />}
                    {focusedIsDevOnly && (
                      <span
                        title="Evaluated on dev split only — not yet promoted to Sealed Eval"
                        className="inline-flex items-center gap-1 rounded-md bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-200"
                      >
                        <FlaskConical className="h-2.5 w-2.5 text-amber-600" />
                        Dev-Only
                      </span>
                    )}
                  </div>
                  <h2 className="mt-2 text-lg font-bold text-slate-900">
                    {focusedNode.agent_name}
                  </h2>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <ModelChip model={focusedNode.model} />
                    <ReasoningChip effort={focusedNode.reasoning_effort} />
                  </div>
                </div>

                {focusedNode.changelog && (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700 leading-relaxed">
                    <div className="flex items-center gap-1.5 font-semibold text-slate-800 mb-1">
                      <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                      Changelog
                    </div>
                    {focusedNode.changelog}
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg bg-indigo-50/60 p-2.5 ring-1 ring-inset ring-indigo-100">
                    <div className="text-[10px] font-medium text-indigo-700">Eval Score</div>
                    {focusedIsDevOnly ? (
                      <div className="mt-1">
                        <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-inset ring-amber-200">
                          <FlaskConical className="h-3 w-3 text-amber-600" />
                          Dev-Only
                        </span>
                      </div>
                    ) : (
                      <div className="mt-0.5 font-mono text-sm font-bold text-slate-900 tabular-nums">
                        {formatMeanStd(focusedNode.eval_score_mean, focusedNode.eval_score_std)}
                      </div>
                    )}
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-inset ring-slate-200">
                    <div className="text-[10px] font-medium text-slate-500">Dev Score</div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-slate-800 tabular-nums">
                      {formatMeanStd(focusedNode.dev_score_mean, focusedNode.dev_score_std)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-inset ring-slate-200">
                    <div className="text-[10px] font-medium text-slate-500">Δ vs Parent</div>
                    <div className="mt-0.5 font-mono text-sm font-bold tabular-nums">
                      {isFiniteNumber(focusedNode.delta_vs_parent) ? (
                        <DeltaText value={focusedNode.delta_vs_parent} />
                      ) : isFiniteNumber(focusedNode.delta_dev_vs_parent) ? (
                        <span className="inline-flex items-baseline gap-1">
                          <DeltaText value={focusedNode.delta_dev_vs_parent} />
                          <span className="font-sans text-[10px] font-medium text-slate-400">
                            (dev)
                          </span>
                        </span>
                      ) : (
                        <DeltaText value={null} />
                      )}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-inset ring-slate-200">
                    <div className="text-[10px] font-medium text-slate-500">Δ vs Baseline</div>
                    <div className="mt-0.5 font-mono text-sm font-bold tabular-nums">
                      {focusedNode.is_baseline ? (
                        <span className="text-slate-400">0.0</span>
                      ) : isFiniteNumber(focusedNode.delta_vs_baseline) ? (
                        <DeltaText value={focusedNode.delta_vs_baseline} />
                      ) : isFiniteNumber(focusedNode.delta_vs_baseline_dev) ? (
                        <span className="inline-flex items-baseline gap-1">
                          <DeltaText value={focusedNode.delta_vs_baseline_dev} />
                          <span className="font-sans text-[10px] font-medium text-slate-400">
                            (dev)
                          </span>
                        </span>
                      ) : (
                        <DeltaText value={null} />
                      )}
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs">
                  <span className="text-slate-500 font-medium">Overfit Gap (dev − eval)</span>
                  <OverfitBadge
                    gap={focusedNode.overfit_gap}
                    warning={focusedNode.overfit_warning}
                    severity={focusedNode.overfit_severity}
                  />
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs font-mono text-slate-600 tabular-nums">
                  <div className="flex items-center gap-1.5 rounded-lg bg-slate-50 px-2.5 py-2 ring-1 ring-inset ring-slate-200">
                    <Clock className="h-3.5 w-3.5 text-slate-400" />
                    <span>{formatLatencyMs(focusedNode.p95_latency_ms)}</span>
                  </div>
                  <div className="flex items-center gap-1.5 rounded-lg bg-slate-50 px-2.5 py-2 ring-1 ring-inset ring-slate-200">
                    <DollarSign className="h-3.5 w-3.5 text-slate-400" />
                    <span>{formatCost(focusedNode.cost_per_1k_usd)}</span>
                  </div>
                </div>

                <div className="text-[11px] text-slate-400 font-mono">
                  Created {formatDateTime(focusedNode.created_at)}
                </div>

                <div className="flex flex-col gap-2 pt-1">
                  <Link
                    to={`/submissions/${focusedNode.id}`}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-indigo-600"
                  >
                    <span>
                      {focusedIsDevOnly
                        ? 'Inspect & Promote to Sealed Eval'
                        : 'Open Full Submission Detail'}
                    </span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                  {focusedNode.parent_id && (
                    <Link
                      to={`/compare?a=${encodeURIComponent(
                        focusedNode.parent_id
                      )}&b=${encodeURIComponent(focusedNode.id)}`}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-700 transition-colors hover:bg-indigo-100"
                    >
                      <GitCompareArrows className="h-3.5 w-3.5" />
                      <span>Compare with Parent</span>
                    </Link>
                  )}
                </div>
              </>
            ) : (
              <div className="text-xs text-slate-500">
                Click any version node in the lineage tree to preview changelog and metrics.
              </div>
            )}
          </aside>
        </div>
      )}

      {/* Floating Compare Selection Bar */}
      {selectedNodes.length > 0 && (
        <div className="fixed bottom-5 left-1/2 z-40 -translate-x-1/2">
          <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-slate-700 bg-slate-900/95 px-4 py-2.5 text-white shadow-2xl backdrop-blur">
            <div className="flex items-center gap-2 text-xs">
              <GitCompareArrows className="h-4 w-4 text-indigo-400" />
              {selectedNodes.map((n, idx) => (
                <React.Fragment key={n.id}>
                  <span className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-1 font-medium text-slate-100 ring-1 ring-inset ring-slate-700">
                    <span>{n.agent_name}</span>
                    <span className="font-mono text-indigo-300">{n.version_tag}</span>
                  </span>
                  {idx === 0 && selectedNodes.length === 2 && (
                    <span className="text-slate-400">vs</span>
                  )}
                </React.Fragment>
              ))}
              {selectedNodes.length === 1 && (
                <span className="text-slate-400">Pick 1 more node to compare</span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              {selectedNodes.length === 2 && (
                <button
                  type="button"
                  onClick={() =>
                    navigate(
                      `/compare?a=${encodeURIComponent(
                        selectedNodes[0].id
                      )}&b=${encodeURIComponent(selectedNodes[1].id)}`
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-400"
                >
                  <span>Compare Selected (2)</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => setSelectedIds([])}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
