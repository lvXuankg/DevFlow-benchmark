import React, { useCallback, useMemo, useState } from 'react';
import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { Award, Clock, DollarSign } from 'lucide-react';
import type { LeaderboardEntry } from '../types/arena';
import { formatCost, formatLatencyMs, formatMeanStd, isFiniteNumber } from '../utils/format';

interface ParetoChartProps {
  entries: LeaderboardEntry[];
  paretoCostIds: string[];
  paretoLatencyIds: string[];
  baselineScore?: number | null;
  onSelectSubmission?: (submissionId: string) => void;
}

interface ChartPoint {
  x: number;
  y: number;
  entry: LeaderboardEntry;
  isParetoAxis: boolean;
}

const CustomTooltip: React.FC<{
  active?: boolean;
  payload?: Array<{ payload: ChartPoint }>;
  axis: 'cost' | 'latency';
}> = ({ active, payload, axis }) => {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0]?.payload;
  if (!pt?.entry) return null;
  const e = pt.entry;

  return (
    <div className="w-64 rounded-xl border border-slate-200 bg-white/95 p-3 shadow-lg backdrop-blur text-xs">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="font-semibold text-slate-900">
            {e.agent_name}{' '}
            <span className="font-mono text-indigo-600">{e.version_tag}</span>
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-slate-500">
            {e.model} · effort:{e.reasoning_effort ?? 'none'}
          </div>
        </div>
        {pt.isParetoAxis && (
          <span className="inline-flex items-center gap-0.5 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
            <Award className="h-2.5 w-2.5" />
            Pareto
          </span>
        )}
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-1.5 border-t border-slate-100 pt-2 font-mono text-[11px] tabular-nums">
        <div>
          <div className="font-sans text-[10px] text-slate-400">Eval Score</div>
          <div className="font-semibold text-slate-900">
            {formatMeanStd(e.eval_score_mean, e.eval_score_std)}
          </div>
        </div>
        <div>
          <div className="font-sans text-[10px] text-slate-400">Dev Score</div>
          <div className="text-slate-700">
            {formatMeanStd(e.dev_score_mean, e.dev_score_std)}
          </div>
        </div>
        <div>
          <div className="font-sans text-[10px] text-slate-400">
            {axis === 'cost' ? 'Cost / 1K' : 'p95 Latency'}
          </div>
          <div className="font-semibold text-indigo-700">
            {axis === 'cost'
              ? formatCost(e.cost_per_1k_usd)
              : formatLatencyMs(e.p95_latency_ms)}
          </div>
        </div>
        <div>
          <div className="font-sans text-[10px] text-slate-400">Overfit Gap</div>
          <div
            className={
              e.overfit_warning ? 'font-semibold text-amber-700' : 'text-slate-600'
            }
          >
            {isFiniteNumber(e.overfit_gap)
              ? `${e.overfit_gap > 0 ? '+' : ''}${e.overfit_gap.toFixed(1)}`
              : '—'}
          </div>
        </div>
      </div>

      <div className="mt-2 text-[10px] text-indigo-600 font-medium">
        Click point to inspect submission →
      </div>
    </div>
  );
};

interface CustomDotProps {
  cx?: number;
  cy?: number;
  payload?: ChartPoint;
  variant: 'pareto' | 'baseline' | 'regular';
  onClick?: (id: string) => void;
}

const CustomDot: React.FC<CustomDotProps> = ({ cx, cy, payload, variant, onClick }) => {
  if (cx === undefined || cy === undefined || !payload) return null;
  const e = payload.entry;
  const handleClick = () => onClick?.(e.submission_id);

  const strokeColor = e.overfit_warning
    ? e.overfit_severity === 'high'
      ? '#E11D48'
      : '#D97706'
    : '#FFFFFF';

  return (
    <g
      transform={`translate(${cx}, ${cy})`}
      onClick={handleClick}
      style={{ cursor: onClick ? 'pointer' : 'default' }}
      className="group"
    >
      {/* Stable invisible hit target anchored at (cx, cy) so hover never shifts or flickers */}
      <circle cx={0} cy={0} r={14} fill="transparent" />

      {/* Visual marker scales strictly around local (0, 0) with pointer-events disabled */}
      <g
        style={{ transformOrigin: '0px 0px', pointerEvents: 'none' }}
        className="transition-transform duration-150 ease-out group-hover:scale-125"
      >
        {variant === 'pareto' ? (
          <>
            <circle cx={0} cy={0} r={10} fill="#10B981" fillOpacity={0.2} />
            <circle
              cx={0}
              cy={0}
              r={6}
              fill="#059669"
              stroke="#FFFFFF"
              strokeWidth={2}
            />
          </>
        ) : variant === 'baseline' ? (
          <rect
            x={-6}
            y={-6}
            width={12}
            height={12}
            rx={2}
            transform="rotate(45)"
            fill="#334155"
            stroke="#FFFFFF"
            strokeWidth={1.75}
          />
        ) : (
          <circle
            cx={0}
            cy={0}
            r={5.5}
            fill={e.overfit_warning ? '#FEF3C7' : '#6366F1'}
            stroke={strokeColor}
            strokeWidth={2}
          />
        )}
      </g>
    </g>
  );
};

export const ParetoChart: React.FC<ParetoChartProps> = ({
  entries,
  paretoCostIds,
  paretoLatencyIds,
  baselineScore,
  onSelectSubmission,
}) => {
  const [axis, setAxis] = useState<'cost' | 'latency'>('cost');

  const { paretoPoints, baselinePoints, regularPoints, yDomain, xDomain } = useMemo(() => {
    const paretoSet = new Set(axis === 'cost' ? paretoCostIds : paretoLatencyIds);

    // Fallback compute local Pareto frontier if backend returned empty arrays
    const valid = entries.filter(
      (e) =>
        isFiniteNumber(e.eval_score_mean) &&
        isFiniteNumber(axis === 'cost' ? e.cost_per_1k_usd : e.p95_latency_ms)
    );

    if (paretoSet.size === 0 && valid.length > 0) {
      const sorted = [...valid].sort((a, b) => {
        const ax = (axis === 'cost' ? a.cost_per_1k_usd : a.p95_latency_ms) ?? 0;
        const bx = (axis === 'cost' ? b.cost_per_1k_usd : b.p95_latency_ms) ?? 0;
        if (ax !== bx) return ax - bx;
        return (b.eval_score_mean ?? 0) - (a.eval_score_mean ?? 0);
      });
      let bestY = -Infinity;
      for (const item of sorted) {
        if ((item.eval_score_mean ?? -Infinity) > bestY) {
          paretoSet.add(item.submission_id);
          bestY = item.eval_score_mean ?? bestY;
        }
      }
    }

    const pareto: ChartPoint[] = [];
    const baseline: ChartPoint[] = [];
    const regular: ChartPoint[] = [];

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (const e of valid) {
      const x = (axis === 'cost' ? e.cost_per_1k_usd : e.p95_latency_ms) as number;
      const y = e.eval_score_mean as number;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);

      const isParetoAxis = paretoSet.has(e.submission_id);
      const pt: ChartPoint = { x, y, entry: e, isParetoAxis };

      if (isParetoAxis) {
        pareto.push(pt);
      } else if (e.is_baseline) {
        baseline.push(pt);
      } else {
        regular.push(pt);
      }
    }

    pareto.sort((a, b) => a.x - b.x || a.y - b.y);

    const padY = Math.max(3, (maxY - minY) * 0.14);
    const padX = maxX > minX ? (maxX - minX) * 0.1 : Math.max(0.05, maxX * 0.2 || 1);

    const yMin = valid.length > 0 ? Math.max(0, Math.floor((minY - padY) / 5) * 5) : 0;
    const yMax = valid.length > 0 ? Math.min(100, Math.ceil((maxY + padY) / 5) * 5) : 100;

    return {
      paretoPoints: pareto,
      baselinePoints: baseline,
      regularPoints: regular,
      yDomain: [yMin, yMax > yMin ? yMax : Math.min(100, yMin + 10)] as [number, number],
      xDomain:
        valid.length > 0
          ? ([Math.max(0, Number((minX - padX).toFixed(4))), Number((maxX + padX).toFixed(4))] as [
              number,
              number
            ])
          : ([0, 1] as [number, number]),
    };
  }, [entries, paretoCostIds, paretoLatencyIds, axis]);

  const renderRegularDot = useCallback(
    (props: unknown) => {
      const p = props as { cx?: number; cy?: number; payload?: ChartPoint };
      return (
        <CustomDot
          cx={p.cx}
          cy={p.cy}
          payload={p.payload}
          variant="regular"
          onClick={onSelectSubmission}
        />
      );
    },
    [onSelectSubmission]
  );

  const renderBaselineDot = useCallback(
    (props: unknown) => {
      const p = props as { cx?: number; cy?: number; payload?: ChartPoint };
      return (
        <CustomDot
          cx={p.cx}
          cy={p.cy}
          payload={p.payload}
          variant="baseline"
          onClick={onSelectSubmission}
        />
      );
    },
    [onSelectSubmission]
  );

  const renderParetoDot = useCallback(
    (props: unknown) => {
      const p = props as { cx?: number; cy?: number; payload?: ChartPoint };
      return (
        <CustomDot
          cx={p.cx}
          cy={p.cy}
          payload={p.payload}
          variant="pareto"
          onClick={onSelectSubmission}
        />
      );
    },
    [onSelectSubmission]
  );

  const totalPoints = paretoPoints.length + baselinePoints.length + regularPoints.length;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Pareto Frontier — Eval Quality vs {axis === 'cost' ? 'Cost / 1K' : 'p95 Latency'}
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">
            Top-left is optimal (higher Eval Score, lower {axis === 'cost' ? 'cost' : 'latency'}).
            Dashed emerald line connects non-dominated submissions.
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 ring-1 ring-inset ring-slate-200">
          <button
            type="button"
            onClick={() => setAxis('cost')}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all ${
              axis === 'cost'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <DollarSign className="h-3.5 w-3.5" />
            <span>Cost / 1K ($)</span>
          </button>
          <button
            type="button"
            onClick={() => setAxis('latency')}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-all ${
              axis === 'latency'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Clock className="h-3.5 w-3.5" />
            <span>p95 Latency (ms)</span>
          </button>
        </div>
      </div>

      {totalPoints === 0 ? (
        <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-200 text-xs text-slate-400">
          No evaluated submissions with cost/latency metrics in this category yet.
        </div>
      ) : (
        <>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 24, bottom: 20, left: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  type="number"
                  dataKey="x"
                  domain={xDomain}
                  tick={{ fontSize: 11, fill: '#64748B', fontFamily: 'JetBrains Mono, monospace' }}
                  tickFormatter={(v: number) =>
                    axis === 'cost'
                      ? v < 0.01
                        ? `$${v.toFixed(3)}`
                        : `$${v.toFixed(2)}`
                      : `${Math.round(v)}ms`
                  }
                  label={{
                    value: axis === 'cost' ? 'Cost per 1,000 Calls (USD)' : 'p95 Latency (ms)',
                    position: 'insideBottom',
                    offset: -10,
                    style: { fontSize: 11, fill: '#475569', fontWeight: 500 },
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  domain={yDomain}
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: '#64748B', fontFamily: 'JetBrains Mono, monospace' }}
                  label={{
                    value: 'Eval Ranking Score',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 12,
                    style: { fontSize: 11, fill: '#475569', fontWeight: 500 },
                  }}
                />
                <ZAxis range={[70, 70]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3', stroke: '#94A3B8' }}
                  wrapperStyle={{ pointerEvents: 'none', zIndex: 30 }}
                  isAnimationActive={false}
                  content={<CustomTooltip axis={axis} />}
                />
                {isFiniteNumber(baselineScore) && (
                  <ReferenceLine
                    y={baselineScore}
                    stroke="#64748B"
                    strokeDasharray="4 4"
                    label={{
                      value: `Baseline v0 (${baselineScore.toFixed(1)})`,
                      position: 'insideTopRight',
                      fill: '#475569',
                      fontSize: 10,
                    }}
                  />
                )}
                <Scatter
                  name="Dominated / Other"
                  data={regularPoints}
                  isAnimationActive={false}
                  shape={renderRegularDot}
                />
                <Scatter
                  name="Baseline v0"
                  data={baselinePoints}
                  isAnimationActive={false}
                  shape={renderBaselineDot}
                />
                <Scatter
                  name="Pareto Frontier"
                  data={paretoPoints}
                  isAnimationActive={false}
                  line={{ stroke: '#059669', strokeWidth: 2, strokeDasharray: '6 4' }}
                  lineType="joint"
                  shape={renderParetoDot}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-600 ring-2 ring-emerald-200" />
                Pareto Frontier ({paretoPoints.length})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rotate-45 bg-slate-700" />
                DevFlow Baseline v0
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-indigo-500" />
                Candidate Version
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full bg-amber-100 ring-2 ring-amber-500" />
                Overfit Warning
              </span>
            </div>
            <span className="font-mono text-[10px] text-slate-400">
              Click any dot to inspect version details
            </span>
          </div>
        </>
      )}
    </div>
  );
};
