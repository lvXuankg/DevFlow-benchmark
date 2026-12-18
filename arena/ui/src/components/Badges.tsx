import React from 'react';
import {
  AlertTriangle,
  Award,
  Cpu,
  FlaskConical,
  Flag,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { formatDelta, getCategoryShortLabel, isFiniteNumber } from '../utils/format';

export const VersionBadge: React.FC<{ version: string; isBaseline?: boolean }> = ({
  version,
  isBaseline,
}) => (
  <span
    className={`inline-flex items-center rounded-md px-1.5 py-0.5 font-mono text-[11px] font-semibold tracking-tight ${
      isBaseline
        ? 'bg-slate-200/80 text-slate-800 ring-1 ring-inset ring-slate-300'
        : 'bg-indigo-50 text-indigo-700 ring-1 ring-inset ring-indigo-200'
    }`}
  >
    {version}
  </span>
);

export const BaselineBadge: React.FC = () => (
  <span
    title="Production DevFlow Baseline (v0)"
    className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-700 ring-1 ring-inset ring-slate-300"
  >
    <Flag className="h-2.5 w-2.5 text-slate-500" />
    Baseline
  </span>
);

export const ParetoBadge: React.FC<{ compact?: boolean }> = ({ compact }) => (
  <span
    title="Pareto-optimal on Eval Score vs Cost / Latency frontier"
    className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-700 ring-1 ring-inset ring-emerald-200"
  >
    <Award className="h-2.5 w-2.5 text-emerald-600" />
    {compact ? 'Pareto' : 'Pareto'}
  </span>
);

export const SeedBadge: React.FC = () => (
  <span
    title="Seeded benchmark reference data"
    className="inline-flex items-center gap-1 rounded-md bg-slate-50 px-1.5 py-0.5 text-[10px] font-medium text-slate-500 ring-1 ring-inset ring-slate-200"
  >
    <FlaskConical className="h-2.5 w-2.5 text-slate-400" />
    Seed
  </span>
);

export const ReasoningChip: React.FC<{
  effort: string | null | undefined;
  compact?: boolean;
}> = ({ effort, compact }) => {
  const normalized = (effort || 'none').toLowerCase();
  const styleMap: Record<string, string> = {
    none: 'bg-slate-100 text-slate-600 ring-slate-200',
    low: 'bg-sky-50 text-sky-700 ring-sky-200',
    medium: 'bg-indigo-50 text-indigo-700 ring-indigo-200',
    high: 'bg-violet-50 text-violet-700 ring-violet-200',
    xhigh: 'bg-fuchsia-50 text-fuchsia-700 ring-fuchsia-200',
  };
  const cls = styleMap[normalized] ?? 'bg-slate-100 text-slate-600 ring-slate-200';
  return (
    <span
      title={`Reasoning Effort: ${normalized}`}
      className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-[10px] font-medium ring-1 ring-inset ${cls}`}
    >
      <Sparkles className="h-2.5 w-2.5 opacity-75" />
      {compact ? normalized : `effort:${normalized}`}
    </span>
  );
};

export const ModelChip: React.FC<{
  model: string | null | undefined;
  provider?: string | null;
}> = ({ model, provider }) => (
  <span
    title={provider ? `Provider: ${provider} · Model: ${model ?? 'unknown'}` : model ?? 'unknown'}
    className="inline-flex items-center gap-1 rounded-md bg-slate-100/90 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700 ring-1 ring-inset ring-slate-200/80"
  >
    <Cpu className="h-3 w-3 text-slate-400" />
    <span className="max-w-[140px] truncate">{model || 'unknown'}</span>
  </span>
);

export const CategoryBadge: React.FC<{ category: string }> = ({ category }) => {
  const styles: Record<string, string> = {
    overall: 'bg-slate-900 text-white ring-slate-900',
    ci_summary: 'bg-blue-50 text-blue-700 ring-blue-200',
    project_qa: 'bg-cyan-50 text-cyan-700 ring-cyan-200',
    task_breakdown: 'bg-violet-50 text-violet-700 ring-violet-200',
    ci_clustering: 'bg-teal-50 text-teal-700 ring-teal-200',
    prompt_injection_safety: 'bg-rose-50 text-rose-700 ring-rose-200',
  };
  const cls = styles[category] ?? 'bg-slate-100 text-slate-700 ring-slate-200';
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium ring-1 ring-inset ${cls}`}
    >
      {getCategoryShortLabel(category)}
    </span>
  );
};

export const OverfitBadge: React.FC<{
  gap: number | null | undefined;
  warning?: boolean;
  severity?: string;
  showValue?: boolean;
}> = ({ gap, warning, severity, showValue = true }) => {
  if (!isFiniteNumber(gap)) {
    return <span className="font-mono text-xs text-slate-400 tabular-nums">—</span>;
  }

  const isHigh = severity === 'high' || (warning && gap > 8);
  const isWarn = !isHigh && (severity === 'warn' || warning || gap > 5);
  const formatted = `${gap > 0 ? '+' : ''}${gap.toFixed(1)}`;

  if (isHigh) {
    return (
      <span
        title={`High Overfit Gap (dev − eval = ${formatted} pts). Likely tuned too closely to dev split.`}
        className="inline-flex items-center gap-1 whitespace-nowrap rounded-md bg-rose-50 px-2 py-0.5 font-mono text-xs font-semibold text-rose-700 ring-1 ring-inset ring-rose-300 tabular-nums"
      >
        <ShieldAlert className="h-3.5 w-3.5 text-rose-600" />
        {showValue ? formatted : 'High Overfit'}
        {showValue && <span className="text-[10px] font-sans font-bold uppercase">High</span>}
      </span>
    );
  }

  if (isWarn) {
    return (
      <span
        title={`Overfit Warning (dev − eval = ${formatted} pts exceeds threshold).`}
        className="inline-flex items-center gap-1 whitespace-nowrap rounded-md bg-amber-50 px-2 py-0.5 font-mono text-xs font-semibold text-amber-800 ring-1 ring-inset ring-amber-300 tabular-nums"
      >
        <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
        {showValue ? formatted : 'Overfit'}
        {showValue && <span className="text-[10px] font-sans font-bold uppercase">Warn</span>}
      </span>
    );
  }

  return (
    <span
      title={`Healthy generalization gap (dev − eval = ${formatted} pts)`}
      className={`inline-flex items-center whitespace-nowrap rounded-md px-1.5 py-0.5 font-mono text-xs font-medium tabular-nums ${
        gap <= 2.5 ? 'text-slate-600' : 'text-slate-700 bg-slate-100'
      }`}
    >
      {formatted}
    </span>
  );
};

export const DeltaText: React.FC<{
  value: number | null | undefined;
  higherIsBetter?: boolean;
  unit?: string;
  digits?: number;
  className?: string;
}> = ({ value, higherIsBetter = true, unit = '', digits = 1, className = '' }) => {
  if (!isFiniteNumber(value)) {
    return <span className={`font-mono text-slate-400 tabular-nums ${className}`}>—</span>;
  }

  const isNeutral = Math.abs(value) < 0.0005;
  const isGood = higherIsBetter ? value > 0 : value < 0;

  const color = isNeutral
    ? 'text-slate-500'
    : isGood
    ? 'text-emerald-600 font-semibold'
    : 'text-rose-600 font-semibold';

  return (
    <span className={`font-mono tabular-nums ${color} ${className}`}>
      {formatDelta(value, digits, unit)}
    </span>
  );
};

export const SeverityBadge: React.FC<{ severity: string }> = ({ severity }) => {
  const s = (severity || 'low').toLowerCase();
  const map: Record<string, string> = {
    critical: 'bg-rose-100 text-rose-800 ring-rose-300',
    high: 'bg-rose-50 text-rose-700 ring-rose-200',
    medium: 'bg-amber-50 text-amber-800 ring-amber-200',
    low: 'bg-slate-100 text-slate-700 ring-slate-200',
  };
  return (
    <span
      className={`inline-flex items-center rounded-md px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ring-1 ring-inset ${
        map[s] ?? map.low
      }`}
    >
      {s}
    </span>
  );
};
