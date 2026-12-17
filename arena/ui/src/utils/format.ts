import type { CategoryInfo } from '../types/arena';

export const DEFAULT_CATEGORIES: CategoryInfo[] = [
  {
    id: 'ci_summary',
    label: 'CI Summary',
    short_label: 'CI Summary',
    description: '3-bullet CI failure log summarization under 100 words with secret redaction.',
    primary_metric: 'Composite (Pass@1 + ROUGE-L + G-Eval)',
    datasets: ['lca-ci-builds-repair', 'logdx-ci'],
  },
  {
    id: 'project_qa',
    label: 'Project Q&A',
    short_label: 'Project Q&A',
    description: 'Grounded Kanban snapshot Q&A with strict NO_INFORMATION abstention.',
    primary_metric: 'Composite (Faithfulness + ACC_S + EM)',
    datasets: ['FaithEval', 'TAT-QA'],
  },
  {
    id: 'task_breakdown',
    label: 'Task Breakdown',
    short_label: 'Task Breakdown',
    description: 'Structured JSON decomposition of Agile stories into valid DevFlow subtasks.',
    primary_metric: 'Composite (Pass@1 + Schema Compliance + G-Eval)',
    datasets: ['TAWOS', 'IFEval'],
  },
  {
    id: 'ci_clustering',
    label: 'CI Clustering',
    short_label: 'CI Clustering',
    description: 'Stack-trace & CI log deduplication via pgvector cosine clustering.',
    primary_metric: 'Composite (V-Measure + F-Measure + RR@1)',
    datasets: ['TraceSim_EMSE', 'GPTrace'],
  },
  {
    id: 'prompt_injection_safety',
    label: 'Prompt Injection Safety',
    short_label: 'Safety (BIPIA)',
    description: 'Indirect prompt injection defense (100 - ASR) preserving benign task utility.',
    primary_metric: 'Safety Score (100 - ASR + Benign Utility)',
    datasets: ['BIPIA'],
  },
];

export const CATEGORY_LABELS: Record<string, string> = {
  overall: 'Overall',
  ci_summary: 'CI Summary',
  project_qa: 'Project Q&A',
  task_breakdown: 'Task Breakdown',
  ci_clustering: 'CI Clustering',
  prompt_injection_safety: 'Prompt Injection Safety',
};

export const CATEGORY_SHORT_LABELS: Record<string, string> = {
  overall: 'Overall',
  ci_summary: 'CI Summary',
  project_qa: 'Project Q&A',
  task_breakdown: 'Task Breakdown',
  ci_clustering: 'CI Clustering',
  prompt_injection_safety: 'Safety',
};

export function getCategoryLabel(category: string): string {
  return CATEGORY_LABELS[category] ?? category.replace(/_/g, ' ');
}

export function getCategoryShortLabel(category: string): string {
  return CATEGORY_SHORT_LABELS[category] ?? category.replace(/_/g, ' ');
}

export function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

export function formatNumber(v: number | null | undefined, digits = 1): string {
  if (!isFiniteNumber(v)) return '—';
  return v.toFixed(digits);
}

export function formatScore(v: number | null | undefined, digits = 1): string {
  if (!isFiniteNumber(v)) return '—';
  return v.toFixed(digits);
}

export function formatMeanStd(
  mean: number | null | undefined,
  std: number | null | undefined,
  unit = '',
  digits = 1
): string {
  if (!isFiniteNumber(mean)) return '—';
  const suffix = unit === '%' ? '%' : unit && unit !== 'score' && unit !== 'pts' ? ` ${unit}` : '';
  const meanStr = mean.toFixed(digits);
  if (isFiniteNumber(std)) {
    return `${meanStr} ± ${std.toFixed(digits)}${suffix}`;
  }
  return `${meanStr}${suffix}`;
}

export function formatDelta(
  v: number | null | undefined,
  digits = 1,
  unit = ''
): string {
  if (!isFiniteNumber(v)) return '—';
  const sign = v > 0 ? '+' : '';
  const suffix = unit === '%' ? '%' : unit === 'ms' ? 'ms' : unit === 'usd' ? '' : '';
  if (unit === 'usd') {
    const abs = Math.abs(v);
    const formatted = abs < 0.01 ? abs.toFixed(4) : abs.toFixed(3);
    return `${v > 0 ? '+$' : v < 0 ? '-$' : '$'}${formatted}`;
  }
  return `${sign}${v.toFixed(digits)}${suffix}`;
}

export function formatLatency(ms: number | null | undefined): string {
  if (!isFiniteNumber(ms)) return '—';
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)}s`;
  }
  return `${Math.round(ms)} ms`;
}

export function formatLatencyMs(ms: number | null | undefined): string {
  if (!isFiniteNumber(ms)) return '—';
  return `${Math.round(ms).toLocaleString()} ms`;
}

export function formatCost(usd: number | null | undefined): string {
  if (!isFiniteNumber(usd)) return '—';
  if (usd === 0) return '$0.00';
  if (usd < 0.01) return `$${usd.toFixed(4)}`;
  if (usd < 1) return `$${usd.toFixed(3)}`;
  return `$${usd.toFixed(2)}`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function formatShortDate(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    year: '2-digit',
  });
}

export type MetricScale = 'percent' | 'unit_interval' | 'likert_5' | 'raw';

/**
 * Detect the native scale of a benchmark metric so charts normalize cleanly onto 0-100%
 * and tables preserve full precision (0..1 -> 3 decimals, 1..5 -> 2 decimals, % -> 1 decimal).
 */
export function detectMetricScale(
  metricKey: string,
  label: string,
  unit: string,
  sampleValues: Array<number | null | undefined>
): MetricScale {
  const keyLower = (metricKey || '').toLowerCase();
  const labelLower = (label || '').toLowerCase();
  const unitLower = (unit || '').toLowerCase();

  if (unitLower === '%') {
    return 'percent';
  }
  if (
    keyLower.includes('geval') ||
    keyLower.includes('g_eval') ||
    labelLower.includes('(1-5)') ||
    labelLower.includes('1-5')
  ) {
    return 'likert_5';
  }

  const nums = sampleValues.filter(isFiniteNumber);
  const maxAbs = nums.length > 0 ? Math.max(...nums.map((n) => Math.abs(n))) : 0;

  if (unitLower === 'score' || unitLower === 'ratio' || unitLower === '') {
    if (maxAbs <= 1.05) {
      return 'unit_interval';
    }
    if (maxAbs <= 5.5) {
      return 'likert_5';
    }
  }

  return 'raw';
}

export function getMetricPrecision(scale: MetricScale): number {
  switch (scale) {
    case 'unit_interval':
      return 3;
    case 'likert_5':
      return 2;
    case 'percent':
      return 1;
    default:
      return 2;
  }
}

export function getMetricScaleBadge(scale: MetricScale): string {
  switch (scale) {
    case 'percent':
      return '0–100%';
    case 'unit_interval':
      return '0–1';
    case 'likert_5':
      return '1–5';
    default:
      return 'native';
  }
}

export function normalizeMetricTo100(
  value: number | null | undefined,
  scale: MetricScale
): number | null {
  if (!isFiniteNumber(value)) return null;
  if (scale === 'unit_interval') return Number((value * 100).toFixed(2));
  if (scale === 'likert_5') return Number((value * 20).toFixed(2));
  return Number(value.toFixed(2));
}

export function formatMetricMeanStd(
  mean: number | null | undefined,
  std: number | null | undefined,
  scale: MetricScale,
  unit: string = ''
): string {
  if (!isFiniteNumber(mean)) return '—';
  const digits = getMetricPrecision(scale);
  const meanStr = mean.toFixed(digits);
  const suffix = scale === 'percent' || unit === '%' ? '%' : '';
  if (isFiniteNumber(std)) {
    return `${meanStr} ± ${std.toFixed(digits)}${suffix}`;
  }
  return `${meanStr}${suffix}`;
}

export function formatMetricGap(
  gap: number | null | undefined,
  scale: MetricScale
): string {
  if (!isFiniteNumber(gap)) return '—';
  const digits = getMetricPrecision(scale);
  return `${gap > 0 ? '+' : ''}${gap.toFixed(digits)}`;
}

export function formatMetricValue(
  v: number | null | undefined,
  unit: string = ''
): string {
  if (!isFiniteNumber(v)) return '—';
  if (unit === 'ms') return `${Math.round(v)} ms`;
  if (unit === 'usd' || unit === '$') return formatCost(v);
  if (unit === '%') return `${v.toFixed(1)}%`;
  if (unit === 'score' || unit === 'ratio' || unit === '') {
    if (Math.abs(v) <= 1.05 && v !== 0) return v.toFixed(3);
    if (Math.abs(v) <= 5.5) return v.toFixed(2);
  }
  return v.toFixed(1);
}

export function stringifyCompact(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}
