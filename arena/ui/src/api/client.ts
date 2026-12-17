import type {
  BenchmarkRun,
  CategoryInfo,
  CompareResponse,
  CreateSubmissionPayload,
  DevErrorsResponse,
  EvolutionNode,
  EvolutionTreeResponse,
  HealthResponse,
  LeaderboardResponse,
  PromoteSubmissionPayload,
  PromoteSubmissionResponse,
  SubmissionDetail,
  TriggerRunPayload,
} from '../types/arena';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');

function buildUrl(path: string, params?: Record<string, string | number | undefined | null>): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const fullPath = `${RAW_BASE}${normalizedPath}`;
  if (!params) return fullPath;
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') {
      search.set(k, String(v));
    }
  }
  const qs = search.toString();
  return qs ? `${fullPath}?${qs}` : fullPath;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail: unknown = null;
    let message = `Request failed (${res.status} ${res.statusText})`;
    try {
      const body = await res.json();
      detail = body;
      if (typeof body?.detail === 'string') {
        message = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        message = body.detail.map((d: { msg?: string }) => d.msg).join('; ');
      } else if (typeof body?.message === 'string') {
        message = body.message;
      }
    } catch {
      const text = await res.text().catch(() => '');
      if (text) message = text.slice(0, 240);
    }
    throw new ApiError(message, res.status, detail);
  }

  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthResponse>(buildUrl('/api/health')),

  getCategories: () => request<CategoryInfo[]>(buildUrl('/api/categories')),

  getLeaderboard: (category: string = 'overall', agent?: string) =>
    request<LeaderboardResponse>(
      buildUrl('/api/leaderboard', {
        category,
        agent: agent && agent !== 'all' ? agent : undefined,
      })
    ),

  getSubmission: (id: string) =>
    request<SubmissionDetail>(buildUrl(`/api/submissions/${encodeURIComponent(id)}`)),

  getDevErrors: (
    id: string,
    filters?: { error_type?: string; severity?: string }
  ) =>
    request<DevErrorsResponse>(
      buildUrl(`/api/submissions/${encodeURIComponent(id)}/dev-errors`, {
        error_type: filters?.error_type,
        severity: filters?.severity,
      })
    ),

  getCompare: (idA: string, idB: string) =>
    request<CompareResponse>(buildUrl('/api/compare', { a: idA, b: idB })),

  getEvolutionTree: (category: string = 'overall', agent?: string) =>
    request<EvolutionTreeResponse>(
      buildUrl('/api/evolution-tree', {
        category,
        agent: agent && agent !== 'all' ? agent : undefined,
      })
    ),

  listAllSubmissionOptions: async (): Promise<EvolutionNode[]> => {
    const tree = await api.getEvolutionTree('overall');
    return tree.nodes ?? [];
  },

  triggerRun: (payload: TriggerRunPayload) =>
    request<BenchmarkRun>(buildUrl('/api/runs'), {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  promoteSubmission: (id: string, payload?: PromoteSubmissionPayload) =>
    request<PromoteSubmissionResponse>(
      buildUrl(`/api/submissions/${encodeURIComponent(id)}/promote`),
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      }
    ),

  createSubmission: (payload: CreateSubmissionPayload) =>
    request<SubmissionDetail>(buildUrl('/api/submissions'), {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
