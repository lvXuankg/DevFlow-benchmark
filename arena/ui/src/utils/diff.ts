import type {
  ArchEdge,
  ArchNode,
  ArchitectureDiff,
  ModifiedNodeDiff,
} from '../types/arena';

export interface NormalizedArchDiff {
  hasChanges: boolean;
  addedNodeIds: Set<string>;
  removedNodeIds: Set<string>;
  modifiedNodeIds: Set<string>;
  removedNodes: ArchNode[];
  modifiedMap: Map<string, ModifiedNodeDiff>;
  addedEdgeKeys: Set<string>;
  removedEdgeKeys: Set<string>;
  removedEdges: ArchEdge[];
  counts: {
    addedNodes: number;
    removedNodes: number;
    modifiedNodes: number;
    addedEdges: number;
    removedEdges: number;
  };
}

export function edgeKey(
  edge:
    | {
        id?: string;
        source?: string;
        target?: string;
        label?: string | null;
        condition?: string | null;
      }
    | string
): string {
  if (typeof edge === 'string') return edge;
  if (edge.source && edge.target) {
    const label = edge.label ?? '';
    const condition = edge.condition ?? '';
    if (label || condition) {
      return `${edge.source}->${edge.target}|${label}|${condition}`;
    }
    return `${edge.source}->${edge.target}`;
  }
  return edge.id ?? '';
}

export function normalizeArchDiff(diff: ArchitectureDiff | null | undefined): NormalizedArchDiff {
  const addedNodeIds = new Set<string>();
  const removedNodeIds = new Set<string>();
  const modifiedNodeIds = new Set<string>();
  const removedNodes: ArchNode[] = [];
  const modifiedMap = new Map<string, ModifiedNodeDiff>();
  const addedEdgeKeys = new Set<string>();
  const removedEdgeKeys = new Set<string>();
  const removedEdges: ArchEdge[] = [];

  if (!diff) {
    return {
      hasChanges: false,
      addedNodeIds,
      removedNodeIds,
      modifiedNodeIds,
      removedNodes,
      modifiedMap,
      addedEdgeKeys,
      removedEdgeKeys,
      removedEdges,
      counts: {
        addedNodes: 0,
        removedNodes: 0,
        modifiedNodes: 0,
        addedEdges: 0,
        removedEdges: 0,
      },
    };
  }

  for (const item of diff.added_nodes ?? []) {
    if (typeof item === 'string') {
      addedNodeIds.add(item);
    } else if (item && typeof item.id === 'string') {
      addedNodeIds.add(item.id);
    }
  }

  for (const item of diff.removed_nodes ?? []) {
    if (typeof item === 'string') {
      removedNodeIds.add(item);
      removedNodes.push({
        id: item,
        label: item,
        type: 'removed',
        description: 'Removed from parent architecture',
      });
    } else if (item && typeof item.id === 'string') {
      removedNodeIds.add(item.id);
      removedNodes.push(item);
    }
  }

  for (const item of diff.modified_nodes ?? []) {
    if (typeof item === 'string') {
      modifiedNodeIds.add(item);
      modifiedMap.set(item, { id: item });
    } else if (item && typeof item.id === 'string') {
      modifiedNodeIds.add(item.id);
      modifiedMap.set(item.id, item);
    }
  }

  for (const edge of diff.added_edges ?? []) {
    const k = edgeKey(edge);
    if (k) addedEdgeKeys.add(k);
    if (typeof edge !== 'string' && edge.id && (!edge.source || !edge.target)) {
      addedEdgeKeys.add(edge.id);
    }
  }

  for (const edge of diff.removed_edges ?? []) {
    const k = edgeKey(edge);
    if (k) removedEdgeKeys.add(k);
    if (typeof edge !== 'string') {
      if (edge.id && (!edge.source || !edge.target)) removedEdgeKeys.add(edge.id);
      if (edge.source && edge.target) {
        removedEdges.push(edge);
      }
    } else if (edge.includes('->')) {
      const arrowIdx = edge.indexOf('->');
      const source = edge.slice(0, arrowIdx).trim();
      const rest = edge.slice(arrowIdx + 2);
      const [rawTarget, rawLabel, ...restCond] = rest.split('|');
      const target = (rawTarget ?? '').trim();
      if (source && target) {
        const label = rawLabel ? rawLabel : undefined;
        const condition = restCond.length > 0 ? restCond.join('|') || undefined : undefined;
        removedEdges.push({
          id: edge,
          source,
          target,
          ...(label !== undefined ? { label } : {}),
          ...(condition !== undefined ? { condition } : {}),
        });
      }
    }
  }

  const counts = {
    addedNodes: addedNodeIds.size,
    removedNodes: removedNodeIds.size,
    modifiedNodes: modifiedNodeIds.size,
    addedEdges: (diff.added_edges ?? []).length,
    removedEdges: (diff.removed_edges ?? []).length,
  };

  return {
    hasChanges:
      counts.addedNodes > 0 ||
      counts.removedNodes > 0 ||
      counts.modifiedNodes > 0 ||
      counts.addedEdges > 0 ||
      counts.removedEdges > 0,
    addedNodeIds,
    removedNodeIds,
    modifiedNodeIds,
    removedNodes,
    modifiedMap,
    addedEdgeKeys,
    removedEdgeKeys,
    removedEdges,
    counts,
  };
}

export interface LineDiffRow {
  type: 'equal' | 'removed' | 'added';
  lineA: number | null;
  lineB: number | null;
  text: string;
}

/**
 * Lightweight deterministic LCS line-level diff for comparing system/user prompts.
 */
export function computeLineDiff(textA: string, textB: string): LineDiffRow[] {
  const a = textA ? textA.split(/\r?\n/) : [];
  const b = textB ? textB.split(/\r?\n/) : [];
  const m = a.length;
  const n = b.length;

  // Guard against huge inputs
  if (m * n > 250000) {
    const rows: LineDiffRow[] = [];
    a.forEach((line, idx) =>
      rows.push({ type: 'removed', lineA: idx + 1, lineB: null, text: line })
    );
    b.forEach((line, idx) =>
      rows.push({ type: 'added', lineA: null, lineB: idx + 1, text: line })
    );
    return rows;
  }

  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const result: LineDiffRow[] = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      result.push({ type: 'equal', lineA: i + 1, lineB: j + 1, text: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      result.push({ type: 'removed', lineA: i + 1, lineB: null, text: a[i] });
      i++;
    } else {
      result.push({ type: 'added', lineA: null, lineB: j + 1, text: b[j] });
      j++;
    }
  }
  while (i < m) {
    result.push({ type: 'removed', lineA: i + 1, lineB: null, text: a[i] });
    i++;
  }
  while (j < n) {
    result.push({ type: 'added', lineA: null, lineB: j + 1, text: b[j] });
    j++;
  }
  return result;
}
