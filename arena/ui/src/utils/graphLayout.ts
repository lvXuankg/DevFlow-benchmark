import type { ArchEdge, ArchNode, ModifiedNodeDiff } from '../types/arena';
import { edgeKey, type NormalizedArchDiff } from './diff';

export type GraphDirection = 'horizontal' | 'vertical';
export type LabelDensity = 'auto' | 'all' | 'hover';
export type NodeDiffStatus = 'normal' | 'added' | 'modified' | 'removed';
export type EdgeDiffStatus = 'normal' | 'added' | 'removed';
export type PortSide = 'left' | 'right' | 'top' | 'bottom';

export interface Point {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface GraphLayoutConstants {
  nodeWidth: number;
  nodeHeight: number;
  labelMaxWidth: number;
  labelMinWidth: number;
  labelPadX: number;
  labelPadY: number;
  labelLineHeight: number;
  labelMaxLines: number;
  nodeClearance: number;
}

export const GRAPH_LAYOUT: GraphLayoutConstants = {
  nodeWidth: 264,
  nodeHeight: 118,
  labelMaxWidth: 184,
  labelMinWidth: 40,
  labelPadX: 24, // 16px (px-2) + 2px border + 6px safety buffer
  labelPadY: 12, // 8px (py-1) + 2px border + 2px subpixel safety buffer
  labelLineHeight: 14,
  labelMaxLines: 2,
  nodeClearance: 14,
};

export interface PositionedNode {
  node: ArchNode;
  layer: number;
  order: number;
  x: number;
  y: number;
  width: number;
  height: number;
  status: NodeDiffStatus;
  modInfo?: ModifiedNodeDiff;
}

export interface StyledEdge {
  key: string;
  edge: ArchEdge;
  status: EdgeDiffStatus;
  isBackEdge: boolean;
  isSkipEdge: boolean;
  laneIndex: number;
}

export interface PortAnchor {
  x: number;
  y: number;
  side: PortSide;
  edgeKey: string;
  nodeId: string;
  kind: 'source' | 'target';
}

export interface PlacedEdgeLabel {
  text: string;
  displayText: string;
  lines: string[];
  truncated: boolean;
  x: number;
  y: number;
  width: number;
  height: number;
  rect: Rect;
  anchorX: number;
  anchorY: number;
  displaced: boolean;
  visibleInAuto: boolean;
  dimmedInAuto: boolean;
}

export interface LayoutEdge {
  se: StyledEdge;
  sourcePort: PortAnchor;
  targetPort: PortAnchor;
  d: string;
  polyline: Point[];
  isOrthogonal: boolean;
  crossingGroupSize: number;
  dash: string | undefined;
  label: PlacedEdgeLabel | null;
}

export interface ComputeGraphLayoutOptions {
  nodes: ArchNode[];
  edges: ArchEdge[];
  direction: GraphDirection;
  diffNorm: NormalizedArchDiff;
  showDiff: boolean;
  showRemoved: boolean;
  labelDensity?: LabelDensity;
}

export interface GraphLayoutResult {
  nodes: PositionedNode[];
  edges: LayoutEdge[];
  portsByNodeId: Record<string, PortAnchor[]>;
  width: number;
  height: number;
  contentBounds: Rect;
  layerCount: number;
  hiddenRemovedNodesCount: number;
  hiddenRemovedEdgesCount: number;
}

const BASE_PAD = 40;
const ARROW_PULLBACK = 2.5;
const GUTTER_EDGE_PAD = 22;
const GUTTER_TRACK_GAP = 18;
const CORNER_RADIUS = 12;
const CORNER_ARC_STEPS = 4;
const BEZIER_SAMPLES = 28;
const LABEL_PADDING = 8;
const ARROW_ZONE_RADIUS = 14;
const H_OUTER_LANE_BASE = 56;
const H_OUTER_LANE_STEP = 58;
const V_OUTER_LANE_BASE = 58;
const V_OUTER_LANE_STEP = 60;

const NARROW_CHARS = new Set(Array.from("iljtfI1.,;:|!()[]'`"));
const SLIM_CHARS = new Set(Array.from('r-/\\'));
const WIDE_LOWER_CHARS = new Set(Array.from('mw'));
const WIDE_UPPER_CHARS = new Set(Array.from('MWOQGD'));
const WIDE_SYMBOL_CHARS = new Set(Array.from('%@'));

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function cmpStr(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function fmt(v: number): string {
  const r = Math.round(v * 100) / 100;
  return r === 0 ? '0' : String(r);
}

function pairKeyOf(source: string, target: string): string {
  return `${source}->${target}`;
}

function estimateCharWidth(ch: string): number {
  if (ch === ' ') return 3.4;
  if (ch === '↻') return 11.0;
  if (ch === '…') return 9.2;
  if (ch === '→' || ch === '←') return 9.8;
  if (NARROW_CHARS.has(ch)) return 4.0;
  if (SLIM_CHARS.has(ch)) return 4.6;
  if (WIDE_LOWER_CHARS.has(ch)) return 9.2;
  if (WIDE_UPPER_CHARS.has(ch)) return 9.8;
  if (WIDE_SYMBOL_CHARS.has(ch)) return 9.0;
  const code = ch.charCodeAt(0);
  if (code >= 97 && code <= 122) return 6.2; // a-z
  if (code >= 65 && code <= 90) return 7.8; // A-Z
  if (code >= 33 && code <= 126) return 6.5; // digits & ASCII punctuation/symbols
  return 10.5; // conservative fallback for non-ASCII glyphs
}

function estimateTextWidth(text: string): number {
  let w = 0;
  for (const ch of text) {
    w += estimateCharWidth(ch);
  }
  return w;
}

function truncateToWidth(text: string, maxInnerWidth: number): string {
  const ellipsis = '…';
  const ellipsisW = estimateCharWidth(ellipsis);
  const chars = Array.from(text.trimEnd());
  let w = 0;
  let end = 0;
  for (let i = 0; i < chars.length; i++) {
    const cw = estimateCharWidth(chars[i]);
    if (w + cw + ellipsisW > maxInnerWidth) break;
    w += cw;
    end = i + 1;
  }
  return end > 0 ? `${chars.slice(0, end).join('').trimEnd()}${ellipsis}` : ellipsis;
}

function splitLongToken(token: string, maxInnerWidth: number): string[] {
  const parts: string[] = [];
  let current = '';
  let currentW = 0;
  for (const ch of token) {
    const cw = estimateCharWidth(ch);
    if (current.length > 0 && currentW + cw > maxInnerWidth) {
      parts.push(current);
      current = ch;
      currentW = cw;
    } else {
      current += ch;
      currentW += cw;
    }
  }
  if (current.length > 0) parts.push(current);
  return parts;
}

export function measureWrappedLabel(
  text: string,
  maxWidth = GRAPH_LAYOUT.labelMaxWidth,
  maxLines = GRAPH_LAYOUT.labelMaxLines
): { lines: string[]; width: number; height: number; truncated: boolean } {
  const trimmed = text.trim().replace(/\s+/g, ' ');
  if (!trimmed || maxLines <= 0) {
    return { lines: [], width: 0, height: 0, truncated: false };
  }

  const innerMaxWidth = Math.max(16, maxWidth - GRAPH_LAYOUT.labelPadX);
  const spaceW = estimateCharWidth(' ');
  const rawWords = trimmed.split(' ');
  const tokens: string[] = [];
  for (const word of rawWords) {
    if (estimateTextWidth(word) > innerMaxWidth) {
      tokens.push(...splitLongToken(word, innerMaxWidth));
    } else {
      tokens.push(word);
    }
  }

  const wrapped: string[] = [];
  let current = '';
  let currentW = 0;

  for (const token of tokens) {
    const tw = estimateTextWidth(token);
    if (current.length === 0) {
      current = token;
      currentW = tw;
    } else if (currentW + spaceW + tw <= innerMaxWidth) {
      current = `${current} ${token}`;
      currentW += spaceW + tw;
    } else {
      wrapped.push(current);
      current = token;
      currentW = tw;
    }
  }
  if (current.length > 0) wrapped.push(current);

  let truncated = false;
  let lines = wrapped;
  if (wrapped.length > maxLines) {
    truncated = true;
    lines = wrapped.slice(0, maxLines);
    lines[maxLines - 1] = truncateToWidth(lines[maxLines - 1], innerMaxWidth);
  }

  // In CSS, when a max-width inline/button element wraps onto multiple lines,
  // its shrink-to-fit box expands to maxWidth (not the longest wrapped line).
  const width =
    lines.length > 1 || truncated
      ? Math.max(GRAPH_LAYOUT.labelMinWidth, Math.ceil(maxWidth))
      : clamp(
          Math.ceil(estimateTextWidth(lines[0]) + GRAPH_LAYOUT.labelPadX),
          GRAPH_LAYOUT.labelMinWidth,
          Math.ceil(maxWidth)
        );
  const height = lines.length * GRAPH_LAYOUT.labelLineHeight + GRAPH_LAYOUT.labelPadY;

  return { lines, width, height, truncated };
}

export function rectsOverlap(a: Rect, b: Rect, padding = 0): boolean {
  return (
    a.x - padding < b.x + b.width &&
    a.x + a.width + padding > b.x &&
    a.y - padding < b.y + b.height &&
    a.y + a.height + padding > b.y
  );
}

export function segmentIntersectsRect(a: Point, b: Point, rect: Rect, padding = 0): boolean {
  const minX = rect.x - padding;
  const maxX = rect.x + rect.width + padding;
  const minY = rect.y - padding;
  const maxY = rect.y + rect.height + padding;
  if (minX > maxX || minY > maxY) return false;

  const dx = b.x - a.x;
  const dy = b.y - a.y;
  let t0 = 0;
  let t1 = 1;

  const checks: Array<[number, number]> = [
    [-dx, a.x - minX],
    [dx, maxX - a.x],
    [-dy, a.y - minY],
    [dy, maxY - a.y],
  ];

  for (const [p, q] of checks) {
    if (p === 0) {
      if (q < 0) return false;
    } else {
      const r = q / p;
      if (p < 0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }

  return t0 <= t1;
}

function outwardNormal(side: PortSide): Point {
  switch (side) {
    case 'left':
      return { x: -1, y: 0 };
    case 'right':
      return { x: 1, y: 0 };
    case 'top':
      return { x: 0, y: -1 };
    case 'bottom':
      return { x: 0, y: 1 };
  }
}

function sampleCubicBezier(p0: Point, p1: Point, p2: Point, p3: Point, steps: number): Point[] {
  const pts: Point[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const mt2 = mt * mt;
    const t2 = t * t;
    pts.push({
      x: mt2 * mt * p0.x + 3 * mt2 * t * p1.x + 3 * mt * t2 * p2.x + t2 * t * p3.x,
      y: mt2 * mt * p0.y + 3 * mt2 * t * p1.y + 3 * mt * t2 * p2.y + t2 * t * p3.y,
    });
  }
  return pts;
}

function simplifyOrthogonalWaypoints(raw: Point[]): Point[] {
  const dedup: Point[] = [];
  for (const pt of raw) {
    const prev = dedup[dedup.length - 1];
    if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) > 0.01) {
      dedup.push({ x: pt.x, y: pt.y });
    }
  }
  if (dedup.length <= 2) return dedup;

  const out: Point[] = [dedup[0]];
  for (let i = 1; i < dedup.length - 1; i++) {
    const prev = out[out.length - 1];
    const curr = dedup[i];
    const next = dedup[i + 1];
    const cross = (curr.x - prev.x) * (next.y - curr.y) - (curr.y - prev.y) * (next.x - curr.x);
    if (Math.abs(cross) > 0.05) {
      out.push(curr);
    }
  }
  out.push(dedup[dedup.length - 1]);
  return out;
}

function buildRoundedOrthogonal(waypoints: Point[]): { d: string; polyline: Point[] } {
  const pts = simplifyOrthogonalWaypoints(waypoints);
  if (pts.length === 0) return { d: '', polyline: [] };
  if (pts.length === 1) {
    return { d: `M ${fmt(pts[0].x)} ${fmt(pts[0].y)}`, polyline: [{ ...pts[0] }] };
  }

  const cmds: string[] = [`M ${fmt(pts[0].x)} ${fmt(pts[0].y)}`];
  const polyline: Point[] = [{ ...pts[0] }];

  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const next = pts[i + 1];

    const v1x = curr.x - prev.x;
    const v1y = curr.y - prev.y;
    const len1 = Math.hypot(v1x, v1y);
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const len2 = Math.hypot(v2x, v2y);

    const r = Math.min(CORNER_RADIUS, 0.45 * len1, 0.45 * len2);
    if (r <= 0.25 || len1 <= 0.01 || len2 <= 0.01) {
      cmds.push(`L ${fmt(curr.x)} ${fmt(curr.y)}`);
      polyline.push({ ...curr });
      continue;
    }

    const pStart: Point = {
      x: curr.x - (v1x / len1) * r,
      y: curr.y - (v1y / len1) * r,
    };
    const pEnd: Point = {
      x: curr.x + (v2x / len2) * r,
      y: curr.y + (v2y / len2) * r,
    };

    cmds.push(`L ${fmt(pStart.x)} ${fmt(pStart.y)}`);
    cmds.push(`Q ${fmt(curr.x)} ${fmt(curr.y)}, ${fmt(pEnd.x)} ${fmt(pEnd.y)}`);
    polyline.push(pStart);

    for (let s = 1; s <= CORNER_ARC_STEPS; s++) {
      const t = s / CORNER_ARC_STEPS;
      const mt = 1 - t;
      polyline.push({
        x: mt * mt * pStart.x + 2 * mt * t * curr.x + t * t * pEnd.x,
        y: mt * mt * pStart.y + 2 * mt * t * curr.y + t * t * pEnd.y,
      });
    }
  }

  const last = pts[pts.length - 1];
  cmds.push(`L ${fmt(last.x)} ${fmt(last.y)}`);
  polyline.push({ ...last });

  return { d: cmds.join(' '), polyline };
}

function buildCubicPath(p0: Point, p1: Point, p2: Point, p3: Point): string {
  return `M ${fmt(p0.x)} ${fmt(p0.y)} C ${fmt(p1.x)} ${fmt(p1.y)}, ${fmt(p2.x)} ${fmt(p2.y)}, ${fmt(p3.x)} ${fmt(p3.y)}`;
}

interface PolylineSample {
  x: number;
  y: number;
  nx: number;
  ny: number;
}

function computePolylineCumLengths(poly: Point[]): number[] {
  const cum = [0];
  for (let i = 1; i < poly.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(poly[i].x - poly[i - 1].x, poly[i].y - poly[i - 1].y));
  }
  return cum;
}

function samplePolylineAt(poly: Point[], cum: number[], t: number): PolylineSample {
  if (poly.length === 0) return { x: 0, y: 0, nx: 0, ny: -1 };
  if (poly.length === 1) return { x: poly[0].x, y: poly[0].y, nx: 0, ny: -1 };
  const total = cum[cum.length - 1];
  if (total <= 1e-6) return { x: poly[0].x, y: poly[0].y, nx: 0, ny: -1 };

  const target = clamp(t, 0, 1) * total;
  let lo = 0;
  let hi = cum.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (cum[mid] <= target) lo = mid;
    else hi = mid - 1;
  }

  const segLen = cum[lo + 1] - cum[lo];
  const localT = segLen > 1e-6 ? (target - cum[lo]) / segLen : 0;
  const a = poly[lo];
  const b = poly[lo + 1];
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const inv = segLen > 1e-6 ? 1 / segLen : 0;

  return {
    x: a.x + dx * localT,
    y: a.y + dy * localT,
    nx: -dy * inv,
    ny: dx * inv,
  };
}

function nearestPointOnPolyline(
  poly: Point[],
  px: number,
  py: number
): { x: number; y: number; dist: number } {
  if (poly.length === 0) return { x: px, y: py, dist: 0 };
  let bestX = poly[0].x;
  let bestY = poly[0].y;
  let bestD2 = (px - bestX) * (px - bestX) + (py - bestY) * (py - bestY);

  for (let i = 1; i < poly.length; i++) {
    const a = poly[i - 1];
    const b = poly[i];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    const t = len2 > 1e-9 ? clamp(((px - a.x) * dx + (py - a.y) * dy) / len2, 0, 1) : 0;
    const qx = a.x + dx * t;
    const qy = a.y + dy * t;
    const d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestX = qx;
      bestY = qy;
    }
  }

  return { x: bestX, y: bestY, dist: Math.sqrt(bestD2) };
}

function polylineBounds(poly: Point[]): Rect {
  if (poly.length === 0) return { x: 0, y: 0, width: 0, height: 0 };
  let minX = poly[0].x;
  let minY = poly[0].y;
  let maxX = poly[0].x;
  let maxY = poly[0].y;
  for (let i = 1; i < poly.length; i++) {
    const p = poly[i];
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

function assignPackedLanes(
  edges: StyledEdge[],
  layerMap: Map<string, number>,
  kind: 'skip' | 'back'
): number {
  const items = edges.map((se) => {
    const s = layerMap.get(se.edge.source) ?? 0;
    const t = layerMap.get(se.edge.target) ?? 0;
    return {
      se,
      lo: Math.min(s, t),
      hi: Math.max(s, t),
      span: Math.abs(t - s),
    };
  });

  // Shorter spans on inner lanes (closer to the graph), active before removed on ties.
  items.sort((a, b) => {
    if (a.span !== b.span) return a.span - b.span;
    if (a.lo !== b.lo) return a.lo - b.lo;
    const ar = a.se.status === 'removed' ? 1 : 0;
    const br = b.se.status === 'removed' ? 1 : 0;
    if (ar !== br) return ar - br;
    return cmpStr(a.se.key, b.se.key);
  });

  const lanes: Array<Array<{ lo: number; hi: number }>> = [];
  for (const item of items) {
    let chosen = -1;
    for (let l = 0; l < lanes.length; l++) {
      // Keep at least one untouched layer strictly between packed intervals
      // so adjacent gutter drops and labels cannot collide on the same lane.
      const fits = lanes[l].every(
        (occ) => item.hi + 2 <= occ.lo || occ.hi + 2 <= item.lo
      );
      if (fits) {
        chosen = l;
        break;
      }
    }
    if (chosen === -1) {
      chosen = lanes.length;
      lanes.push([]);
    }
    lanes[chosen].push({ lo: item.lo, hi: item.hi });
    item.se.laneIndex = chosen;
    void kind;
  }

  return lanes.length;
}

interface LabelMeasurement {
  text: string;
  displayText: string;
  lines: string[];
  width: number;
  height: number;
  truncated: boolean;
}

interface RoutingPlan {
  se: StyledEdge;
  isOrthogonal: boolean;
  srcSide: PortSide;
  dstSide: PortSide;
  srcGutter: number | null; // gutter index in [-1, maxLayer]
  dstGutter: number | null;
  srcGutterCoord: number | null;
  dstGutterCoord: number | null;
  srcPort: PortAnchor;
  dstPort: PortAnchor;
  laneCoord: number;
  labelInfo: LabelMeasurement | null;
  crossingGroupSize: number;
  prefT: number;
  prefNormalOffset: number;
}

interface GutterEntry {
  edgeIdx: number;
  kind: 'source' | 'target';
  nodeId: string;
  isSkip: boolean;
  laneIndex: number;
  edgeKey: string;
}

interface GutterBucket {
  fromLowP: GutterEntry[]; // attached to layer g's high-P side (right in H, bottom in V)
  fromHighP: GutterEntry[]; // attached to layer g+1's low-P side (left in H, top in V)
}

interface PortRequest {
  edgeIdx: number;
  kind: 'source' | 'target';
  side: PortSide;
  nodeId: string;
  sortKey: number;
  isRemoved: boolean;
  edgeKey: string;
}

interface IntermediateEdge {
  plan: RoutingPlan;
  dash: string | undefined;
  cubic: [Point, Point, Point, Point] | null;
  waypoints: Point[] | null;
  laneSegA: Point | null;
  laneSegB: Point | null;
  polyline: Point[];
  cumLengths: number[];
  bounds: Rect;
  label: PlacedEdgeLabel | null;
}

function getOrCreateGutter(map: Map<number, GutterBucket>, g: number): GutterBucket {
  let bucket = map.get(g);
  if (!bucket) {
    bucket = { fromLowP: [], fromHighP: [] };
    map.set(g, bucket);
  }
  return bucket;
}

export function computeGraphLayout(options: ComputeGraphLayoutOptions): GraphLayoutResult {
  const { nodes, edges, direction, diffNorm, showDiff, showRemoved } = options;
  const isHoriz = direction === 'horizontal';
  const nodeW = GRAPH_LAYOUT.nodeWidth;
  const nodeH = GRAPH_LAYOUT.nodeHeight;
  const nodeClearance = GRAPH_LAYOUT.nodeClearance;
  const includeRemoved = showDiff && showRemoved;

  // 1. Collect active and (optional) removed nodes
  const activeNodeIds = new Set<string>();
  const fullNodeMap = new Map<string, ArchNode>();
  const nodeMap = new Map<string, ArchNode>();
  const orderedIds: string[] = [];

  for (const n of nodes) {
    if (!fullNodeMap.has(n.id)) {
      activeNodeIds.add(n.id);
      fullNodeMap.set(n.id, n);
      nodeMap.set(n.id, n);
      orderedIds.push(n.id);
    }
  }

  let hiddenRemovedNodesCount = 0;
  if (showDiff) {
    for (const rn of diffNorm.removedNodes) {
      if (!fullNodeMap.has(rn.id)) {
        fullNodeMap.set(rn.id, rn);
        if (includeRemoved) {
          nodeMap.set(rn.id, rn);
          orderedIds.push(rn.id);
        } else {
          hiddenRemovedNodesCount++;
        }
      }
    }
  }

  // 2. Collect edges with globally unique keys (preserving parallel edges)
  const hasUnlabeledActivePair = new Set<string>();
  for (const e of edges) {
    if (!nodeMap.has(e.source) || !nodeMap.has(e.target)) continue;
    if (!(e.label ?? '') && !(e.condition ?? '')) {
      hasUnlabeledActivePair.add(pairKeyOf(e.source, e.target));
    }
  }

  const usedKeys = new Set<string>();
  const allocUniqueKey = (base: string): string => {
    const clean = base || 'edge';
    if (!usedKeys.has(clean)) {
      usedKeys.add(clean);
      return clean;
    }
    let suffix = 2;
    while (usedKeys.has(`${clean}#${suffix}`)) suffix++;
    const unique = `${clean}#${suffix}`;
    usedKeys.add(unique);
    return unique;
  };

  const mergedEdges: StyledEdge[] = [];
  const seenActiveEdgeKeys = new Set<string>();

  for (const e of edges) {
    if (!nodeMap.has(e.source) || !nodeMap.has(e.target)) continue;
    const k = edgeKey(e);
    const pk = pairKeyOf(e.source, e.target);
    seenActiveEdgeKeys.add(k);

    const isAdded =
      showDiff &&
      (diffNorm.addedEdgeKeys.has(k) ||
        (diffNorm.addedEdgeKeys.has(pk) && (!hasUnlabeledActivePair.has(pk) || k === pk)) ||
        (e.id ? diffNorm.addedEdgeKeys.has(e.id) : false));

    mergedEdges.push({
      key: allocUniqueKey(e.id || k),
      edge: e,
      status: isAdded ? 'added' : 'normal',
      isBackEdge: false,
      isSkipEdge: false,
      laneIndex: 0,
    });
  }

  let hiddenRemovedEdgesCount = 0;
  const seenRemovedEdgeKeys = new Set<string>();
  if (showDiff) {
    for (const re of diffNorm.removedEdges) {
      if (!fullNodeMap.has(re.source) || !fullNodeMap.has(re.target)) continue;
      const k = edgeKey(re);
      if (seenActiveEdgeKeys.has(k) || seenRemovedEdgeKeys.has(k)) continue;
      seenRemovedEdgeKeys.add(k);

      if (includeRemoved && nodeMap.has(re.source) && nodeMap.has(re.target)) {
        mergedEdges.push({
          key: allocUniqueKey(`removed-${re.id || k}`),
          edge: re,
          status: 'removed',
          isBackEdge: false,
          isSkipEdge: false,
          laneIndex: 0,
        });
      } else {
        hiddenRemovedEdgesCount++;
      }
    }
  }

  if (orderedIds.length === 0) {
    return {
      nodes: [],
      edges: [],
      portsByNodeId: {},
      width: 0,
      height: 0,
      contentBounds: { x: 0, y: 0, width: 0, height: 0 },
      layerCount: 0,
      hiddenRemovedNodesCount,
      hiddenRemovedEdgesCount,
    };
  }

  const indexOf = new Map<string, number>();
  orderedIds.forEach((id, i) => indexOf.set(id, i));

  // 3. Deterministic cycle-breaking (active edges first so removed ghosts cannot distort active DAG)
  const forwardAdj = new Map<string, string[]>();
  const forwardInAdj = new Map<string, string[]>();
  const inDegree = new Map<string, number>();
  for (const id of orderedIds) {
    forwardAdj.set(id, []);
    forwardInAdj.set(id, []);
    inDegree.set(id, 0);
  }

  const isCycleCreating = (src: string, dst: string): boolean => {
    if (src === dst) return true;
    const visited = new Set<string>([dst]);
    const queue = [dst];
    let head = 0;
    while (head < queue.length) {
      const curr = queue[head++];
      if (curr === src) return true;
      for (const nxt of forwardAdj.get(curr) ?? []) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          queue.push(nxt);
        }
      }
    }
    return false;
  };

  const edgesForCyclePass = [
    ...mergedEdges.filter((se) => se.status !== 'removed'),
    ...mergedEdges.filter((se) => se.status === 'removed'),
  ];

  const isRetryHinted = (e: ArchEdge): boolean => {
    const hint = `${e.label ?? ''} ${e.condition ?? ''}`.toLowerCase();
    return hint.includes('retry') || hint.includes('loop') || hint.includes('invalid');
  };

  for (const se of edgesForCyclePass) {
    const { source, target } = se.edge;
    const srcIdx = indexOf.get(source) ?? 0;
    const dstIdx = indexOf.get(target) ?? 0;
    const looksLikeRetryLoop = isRetryHinted(se.edge) && dstIdx <= srcIdx;

    if (looksLikeRetryLoop || isCycleCreating(source, target)) {
      se.isBackEdge = true;
    } else {
      forwardAdj.get(source)!.push(target);
      forwardInAdj.get(target)!.push(source);
      inDegree.set(target, (inDegree.get(target) ?? 0) + 1);
    }
  }

  // Kahn's topological sort + longest-path layering
  const layerMap = new Map<string, number>();
  const kahnIn = new Map<string, number>(inDegree);
  const queue: string[] = [];
  for (const id of orderedIds) {
    if ((kahnIn.get(id) ?? 0) === 0) {
      queue.push(id);
      layerMap.set(id, 0);
    }
  }

  let qHead = 0;
  while (qHead < queue.length) {
    const u = queue[qHead++];
    const uLayer = layerMap.get(u) ?? 0;
    for (const v of forwardAdj.get(u) ?? []) {
      const nextLayer = Math.max(layerMap.get(v) ?? 0, uLayer + 1);
      layerMap.set(v, nextLayer);
      const deg = (kahnIn.get(v) ?? 1) - 1;
      kahnIn.set(v, deg);
      if (deg === 0) {
        queue.push(v);
      }
    }
  }

  for (const id of orderedIds) {
    if (!layerMap.has(id)) layerMap.set(id, 0);
  }

  // Place disconnected/source-only removed nodes near their neighbors instead of stranding at layer 0
  if (includeRemoved) {
    for (const id of orderedIds) {
      if (activeNodeIds.has(id)) continue;
      const fwdIn = forwardInAdj.get(id)?.length ?? 0;
      const fwdOut = forwardAdj.get(id)?.length ?? 0;
      if (fwdIn === 0 && fwdOut > 0) {
        const minOut = Math.min(
          ...(forwardAdj.get(id) ?? []).map((v) => layerMap.get(v) ?? 0)
        );
        if (Number.isFinite(minOut) && minOut > 0) {
          layerMap.set(id, minOut - 1);
        }
      } else if (fwdIn === 0 && fwdOut === 0) {
        const inNeighbors: number[] = [];
        const outNeighbors: number[] = [];
        let hasRetryOut = false;
        for (const se of mergedEdges) {
          if (se.edge.target === id && se.edge.source !== id) {
            inNeighbors.push(layerMap.get(se.edge.source) ?? 0);
          } else if (se.edge.source === id && se.edge.target !== id) {
            outNeighbors.push(layerMap.get(se.edge.target) ?? 0);
            if (isRetryHinted(se.edge)) hasRetryOut = true;
          }
        }
        if (inNeighbors.length > 0) {
          layerMap.set(id, Math.max(...inNeighbors) + 1);
        } else if (outNeighbors.length > 0) {
          layerMap.set(
            id,
            hasRetryOut ? Math.max(...outNeighbors) + 1 : Math.max(0, Math.min(...outNeighbors) - 1)
          );
        }
      }
    }
  }

  // Classify edges and pack outer skip/back lanes
  const skipEdges: StyledEdge[] = [];
  const backEdges: StyledEdge[] = [];
  for (const se of mergedEdges) {
    const sLayer = layerMap.get(se.edge.source) ?? 0;
    const tLayer = layerMap.get(se.edge.target) ?? 0;
    if (sLayer >= tLayer) {
      se.isBackEdge = true;
      se.isSkipEdge = false;
      backEdges.push(se);
    } else if (tLayer - sLayer > 1) {
      se.isBackEdge = false;
      se.isSkipEdge = true;
      skipEdges.push(se);
    } else {
      se.isBackEdge = false;
      se.isSkipEdge = false;
      se.laneIndex = 0;
    }
  }

  const skipLaneCount = assignPackedLanes(skipEdges, layerMap, 'skip');
  const backLaneCount = assignPackedLanes(backEdges, layerMap, 'back');

  // 4. Crossing reduction (6-sweep weighted barycenter with deterministic tie-breaking)
  let maxLayer = 0;
  for (const id of orderedIds) {
    const l = layerMap.get(id) ?? 0;
    if (l > maxLayer) maxLayer = l;
  }

  const layers: string[][] = Array.from({ length: maxLayer + 1 }, () => []);
  for (const id of orderedIds) {
    layers[layerMap.get(id) ?? 0].push(id);
  }

  // Side affinity tie-breaker among equal-barycenter nodes:
  // skip-connected active nodes float toward the skip side (-1);
  // back-connected active nodes sink toward the back side (+1).
  const activeSkipCount = new Map<string, number>();
  const activeBackCount = new Map<string, number>();
  for (const se of mergedEdges) {
    if (se.status === 'removed') continue;
    if (se.isSkipEdge) {
      activeSkipCount.set(se.edge.source, (activeSkipCount.get(se.edge.source) ?? 0) + 1);
    } else if (se.isBackEdge && se.edge.source !== se.edge.target) {
      activeBackCount.set(se.edge.source, (activeBackCount.get(se.edge.source) ?? 0) + 1);
    }
  }

  const isRemovedNode = (id: string): boolean => showDiff && diffNorm.removedNodeIds.has(id);

  const sideAffinity = (id: string): number => {
    const back = (activeBackCount.get(id) ?? 0) > 0 ? 1 : 0;
    const skip = (activeSkipCount.get(id) ?? 0) > 0 ? 1 : 0;
    return back - skip;
  };

  const tieBreakNodes = (a: string, b: string): number => {
    const ar = isRemovedNode(a) ? 1 : 0;
    const br = isRemovedNode(b) ? 1 : 0;
    if (ar !== br) return ar - br;
    const aff = sideAffinity(a) - sideAffinity(b);
    if (aff !== 0) return aff;
    const ia = indexOf.get(a) ?? 0;
    const ib = indexOf.get(b) ?? 0;
    if (ia !== ib) return ia - ib;
    return cmpStr(a, b);
  };

  for (const list of layers) {
    list.sort(tieBreakNodes);
  }

  const adjNeighborsPrev = new Map<string, Array<{ id: string; weight: number }>>();
  const adjNeighborsNext = new Map<string, Array<{ id: string; weight: number }>>();
  for (const se of mergedEdges) {
    if (se.isBackEdge || se.isSkipEdge) continue;
    const w = se.status === 'removed' ? 0.35 : 1.0;
    const s = se.edge.source;
    const t = se.edge.target;
    const nextList = adjNeighborsNext.get(s) ?? [];
    nextList.push({ id: t, weight: w });
    adjNeighborsNext.set(s, nextList);
    const prevList = adjNeighborsPrev.get(t) ?? [];
    prevList.push({ id: s, weight: w });
    adjNeighborsPrev.set(t, prevList);
  }

  const orderMap = new Map<string, number>();
  const refreshOrderMap = (): void => {
    for (const list of layers) {
      for (let i = 0; i < list.length; i++) {
        orderMap.set(list[i], i);
      }
    }
  };
  refreshOrderMap();

  const sweepLayer = (layerIdx: number, refLayerIdx: number, usePrev: boolean): void => {
    const list = layers[layerIdx];
    const refList = layers[refLayerIdx];
    if (list.length <= 1 || refList.length === 0) return;

    const refDenom = Math.max(1, refList.length - 1);
    const curDenom = Math.max(1, list.length - 1);
    const bary = new Map<string, number>();

    for (const id of list) {
      const nbrs = (usePrev ? adjNeighborsPrev.get(id) : adjNeighborsNext.get(id)) ?? [];
      let sum = 0;
      let wSum = 0;
      for (const n of nbrs) {
        const ord = orderMap.get(n.id);
        if (ord !== undefined) {
          const norm = refList.length === 1 ? 0.5 : ord / refDenom;
          sum += norm * n.weight;
          wSum += n.weight;
        }
      }
      if (wSum > 0) {
        bary.set(id, sum / wSum);
      } else {
        bary.set(id, (orderMap.get(id) ?? 0) / curDenom);
      }
    }

    list.sort((a, b) => {
      const ba = bary.get(a) ?? 0.5;
      const bb = bary.get(b) ?? 0.5;
      if (Math.abs(ba - bb) > 1e-6) return ba - bb;
      return tieBreakNodes(a, b);
    });

    for (let i = 0; i < list.length; i++) {
      orderMap.set(list[i], i);
    }
  };

  for (let pass = 0; pass < 3; pass++) {
    for (let l = 1; l <= maxLayer; l++) sweepLayer(l, l - 1, true);
    for (let l = maxLayer - 1; l >= 0; l--) sweepLayer(l, l + 1, false);
  }

  // 5. Preliminary routing plan (sides + gutter reservations + label metrics)
  const lowPSide: PortSide = isHoriz ? 'left' : 'top';
  const highPSide: PortSide = isHoriz ? 'right' : 'bottom';
  const lowSSide: PortSide = isHoriz ? 'top' : 'left';
  const highSSide: PortSide = isHoriz ? 'bottom' : 'right';

  const gutters = new Map<number, GutterBucket>();
  const plans: RoutingPlan[] = [];

  const isClearOnLowS = (nodeId: string): boolean => (orderMap.get(nodeId) ?? 0) === 0;
  const isClearOnHighS = (nodeId: string): boolean => {
    const l = layerMap.get(nodeId) ?? 0;
    return (orderMap.get(nodeId) ?? 0) === layers[l].length - 1;
  };

  for (let idx = 0; idx < mergedEdges.length; idx++) {
    const se = mergedEdges[idx];
    const sLayer = layerMap.get(se.edge.source) ?? 0;
    const tLayer = layerMap.get(se.edge.target) ?? 0;
    const isOrthogonal = se.isBackEdge || se.isSkipEdge;

    const rawText = (se.edge.label || se.edge.condition || '').trim();
    let labelInfo: LabelMeasurement | null = null;
    if (rawText.length > 0) {
      const displayText = se.isBackEdge ? `↻ ${rawText}` : rawText;
      const m = measureWrappedLabel(displayText);
      labelInfo = { text: rawText, displayText, ...m };
    }

    let srcSide: PortSide = highPSide;
    let dstSide: PortSide = lowPSide;
    let srcGutter: number | null = null;
    let dstGutter: number | null = null;

    if (isOrthogonal) {
      const isSkip = se.isSkipEdge;
      const outerSide = isSkip ? lowSSide : highSSide;
      const isClear = isSkip ? isClearOnLowS : isClearOnHighS;
      const isSelfLoop = se.edge.source === se.edge.target;

      if (isSelfLoop) {
        if (isClear(se.edge.source)) {
          srcSide = outerSide;
          dstSide = outerSide;
        } else {
          // Exit high-P into gutter sLayer, loop outside, return via gutter sLayer - 1 into low-P
          srcSide = highPSide;
          srcGutter = sLayer;
          dstSide = lowPSide;
          dstGutter = sLayer - 1;
        }
      } else if (isSkip) {
        if (isClear(se.edge.source)) {
          srcSide = outerSide;
        } else {
          srcSide = highPSide;
          srcGutter = sLayer;
        }
        if (isClear(se.edge.target)) {
          dstSide = outerSide;
        } else {
          dstSide = lowPSide;
          dstGutter = tLayer - 1;
        }
      } else {
        // Back-edge or same-layer edge: exit bottom/right if clear, else high-P (dataflow output)
        // and enter bottom/right if clear, else low-P (dataflow input).
        if (isClear(se.edge.source)) {
          srcSide = outerSide;
        } else {
          srcSide = highPSide;
          srcGutter = sLayer;
        }
        if (isClear(se.edge.target)) {
          dstSide = outerSide;
        } else {
          dstSide = lowPSide;
          dstGutter = tLayer - 1;
        }
      }

      if (srcGutter !== null) {
        const b = getOrCreateGutter(gutters, srcGutter);
        const entry: GutterEntry = {
          edgeIdx: idx,
          kind: 'source',
          nodeId: se.edge.source,
          isSkip,
          laneIndex: se.laneIndex,
          edgeKey: se.key,
        };
        if (srcSide === highPSide) b.fromLowP.push(entry);
        else b.fromHighP.push(entry);
      }

      if (dstGutter !== null) {
        const b = getOrCreateGutter(gutters, dstGutter);
        const entry: GutterEntry = {
          edgeIdx: idx,
          kind: 'target',
          nodeId: se.edge.target,
          isSkip,
          laneIndex: se.laneIndex,
          edgeKey: se.key,
        };
        if (dstSide === highPSide) b.fromLowP.push(entry);
        else b.fromHighP.push(entry);
      }
    }

    plans.push({
      se,
      isOrthogonal,
      srcSide,
      dstSide,
      srcGutter,
      dstGutter,
      srcGutterCoord: null,
      dstGutterCoord: null,
      srcPort: { x: 0, y: 0, side: srcSide, edgeKey: se.key, nodeId: se.edge.source, kind: 'source' },
      dstPort: { x: 0, y: 0, side: dstSide, edgeKey: se.key, nodeId: se.edge.target, kind: 'target' },
      laneCoord: 0,
      labelInfo,
      crossingGroupSize: 1,
      prefT: 0.5,
      prefNormalOffset: 0,
    });
  }

  // Analyze adjacent edges per gap (crossings, parallel pairs, max label dimensions)
  const gapAdjIndices: number[][] = Array.from({ length: maxLayer }, () => []);
  for (let i = 0; i < plans.length; i++) {
    const p = plans[i];
    if (!p.isOrthogonal) {
      const g = layerMap.get(p.se.edge.source) ?? 0;
      if (g >= 0 && g < maxLayer) gapAdjIndices[g].push(i);
    }
  }

  const gapSizes: number[] = new Array<number>(maxLayer).fill(0);
  let globalMaxParallel = 1;
  let globalMaxLabeledInGap = 0;
  let maxNodesInLayer = 1;
  for (const list of layers) {
    if (list.length > maxNodesInLayer) maxNodesInLayer = list.length;
  }

  for (let g = 0; g < maxLayer; g++) {
    const idxs = gapAdjIndices[g];
    let maxLW = 0;
    let maxLH = 0;
    let labeledCount = 0;
    const parallelGroups = new Map<string, number[]>();

    for (const i of idxs) {
      const p = plans[i];
      if (p.labelInfo) {
        labeledCount++;
        if (p.labelInfo.width > maxLW) maxLW = p.labelInfo.width;
        if (p.labelInfo.height > maxLH) maxLH = p.labelInfo.height;
      }
      const pk = pairKeyOf(p.se.edge.source, p.se.edge.target);
      const grp = parallelGroups.get(pk) ?? [];
      grp.push(i);
      parallelGroups.set(pk, grp);
    }

    let parallelMax = 1;
    for (const grp of parallelGroups.values()) {
      if (grp.length > parallelMax) parallelMax = grp.length;
      if (grp.length >= 2) {
        grp.sort((a, b) => {
          const ar = plans[a].se.status === 'removed' ? 1 : 0;
          const br = plans[b].se.status === 'removed' ? 1 : 0;
          if (ar !== br) return ar - br;
          return cmpStr(plans[a].se.key, plans[b].se.key);
        });
        for (let k = 0; k < grp.length; k++) {
          const plan = plans[grp[k]];
          plan.crossingGroupSize = Math.max(plan.crossingGroupSize, grp.length);
          if (isHoriz) {
            plan.prefT = grp.length === 2 ? (k === 0 ? 0.44 : 0.56) : 0.34 + (0.32 * k) / (grp.length - 1);
            plan.prefNormalOffset = (k - (grp.length - 1) / 2) * 28;
          } else {
            plan.prefT = grp.length === 2 ? (k === 0 ? 0.34 : 0.66) : 0.24 + (0.52 * k) / (grp.length - 1);
            plan.prefNormalOffset = 0;
          }
        }
      }
    }

    // Crossing pairs in gap g (strict endpoint-order inversion)
    let crossPairs = 0;
    const crossAdj = new Map<number, Set<number>>();
    for (let a = 0; a < idxs.length; a++) {
      for (let b = a + 1; b < idxs.length; b++) {
        const ia = idxs[a];
        const ib = idxs[b];
        const pa = plans[ia].se.edge;
        const pb = plans[ib].se.edge;
        const sa = orderMap.get(pa.source) ?? 0;
        const ta = orderMap.get(pa.target) ?? 0;
        const sb = orderMap.get(pb.source) ?? 0;
        const tb = orderMap.get(pb.target) ?? 0;
        if ((sa - sb) * (ta - tb) < 0) {
          crossPairs++;
          if (!crossAdj.has(ia)) crossAdj.set(ia, new Set());
          if (!crossAdj.has(ib)) crossAdj.set(ib, new Set());
          crossAdj.get(ia)!.add(ib);
          crossAdj.get(ib)!.add(ia);
        }
      }
    }

    // Stagger preferred t across each connected crossing component
    const visitedCross = new Set<number>();
    for (const startIdx of crossAdj.keys()) {
      if (visitedCross.has(startIdx)) continue;
      const comp: number[] = [];
      const stack = [startIdx];
      visitedCross.add(startIdx);
      while (stack.length > 0) {
        const cur = stack.pop()!;
        comp.push(cur);
        for (const nxt of crossAdj.get(cur) ?? []) {
          if (!visitedCross.has(nxt)) {
            visitedCross.add(nxt);
            stack.push(nxt);
          }
        }
      }
      comp.sort((a, b) => {
        const sa = orderMap.get(plans[a].se.edge.source) ?? 0;
        const sb = orderMap.get(plans[b].se.edge.source) ?? 0;
        if (sa !== sb) return sa - sb;
        const ta = orderMap.get(plans[a].se.edge.target) ?? 0;
        const tb = orderMap.get(plans[b].se.edge.target) ?? 0;
        if (ta !== tb) return ta - tb;
        const ar = plans[a].se.status === 'removed' ? 1 : 0;
        const br = plans[b].se.status === 'removed' ? 1 : 0;
        if (ar !== br) return ar - br;
        return cmpStr(plans[a].se.key, plans[b].se.key);
      });
      const n = comp.length;
      for (let k = 0; k < n; k++) {
        const plan = plans[comp[k]];
        const degreeGroup = (crossAdj.get(comp[k])?.size ?? 0) + 1;
        plan.crossingGroupSize = Math.max(plan.crossingGroupSize, degreeGroup);
        if (n === 2) {
          plan.prefT = k === 0 ? 0.30 : 0.70;
        } else if (n === 3) {
          plan.prefT = k === 0 ? 0.24 : k === 1 ? 0.50 : 0.76;
        } else {
          plan.prefT = 0.22 + (0.56 * k) / (n - 1);
        }
      }
    }

    if (parallelMax > globalMaxParallel) globalMaxParallel = parallelMax;
    if (labeledCount > globalMaxLabeledInGap) globalMaxLabeledInGap = labeledCount;

    const bucket = gutters.get(g);
    const lowCount = bucket?.fromLowP.length ?? 0;
    const highCount = bucket?.fromHighP.length ?? 0;
    const gutterSpan =
      (lowCount > 0 ? GUTTER_EDGE_PAD + (lowCount - 1) * GUTTER_TRACK_GAP + 14 : 0) +
      (highCount > 0 ? GUTTER_EDGE_PAD + (highCount - 1) * GUTTER_TRACK_GAP + 14 : 0);

    if (isHoriz) {
      const labelNeed = maxLW > 0 ? maxLW + 2 * nodeClearance + 20 : 120;
      const crossBonus = crossPairs > 0 ? Math.min(90, 28 + crossPairs * 18) : 0;
      const parallelBonus = parallelMax >= 2 ? 32 * (parallelMax - 1) : 0;
      const coreGap = clamp(Math.max(148, labelNeed + crossBonus + parallelBonus), 148, 340);
      const extra =
        gutterSpan +
        (crossPairs >= 2 ? 30 : 0) +
        (parallelMax >= 3 ? 28 : 0) +
        (gutterSpan > 0 && maxLW > 0 ? Math.max(0, maxLW + 24 - coreGap) : 0);
      gapSizes[g] = coreGap + extra;
    } else {
      const labelNeed = maxLH > 0 ? maxLH + 2 * nodeClearance + 28 : 96;
      const crossBonus = crossPairs > 0 ? Math.min(72, 24 + crossPairs * 16) : 0;
      const parallelBonus = parallelMax >= 2 ? 40 * (parallelMax - 1) : 0;
      const coreGap = clamp(Math.max(116, labelNeed + crossBonus + parallelBonus), 116, 240);
      const extra =
        gutterSpan +
        (crossPairs >= 2 ? 28 : 0) +
        (parallelMax >= 3 ? 32 : 0) +
        (gutterSpan > 0 && maxLH > 0 ? Math.max(0, maxLH + 24 - coreGap) : 0);
      gapSizes[g] = coreGap + extra;
    }
  }

  // 6. Position nodes
  const crossGap = isHoriz
    ? maxNodesInLayer >= 4 || globalMaxLabeledInGap >= 4 || globalMaxParallel >= 2
      ? 92
      : 78
    : maxNodesInLayer >= 4 || globalMaxParallel >= 2
      ? 92
      : 76;

  const nodeP = isHoriz ? nodeW : nodeH;
  const nodeS = isHoriz ? nodeH : nodeW;
  const totalInnerS = maxNodesInLayer * nodeS + (maxNodesInLayer - 1) * crossGap;

  const layerStartP: number[] = new Array<number>(maxLayer + 1).fill(0);
  const layerEndP: number[] = new Array<number>(maxLayer + 1).fill(0);
  let cursorP = 0;
  for (let l = 0; l <= maxLayer; l++) {
    layerStartP[l] = cursorP;
    layerEndP[l] = cursorP + nodeP;
    cursorP += nodeP + (l < maxLayer ? gapSizes[l] : 0);
  }

  const positioned: PositionedNode[] = [];
  const posById = new Map<string, PositionedNode>();

  for (let l = 0; l <= maxLayer; l++) {
    const list = layers[l];
    const spanS = list.length * nodeS + (list.length - 1) * crossGap;
    const offsetS = (totalInnerS - spanS) / 2;

    for (let order = 0; order < list.length; order++) {
      const id = list[order];
      const node = nodeMap.get(id)!;
      const status: NodeDiffStatus = !showDiff
        ? 'normal'
        : diffNorm.removedNodeIds.has(id)
          ? 'removed'
          : diffNorm.addedNodeIds.has(id)
            ? 'added'
            : diffNorm.modifiedNodeIds.has(id)
              ? 'modified'
              : 'normal';

      const pCoord = layerStartP[l];
      const sCoord = offsetS + order * (nodeS + crossGap);
      const pn: PositionedNode = {
        node,
        layer: l,
        order,
        x: isHoriz ? pCoord : sCoord,
        y: isHoriz ? sCoord : pCoord,
        width: nodeW,
        height: nodeH,
        status,
        ...(diffNorm.modifiedMap.has(id) ? { modInfo: diffNorm.modifiedMap.get(id) } : {}),
      };
      positioned.push(pn);
      posById.set(id, pn);
    }
  }

  let minNodeX = Infinity;
  let maxNodeRightX = -Infinity;
  let minNodeY = Infinity;
  let maxNodeBottomY = -Infinity;
  for (const pn of positioned) {
    if (pn.x < minNodeX) minNodeX = pn.x;
    if (pn.x + pn.width > maxNodeRightX) maxNodeRightX = pn.x + pn.width;
    if (pn.y < minNodeY) minNodeY = pn.y;
    if (pn.y + pn.height > maxNodeBottomY) maxNodeBottomY = pn.y + pn.height;
  }

  // 7. Compute outer lane coordinates (accounting for label width in vertical mode)
  const skipLaneCoords: number[] = new Array<number>(skipLaneCount).fill(0);
  const backLaneCoords: number[] = new Array<number>(backLaneCount).fill(0);

  if (isHoriz) {
    for (let i = 0; i < skipLaneCount; i++) {
      skipLaneCoords[i] = minNodeY - H_OUTER_LANE_BASE - i * H_OUTER_LANE_STEP;
    }
    for (let i = 0; i < backLaneCount; i++) {
      backLaneCoords[i] = maxNodeBottomY + H_OUTER_LANE_BASE + i * H_OUTER_LANE_STEP;
    }
  } else {
    const maxSkipLabelW = new Array<number>(skipLaneCount).fill(0);
    const maxBackLabelW = new Array<number>(backLaneCount).fill(0);
    for (const plan of plans) {
      if (!plan.isOrthogonal || !plan.labelInfo) continue;
      if (plan.se.isSkipEdge) {
        maxSkipLabelW[plan.se.laneIndex] = Math.max(
          maxSkipLabelW[plan.se.laneIndex],
          plan.labelInfo.width
        );
      } else {
        maxBackLabelW[plan.se.laneIndex] = Math.max(
          maxBackLabelW[plan.se.laneIndex],
          plan.labelInfo.width
        );
      }
    }

    let leftCursor = minNodeX;
    for (let i = 0; i < skipLaneCount; i++) {
      const wCurr = maxSkipLabelW[i];
      if (i === 0) {
        leftCursor -= Math.max(
          V_OUTER_LANE_BASE,
          wCurr > 0 ? Math.ceil(wCurr / 2) + nodeClearance + 14 : V_OUTER_LANE_BASE
        );
      } else {
        const wPrev = maxSkipLabelW[i - 1];
        leftCursor -= Math.max(
          V_OUTER_LANE_STEP,
          wCurr > 0 || wPrev > 0 ? Math.ceil((wPrev + wCurr) / 2) + 18 : V_OUTER_LANE_STEP
        );
      }
      skipLaneCoords[i] = leftCursor;
    }

    let rightCursor = maxNodeRightX;
    for (let i = 0; i < backLaneCount; i++) {
      const wCurr = maxBackLabelW[i];
      if (i === 0) {
        rightCursor += Math.max(
          V_OUTER_LANE_BASE,
          wCurr > 0 ? Math.ceil(wCurr / 2) + nodeClearance + 14 : V_OUTER_LANE_BASE
        );
      } else {
        const wPrev = maxBackLabelW[i - 1];
        rightCursor += Math.max(
          V_OUTER_LANE_STEP,
          wCurr > 0 || wPrev > 0 ? Math.ceil((wPrev + wCurr) / 2) + 18 : V_OUTER_LANE_STEP
        );
      }
      backLaneCoords[i] = rightCursor;
    }
  }

  for (const plan of plans) {
    if (plan.isOrthogonal) {
      plan.laneCoord = plan.se.isSkipEdge
        ? skipLaneCoords[plan.se.laneIndex]
        : backLaneCoords[plan.se.laneIndex];
    }
  }

  // 8. Assign non-overlapping gutter track coordinates
  const nodeCenterS = (id: string): number => {
    const pn = posById.get(id)!;
    return isHoriz ? pn.y + pn.height / 2 : pn.x + pn.width / 2;
  };
  const nodeCenterP = (id: string): number => {
    const pn = posById.get(id)!;
    return isHoriz ? pn.x + pn.width / 2 : pn.y + pn.height / 2;
  };

  const sortGutterEntries = (entries: GutterEntry[]): GutterEntry[] => {
    // Nodes closer to their outer lane take tracks closer to their layer so stubs do not cross drops.
    const skip = entries
      .filter((e) => e.isSkip)
      .sort((a, b) => {
        const sa = nodeCenterS(a.nodeId);
        const sb = nodeCenterS(b.nodeId);
        if (Math.abs(sa - sb) > 1e-6) return sa - sb;
        if (a.laneIndex !== b.laneIndex) return a.laneIndex - b.laneIndex;
        return cmpStr(a.edgeKey, b.edgeKey);
      });
    const back = entries
      .filter((e) => !e.isSkip)
      .sort((a, b) => {
        const sa = nodeCenterS(a.nodeId);
        const sb = nodeCenterS(b.nodeId);
        if (Math.abs(sa - sb) > 1e-6) return sb - sa;
        if (a.laneIndex !== b.laneIndex) return a.laneIndex - b.laneIndex;
        return cmpStr(a.edgeKey, b.edgeKey);
      });
    return [...skip, ...back];
  };

  for (const [g, bucket] of gutters.entries()) {
    const sortedLow = sortGutterEntries(bucket.fromLowP);
    for (let i = 0; i < sortedLow.length; i++) {
      const entry = sortedLow[i];
      const coord = layerEndP[g] + GUTTER_EDGE_PAD + i * GUTTER_TRACK_GAP;
      if (entry.kind === 'source') plans[entry.edgeIdx].srcGutterCoord = coord;
      else plans[entry.edgeIdx].dstGutterCoord = coord;
    }

    const sortedHigh = sortGutterEntries(bucket.fromHighP);
    for (let i = 0; i < sortedHigh.length; i++) {
      const entry = sortedHigh[i];
      const coord = layerStartP[g + 1] - GUTTER_EDGE_PAD - i * GUTTER_TRACK_GAP;
      if (entry.kind === 'source') plans[entry.edgeIdx].srcGutterCoord = coord;
      else plans[entry.edgeIdx].dstGutterCoord = coord;
    }
  }

  // 9. Distribute and sort port anchors on every (nodeId, side)
  const portBuckets = new Map<string, PortRequest[]>();
  const addPortReq = (req: PortRequest): void => {
    const key = `${req.nodeId}\0${req.side}`;
    const list = portBuckets.get(key) ?? [];
    list.push(req);
    portBuckets.set(key, list);
  };

  const lowSSortBase = (isHoriz ? minNodeY : minNodeX) - 10000;
  const highSSortBase = (isHoriz ? maxNodeBottomY : maxNodeRightX) + 10000;

  for (let i = 0; i < plans.length; i++) {
    const plan = plans[i];
    const { source, target } = plan.se.edge;
    const isRemoved = plan.se.status === 'removed';
    const isSelfLoop = source === target;

    let srcSort = 0;
    let dstSort = 0;

    if (!plan.isOrthogonal) {
      srcSort = nodeCenterS(target);
      dstSort = nodeCenterS(source);
    } else if (isSelfLoop && plan.srcSide === plan.dstSide) {
      // Unobstructed self-loop on outer S-side: flow clockwise (exit higher P, return lower P)
      const c = nodeCenterP(source);
      srcSort = c + 1;
      dstSort = c - 1;
    } else {
      const srcOnPSide = plan.srcSide === lowPSide || plan.srcSide === highPSide;
      const dstOnPSide = plan.dstSide === lowPSide || plan.dstSide === highPSide;
      if (srcOnPSide) {
        // Inner lane (laneIndex 0) sits closer to outer border so nested turns do not cross
        srcSort = plan.se.isSkipEdge
          ? lowSSortBase + plan.se.laneIndex
          : highSSortBase - plan.se.laneIndex;
      } else {
        srcSort = plan.dstGutterCoord ?? nodeCenterP(target);
      }

      if (dstOnPSide) {
        dstSort = plan.se.isSkipEdge
          ? lowSSortBase + plan.se.laneIndex
          : highSSortBase - plan.se.laneIndex;
      } else {
        dstSort = plan.srcGutterCoord ?? nodeCenterP(source);
      }
    }

    addPortReq({
      edgeIdx: i,
      kind: 'source',
      side: plan.srcSide,
      nodeId: source,
      sortKey: srcSort,
      isRemoved,
      edgeKey: plan.se.key,
    });
    addPortReq({
      edgeIdx: i,
      kind: 'target',
      side: plan.dstSide,
      nodeId: target,
      sortKey: dstSort,
      isRemoved,
      edgeKey: plan.se.key,
    });
  }

  const portsByNodeId: Record<string, PortAnchor[]> = {};
  for (const pn of positioned) {
    portsByNodeId[pn.node.id] = [];
  }

  const uniquePorts: PortAnchor[] = [];
  for (const reqs of portBuckets.values()) {
    reqs.sort((a, b) => {
      if (Math.abs(a.sortKey - b.sortKey) > 1e-6) return a.sortKey - b.sortKey;
      if (a.isRemoved !== b.isRemoved) return a.isRemoved ? 1 : -1;
      if (a.edgeKey !== b.edgeKey) return cmpStr(a.edgeKey, b.edgeKey);
      return a.kind === b.kind ? 0 : a.kind === 'target' ? -1 : 1;
    });

    const count = reqs.length;
    const span = count >= 6 ? 0.72 : count >= 4 ? 0.6 : 0.44;
    const startFrac = (1 - span) / 2;

    for (let i = 0; i < count; i++) {
      const req = reqs[i];
      const frac = count === 1 ? 0.5 : startFrac + (i / (count - 1)) * span;
      const pn = posById.get(req.nodeId)!;
      let x = pn.x;
      let y = pn.y;
      if (req.side === 'left') {
        x = pn.x;
        y = pn.y + frac * pn.height;
      } else if (req.side === 'right') {
        x = pn.x + pn.width;
        y = pn.y + frac * pn.height;
      } else if (req.side === 'top') {
        x = pn.x + frac * pn.width;
        y = pn.y;
      } else {
        x = pn.x + frac * pn.width;
        y = pn.y + pn.height;
      }

      const anchor = req.kind === 'source' ? plans[req.edgeIdx].srcPort : plans[req.edgeIdx].dstPort;
      anchor.x = x;
      anchor.y = y;
      portsByNodeId[req.nodeId].push(anchor);
      uniquePorts.push(anchor);
    }
  }

  // 10. Build edge geometry (before coordinate normalization; SVG `d` generated after shift)
  const intermediates: IntermediateEdge[] = [];

  for (const plan of plans) {
    const { se, srcPort, dstPort } = plan;
    const normal = outwardNormal(dstPort.side);
    const targetEnd: Point = {
      x: dstPort.x + normal.x * ARROW_PULLBACK,
      y: dstPort.y + normal.y * ARROW_PULLBACK,
    };

    const dash =
      se.status === 'removed'
        ? se.isBackEdge
          ? '4 3'
          : '5 4'
        : se.isBackEdge
          ? '6 3'
          : undefined;

    if (!plan.isOrthogonal) {
      const p0: Point = { x: srcPort.x, y: srcPort.y };
      const p3: Point = targetEnd;
      let p1: Point;
      let p2: Point;
      if (isHoriz) {
        const span = Math.abs(p3.x - p0.x);
        const dx = Math.min(span * 0.52, Math.max(36, span * 0.46));
        p1 = { x: p0.x + dx, y: p0.y };
        p2 = { x: p3.x - dx, y: p3.y };
      } else {
        const span = Math.abs(p3.y - p0.y);
        const dy = Math.min(span * 0.52, Math.max(32, span * 0.46));
        p1 = { x: p0.x, y: p0.y + dy };
        p2 = { x: p3.x, y: p3.y - dy };
      }
      const polyline = sampleCubicBezier(p0, p1, p2, p3, BEZIER_SAMPLES);
      intermediates.push({
        plan,
        dash,
        cubic: [p0, p1, p2, p3],
        waypoints: null,
        laneSegA: null,
        laneSegB: null,
        polyline,
        cumLengths: computePolylineCumLengths(polyline),
        bounds: polylineBounds(polyline),
        label: null,
      });
    } else {
      const raw: Point[] = [{ x: srcPort.x, y: srcPort.y }];
      let laneSegA: Point;
      let laneSegB: Point;

      if (isHoriz) {
        if (plan.srcGutterCoord !== null) {
          raw.push({ x: plan.srcGutterCoord, y: srcPort.y });
          laneSegA = { x: plan.srcGutterCoord, y: plan.laneCoord };
        } else {
          laneSegA = { x: srcPort.x, y: plan.laneCoord };
        }
        raw.push(laneSegA);

        if (plan.dstGutterCoord !== null) {
          laneSegB = { x: plan.dstGutterCoord, y: plan.laneCoord };
          raw.push(laneSegB);
          raw.push({ x: plan.dstGutterCoord, y: targetEnd.y });
        } else {
          laneSegB = { x: targetEnd.x, y: plan.laneCoord };
          raw.push(laneSegB);
        }
      } else {
        if (plan.srcGutterCoord !== null) {
          raw.push({ x: srcPort.x, y: plan.srcGutterCoord });
          laneSegA = { x: plan.laneCoord, y: plan.srcGutterCoord };
        } else {
          laneSegA = { x: plan.laneCoord, y: srcPort.y };
        }
        raw.push(laneSegA);

        if (plan.dstGutterCoord !== null) {
          laneSegB = { x: plan.laneCoord, y: plan.dstGutterCoord };
          raw.push(laneSegB);
          raw.push({ x: targetEnd.x, y: plan.dstGutterCoord });
        } else {
          laneSegB = { x: plan.laneCoord, y: targetEnd.y };
          raw.push(laneSegB);
        }
      }

      raw.push(targetEnd);
      const { polyline } = buildRoundedOrthogonal(raw);
      intermediates.push({
        plan,
        dash,
        cubic: null,
        waypoints: simplifyOrthogonalWaypoints(raw),
        laneSegA,
        laneSegB,
        polyline,
        cumLengths: computePolylineCumLengths(polyline),
        bounds: polylineBounds(polyline),
        label: null,
      });
    }
  }

  // 11. Collision-free label placement for ALL labeled edges (independent of labelDensity)
  const nodeRects: Rect[] = positioned.map((pn) => ({
    x: pn.x,
    y: pn.y,
    width: pn.width,
    height: pn.height,
  }));
  const arrowRects: Rect[] = plans.map((p) => ({
    x: p.dstPort.x - ARROW_ZONE_RADIUS,
    y: p.dstPort.y - ARROW_ZONE_RADIUS,
    width: ARROW_ZONE_RADIUS * 2,
    height: ARROW_ZONE_RADIUS * 2,
  }));
  const placedRects: Rect[] = [];

  // Index active label texts per gap/lane for `visibleInAuto` de-duplication
  const activeLabelsByAdjGap = new Map<number, Set<string>>();
  const activeLabelsByOrthoKind = new Map<string, Set<string>>();
  for (const inter of intermediates) {
    const { se, labelInfo, isOrthogonal } = inter.plan;
    if (se.status === 'removed' || !labelInfo) continue;
    const lower = labelInfo.text.toLowerCase();
    if (!isOrthogonal) {
      const g = layerMap.get(se.edge.source) ?? 0;
      const set = activeLabelsByAdjGap.get(g) ?? new Set<string>();
      set.add(lower);
      activeLabelsByAdjGap.set(g, set);
    } else {
      const k = se.isSkipEdge ? 'skip' : 'back';
      const set = activeLabelsByOrthoKind.get(k) ?? new Set<string>();
      set.add(lower);
      activeLabelsByOrthoKind.set(k, set);
    }
  }

  const labelOrder = intermediates
    .map((inter, idx) => ({ inter, idx }))
    .filter(({ inter }) => inter.plan.labelInfo !== null);

  labelOrder.sort((a, b) => {
    const ar = a.inter.plan.se.status === 'removed' ? 1 : 0;
    const br = b.inter.plan.se.status === 'removed' ? 1 : 0;
    if (ar !== br) return ar - br;
    const ak = !a.inter.plan.isOrthogonal ? 0 : a.inter.plan.se.isSkipEdge ? 1 : 2;
    const bk = !b.inter.plan.isOrthogonal ? 0 : b.inter.plan.se.isSkipEdge ? 1 : 2;
    if (ak !== bk) return ak - bk;
    const as = layerMap.get(a.inter.plan.se.edge.source) ?? 0;
    const bs = layerMap.get(b.inter.plan.se.edge.source) ?? 0;
    if (as !== bs) return as - bs;
    if (a.inter.plan.se.laneIndex !== b.inter.plan.se.laneIndex) {
      return a.inter.plan.se.laneIndex - b.inter.plan.se.laneIndex;
    }
    return cmpStr(a.inter.plan.se.key, b.inter.plan.se.key);
  });

  const isValidRect = (rect: Rect, checkArrows: boolean): boolean => {
    for (let i = 0; i < nodeRects.length; i++) {
      if (rectsOverlap(rect, nodeRects[i], nodeClearance)) return false;
    }
    for (let i = 0; i < placedRects.length; i++) {
      if (rectsOverlap(rect, placedRects[i], LABEL_PADDING)) return false;
    }
    if (checkArrows) {
      for (let i = 0; i < arrowRects.length; i++) {
        if (rectsOverlap(rect, arrowRects[i], 0)) return false;
      }
    }
    return true;
  };

  const countOtherEdgeCrossings = (rect: Rect, ownIdx: number): number => {
    let count = 0;
    for (let i = 0; i < intermediates.length; i++) {
      if (i === ownIdx) continue;
      const other = intermediates[i];
      if (!rectsOverlap(rect, other.bounds, 2)) continue;
      const poly = other.polyline;
      for (let s = 1; s < poly.length; s++) {
        if (segmentIntersectsRect(poly[s - 1], poly[s], rect, 2)) {
          count++;
          break;
        }
      }
    }
    return count;
  };

  for (const { inter, idx } of labelOrder) {
    const plan = inter.plan;
    const info = plan.labelInfo!;
    const halfW = info.width / 2;
    const halfH = info.height / 2;
    const poly = inter.polyline;
    const cum = inter.cumLengths;

    let prefX = 0;
    let prefY = 0;
    let outNx = 0;
    let outNy = 0;

    if (plan.isOrthogonal && inter.laneSegA && inter.laneSegB) {
      prefX = (inter.laneSegA.x + inter.laneSegB.x) / 2;
      prefY = (inter.laneSegA.y + inter.laneSegB.y) / 2;
      if (isHoriz) {
        outNx = 0;
        outNy = plan.se.isSkipEdge ? -1 : 1;
      } else {
        outNx = plan.se.isSkipEdge ? -1 : 1;
        outNy = 0;
      }
    } else {
      const sample = samplePolylineAt(poly, cum, plan.prefT);
      prefX = sample.x + (isHoriz ? 0 : plan.prefNormalOffset);
      prefY = sample.y + (isHoriz ? plan.prefNormalOffset : 0);
      outNx = sample.nx;
      outNy = sample.ny;
    }

    let bestX = prefX;
    let bestY = prefY;
    let bestScore = Infinity;
    let found = false;

    const tryCandidate = (cx: number, cy: number, checkArrows: boolean): void => {
      const rect: Rect = { x: cx - halfW, y: cy - halfH, width: info.width, height: info.height };
      if (!isValidRect(rect, checkArrows)) return;

      const distToPref = Math.hypot(cx - prefX, cy - prefY);
      const nearest = nearestPointOnPolyline(poly, cx, cy);
      const crossings = countOtherEdgeCrossings(rect, idx);
      let sidePenalty = 0;
      if (plan.isOrthogonal) {
        const inward = (cx - prefX) * -outNx + (cy - prefY) * -outNy;
        if (inward > 4) sidePenalty = 1;
      }
      const score = distToPref + 2.5 * nearest.dist + 120 * crossings + 15 * sidePenalty;
      if (score < bestScore) {
        bestScore = score;
        bestX = cx;
        bestY = cy;
        found = true;
      }
    };

    // Stage 1: Primary neighborhood along preferred anchor/segment
    if (plan.isOrthogonal && inter.laneSegA && inter.laneSegB) {
      const a = inter.laneSegA;
      const b = inter.laneSegB;
      const uSlots = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.12, 0.88];
      const offsets = [0, 18, 32, 46, 62, 80, -18, -32, -48];
      for (const off of offsets) {
        for (const u of uSlots) {
          const cx = a.x + (b.x - a.x) * u + outNx * off;
          const cy = a.y + (b.y - a.y) * u + outNy * off;
          tryCandidate(cx, cy, true);
        }
      }
    } else {
      const rawTs = [
        plan.prefT,
        plan.prefT - 0.1,
        plan.prefT + 0.1,
        plan.prefT - 0.18,
        plan.prefT + 0.18,
        0.5,
        0.35,
        0.65,
        0.25,
        0.75,
        0.18,
        0.82,
      ];
      const ts: number[] = [];
      for (const rt of rawTs) {
        const ct = Math.round(clamp(rt, 0.15, 0.85) * 100) / 100;
        if (!ts.includes(ct)) ts.push(ct);
      }

      const normOffsets = [0, 14, -14, 26, -26, 38, -38, 52, -52, 68, -68];
      if (plan.prefNormalOffset !== 0) {
        normOffsets.unshift(plan.prefNormalOffset, -plan.prefNormalOffset);
      }
      const crossOffsets = [0, 14, -14, 28, -28, 44, -44, 62, -62, 84, -84];

      for (const t of ts) {
        const s = samplePolylineAt(poly, cum, t);
        for (const off of crossOffsets) {
          tryCandidate(isHoriz ? s.x : s.x + off, isHoriz ? s.y + off : s.y, true);
        }
        for (const off of normOffsets) {
          tryCandidate(s.x + s.nx * off, s.y + s.ny * off, true);
        }
      }
    }

    // Stage 2: Full polyline sweep
    if (!found) {
      const sweepOffsets = [0, 18, -18, 36, -36, 56, -56, 80, -80];
      for (let t = 0.12; t <= 0.881; t += 0.06) {
        const s = samplePolylineAt(poly, cum, t);
        for (const off of sweepOffsets) {
          tryCandidate(s.x + s.nx * off, s.y + s.ny * off, true);
          tryCandidate(isHoriz ? s.x : s.x + off, isHoriz ? s.y + off : s.y, true);
        }
      }
    }

    // Stage 3: Expanding deterministic spiral search around preferred anchor
    if (!found) {
      const baseAngle =
        outNx !== 0 || outNy !== 0 ? Math.atan2(outNy, outNx) : isHoriz ? -Math.PI / 2 : 0;
      for (const checkArrows of [true, false]) {
        for (let r = 20; r <= 3600; r += 20) {
          const steps = r <= 120 ? 16 : r <= 360 ? 24 : 36;
          for (let k = 0; k < steps; k++) {
            const angle = baseAngle + (k * 2 * Math.PI) / steps;
            tryCandidate(prefX + Math.cos(angle) * r, prefY + Math.sin(angle) * r, checkArrows);
          }
          if (found) break;
        }
        if (found) break;
      }
    }

    const rect: Rect = {
      x: bestX - halfW,
      y: bestY - halfH,
      width: info.width,
      height: info.height,
    };
    placedRects.push(rect);

    const nearest = nearestPointOnPolyline(poly, bestX, bestY);
    const displaced = nearest.dist > 20;
    const isRemoved = plan.se.status === 'removed';
    let visibleInAuto = true;
    if (isRemoved) {
      const lower = info.text.toLowerCase();
      const sameTextActive = plan.isOrthogonal
        ? activeLabelsByOrthoKind.get(plan.se.isSkipEdge ? 'skip' : 'back')?.has(lower) ?? false
        : activeLabelsByAdjGap.get(layerMap.get(plan.se.edge.source) ?? 0)?.has(lower) ?? false;
      visibleInAuto = !(displaced || sameTextActive || plan.crossingGroupSize >= 3);
    }

    inter.label = {
      text: info.text,
      displayText: info.displayText,
      lines: info.lines,
      truncated: info.truncated,
      x: bestX,
      y: bestY,
      width: info.width,
      height: info.height,
      rect,
      anchorX: nearest.x,
      anchorY: nearest.y,
      displaced,
      visibleInAuto,
      dimmedInAuto: isRemoved,
    };
  }

  // 12. Coordinate normalization so everything lies inside [BASE_PAD, width - BASE_PAD] x [BASE_PAD, height - BASE_PAD]
  let minX = minNodeX;
  let minY = minNodeY;
  let maxX = maxNodeRightX;
  let maxY = maxNodeBottomY;

  for (const p of uniquePorts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  for (const inter of intermediates) {
    for (const pt of inter.polyline) {
      if (pt.x < minX) minX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y > maxY) maxY = pt.y;
    }
    if (inter.label) {
      const r = inter.label.rect;
      if (r.x < minX) minX = r.x;
      if (r.y < minY) minY = r.y;
      if (r.x + r.width > maxX) maxX = r.x + r.width;
      if (r.y + r.height > maxY) maxY = r.y + r.height;
    }
  }

  const shiftX = BASE_PAD - minX;
  const shiftY = BASE_PAD - minY;

  for (const pn of positioned) {
    pn.x += shiftX;
    pn.y += shiftY;
  }
  for (const p of uniquePorts) {
    p.x += shiftX;
    p.y += shiftY;
  }

  const layoutEdges: LayoutEdge[] = intermediates.map((inter) => {
    let d: string;
    let polyline: Point[];

    if (inter.cubic) {
      const [p0, p1, p2, p3] = inter.cubic.map((pt) => ({ x: pt.x + shiftX, y: pt.y + shiftY }));
      d = buildCubicPath(p0, p1, p2, p3);
      polyline = inter.polyline.map((pt) => ({ x: pt.x + shiftX, y: pt.y + shiftY }));
    } else {
      const shiftedWaypoints = (inter.waypoints ?? []).map((pt) => ({
        x: pt.x + shiftX,
        y: pt.y + shiftY,
      }));
      const built = buildRoundedOrthogonal(shiftedWaypoints);
      d = built.d;
      polyline = built.polyline;
    }

    let label = inter.label;
    if (label) {
      label = {
        ...label,
        x: label.x + shiftX,
        y: label.y + shiftY,
        rect: {
          x: label.rect.x + shiftX,
          y: label.rect.y + shiftY,
          width: label.rect.width,
          height: label.rect.height,
        },
        anchorX: label.anchorX + shiftX,
        anchorY: label.anchorY + shiftY,
      };
    }

    return {
      se: inter.plan.se,
      sourcePort: inter.plan.srcPort,
      targetPort: inter.plan.dstPort,
      d,
      polyline,
      isOrthogonal: inter.plan.isOrthogonal,
      crossingGroupSize: inter.plan.crossingGroupSize,
      dash: inter.dash,
      label,
    };
  });

  const contentBounds: Rect = {
    x: BASE_PAD,
    y: BASE_PAD,
    width: maxX - minX,
    height: maxY - minY,
  };

  return {
    nodes: positioned,
    edges: layoutEdges,
    portsByNodeId,
    width: Math.ceil(contentBounds.width + BASE_PAD * 2),
    height: Math.ceil(contentBounds.height + BASE_PAD * 2),
    contentBounds,
    layerCount: maxLayer + 1,
    hiddenRemovedNodesCount,
    hiddenRemovedEdgesCount,
  };
}
