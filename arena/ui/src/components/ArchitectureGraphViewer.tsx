import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowLeftRight,
  ArrowRight,
  ArrowUpDown,
  Box,
  BrainCircuit,
  CheckCircle2,
  Database,
  Eye,
  EyeOff,
  FileCode2,
  FileInput,
  GitCompare,
  Maximize2,
  Network,
  RotateCcw,
  Search,
  Send,
  ShieldCheck,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { ArchEdge, ArchNode, ArchitectureDiff, ArchitectureGraph } from '../types/arena';
import { normalizeArchDiff } from '../utils/diff';
import { stringifyCompact } from '../utils/format';
import {
  computeGraphLayout,
  GRAPH_LAYOUT,
  type GraphDirection,
  type LabelDensity,
  type LayoutEdge,
  type PortAnchor,
  type PositionedNode,
} from '../utils/graphLayout';

export interface ArchitectureGraphViewerProps {
  graph: ArchitectureGraph | null | undefined;
  diff?: ArchitectureDiff | null;
  showDiff?: boolean;
  onToggleDiff?: (show: boolean) => void;
  diffLabel?: string;
  title?: string;
  subtitle?: string;
  defaultDirection?: 'horizontal' | 'vertical';
}

type SelectionTarget = { type: 'node'; id: string } | { type: 'edge'; key: string };

interface FocusState {
  active: boolean;
  primaryNodeId: string | null;
  primaryEdgeKey: string | null;
  connectedNodeIds: Set<string>;
  connectedEdgeKeys: Set<string>;
}

interface NodeVisual {
  icon: React.FC<{ className?: string }>;
  accentBar: string;
  iconBg: string;
  iconText: string;
  label: string;
}

const MIN_ZOOM = 0.4;
const MAX_ZOOM = 1.6;
const ZOOM_STEP = 0.1;
const FIT_MIN_ZOOM = 0.45;
const FIT_MAX_ZOOM = 1.05;
const FIT_PADDING = 48;
const EMPTY_NODES: ArchNode[] = [];
const EMPTY_EDGES: ArchEdge[] = [];

const LABEL_DENSITY_OPTIONS: ReadonlyArray<{
  value: LabelDensity;
  label: string;
  title: string;
}> = [
  {
    value: 'auto',
    label: 'Auto',
    title: 'Show active edge labels and suppress redundant removed labels in tight gaps',
  },
  {
    value: 'all',
    label: 'All',
    title: 'Show all edge labels',
  },
  {
    value: 'hover',
    label: 'Hover',
    title: 'Show edge labels only on hover or selection',
  },
];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function nearestPointOnRectEdge(
  ax: number,
  ay: number,
  rect: { x: number; y: number; width: number; height: number }
): { x: number; y: number } {
  const minX = rect.x;
  const maxX = rect.x + rect.width;
  const minY = rect.y;
  const maxY = rect.y + rect.height;

  const cx = clamp(ax, minX, maxX);
  const cy = clamp(ay, minY, maxY);

  // If the anchor falls strictly inside the rect, snap to the nearest side.
  if (ax > minX && ax < maxX && ay > minY && ay < maxY) {
    const dLeft = ax - minX;
    const dRight = maxX - ax;
    const dTop = ay - minY;
    const dBottom = maxY - ay;
    const m = Math.min(dLeft, dRight, dTop, dBottom);
    if (m === dLeft) return { x: minX, y: ay };
    if (m === dRight) return { x: maxX, y: ay };
    if (m === dTop) return { x: ax, y: minY };
    return { x: ax, y: maxY };
  }

  return { x: cx, y: cy };
}

function getNodeVisual(type: string): NodeVisual {
  const t = (type || '').toLowerCase();
  if (t.includes('input') || t.includes('ingest') || t.includes('source')) {
    return {
      icon: FileInput,
      accentBar: 'bg-sky-500',
      iconBg: 'bg-sky-50',
      iconText: 'text-sky-600',
      label: type || 'input',
    };
  }
  if (
    t.includes('sanitiz') ||
    t.includes('guard') ||
    t.includes('defense') ||
    t.includes('filter') ||
    t.includes('safety')
  ) {
    return {
      icon: ShieldCheck,
      accentBar: 'bg-emerald-500',
      iconBg: 'bg-emerald-50',
      iconText: 'text-emerald-600',
      label: type,
    };
  }
  if (
    t.includes('pgvector') ||
    t.includes('vector') ||
    t.includes('embed') ||
    t.includes('cluster') ||
    t.includes('db')
  ) {
    return {
      icon: Database,
      accentBar: 'bg-teal-500',
      iconBg: 'bg-teal-50',
      iconText: 'text-teal-600',
      label: type,
    };
  }
  if (
    t.includes('retriev') ||
    t.includes('context') ||
    t.includes('search') ||
    t.includes('snapshot')
  ) {
    return {
      icon: Search,
      accentBar: 'bg-cyan-500',
      iconBg: 'bg-cyan-50',
      iconText: 'text-cyan-600',
      label: type,
    };
  }
  if (t.includes('prompt') || t.includes('template')) {
    return {
      icon: FileCode2,
      accentBar: 'bg-indigo-500',
      iconBg: 'bg-indigo-50',
      iconText: 'text-indigo-600',
      label: type,
    };
  }
  if (t.includes('llm') || t.includes('model') || t.includes('reason') || t.includes('agent')) {
    return {
      icon: BrainCircuit,
      accentBar: 'bg-violet-500',
      iconBg: 'bg-violet-50',
      iconText: 'text-violet-600',
      label: type,
    };
  }
  if (t.includes('valid') || t.includes('schema') || t.includes('verify') || t.includes('check')) {
    return {
      icon: CheckCircle2,
      accentBar: 'bg-amber-500',
      iconBg: 'bg-amber-50',
      iconText: 'text-amber-600',
      label: type,
    };
  }
  if (t.includes('retry') || t.includes('repair') || t.includes('loop') || t.includes('fallback')) {
    return {
      icon: RotateCcw,
      accentBar: 'bg-orange-500',
      iconBg: 'bg-orange-50',
      iconText: 'text-orange-600',
      label: type,
    };
  }
  if (t.includes('router') || t.includes('gateway') || t.includes('dispatch')) {
    return {
      icon: Network,
      accentBar: 'bg-blue-500',
      iconBg: 'bg-blue-50',
      iconText: 'text-blue-600',
      label: type,
    };
  }
  if (t.includes('output') || t.includes('response') || t.includes('emit')) {
    return {
      icon: Send,
      accentBar: 'bg-emerald-600',
      iconBg: 'bg-emerald-50',
      iconText: 'text-emerald-700',
      label: type,
    };
  }
  if (t === 'removed') {
    return {
      icon: Trash2,
      accentBar: 'bg-rose-500',
      iconBg: 'bg-rose-50',
      iconText: 'text-rose-600',
      label: 'removed',
    };
  }
  return {
    icon: Box,
    accentBar: 'bg-slate-400',
    iconBg: 'bg-slate-100',
    iconText: 'text-slate-600',
    label: type || 'node',
  };
}

function getEdgeStyle(
  re: LayoutEdge,
  markerIdPrefix: string,
  isDirectActive: boolean,
  isConnected: boolean
): { stroke: string; marker: string; strokeWidth: number } {
  const { status, isBackEdge, isSkipEdge } = re.se;
  const baseWidth =
    status === 'added'
      ? 2.2
      : status === 'removed'
      ? 1.75
      : isBackEdge || isSkipEdge
      ? 1.9
      : 1.75;
  const strokeWidth = isDirectActive
    ? baseWidth + 0.9
    : isConnected
    ? baseWidth + 0.55
    : baseWidth;

  if (status === 'added') {
    return { stroke: '#059669', marker: `url(#${markerIdPrefix}-added)`, strokeWidth };
  }
  if (status === 'removed') {
    return { stroke: '#E11D48', marker: `url(#${markerIdPrefix}-removed)`, strokeWidth };
  }
  if (isDirectActive) {
    return { stroke: '#4F46E5', marker: `url(#${markerIdPrefix}-active)`, strokeWidth };
  }
  if (isBackEdge) {
    return { stroke: '#D97706', marker: `url(#${markerIdPrefix}-back)`, strokeWidth };
  }
  if (isConnected) {
    return { stroke: '#4F46E5', marker: `url(#${markerIdPrefix}-active)`, strokeWidth };
  }
  if (isSkipEdge) {
    return { stroke: '#6366F1', marker: `url(#${markerIdPrefix}-skip)`, strokeWidth };
  }
  return { stroke: '#94A3B8', marker: `url(#${markerIdPrefix}-normal)`, strokeWidth };
}

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!target || !(target instanceof Element)) return false;
  return Boolean(target.closest('button, a, input, select, textarea, [data-graph-interactive="true"]'));
}

export const ArchitectureGraphViewer: React.FC<ArchitectureGraphViewerProps> = ({
  graph,
  diff,
  showDiff = false,
  onToggleDiff,
  diffLabel = 'Diff vs Parent',
  title = 'Architecture & Processing Flow',
  subtitle,
  defaultDirection = 'horizontal',
}) => {
  const [zoom, setZoom] = useState(1);
  const [direction, setDirection] = useState<GraphDirection>(defaultDirection);
  const [labelDensity, setLabelDensity] = useState<LabelDensity>('auto');
  const [showRemoved, setShowRemoved] = useState(true);
  const [selection, setSelection] = useState<SelectionTarget | null>(null);
  const [hovered, setHovered] = useState<SelectionTarget | null>(null);
  const [isPanning, setIsPanning] = useState(false);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;

  const hasAutoFitRef = useRef(false);
  const panStateRef = useRef({
    active: false,
    startX: 0,
    startY: 0,
    scrollLeft: 0,
    scrollTop: 0,
    didDrag: false,
  });

  const rawId = useId();
  const markerIdPrefix = `arch-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;

  const diffNorm = useMemo(() => normalizeArchDiff(diff), [diff]);
  const diffAvailable = Boolean(diff && (diff.has_parent !== false || diffNorm.hasChanges));
  const activeDiff = showDiff && diffAvailable;
  const hasRemovedItems = diffNorm.counts.removedNodes > 0 || diffNorm.counts.removedEdges > 0;

  const graphNodes = graph?.nodes ?? EMPTY_NODES;
  const graphEdges = graph?.edges ?? EMPTY_EDGES;
  const hasAnyGraphData = Boolean(graph && (graphNodes.length > 0 || diffNorm.removedNodes.length > 0));

  const layout = useMemo(
    () =>
      computeGraphLayout({
        nodes: graphNodes,
        edges: graphEdges,
        direction,
        diffNorm,
        showDiff: activeDiff,
        showRemoved,
        labelDensity,
      }),
    [graphNodes, graphEdges, direction, diffNorm, activeDiff, showRemoved, labelDensity]
  );

  const layoutRef = useRef(layout);
  layoutRef.current = layout;

  const posById = useMemo(() => {
    const map = new Map<string, PositionedNode>();
    for (const item of layout.nodes) {
      map.set(item.node.id, item);
    }
    return map;
  }, [layout.nodes]);

  const edgeByKey = useMemo(() => {
    const map = new Map<string, LayoutEdge>();
    for (const edge of layout.edges) {
      map.set(edge.se.key, edge);
    }
    return map;
  }, [layout.edges]);

  // Clear selection/hover when the referenced node or edge leaves the visible layout.
  useEffect(() => {
    if (selection) {
      const exists =
        selection.type === 'node' ? posById.has(selection.id) : edgeByKey.has(selection.key);
      if (!exists) setSelection(null);
    }
  }, [selection, posById, edgeByKey]);

  useEffect(() => {
    if (hovered) {
      const exists =
        hovered.type === 'node' ? posById.has(hovered.id) : edgeByKey.has(hovered.key);
      if (!exists) setHovered(null);
    }
  }, [hovered, posById, edgeByKey]);

  // Escape clears current selection.
  useEffect(() => {
    if (!selection) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelection(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [selection]);

  const applyZoom = useCallback((next: number) => {
    const clamped = Number(clamp(next, MIN_ZOOM, MAX_ZOOM).toFixed(2));
    zoomRef.current = clamped;
    setZoom(clamped);
  }, []);

  const fitToView = useCallback((minZoom: number = FIT_MIN_ZOOM) => {
    const el = containerRef.current;
    if (!el) return;
    const cw = el.clientWidth;
    const ch = el.clientHeight;
    if (cw <= 0 || ch <= 0) return;

    const { contentBounds, width: lw, height: lh } = layoutRef.current;
    const hasBounds =
      contentBounds &&
      Number.isFinite(contentBounds.width) &&
      Number.isFinite(contentBounds.height) &&
      contentBounds.width > 0 &&
      contentBounds.height > 0;

    const bw = hasBounds ? contentBounds.width : lw;
    const bh = hasBounds ? contentBounds.height : lh;
    const bx = hasBounds ? contentBounds.x : 0;
    const by = hasBounds ? contentBounds.y : 0;
    if (bw <= 0 || bh <= 0) return;

    const computedMaxH = parseFloat(window.getComputedStyle(el).maxHeight);
    const availableH = Number.isFinite(computedMaxH)
      ? Math.max(ch, Math.min(computedMaxH, bh + FIT_PADDING))
      : ch;

    const scaleX = Math.max(0.1, cw - FIT_PADDING) / bw;
    const scaleY = Math.max(0.1, availableH - FIT_PADDING) / bh;
    const nextZoom = Number(clamp(Math.min(scaleX, scaleY), minZoom, FIT_MAX_ZOOM).toFixed(2));

    zoomRef.current = nextZoom;
    setZoom(nextZoom);

    const edgePad = FIT_PADDING / 2;
    const scaledBoundsW = bw * nextZoom;
    const scaledBoundsH = bh * nextZoom;
    const centerX = bx + bw / 2;
    const centerY = by + bh / 2;

    requestAnimationFrame(() => {
      const target = containerRef.current;
      if (!target) return;
      const maxScrollX = Math.max(0, target.scrollWidth - target.clientWidth);
      const maxScrollY = Math.max(0, target.scrollHeight - target.clientHeight);
      const desiredLeft =
        scaledBoundsW > target.clientWidth
          ? Math.max(0, bx * nextZoom - edgePad)
          : centerX * nextZoom - target.clientWidth / 2;
      const desiredTop =
        scaledBoundsH > target.clientHeight
          ? Math.max(0, by * nextZoom - edgePad)
          : centerY * nextZoom - target.clientHeight / 2;
      target.scrollLeft = clamp(desiredLeft, 0, maxScrollX);
      target.scrollTop = clamp(desiredTop, 0, maxScrollY);
    });
  }, []);

  // Observe container resize so the initial non-empty mount auto-fits without hijacking later zoom.
  useEffect(() => {
    const el = containerRef.current;
    if (!el || !hasAnyGraphData) return;
    if (typeof ResizeObserver === 'undefined') {
      if (!hasAutoFitRef.current && el.clientWidth > 0 && el.clientHeight > 0) {
        hasAutoFitRef.current = true;
        fitToView();
      }
      return;
    }

    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      if (!hasAutoFitRef.current && width > 0 && height > 0) {
        hasAutoFitRef.current = true;
        fitToView();
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [hasAnyGraphData, fitToView]);

  // Re-fit when graph identity or flow direction changes.
  useEffect(() => {
    if (!hasAnyGraphData) {
      hasAutoFitRef.current = false;
      return;
    }
    const el = containerRef.current;
    if (el && el.clientWidth > 0 && el.clientHeight > 0) {
      hasAutoFitRef.current = true;
      fitToView();
    } else {
      hasAutoFitRef.current = false;
    }
  }, [graph, direction, hasAnyGraphData, fitToView]);

  // Ctrl/Cmd + wheel cursor-anchored zoom (non-passive so browser page zoom is suppressed).
  useEffect(() => {
    const el = containerRef.current;
    if (!el || !hasAnyGraphData) return;

    const handleWheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();

      const stage = stageRef.current;
      if (!stage) return;

      const prevZoom = zoomRef.current;
      const delta = clamp(e.deltaY, -100, 100);
      const factor = Math.exp(-delta * 0.0018);
      let nextZoom = Number(clamp(prevZoom * factor, MIN_ZOOM, MAX_ZOOM).toFixed(2));
      if (nextZoom === prevZoom && Math.abs(delta) >= 4) {
        nextZoom = Number(clamp(prevZoom + (delta < 0 ? 0.01 : -0.01), MIN_ZOOM, MAX_ZOOM).toFixed(2));
      }
      if (nextZoom === prevZoom) return;

      const stageRect = stage.getBoundingClientRect();
      const containerRect = el.getBoundingClientRect();
      const graphX = (e.clientX - stageRect.left) / prevZoom;
      const graphY = (e.clientY - stageRect.top) / prevZoom;
      const viewX = e.clientX - containerRect.left;
      const viewY = e.clientY - containerRect.top;

      zoomRef.current = nextZoom;
      setZoom(nextZoom);

      requestAnimationFrame(() => {
        const target = containerRef.current;
        if (!target) return;
        const maxScrollX = Math.max(0, target.scrollWidth - target.clientWidth);
        const maxScrollY = Math.max(0, target.scrollHeight - target.clientHeight);
        target.scrollLeft = clamp(graphX * nextZoom - viewX, 0, maxScrollX);
        target.scrollTop = clamp(graphY * nextZoom - viewY, 0, maxScrollY);
      });
    };

    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => el.removeEventListener('wheel', handleWheel);
  }, [hasAnyGraphData]);

  // Global mouse move/up listeners while drag-panning the canvas.
  useEffect(() => {
    if (!isPanning) return;

    const handleMouseMove = (e: MouseEvent) => {
      const pan = panStateRef.current;
      const el = containerRef.current;
      if (!pan.active || !el) return;
      const dx = e.clientX - pan.startX;
      const dy = e.clientY - pan.startY;
      if (!pan.didDrag && Math.hypot(dx, dy) > 4) {
        pan.didDrag = true;
      }
      if (pan.didDrag) {
        el.scrollLeft = pan.scrollLeft - dx;
        el.scrollTop = pan.scrollTop - dy;
      }
    };

    const handleMouseUp = () => {
      panStateRef.current.active = false;
      setIsPanning(false);
    };

    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
    };
  }, [isPanning]);

  const handleCanvasMouseDown = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if (isInteractiveTarget(e.target)) return;
    const el = containerRef.current;
    if (!el) return;

    // Ignore clicks on native scrollbars.
    const rect = el.getBoundingClientRect();
    if (e.clientX >= rect.left + el.clientWidth || e.clientY >= rect.top + el.clientHeight) {
      return;
    }

    panStateRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      scrollLeft: el.scrollLeft,
      scrollTop: el.scrollTop,
      didDrag: false,
    };
    setIsPanning(true);
  }, []);

  const handleCanvasClick = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (panStateRef.current.didDrag) {
      panStateRef.current.didDrag = false;
      return;
    }
    if (isInteractiveTarget(e.target)) return;
    setSelection(null);
  }, []);

  const focus = hovered ?? selection;

  const focusState = useMemo<FocusState>(() => {
    const connectedNodeIds = new Set<string>();
    const connectedEdgeKeys = new Set<string>();

    if (!focus) {
      return {
        active: false,
        primaryNodeId: null,
        primaryEdgeKey: null,
        connectedNodeIds,
        connectedEdgeKeys,
      };
    }

    if (focus.type === 'node') {
      connectedNodeIds.add(focus.id);
      for (const re of layout.edges) {
        if (re.se.edge.source === focus.id || re.se.edge.target === focus.id) {
          connectedEdgeKeys.add(re.se.key);
          connectedNodeIds.add(re.se.edge.source);
          connectedNodeIds.add(re.se.edge.target);
        }
      }
      return {
        active: true,
        primaryNodeId: focus.id,
        primaryEdgeKey: null,
        connectedNodeIds,
        connectedEdgeKeys,
      };
    }

    connectedEdgeKeys.add(focus.key);
    const targetEdge = edgeByKey.get(focus.key);
    if (targetEdge) {
      connectedNodeIds.add(targetEdge.se.edge.source);
      connectedNodeIds.add(targetEdge.se.edge.target);
    }
    return {
      active: true,
      primaryNodeId: null,
      primaryEdgeKey: focus.key,
      connectedNodeIds,
      connectedEdgeKeys,
    };
  }, [focus, layout.edges, edgeByKey]);

  const sortedEdges = useMemo(() => {
    const rankOf = (re: LayoutEdge): number => {
      const key = re.se.key;
      if (focus?.type === 'edge' && focus.key === key) {
        return 5;
      }
      if (focusState.active && focusState.connectedEdgeKeys.has(key)) {
        return 4;
      }
      if (re.se.status === 'added') return 3;
      if (re.se.isBackEdge || re.se.isSkipEdge) return 2;
      if (re.se.status === 'normal') return 1;
      return 0;
    };
    return [...layout.edges].sort((a, b) => rankOf(a) - rankOf(b));
  }, [layout.edges, focus, focusState]);

  const isEdgeLabelVisible = useCallback(
    (re: LayoutEdge): boolean => {
      if (!re.label) return false;
      const isDirect =
        (focus?.type === 'edge' && focus.key === re.se.key) ||
        (selection?.type === 'edge' && selection.key === re.se.key);
      const isConnectedToFocusedNode =
        focus?.type === 'node' &&
        (re.se.edge.source === focus.id || re.se.edge.target === focus.id);

      if (isDirect || isConnectedToFocusedNode) return true;
      if (labelDensity === 'all') return true;
      if (labelDensity === 'auto') return re.label.visibleInAuto;
      return false;
    },
    [focus, selection, labelDensity]
  );

  const selectedNode =
    selection?.type === 'node' ? posById.get(selection.id) ?? null : null;
  const selectedEdge =
    selection?.type === 'edge' ? edgeByKey.get(selection.key) ?? null : null;

  const incomingEdges = useMemo(
    () =>
      selectedNode
        ? layout.edges.filter((re) => re.se.edge.target === selectedNode.node.id)
        : [],
    [selectedNode, layout.edges]
  );

  const outgoingEdges = useMemo(
    () =>
      selectedNode
        ? layout.edges.filter((re) => re.se.edge.source === selectedNode.node.id)
        : [],
    [selectedNode, layout.edges]
  );

  if (!hasAnyGraphData) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-sm text-slate-500 shadow-card">
        No architecture graph defined for this submission.
      </div>
    );
  }

  const scaledWidth = Math.ceil(layout.width * zoom);
  const scaledHeight = Math.ceil(layout.height * zoom);
  const hiddenRemovedTotal = layout.hiddenRemovedNodesCount + layout.hiddenRemovedEdgesCount;
  const showRemovedCount =
    hiddenRemovedTotal > 0
      ? hiddenRemovedTotal
      : diffNorm.counts.removedNodes + diffNorm.counts.removedEdges;

  const renderEdgeBadges = (re: LayoutEdge) => (
    <span className="inline-flex shrink-0 flex-wrap items-center gap-1">
      {re.se.status === 'added' && (
        <span className="rounded bg-emerald-100 px-1 py-0.5 font-mono text-[9px] font-bold uppercase leading-none text-emerald-800">
          added
        </span>
      )}
      {re.se.status === 'removed' && (
        <span className="rounded bg-rose-100 px-1 py-0.5 font-mono text-[9px] font-bold uppercase leading-none text-rose-800">
          removed
        </span>
      )}
      {re.se.isBackEdge && (
        <span className="rounded bg-amber-100 px-1 py-0.5 font-mono text-[9px] font-semibold uppercase leading-none text-amber-800">
          retry
        </span>
      )}
      {re.se.isSkipEdge && (
        <span className="rounded bg-indigo-100 px-1 py-0.5 font-mono text-[9px] font-semibold uppercase leading-none text-indigo-800">
          skip
        </span>
      )}
    </span>
  );

  const renderConnectionSection = (
    heading: string,
    edges: LayoutEdge[],
    kind: 'incoming' | 'outgoing',
    emptyText: string
  ) => (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5">
      <div className="mb-1.5 flex items-center justify-between">
        <span className="text-[10.5px] font-semibold uppercase tracking-wider text-slate-500">
          {heading} ({edges.length})
        </span>
      </div>
      {edges.length === 0 ? (
        <span className="text-[11px] text-slate-400">{emptyText}</span>
      ) : (
        <ul className="space-y-1.5">
          {edges.map((re) => {
            const peerId = kind === 'incoming' ? re.se.edge.source : re.se.edge.target;
            const peerNode = posById.get(peerId);
            const peerLabel = peerNode?.node.label ?? peerId;
            const rawLabel = (re.se.edge.label ?? '').trim();
            const rawCondition = (re.se.edge.condition ?? '').trim();
            const hasDistinctCondition =
              Boolean(rawCondition) && rawCondition.toLowerCase() !== rawLabel.toLowerCase();

            const rowTone =
              re.se.status === 'removed'
                ? 'border-dashed border-rose-200 bg-rose-50/40'
                : re.se.status === 'added'
                ? 'border-emerald-200 bg-emerald-50/40'
                : 'border-slate-200/90 bg-white';

            return (
              <li
                key={re.se.key}
                className={`rounded-md border p-2 transition-colors hover:border-indigo-300 ${rowTone}`}
              >
                <div className="flex items-start justify-between gap-1.5">
                  <button
                    type="button"
                    disabled={!peerNode}
                    onClick={() => peerNode && setSelection({ type: 'node', id: peerId })}
                    title={`Inspect node: ${peerLabel}`}
                    className="group inline-flex min-w-0 items-start gap-1 text-left text-[11.5px] font-semibold leading-snug text-slate-800 hover:text-indigo-700 disabled:cursor-default disabled:hover:text-slate-800"
                  >
                    {kind === 'incoming' ? (
                      <ArrowLeft className="mt-0.5 h-3 w-3 shrink-0 text-slate-400 group-hover:text-indigo-500" />
                    ) : (
                      <ArrowRight className="mt-0.5 h-3 w-3 shrink-0 text-slate-400 group-hover:text-indigo-500" />
                    )}
                    <span className="break-words">{peerLabel}</span>
                  </button>
                  {renderEdgeBadges(re)}
                </div>

                <button
                  type="button"
                  onClick={() => setSelection({ type: 'edge', key: re.se.key })}
                  title="Inspect edge details"
                  className="mt-1 block w-full rounded px-1 py-0.5 text-left text-[11px] leading-snug text-slate-600 transition-colors hover:bg-indigo-50/70 hover:text-indigo-800"
                >
                  {rawLabel || rawCondition ? (
                    <span className="block space-y-0.5 break-words">
                      {rawLabel && (
                        <span className="block">
                          {re.se.isBackEdge ? '↻ ' : ''}
                          {rawLabel}
                        </span>
                      )}
                      {hasDistinctCondition && (
                        <span className="block font-mono text-[10px] text-slate-500">
                          {rawLabel ? `when: ${rawCondition}` : `${re.se.isBackEdge ? '↻ ' : ''}${rawCondition}`}
                        </span>
                      )}
                    </span>
                  ) : (
                    <span className="italic text-slate-400">Unlabeled transition</span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );

  const renderEndpointChip = (role: 'Source' | 'Target', nodeId: string) => {
    const target = posById.get(nodeId);
    const visual = getNodeVisual(target?.node.type ?? 'node');
    const Icon = visual.icon;

    return (
      <button
        type="button"
        disabled={!target}
        onClick={() => target && setSelection({ type: 'node', id: nodeId })}
        title={target ? `Jump to ${target.node.label}` : nodeId}
        className="flex w-full items-start gap-2.5 rounded-lg border border-slate-200 bg-white p-2.5 text-left transition-colors hover:border-indigo-300 hover:bg-indigo-50/30 disabled:cursor-default disabled:opacity-70"
      >
        <div
          className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${visual.iconBg} ${visual.iconText}`}
        >
          <Icon className="h-3.5 w-3.5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <span className="text-[9.5px] font-semibold uppercase tracking-wider text-slate-400">
              {role}
            </span>
            {target && (
              <span className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[9px] uppercase text-slate-600">
                {target.node.type}
              </span>
            )}
          </div>
          <div className="mt-0.5 break-words text-xs font-semibold leading-snug text-slate-900">
            {target?.node.label ?? nodeId}
          </div>
          <div className="truncate font-mono text-[10px] text-slate-400">{nodeId}</div>
        </div>
      </button>
    );
  };

  return (
    <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-card">
      {/* Toolbar Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
            <span className="shrink-0 rounded-md bg-slate-200/70 px-1.5 py-0.5 font-mono text-[11px] text-slate-600 tabular-nums">
              {graphNodes.length} nodes · {graphEdges.length} edges
            </span>
          </div>
          {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {diffAvailable && onToggleDiff && (
            <button
              type="button"
              onClick={() => onToggleDiff(!showDiff)}
              aria-pressed={activeDiff}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ring-1 ring-inset ${
                activeDiff
                  ? 'bg-indigo-600 text-white ring-indigo-600 shadow-sm'
                  : 'bg-white text-slate-700 ring-slate-300 hover:bg-slate-50'
              }`}
            >
              <GitCompare className="h-3.5 w-3.5" />
              <span>{diffLabel}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setDirection((d) => (d === 'horizontal' ? 'vertical' : 'horizontal'))}
            title="Toggle Horizontal / Vertical Flow"
            className="inline-flex items-center gap-1.5 rounded-lg bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 ring-1 ring-inset ring-slate-300 transition-colors hover:bg-slate-50 hover:text-slate-900"
          >
            {direction === 'horizontal' ? (
              <ArrowLeftRight className="h-3.5 w-3.5" />
            ) : (
              <ArrowUpDown className="h-3.5 w-3.5" />
            )}
            <span className="hidden sm:inline">
              {direction === 'horizontal' ? 'Horizontal' : 'Vertical'}
            </span>
          </button>

          {/* Label Density Segmented Control */}
          <div
            role="group"
            aria-label="Edge label density"
            className="inline-flex items-center rounded-lg bg-slate-100 p-0.5 ring-1 ring-inset ring-slate-200/90"
          >
            {LABEL_DENSITY_OPTIONS.map((opt) => {
              const isActive = labelDensity === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  aria-pressed={isActive}
                  title={opt.title}
                  onClick={() => setLabelDensity(opt.value)}
                  className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                    isActive
                      ? 'bg-white text-slate-900 shadow-sm ring-1 ring-inset ring-slate-200/80'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          {/* Zoom & Fit Group */}
          <div className="inline-flex items-center rounded-lg bg-white ring-1 ring-inset ring-slate-300">
            <button
              type="button"
              disabled={zoom <= MIN_ZOOM}
              onClick={() => applyZoom(zoomRef.current - ZOOM_STEP)}
              className="rounded-l-lg p-1.5 text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-40"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => applyZoom(1)}
              className="min-w-[46px] border-x border-slate-200 px-2 py-1 font-mono text-[11px] font-medium text-slate-700 tabular-nums transition-colors hover:bg-slate-50 hover:text-indigo-700"
              title="Reset zoom to 100%"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              disabled={zoom >= MAX_ZOOM}
              onClick={() => applyZoom(zoomRef.current + ZOOM_STEP)}
              className="p-1.5 text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-40"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => fitToView(MIN_ZOOM)}
              className="inline-flex items-center gap-1 rounded-r-lg border-l border-slate-200 px-2 py-1.5 text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
              title="Fit graph to view"
            >
              <Maximize2 className="h-3 w-3" />
              <span className="hidden text-[11px] font-medium leading-none sm:inline">Fit</span>
            </button>
          </div>
        </div>
      </div>

      {/* Diff Summary Strip */}
      {activeDiff && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-indigo-100 bg-indigo-50/60 px-4 py-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-indigo-900">Architecture Diff Overlay:</span>
            <span className="inline-flex items-center gap-1 rounded-md bg-emerald-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-800">
              +{diffNorm.counts.addedNodes} added nodes
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-amber-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-800">
              ~{diffNorm.counts.modifiedNodes} modified nodes
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-rose-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-rose-800">
              -{diffNorm.counts.removedNodes} removed nodes
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700 ring-1 ring-inset ring-slate-200">
              Edges: +{diffNorm.counts.addedEdges} / -{diffNorm.counts.removedEdges}
            </span>
            {diff?.prompt_changed && (
              <span className="inline-flex items-center rounded-md bg-violet-100 px-2 py-0.5 text-[11px] font-semibold text-violet-800">
                Prompts Modified
              </span>
            )}
            {!diffNorm.hasChanges && (
              <span className="text-slate-600">Graph topology identical to comparison target.</span>
            )}
          </div>

          {hasRemovedItems && (
            <button
              type="button"
              onClick={() => setShowRemoved((prev) => !prev)}
              aria-pressed={!showRemoved}
              title={
                showRemoved
                  ? 'Hide removed ghost nodes and edges while keeping added/modified highlights'
                  : 'Show removed ghost nodes and edges'
              }
              className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium transition-colors ring-1 ring-inset ${
                showRemoved
                  ? 'bg-white/90 text-slate-700 ring-slate-300/90 hover:bg-white hover:text-rose-700'
                  : 'bg-rose-100/90 text-rose-800 ring-rose-300 hover:bg-rose-100'
              }`}
            >
              {showRemoved ? (
                <>
                  <EyeOff className="h-3 w-3" />
                  <span>Hide removed</span>
                </>
              ) : (
                <>
                  <Eye className="h-3 w-3" />
                  <span>Show removed ({showRemovedCount})</span>
                </>
              )}
            </button>
          )}
        </div>
      )}

      {/* Main Canvas + Inspector Split */}
      <div className="flex flex-col lg:flex-row">
        {/* Interactive Scrollable DAG Canvas */}
        <div
          ref={containerRef}
          onMouseDown={handleCanvasMouseDown}
          onClick={handleCanvasClick}
          className={`relative min-h-[340px] max-h-[640px] flex-1 overflow-auto select-none ${
            isPanning ? 'cursor-grabbing' : 'cursor-grab'
          }`}
          style={{
            backgroundImage:
              'radial-gradient(circle, rgba(148, 163, 184, 0.28) 1px, transparent 1px)',
            backgroundSize: '18px 18px',
            backgroundColor: '#FAFCFF',
          }}
        >
          {layout.nodes.length === 0 ? (
            <div className="flex min-h-[340px] items-center justify-center p-6 text-center text-xs text-slate-500">
              {activeDiff && !showRemoved && hasRemovedItems
                ? 'All nodes in this view were removed. Click "Show removed" above to inspect them.'
                : 'No nodes to display.'}
            </div>
          ) : (
            <div className="flex min-h-[340px] min-w-full">
              <div
                ref={stageRef}
                className="relative m-auto shrink-0"
                style={{
                  width: scaledWidth,
                  height: scaledHeight,
                }}
              >
                <div
                  style={{
                    width: layout.width,
                    height: layout.height,
                    transform: `scale(${zoom})`,
                    transformOrigin: 'top left',
                    position: 'relative',
                  }}
                >
                  {/* Layer 1: SVG Edge Paths, Halos, Leader Lines & Hit Targets */}
                  <svg
                    width={layout.width}
                    height={layout.height}
                    viewBox={`0 0 ${layout.width} ${layout.height}`}
                    className="pointer-events-none absolute inset-0 overflow-visible"
                  >
                    <defs>
                      {(
                        [
                          { id: 'normal', color: '#94A3B8' },
                          { id: 'skip', color: '#6366F1' },
                          { id: 'back', color: '#D97706' },
                          { id: 'added', color: '#059669' },
                          { id: 'removed', color: '#E11D48' },
                          { id: 'active', color: '#4F46E5' },
                        ] as const
                      ).map((m) => (
                        <marker
                          key={m.id}
                          id={`${markerIdPrefix}-${m.id}`}
                          markerUnits="userSpaceOnUse"
                          viewBox="0 0 10 10"
                          markerWidth="9"
                          markerHeight="9"
                          refX="8.5"
                          refY="5"
                          orient="auto-start-reverse"
                        >
                          <path d="M 0 1.8 L 9.5 5 L 0 8.2 z" fill={m.color} />
                        </marker>
                      ))}
                    </defs>

                    {sortedEdges.map((re) => {
                      const isDirectActive = focus?.type === 'edge' && focus.key === re.se.key;
                      const isConnected =
                        focusState.active && focusState.connectedEdgeKeys.has(re.se.key);
                      const isDimmed = focusState.active && !isConnected;
                      const { stroke, marker, strokeWidth } = getEdgeStyle(
                        re,
                        markerIdPrefix,
                        isDirectActive,
                        isConnected
                      );

                      const haloOpacity = isDimmed
                        ? 0.22
                        : isDirectActive || isConnected || re.se.status === 'added'
                        ? 0.95
                        : re.se.status === 'removed'
                        ? 0.55
                        : 0.9;

                      const pathOpacity = isDimmed
                        ? 0.2
                        : re.se.status === 'removed'
                        ? isDirectActive
                          ? 1
                          : isConnected
                          ? 0.85
                          : 0.55
                        : isDirectActive || isConnected
                        ? 1
                        : 0.92;

                      let leaderSegment: { x1: number; y1: number; x2: number; y2: number } | null =
                        null;
                      if (re.label && re.label.displaced && isEdgeLabelVisible(re)) {
                        const pt = nearestPointOnRectEdge(
                          re.label.anchorX,
                          re.label.anchorY,
                          re.label.rect
                        );
                        if (Math.hypot(pt.x - re.label.anchorX, pt.y - re.label.anchorY) >= 4) {
                          leaderSegment = {
                            x1: re.label.anchorX,
                            y1: re.label.anchorY,
                            x2: pt.x,
                            y2: pt.y,
                          };
                        }
                      }

                      return (
                        <g key={re.se.key}>
                          <path
                            d={re.d}
                            fill="none"
                            stroke="#FAFCFF"
                            strokeWidth={strokeWidth + 4.5}
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            opacity={haloOpacity}
                          />
                          <path
                            d={re.d}
                            fill="none"
                            stroke={stroke}
                            strokeWidth={strokeWidth}
                            strokeDasharray={re.dash}
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            markerEnd={marker}
                            opacity={pathOpacity}
                          />
                          {leaderSegment && (
                            <line
                              x1={leaderSegment.x1}
                              y1={leaderSegment.y1}
                              x2={leaderSegment.x2}
                              y2={leaderSegment.y2}
                              stroke={stroke}
                              strokeWidth={1}
                              strokeDasharray="2 2"
                              opacity={
                                isDimmed ? 0.15 : isDirectActive || isConnected ? 0.8 : 0.45
                              }
                            />
                          )}
                          <path
                            d={re.d}
                            fill="none"
                            stroke="transparent"
                            strokeWidth={14}
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            data-graph-interactive="true"
                            className="cursor-pointer"
                            style={{ pointerEvents: 'stroke' }}
                            onMouseEnter={() => setHovered({ type: 'edge', key: re.se.key })}
                            onMouseLeave={() =>
                              setHovered((prev) =>
                                prev?.type === 'edge' && prev.key === re.se.key ? null : prev
                              )
                            }
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelection((prev) =>
                                prev?.type === 'edge' && prev.key === re.se.key
                                  ? null
                                  : { type: 'edge', key: re.se.key }
                              );
                            }}
                          />
                        </g>
                      );
                    })}
                  </svg>

                  {/* Layer 2: HTML Node Cards */}
                  {layout.nodes.map((item) => {
                    const visual = getNodeVisual(item.node.type);
                    const Icon = visual.icon;
                    const isSelected = selection?.type === 'node' && selection.id === item.node.id;
                    const isHoveredNode = hovered?.type === 'node' && hovered.id === item.node.id;
                    const isPrimary = focusState.primaryNodeId === item.node.id;
                    const isConnected =
                      focusState.active && focusState.connectedNodeIds.has(item.node.id);
                    const configCount = item.node.config
                      ? Object.keys(item.node.config).length
                      : 0;

                    let cardSurface = '';
                    if (item.status === 'added') {
                      cardSurface = isSelected
                        ? 'border-indigo-500 bg-emerald-50/45 ring-2 ring-indigo-500/80 shadow-md'
                        : 'border-emerald-400/90 bg-emerald-50/35 ring-1 ring-emerald-500/20 shadow-sm hover:border-emerald-500 hover:shadow';
                    } else if (item.status === 'modified') {
                      cardSurface = isSelected
                        ? 'border-indigo-500 bg-amber-50/45 ring-2 ring-indigo-500/80 shadow-md'
                        : 'border-amber-400/90 bg-amber-50/35 ring-1 ring-amber-500/20 shadow-sm hover:border-amber-500 hover:shadow';
                    } else if (item.status === 'removed') {
                      cardSurface = isSelected
                        ? 'border-dashed border-indigo-500 bg-rose-50/40 ring-2 ring-indigo-500/80 shadow-md'
                        : 'border-dashed border-rose-300 bg-rose-50/30 shadow-sm hover:border-rose-400 hover:shadow';
                    } else {
                      cardSurface = isSelected
                        ? 'border-indigo-500 bg-white ring-2 ring-indigo-500/80 shadow-md'
                        : isHoveredNode
                        ? 'border-indigo-300 bg-white shadow'
                        : 'border-slate-200/95 bg-white shadow-sm hover:border-indigo-300 hover:shadow';
                    }

                    let opacityClass = 'opacity-100';
                    if (focusState.active) {
                      if (isPrimary) {
                        opacityClass = 'opacity-100';
                      } else if (isConnected) {
                        opacityClass = item.status === 'removed' ? 'opacity-85' : 'opacity-100';
                      } else {
                        opacityClass = 'opacity-35';
                      }
                    } else if (item.status === 'removed') {
                      opacityClass = 'opacity-55 hover:opacity-100 focus-visible:opacity-100';
                    }

                    const nodeTitle = `${item.node.label} [${item.node.type}]${
                      item.status !== 'normal' ? ` (${item.status.toUpperCase()})` : ''
                    }${item.node.description ? ` — ${item.node.description}` : ''}`;

                    return (
                      <button
                        key={item.node.id}
                        type="button"
                        data-graph-interactive="true"
                        title={nodeTitle}
                        aria-pressed={isSelected}
                        onMouseEnter={() => setHovered({ type: 'node', id: item.node.id })}
                        onMouseLeave={() =>
                          setHovered((prev) =>
                            prev?.type === 'node' && prev.id === item.node.id ? null : prev
                          )
                        }
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelection((prev) =>
                            prev?.type === 'node' && prev.id === item.node.id
                              ? null
                              : { type: 'node', id: item.node.id }
                          );
                        }}
                        style={{
                          position: 'absolute',
                          left: item.x,
                          top: item.y,
                          width: item.width,
                          height: item.height,
                        }}
                        className={`group flex flex-col justify-between overflow-hidden rounded-xl border py-2 pl-3.5 pr-3 text-left transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 ${
                          isPrimary || isSelected ? 'z-[15]' : 'z-10'
                        } ${cardSurface} ${opacityClass}`}
                      >
                        <span
                          aria-hidden="true"
                          className={`pointer-events-none absolute inset-y-0 left-0 w-1 ${visual.accentBar}`}
                        />

                        <div className="min-w-0">
                          <div className="flex items-start gap-2">
                            <div
                              className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ring-1 ring-inset ring-black/[0.04] ${visual.iconBg} ${visual.iconText}`}
                            >
                              <Icon className="h-3.5 w-3.5" />
                            </div>
                            <div
                              className={`min-w-0 flex-1 line-clamp-2 break-words text-[12.5px] font-semibold leading-[1.3] ${
                                item.status === 'removed'
                                  ? 'text-slate-600 line-through decoration-rose-400/70'
                                  : 'text-slate-900'
                              }`}
                            >
                              {item.node.label}
                            </div>
                          </div>

                          <div className="mt-1.5 flex min-w-0 items-center gap-1.5">
                            <span className="truncate rounded bg-slate-100/90 px-1.5 py-0.5 font-mono text-[9.5px] font-medium uppercase leading-none tracking-wide text-slate-600 ring-1 ring-inset ring-slate-200/70">
                              {visual.label}
                            </span>
                            {configCount > 0 && (
                              <span className="shrink-0 rounded bg-slate-50 px-1 py-0.5 font-mono text-[9px] leading-none text-slate-500 ring-1 ring-inset ring-slate-200/60 tabular-nums">
                                {configCount} cfg
                              </span>
                            )}
                            {item.status !== 'normal' && (
                              <span
                                className={`ml-auto inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[8.5px] font-bold uppercase leading-none tracking-wider ring-1 ring-inset ${
                                  item.status === 'added'
                                    ? 'bg-emerald-600 text-white ring-emerald-700/80'
                                    : item.status === 'modified'
                                    ? 'bg-amber-100 text-amber-900 ring-amber-400/80'
                                    : 'bg-rose-100 text-rose-800 ring-rose-300/90'
                                }`}
                              >
                                {item.status === 'modified' && (
                                  <span
                                    aria-hidden="true"
                                    className="h-1.5 w-1.5 rounded-full bg-amber-500"
                                  />
                                )}
                                {item.status}
                              </span>
                            )}
                          </div>
                        </div>

                        <p
                          className={`mt-1 line-clamp-2 break-words text-[10.5px] leading-[1.35] ${
                            item.node.description
                              ? 'text-slate-500'
                              : 'font-mono text-[10px] text-slate-400'
                          }`}
                        >
                          {item.node.description || item.node.id}
                        </p>
                      </button>
                    );
                  })}

                  {/* Layer 2.5: Subtle Port Anchor Dots (unclipped outside cards) */}
                  {layout.nodes.flatMap((item) => {
                    const ports: PortAnchor[] = layout.portsByNodeId[item.node.id] ?? [];
                    return ports.map((port) => {
                      const edge = edgeByKey.get(port.edgeKey);
                      const edgeStatus = edge?.se.status ?? 'normal';
                      const isPortActive =
                        focusState.active &&
                        (focusState.primaryEdgeKey === port.edgeKey ||
                          focusState.connectedEdgeKeys.has(port.edgeKey));
                      const isPortDimmed = focusState.active && !isPortActive;
                      const isRemoved = item.status === 'removed' || edgeStatus === 'removed';

                      let borderColor = 'border-slate-400';
                      if (edgeStatus === 'added') borderColor = 'border-emerald-500';
                      else if (edgeStatus === 'removed') borderColor = 'border-rose-400';
                      else if (isPortActive) borderColor = 'border-indigo-600';
                      else if (edge?.se.isBackEdge) borderColor = 'border-amber-500';
                      else if (edge?.se.isSkipEdge) borderColor = 'border-indigo-400';

                      const opacityClass = isPortDimmed
                        ? 'opacity-20'
                        : isRemoved && !isPortActive
                        ? 'opacity-55'
                        : 'opacity-100';

                      return (
                        <span
                          key={`port-${port.nodeId}-${port.edgeKey}-${port.kind}`}
                          aria-hidden="true"
                          style={{
                            position: 'absolute',
                            left: port.x,
                            top: port.y,
                            transform: isPortActive
                              ? 'translate(-50%, -50%) scale(1.25)'
                              : 'translate(-50%, -50%)',
                          }}
                          className={`pointer-events-none h-1.5 w-1.5 rounded-full border-[1.5px] bg-white transition-all duration-150 ${borderColor} ${opacityClass} ${
                            isPortActive ? 'z-[16]' : 'z-[12]'
                          }`}
                        />
                      );
                    });
                  })}

                  {/* Layer 3: Clickable Edge Label Pills */}
                  {sortedEdges.map((re) => {
                    const label = re.label;
                    if (!label || !isEdgeLabelVisible(re)) return null;

                    const isDirect = focus?.type === 'edge' && focus.key === re.se.key;
                    const isSelectedEdge =
                      selection?.type === 'edge' && selection.key === re.se.key;
                    const isConnected =
                      focusState.active && focusState.connectedEdgeKeys.has(re.se.key);

                    let pillTone =
                      'bg-white/95 text-slate-700 border-slate-200/95 hover:border-indigo-300 hover:text-slate-900';
                    if (re.se.status === 'removed') {
                      pillTone =
                        'bg-rose-50/85 text-rose-700 border-rose-200 border-dashed hover:border-rose-400 hover:bg-rose-50';
                    } else if (re.se.status === 'added' && re.se.isBackEdge) {
                      pillTone =
                        'bg-emerald-50/95 text-emerald-800 border-emerald-300 border-dashed hover:border-emerald-500';
                    } else if (re.se.status === 'added') {
                      pillTone =
                        'bg-emerald-50/95 text-emerald-800 border-emerald-300 hover:border-emerald-500';
                    } else if (re.se.isBackEdge) {
                      pillTone =
                        'bg-amber-50/95 text-amber-900 border-amber-300 hover:border-amber-400';
                    } else if (re.se.isSkipEdge) {
                      pillTone =
                        'bg-white/95 text-indigo-800 border-indigo-200 hover:border-indigo-400';
                    }

                    const activeRing =
                      isDirect || isSelectedEdge
                        ? re.se.status === 'added'
                          ? 'ring-2 ring-emerald-500/35 shadow-md'
                          : re.se.status === 'removed'
                          ? 'ring-2 ring-rose-500/35 shadow-md'
                          : 'ring-2 ring-indigo-500/35 shadow-md'
                        : 'shadow-sm';

                    let opacityClass = 'opacity-100';
                    if (focusState.active && !isConnected) {
                      opacityClass = 'opacity-20';
                    } else if (re.se.status === 'removed') {
                      opacityClass = isDirect
                        ? 'opacity-100'
                        : isConnected
                        ? 'opacity-85'
                        : 'opacity-55 hover:opacity-100';
                    } else if (
                      labelDensity === 'auto' &&
                      label.dimmedInAuto &&
                      !isDirect &&
                      !isConnected
                    ) {
                      opacityClass = 'opacity-65 hover:opacity-100';
                    }

                    const kindTag = re.se.isBackEdge
                      ? 'retry loop'
                      : re.se.isSkipEdge
                      ? 'skip edge'
                      : 'edge';
                    const statusTag = re.se.status !== 'normal' ? `, ${re.se.status}` : '';
                    const pillTitle = `${label.text} (${kindTag}${statusTag})`;

                    return (
                      <button
                        key={`lbl-${re.se.key}`}
                        type="button"
                        data-graph-interactive="true"
                        title={pillTitle}
                        aria-pressed={selection?.type === 'edge' && selection.key === re.se.key}
                        onMouseEnter={() => setHovered({ type: 'edge', key: re.se.key })}
                        onMouseLeave={() =>
                          setHovered((prev) =>
                            prev?.type === 'edge' && prev.key === re.se.key ? null : prev
                          )
                        }
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelection((prev) =>
                            prev?.type === 'edge' && prev.key === re.se.key
                              ? null
                              : { type: 'edge', key: re.se.key }
                          );
                        }}
                        style={{
                          position: 'absolute',
                          left: label.x,
                          top: label.y,
                          transform: 'translate(-50%, -50%)',
                          width: 'max-content',
                          maxWidth: GRAPH_LAYOUT.labelMaxWidth,
                        }}
                        className={`font-sans text-[10px] font-medium leading-[14px] px-2 py-1 border rounded-full whitespace-normal break-words text-center cursor-pointer backdrop-blur-sm transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                          isDirect ? 'z-30' : isConnected ? 'z-[25]' : 'z-20'
                        } ${pillTone} ${activeRing} ${opacityClass}`}
                      >
                        <span className="line-clamp-2">{label.displayText}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Click-to-Inspect Side Panel (Node or Edge) */}
        {(selectedNode || selectedEdge) && (
          <aside className="flex w-full shrink-0 flex-col gap-3.5 border-t border-slate-200 bg-white p-4 lg:max-h-[640px] lg:w-80 lg:overflow-y-auto lg:border-l lg:border-t-0 xl:w-[340px]">
            {selectedNode && (() => {
              const visual = getNodeVisual(selectedNode.node.type);
              const Icon = visual.icon;
              return (
                <>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2.5">
                      <div
                        className={`mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${visual.iconBg} ${visual.iconText}`}
                      >
                        <Icon className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] uppercase text-slate-600">
                            {selectedNode.node.type}
                          </span>
                          {selectedNode.status !== 'normal' && (
                            <span
                              className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                                selectedNode.status === 'added'
                                  ? 'bg-emerald-100 text-emerald-800'
                                  : selectedNode.status === 'modified'
                                  ? 'bg-amber-100 text-amber-800'
                                  : 'bg-rose-100 text-rose-800'
                              }`}
                            >
                              {selectedNode.status}
                            </span>
                          )}
                        </div>
                        <h4 className="mt-1 break-words text-sm font-semibold leading-snug text-slate-900">
                          {selectedNode.node.label}
                        </h4>
                        <p className="break-all font-mono text-[11px] text-slate-400">
                          {selectedNode.node.id}
                        </p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelection(null)}
                      className="shrink-0 rounded-md p-1 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
                      title="Close inspector"
                      aria-label="Close inspector"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>

                  {selectedNode.node.description && (
                    <p className="whitespace-pre-wrap break-words text-xs leading-relaxed text-slate-600">
                      {selectedNode.node.description}
                    </p>
                  )}

                  {/* Modified Diff Details */}
                  {selectedNode.status === 'modified' && selectedNode.modInfo && (
                    <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-xs">
                      <div className="mb-1.5 font-semibold text-amber-900">Changes vs Parent</div>
                      {selectedNode.modInfo.changes &&
                      !Array.isArray(selectedNode.modInfo.changes) ? (
                        <div className="space-y-1.5 font-mono text-[11px]">
                          {Object.entries(selectedNode.modInfo.changes).map(([k, val]) => {
                            const obj = val as { before?: unknown; after?: unknown } | null;
                            return (
                              <div
                                key={k}
                                className="rounded bg-white/80 p-1.5 ring-1 ring-amber-200/80"
                              >
                                <div className="font-semibold text-slate-700">{k}</div>
                                {obj &&
                                typeof obj === 'object' &&
                                ('before' in obj || 'after' in obj) ? (
                                  <div className="mt-0.5 space-y-0.5">
                                    <div className="break-all text-rose-700 line-through">
                                      {stringifyCompact(obj.before)}
                                    </div>
                                    <div className="break-all text-emerald-700">
                                      {stringifyCompact(obj.after)}
                                    </div>
                                  </div>
                                ) : (
                                  <div className="break-all text-slate-600">
                                    {stringifyCompact(val)}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      ) : Array.isArray(selectedNode.modInfo.changes) ? (
                        <div className="space-y-1.5 font-mono text-[11px]">
                          {selectedNode.modInfo.changes.map((c, idx) => (
                            <div
                              key={idx}
                              className="rounded bg-white/80 p-1.5 ring-1 ring-amber-200/80"
                            >
                              <div className="font-semibold text-slate-700">
                                {c.field ?? 'changed'}
                              </div>
                              <div className="break-all text-rose-700 line-through">
                                {stringifyCompact(c.before ?? c.a_value)}
                              </div>
                              <div className="break-all text-emerald-700">
                                {stringifyCompact(c.after ?? c.b_value)}
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="font-mono text-[11px] text-amber-800">
                          Node configuration or label updated.
                        </div>
                      )}
                    </div>
                  )}

                  {/* Node Config */}
                  <div>
                    <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Node Configuration
                    </div>
                    {selectedNode.node.config &&
                    Object.keys(selectedNode.node.config).length > 0 ? (
                      <div className="divide-y divide-slate-200/80 rounded-lg border border-slate-200 bg-slate-50">
                        {Object.entries(selectedNode.node.config).map(([k, v]) => (
                          <div
                            key={k}
                            className="flex items-start justify-between gap-2 px-2.5 py-1.5 text-xs"
                          >
                            <span className="shrink-0 font-mono text-[11px] text-slate-500">
                              {k}
                            </span>
                            <span className="break-all text-right font-mono text-[11px] text-slate-800">
                              {stringifyCompact(v)}
                            </span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="rounded-lg border border-dashed border-slate-200 px-3 py-2 text-xs text-slate-400">
                        No explicit config parameters.
                      </div>
                    )}
                  </div>

                  {/* Incoming & Outgoing Connections */}
                  <div className="space-y-2.5 text-xs">
                    {renderConnectionSection('Incoming', incomingEdges, 'incoming', 'Entry node')}
                    {renderConnectionSection(
                      'Outgoing',
                      outgoingEdges,
                      'outgoing',
                      'Terminal node'
                    )}
                  </div>
                </>
              );
            })()}

            {selectedEdge && (() => {
              const { se } = selectedEdge;
              const rawLabel = (se.edge.label ?? '').trim();
              const rawCondition = (se.edge.condition ?? '').trim();
              const hasDistinctCondition =
                Boolean(rawCondition) && rawCondition.toLowerCase() !== rawLabel.toLowerCase();

              const notes: string[] = [];
              if (se.status === 'added') notes.push('Added compared to reference');
              if (se.status === 'removed') notes.push('Removed from reference');
              if (se.isBackEdge) notes.push('Back-edge retry loop');
              if (se.isSkipEdge) notes.push('Multi-layer skip connection');

              return (
                <>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-slate-700">
                          Edge
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                            se.isBackEdge
                              ? 'bg-amber-100 text-amber-800'
                              : se.isSkipEdge
                              ? 'bg-indigo-100 text-indigo-800'
                              : 'bg-slate-100 text-slate-600'
                          }`}
                        >
                          {se.isBackEdge ? 'retry loop' : se.isSkipEdge ? 'skip' : 'normal'}
                        </span>
                        {se.status !== 'normal' && (
                          <span
                            className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase ${
                              se.status === 'added'
                                ? 'bg-emerald-100 text-emerald-800'
                                : 'bg-rose-100 text-rose-800'
                            }`}
                          >
                            {se.status}
                          </span>
                        )}
                      </div>
                      <h4 className="mt-1 text-sm font-semibold text-slate-900">
                        Transition Details
                      </h4>
                      {se.edge.id && (
                        <p className="break-all font-mono text-[11px] text-slate-400">
                          {se.edge.id}
                        </p>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelection(null)}
                      className="shrink-0 rounded-md p-1 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
                      title="Close inspector"
                      aria-label="Close inspector"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>

                  {/* Route Card */}
                  <div>
                    <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Route
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2">
                      {renderEndpointChip('Source', se.edge.source)}
                      <div className="my-1 flex justify-center">
                        <ArrowDown className="h-3.5 w-3.5 text-slate-400" />
                      </div>
                      {renderEndpointChip('Target', se.edge.target)}
                    </div>
                  </div>

                  {/* Label & Condition */}
                  <div>
                    <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Label &amp; Condition
                    </div>
                    {!rawLabel && !rawCondition ? (
                      <div className="rounded-lg border border-dashed border-slate-200 px-3 py-2 text-xs text-slate-400">
                        Unlabeled transition
                      </div>
                    ) : (
                      <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs">
                        {rawLabel && (
                          <div>
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                              Label
                            </div>
                            <p className="mt-0.5 whitespace-pre-wrap break-words text-slate-800">
                              {se.isBackEdge ? '↻ ' : ''}
                              {rawLabel}
                            </p>
                          </div>
                        )}
                        {hasDistinctCondition && (
                          <div>
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                              Condition
                            </div>
                            <p className="mt-0.5 whitespace-pre-wrap break-words font-mono text-[11px] text-slate-700">
                              {rawCondition}
                            </p>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {notes.length > 0 && (
                    <div
                      className={`rounded-lg border px-3 py-2 text-[11px] leading-relaxed ${
                        se.status === 'added'
                          ? 'border-emerald-200 bg-emerald-50/60 text-emerald-800'
                          : se.status === 'removed'
                          ? 'border-rose-200 bg-rose-50/60 text-rose-800'
                          : se.isBackEdge
                          ? 'border-amber-200 bg-amber-50/60 text-amber-900'
                          : 'border-indigo-200 bg-indigo-50/60 text-indigo-800'
                      }`}
                    >
                      {notes.join(' · ')}
                    </div>
                  )}
                </>
              );
            })()}
          </aside>
        )}
      </div>

      {/* Compact Legend Footer Bar */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-t border-slate-200 bg-slate-50/70 px-4 py-2 text-[10.5px] text-slate-600">
        <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1">
          <span className="inline-flex items-center gap-1.5">
            <svg width="16" height="6" viewBox="0 0 16 6" aria-hidden="true">
              <line x1="0" y1="3" x2="16" y2="3" stroke="#94A3B8" strokeWidth="2" />
            </svg>
            Normal
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="16" height="6" viewBox="0 0 16 6" aria-hidden="true">
              <line x1="0" y1="3" x2="16" y2="3" stroke="#6366F1" strokeWidth="2" />
            </svg>
            Skip
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="16" height="6" viewBox="0 0 16 6" aria-hidden="true">
              <line
                x1="0"
                y1="3"
                x2="16"
                y2="3"
                stroke="#D97706"
                strokeWidth="2"
                strokeDasharray="4 2.5"
              />
            </svg>
            Retry
          </span>

          {activeDiff && (
            <>
              <span aria-hidden="true" className="h-3 w-px bg-slate-300/80" />
              <span className="inline-flex items-center gap-1.5">
                <svg width="16" height="6" viewBox="0 0 16 6" aria-hidden="true">
                  <line x1="0" y1="3" x2="16" y2="3" stroke="#059669" strokeWidth="2" />
                </svg>
                Added
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  aria-hidden="true"
                  className="inline-block h-2.5 w-3.5 rounded-[3px] border border-amber-400 bg-amber-50"
                />
                Modified
              </span>
              <span className="inline-flex items-center gap-1.5">
                <svg width="16" height="6" viewBox="0 0 16 6" aria-hidden="true">
                  <line
                    x1="0"
                    y1="3"
                    x2="16"
                    y2="3"
                    stroke="#E11D48"
                    strokeWidth="2"
                    strokeDasharray="4 2.5"
                  />
                </svg>
                Removed
              </span>
            </>
          )}
        </div>

        <span className="text-slate-400">
          Drag to pan · Ctrl+scroll to zoom · Click node or edge to inspect
        </span>
      </div>
    </div>
  );
};
