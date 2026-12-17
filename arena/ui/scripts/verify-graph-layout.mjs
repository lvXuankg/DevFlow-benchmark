#!/usr/bin/env node
/**
 * Deterministic verification script for DevFlow Arena ArchitectureGraphViewer layout.
 *
 * Bundles `arena/ui/src/utils/graphLayout.ts` and `arena/ui/src/utils/diff.ts` into a
 * temporary ESM module using the existing `esbuild` in `arena/ui/node_modules` (zero
 * extra dependencies), then verifies geometric and semantic invariants across:
 *   - Every real graph in `submissions/ ** /architecture.json` (including all 5
 *     category graphs inside `submissions/baseline_v0/architecture.json`)
 *   - Every parent-vs-child diff pair (from `parent_id`, including `v0`) plus
 *     consecutive same-agent version pairs, computed with an exact JS port of
 *     `arena/api/app/services/graph_diff.py:compute_architecture_diff`
 *   - Targeted synthetic stress cases (parallel edges, self-loop, top-to-top
 *     back-edge, bottom-to-bottom skip-edge, added/removed back-edge dash,
 *     `showRemoved: false` counts/statuses, empty graph, dense crossing/4-port,
 *     same-layer edge, and `labelDensity` placement stability)
 *
 * Exit code: 0 if all invariants pass, 1 otherwise.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const UI_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(UI_DIR, '..', '..');
const SUBMISSIONS_DIR = path.join(REPO_ROOT, 'submissions');

const requireFromUi = createRequire(path.join(UI_DIR, 'package.json'));
const esbuild = requireFromUi('esbuild');

// ---------------------------------------------------------------------------
// Bundle graphLayout.ts + diff.ts with esbuild into os.tmpdir()
// ---------------------------------------------------------------------------

async function loadLayoutModules() {
  const graphLayoutPath = path.join(UI_DIR, 'src', 'utils', 'graphLayout.ts');
  const diffPath = path.join(UI_DIR, 'src', 'utils', 'diff.ts');

  if (!fs.existsSync(graphLayoutPath)) {
    throw new Error(`Missing target module: ${graphLayoutPath}`);
  }
  if (!fs.existsSync(diffPath)) {
    throw new Error(`Missing target module: ${diffPath}`);
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'devflow-graph-verify-'));
  const outFile = path.join(tmpDir, 'bundle.mjs');
  const glImport = graphLayoutPath.replace(/\\/g, '/');
  const diffImport = diffPath.replace(/\\/g, '/');

  try {
    await esbuild.build({
      stdin: {
        contents: `
          export * as graphLayout from ${JSON.stringify(glImport)};
          export * as diffUtil from ${JSON.stringify(diffImport)};
        `,
        resolveDir: UI_DIR,
        loader: 'ts',
      },
      bundle: true,
      format: 'esm',
      platform: 'node',
      target: 'node20',
      sourcemap: 'inline',
      outfile: outFile,
      logLevel: 'silent',
    });

    const mod = await import(pathToFileURL(outFile).href);
    return {
      graphLayout: mod.graphLayout,
      diffUtil: mod.diffUtil,
      cleanup: () => {
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          // Ignore cleanup errors on exit.
        }
      },
    };
  } catch (err) {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup errors.
    }
    throw err;
  }
}

// ---------------------------------------------------------------------------
// Exact JS port of arena/api/app/services/graph_diff.py:compute_architecture_diff
// ---------------------------------------------------------------------------

function isPlainObject(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

function deepEqual(a, b) {
  // Match Python `dict.get(k)` returning None for missing keys vs JSON null.
  const normA = a === undefined ? null : a;
  const normB = b === undefined ? null : b;
  if (normA === normB) return true;
  if (typeof normA !== typeof normB) return false;
  if (normA === null || normB === null) return false;
  if (Array.isArray(normA) && Array.isArray(normB)) {
    if (normA.length !== normB.length) return false;
    for (let i = 0; i < normA.length; i++) {
      if (!deepEqual(normA[i], normB[i])) return false;
    }
    return true;
  }
  if (isPlainObject(normA) && isPlainObject(normB)) {
    const keysA = Object.keys(normA);
    const keysB = Object.keys(normB);
    if (keysA.length !== keysB.length) return false;
    for (const k of keysA) {
      if (!Object.prototype.hasOwnProperty.call(normB, k)) return false;
      if (!deepEqual(normA[k], normB[k])) return false;
    }
    return true;
  }
  return false;
}

function normalizeGraph(graph) {
  if (!isPlainObject(graph)) return { nodes: [], edges: [] };
  const rawNodes = Array.isArray(graph.nodes) ? graph.nodes : [];
  const rawEdges = Array.isArray(graph.edges) ? graph.edges : [];
  const nodes = rawNodes.filter((n) => isPlainObject(n) && Boolean(n.id));
  const edges = rawEdges.filter((e) => isPlainObject(e) && Boolean(e.source) && Boolean(e.target));
  return { nodes, edges };
}

function edgeSignature(edge) {
  return JSON.stringify([
    String(edge.source ?? ''),
    String(edge.target ?? ''),
    String(edge.label || ''),
    String(edge.condition || ''),
  ]);
}

function diffNodeFields(nodeA, nodeB) {
  const changes = [];
  for (const field of ['label', 'type', 'description']) {
    const valA = nodeA[field] === undefined ? null : nodeA[field];
    const valB = nodeB[field] === undefined ? null : nodeB[field];
    if (!deepEqual(valA, valB)) {
      changes.push({ field, before: valA, after: valB });
    }
  }
  const cfgA = isPlainObject(nodeA.config) ? nodeA.config : {};
  const cfgB = isPlainObject(nodeB.config) ? nodeB.config : {};
  const allKeys = Array.from(new Set([...Object.keys(cfgA), ...Object.keys(cfgB)])).sort();
  for (const key of allKeys) {
    const valA = cfgA[key] === undefined ? null : cfgA[key];
    const valB = cfgB[key] === undefined ? null : cfgB[key];
    if (!deepEqual(valA, valB)) {
      changes.push({ field: `config.${key}`, before: valA, after: valB });
    }
  }
  return changes;
}

function computeArchitectureDiff(graphA, graphB) {
  const { nodes: nodesA, edges: edgesA } = normalizeGraph(graphA);
  const { nodes: nodesB, edges: edgesB } = normalizeGraph(graphB);

  const mapA = new Map();
  for (const n of nodesA) mapA.set(String(n.id), n);
  const mapB = new Map();
  for (const n of nodesB) mapB.set(String(n.id), n);

  const added_nodes = [];
  for (const [nid, nodeB] of mapB.entries()) {
    if (!mapA.has(nid)) added_nodes.push(nodeB);
  }
  const removed_nodes = [];
  for (const [nid, nodeA] of mapA.entries()) {
    if (!mapB.has(nid)) removed_nodes.push(nodeA);
  }

  const modified_nodes = [];
  for (const [nid, nodeB] of mapB.entries()) {
    if (!mapA.has(nid)) continue;
    const nodeA = mapA.get(nid);
    const changes = diffNodeFields(nodeA, nodeB);
    if (changes.length > 0) {
      modified_nodes.push({
        id: nid,
        label: nodeB.label ?? nid,
        type: nodeB.type ?? '',
        before: nodeA,
        after: nodeB,
        changes,
      });
    }
  }

  const edgeMapA = new Map();
  for (const e of edgesA) edgeMapA.set(edgeSignature(e), e);
  const edgeMapB = new Map();
  for (const e of edgesB) edgeMapB.set(edgeSignature(e), e);

  const added_edges = [];
  for (const [sig, e] of edgeMapB.entries()) {
    if (!edgeMapA.has(sig)) added_edges.push(e);
  }
  const removed_edges = [];
  for (const [sig, e] of edgeMapA.entries()) {
    if (!edgeMapB.has(sig)) removed_edges.push(e);
  }

  return {
    has_parent: true,
    added_nodes,
    removed_nodes,
    modified_nodes,
    added_edges,
    removed_edges,
  };
}

// ---------------------------------------------------------------------------
// Discover real graphs & diff pairs under submissions/
// ---------------------------------------------------------------------------

function walkArchitectureFiles(dir) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === '__pycache__' || entry.name === 'node_modules') continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkArchitectureFiles(full));
    } else if (entry.isFile() && entry.name === 'architecture.json') {
      results.push(full);
    }
  }
  return results.sort((a, b) => a.localeCompare(b));
}

function parseVersionNumber(versionTag) {
  const m = String(versionTag ?? '').match(/(\d+)/);
  return m ? Number(m[1]) : Number.MAX_SAFE_INTEGER;
}

function discoverRealCorpus() {
  const files = walkArchitectureFiles(SUBMISSIONS_DIR);
  const graphs = [];
  const baselineByCategory = new Map();
  const submissions = [];
  const bySlug = new Map();

  for (const file of files) {
    const rel = path.relative(REPO_ROOT, file).replace(/\\/g, '/');
    const raw = JSON.parse(fs.readFileSync(file, 'utf8'));

    if (rel === 'submissions/baseline_v0/architecture.json') {
      for (const category of Object.keys(raw).sort()) {
        const g = raw[category];
        if (!isPlainObject(g) || !Array.isArray(g.nodes) || !Array.isArray(g.edges)) continue;
        const entry = {
          name: `baseline_v0/${category}`,
          category,
          graph: { nodes: g.nodes, edges: g.edges },
          file: rel,
          isBaseline: true,
        };
        graphs.push(entry);
        baselineByCategory.set(category, entry);
      }
      continue;
    }

    const category = raw.category || path.basename(path.dirname(path.dirname(file)));
    const agentId = raw.agent_id || 'unknown';
    const versionTag = raw.version_tag || path.basename(path.dirname(file));
    const slug = `${agentId}-${String(category).replace(/_/g, '-')}-${versionTag}`;
    const graph = isPlainObject(raw.architecture_graph)
      ? raw.architecture_graph
      : { nodes: raw.nodes ?? [], edges: raw.edges ?? [] };

    const entry = {
      name: `${category}/${agentId}_${versionTag}`,
      rel,
      file: rel,
      slug,
      category,
      agentId,
      versionTag,
      parentId: raw.parent_id ?? null,
      graph: { nodes: graph.nodes ?? [], edges: graph.edges ?? [] },
      isBaseline: false,
    };
    graphs.push(entry);
    submissions.push(entry);
    bySlug.set(slug, entry);
  }

  // Build deduplicated diff pairs:
  // 1) Explicit parent_id -> child links (including baseline_v0/<category>)
  // 2) Consecutive version pairs within each (category, agentId)
  const diffPairs = [];
  const seenPairs = new Set();

  function addPair(parentEntry, childEntry, kind) {
    const pairKey = `${parentEntry.name} -> ${childEntry.name}`;
    if (seenPairs.has(pairKey)) return;
    seenPairs.add(pairKey);
    diffPairs.push({
      name: `diff(${childEntry.category}): ${shortLabel(parentEntry)} -> ${shortLabel(childEntry)}`,
      kind,
      category: childEntry.category,
      parent: parentEntry,
      child: childEntry,
      diff: computeArchitectureDiff(parentEntry.graph, childEntry.graph),
    });
  }

  function shortLabel(entry) {
    if (entry.isBaseline) return 'baseline_v0';
    return `${entry.agentId}_${entry.versionTag}`;
  }

  for (const sub of submissions) {
    if (!sub.parentId) continue;
    if (sub.parentId === 'v0') {
      const base = baselineByCategory.get(sub.category);
      if (base) addPair(base, sub, 'parent');
    } else if (bySlug.has(sub.parentId)) {
      addPair(bySlug.get(sub.parentId), sub, 'parent');
    } else {
      throw new Error(`Unresolved parent_id "${sub.parentId}" in ${sub.file}`);
    }
  }

  const groups = new Map();
  for (const sub of submissions) {
    const gk = `${sub.category}::${sub.agentId}`;
    if (!groups.has(gk)) groups.set(gk, []);
    groups.get(gk).push(sub);
  }
  for (const list of groups.values()) {
    list.sort(
      (a, b) =>
        parseVersionNumber(a.versionTag) - parseVersionNumber(b.versionTag) ||
        a.versionTag.localeCompare(b.versionTag)
    );
    for (let i = 0; i + 1 < list.length; i++) {
      addPair(list[i], list[i + 1], 'consecutive');
    }
  }

  return { fileCount: files.length, graphs, diffPairs };
}

// ---------------------------------------------------------------------------
// Synthetic stress cases
// ---------------------------------------------------------------------------

function makeNode(id, label = id, type = 'llm', description = '') {
  return { id, label, type, description };
}

function buildSyntheticCases() {
  const cases = [];

  // 1. Distinct parallel edges A -> B + duplicate identical B -> C (normal)
  const parallelGraph = {
    nodes: [
      makeNode('A', 'Classifier Router', 'router', 'Routes to primary or fallback branch'),
      makeNode('B', 'Execution Worker', 'llm', 'Runs selected branch'),
      makeNode('C', 'Output Sink', 'output', 'Final normalized output'),
    ],
    edges: [
      { id: 'p1', source: 'A', target: 'B', label: 'high confidence', condition: 'score >= 0.85' },
      { id: 'p2', source: 'A', target: 'B', label: 'low confidence', condition: 'score < 0.85' },
      { source: 'B', target: 'C', label: 'emit result' },
      { source: 'B', target: 'C', label: 'emit result' },
    ],
  };
  cases.push({
    name: 'synth: parallel_edges_normal',
    graph: parallelGraph,
    diff: null,
    assertExtra(result) {
      const ab = result.edges.filter((e) => e.se.edge.source === 'A' && e.se.edge.target === 'B');
      if (ab.length !== 2) {
        return [`expected 2 distinct A->B parallel edges, got ${ab.length}`];
      }
      const bc = result.edges.filter((e) => e.se.edge.source === 'B' && e.se.edge.target === 'C');
      if (bc.length !== 2) {
        return [`expected 2 B->C edges with unique keys (not dropped), got ${bc.length}`];
      }
      return [];
    },
  });

  // 2. Parallel edges under diff overlay (keep + removed + added between A -> B)
  const parallelParent = {
    nodes: [makeNode('A', 'Router', 'router'), makeNode('B', 'Worker', 'llm')],
    edges: [
      { id: 'e-keep', source: 'A', target: 'B', label: 'keep path', condition: 'mode == 1' },
      { id: 'e-old', source: 'A', target: 'B', label: 'old path', condition: 'mode == 0' },
    ],
  };
  const parallelChild = {
    nodes: [makeNode('A', 'Router', 'router'), makeNode('B', 'Worker', 'llm')],
    edges: [
      { id: 'e-keep', source: 'A', target: 'B', label: 'keep path', condition: 'mode == 1' },
      { id: 'e-new', source: 'A', target: 'B', label: 'new path', condition: 'mode == 2' },
    ],
  };
  cases.push({
    name: 'synth: parallel_edges_diff',
    graph: parallelChild,
    diff: computeArchitectureDiff(parallelParent, parallelChild),
    assertExtra(result, opts) {
      const ab = result.edges.filter((e) => e.se.edge.source === 'A' && e.se.edge.target === 'B');
      const errs = [];
      if (!opts.showDiff) {
        if (ab.length !== 2) errs.push(`showDiff=false: expected 2 A->B edges, got ${ab.length}`);
        return errs;
      }
      if (opts.showRemoved) {
        if (ab.length !== 3) {
          errs.push(`showDiff=true,showRemoved=true: expected 3 A->B edges, got ${ab.length}`);
        }
        const byStatus = new Map();
        for (const e of ab) byStatus.set(e.se.status, (byStatus.get(e.se.status) ?? 0) + 1);
        if (byStatus.get('normal') !== 1 || byStatus.get('added') !== 1 || byStatus.get('removed') !== 1) {
          errs.push(
            `expected A->B statuses {normal:1, added:1, removed:1}, got ${JSON.stringify(
              Object.fromEntries(byStatus)
            )}`
          );
        }
      } else {
        if (ab.length !== 2) {
          errs.push(`showDiff=true,showRemoved=false: expected 2 A->B edges, got ${ab.length}`);
        }
        if (ab.some((e) => e.se.status === 'removed')) {
          errs.push('removed parallel edge leaked when showRemoved=false');
        }
      }
      return errs;
    },
  });

  // 3. Self-loop node in the middle of a 3-node column
  cases.push({
    name: 'synth: self_loop_mid_column',
    graph: {
      nodes: [
        makeNode('S', 'Input Dispatcher', 'input'),
        makeNode('T', 'Top Branch', 'retriever'),
        makeNode('M', 'Middle Self-Loop Stage', 'retry'),
        makeNode('B', 'Bottom Branch', 'sanitizer'),
        makeNode('E', 'Aggregator Output', 'output'),
      ],
      edges: [
        { id: 's-t', source: 'S', target: 'T', label: 'top' },
        { id: 's-m', source: 'S', target: 'M', label: 'mid' },
        { id: 's-b', source: 'S', target: 'B', label: 'bot' },
        { id: 'm-m', source: 'M', target: 'M', label: 'retry transient error', condition: 'attempt < 3' },
        { id: 't-e', source: 'T', target: 'E', label: 'done top' },
        { id: 'm-e', source: 'M', target: 'E', label: 'done mid' },
        { id: 'b-e', source: 'B', target: 'E', label: 'done bot' },
      ],
    },
    diff: null,
    assertExtra(result) {
      const loop = result.edges.find((e) => e.se.edge.source === 'M' && e.se.edge.target === 'M');
      if (!loop) return ['missing self-loop edge M->M'];
      if (!loop.se.isBackEdge) return ['self-loop M->M must have isBackEdge=true'];
      return [];
    },
  });

  // 4. Back-edge from top node of a 3-node column to top node of an earlier 3-node column
  cases.push({
    name: 'synth: back_edge_top_to_top',
    graph: {
      nodes: [
        makeNode('src', 'Entry', 'input'),
        makeNode('a1', 'Col1 Top (Target)', 'llm'),
        makeNode('a2', 'Col1 Middle', 'retriever'),
        makeNode('a3', 'Col1 Bottom', 'sanitizer'),
        makeNode('b1', 'Col2 Top (Source)', 'validator'),
        makeNode('b2', 'Col2 Middle', 'validator'),
        makeNode('b3', 'Col2 Bottom', 'validator'),
        makeNode('out', 'Exit', 'output'),
      ],
      edges: [
        { source: 'src', target: 'a1', label: 'r1' },
        { source: 'src', target: 'a2', label: 'r2' },
        { source: 'src', target: 'a3', label: 'r3' },
        { source: 'a1', target: 'b1', label: 'c1' },
        { source: 'a2', target: 'b2', label: 'c2' },
        { source: 'a3', target: 'b3', label: 'c3' },
        { source: 'b1', target: 'a1', label: 'retry top-to-top', condition: 'invalid' },
        { source: 'b1', target: 'out', label: 'ok1' },
        { source: 'b2', target: 'out', label: 'ok2' },
        { source: 'b3', target: 'out', label: 'ok3' },
      ],
    },
    diff: null,
    assertExtra(result) {
      const be = result.edges.find((e) => e.se.edge.source === 'b1' && e.se.edge.target === 'a1');
      if (!be) return ['missing back-edge b1->a1'];
      if (!be.se.isBackEdge) return ['b1->a1 must be classified as isBackEdge=true'];
      return [];
    },
  });

  // 5. Skip-edge from bottom node of a 3-node column jumping over 2 layers to bottom node of a 3-node column
  cases.push({
    name: 'synth: skip_edge_bottom_to_bottom',
    graph: {
      nodes: [
        makeNode('l0_0', 'L0 Top', 'input'),
        makeNode('l0_1', 'L0 Mid', 'input'),
        makeNode('l0_2', 'L0 Bottom (Skip Src)', 'input'),
        makeNode('l1_0', 'L1 Top', 'sanitizer'),
        makeNode('l1_1', 'L1 Mid', 'sanitizer'),
        makeNode('l1_2', 'L1 Bottom', 'sanitizer'),
        makeNode('l2_0', 'L2 Top', 'llm'),
        makeNode('l2_1', 'L2 Mid', 'llm'),
        makeNode('l2_2', 'L2 Bottom', 'llm'),
        makeNode('l3_0', 'L3 Top', 'output'),
        makeNode('l3_1', 'L3 Mid', 'output'),
        makeNode('l3_2', 'L3 Bottom (Skip Dst)', 'output'),
      ],
      edges: [
        { source: 'l0_0', target: 'l1_0' },
        { source: 'l0_1', target: 'l1_1' },
        { source: 'l0_2', target: 'l1_2' },
        { source: 'l1_0', target: 'l2_0' },
        { source: 'l1_1', target: 'l2_1' },
        { source: 'l1_2', target: 'l2_2' },
        { source: 'l2_0', target: 'l3_0' },
        { source: 'l2_1', target: 'l3_1' },
        { source: 'l2_2', target: 'l3_2' },
        { source: 'l0_2', target: 'l3_2', label: 'bypass 2 layers', condition: 'cached == true' },
      ],
    },
    diff: null,
    assertExtra(result) {
      const se = result.edges.find((e) => e.se.edge.source === 'l0_2' && e.se.edge.target === 'l3_2');
      if (!se) return ['missing skip-edge l0_2->l3_2'];
      if (!se.se.isSkipEdge) return ['l0_2->l3_2 must be classified as isSkipEdge=true'];
      return [];
    },
  });

  // 6. Added back-edge (and removed back-edge) retaining dash + ↻
  const backParent = {
    nodes: [
      makeNode('inp', 'Input', 'input'),
      makeNode('llm', 'LLM', 'llm'),
      makeNode('val', 'Validator', 'validator'),
      makeNode('old_retry', 'Old Blind Retry', 'retry'),
      makeNode('out', 'Output', 'output'),
    ],
    edges: [
      { source: 'inp', target: 'llm', label: 'prompt' },
      { source: 'llm', target: 'val', label: 'draft' },
      { source: 'val', target: 'old_retry', label: 'fail' },
      { source: 'old_retry', target: 'llm', label: 'old blind retry', condition: 'retry' },
      { source: 'val', target: 'out', label: 'pass' },
    ],
  };
  const backChild = {
    nodes: [
      makeNode('inp', 'Input', 'input'),
      makeNode('llm', 'LLM', 'llm'),
      makeNode('val', 'Validator', 'validator'),
      makeNode('out', 'Output', 'output'),
    ],
    edges: [
      { source: 'inp', target: 'llm', label: 'prompt' },
      { source: 'llm', target: 'val', label: 'draft' },
      { source: 'val', target: 'llm', label: 'repair with feedback', condition: 'invalid && attempt < 2' },
      { source: 'val', target: 'out', label: 'pass' },
    ],
  };
  cases.push({
    name: 'synth: added_and_removed_back_edge',
    graph: backChild,
    diff: computeArchitectureDiff(backParent, backChild),
    assertExtra(result, opts) {
      if (!opts.showDiff) return [];
      const errs = [];
      const addedBe = result.edges.find(
        (e) => e.se.edge.source === 'val' && e.se.edge.target === 'llm'
      );
      if (!addedBe) {
        errs.push('missing added back-edge val->llm');
      } else {
        if (addedBe.se.status !== 'added') errs.push(`expected val->llm status=added, got ${addedBe.se.status}`);
        if (!addedBe.se.isBackEdge) errs.push('expected val->llm isBackEdge=true');
        if (typeof addedBe.dash !== 'string' || addedBe.dash.trim() === '') {
          errs.push(`added back-edge val->llm lost dash stroke: ${JSON.stringify(addedBe.dash)}`);
        }
        if (!addedBe.label || !addedBe.label.displayText.includes('↻')) {
          errs.push(`added back-edge val->llm missing ↻ in displayText: ${JSON.stringify(addedBe.label?.displayText)}`);
        }
      }
      if (opts.showRemoved) {
        const remBe = result.edges.find(
          (e) => e.se.edge.source === 'old_retry' && e.se.edge.target === 'llm'
        );
        if (!remBe) {
          errs.push('missing removed back-edge old_retry->llm');
        } else {
          if (remBe.se.status !== 'removed') errs.push(`expected old_retry->llm status=removed, got ${remBe.se.status}`);
          if (typeof remBe.dash !== 'string' || remBe.dash.trim() === '') {
            errs.push(`removed back-edge old_retry->llm lost dash stroke: ${JSON.stringify(remBe.dash)}`);
          }
          if (remBe.se.isBackEdge && (!remBe.label || !remBe.label.displayText.includes('↻'))) {
            errs.push(`removed back-edge old_retry->llm missing ↻ in displayText`);
          }
        }
      }
      return errs;
    },
  });

  // 7. showRemoved: false accuracy (including dangling removed edge exclusion)
  const toggleChild = {
    nodes: [
      makeNode('n_keep', 'Keep', 'input'),
      makeNode('n_mod', 'Modified After', 'llm'),
      makeNode('n_add', 'Added Stage', 'validator'),
      makeNode('n_out', 'Output', 'output'),
    ],
    edges: [
      { source: 'n_keep', target: 'n_mod', label: 'in' },
      { source: 'n_mod', target: 'n_add', label: 'check' },
      { source: 'n_add', target: 'n_out', label: 'ok' },
    ],
  };
  const toggleDiff = {
    has_parent: true,
    added_nodes: [toggleChild.nodes[2]],
    removed_nodes: [
      makeNode('n_rem1', 'Removed 1', 'sanitizer'),
      makeNode('n_rem2', 'Removed 2', 'retry'),
    ],
    modified_nodes: [
      {
        id: 'n_mod',
        label: 'Modified After',
        changes: [{ field: 'label', before: 'Modified Before', after: 'Modified After' }],
      },
    ],
    added_edges: [{ source: 'n_mod', target: 'n_add', label: 'check' }],
    removed_edges: [
      { source: 'n_keep', target: 'n_rem1', label: 'old1' },
      { source: 'n_rem1', target: 'n_rem2', label: 'old2' },
      // Dangling removed edge: neither endpoint exists in full diff graph
      { source: 'ghost_missing_a', target: 'ghost_missing_b', label: 'dangling' },
    ],
  };
  cases.push({
    name: 'synth: show_removed_toggle',
    graph: toggleChild,
    diff: toggleDiff,
    assertExtra(result, opts) {
      const errs = [];
      if (opts.showDiff && !opts.showRemoved) {
        if (result.nodes.some((n) => n.status === 'removed')) {
          errs.push('removed node present when showRemoved=false');
        }
        if (result.edges.some((e) => e.se.status === 'removed')) {
          errs.push('removed edge present when showRemoved=false');
        }
        const addN = result.nodes.find((n) => n.node.id === 'n_add');
        const modN = result.nodes.find((n) => n.node.id === 'n_mod');
        const addE = result.edges.find((e) => e.se.edge.source === 'n_mod' && e.se.edge.target === 'n_add');
        if (addN?.status !== 'added') errs.push(`n_add status expected added, got ${addN?.status}`);
        if (modN?.status !== 'modified') errs.push(`n_mod status expected modified, got ${modN?.status}`);
        if (addE?.se.status !== 'added') errs.push(`n_mod->n_add status expected added, got ${addE?.se.status}`);
        if (result.hiddenRemovedNodesCount !== 2) {
          errs.push(`expected hiddenRemovedNodesCount=2, got ${result.hiddenRemovedNodesCount}`);
        }
        if (result.hiddenRemovedEdgesCount !== 2) {
          errs.push(`expected hiddenRemovedEdgesCount=2 (excluding dangling edge), got ${result.hiddenRemovedEdgesCount}`);
        }
      } else {
        if (result.hiddenRemovedNodesCount !== 0) {
          errs.push(`expected hiddenRemovedNodesCount=0 when not hiding, got ${result.hiddenRemovedNodesCount}`);
        }
        if (result.hiddenRemovedEdgesCount !== 0) {
          errs.push(`expected hiddenRemovedEdgesCount=0 when not hiding, got ${result.hiddenRemovedEdgesCount}`);
        }
      }
      return errs;
    },
  });

  // 8. Empty graph
  cases.push({
    name: 'synth: empty_graph',
    graph: { nodes: [], edges: [] },
    diff: null,
    assertExtra(result) {
      const errs = [];
      if (result.nodes.length !== 0) errs.push(`expected 0 nodes, got ${result.nodes.length}`);
      if (result.edges.length !== 0) errs.push(`expected 0 edges, got ${result.edges.length}`);
      if (result.layerCount !== 0) errs.push(`expected layerCount=0, got ${result.layerCount}`);
      return errs;
    },
  });

  // 9. Dense crossing + 4-port node + same-layer edge
  cases.push({
    name: 'synth: fanout_4_and_crossings',
    graph: {
      nodes: [
        makeNode('hub', '4-Way Router Hub', 'router'),
        makeNode('p1', 'Worker 1', 'llm'),
        makeNode('p2', 'Worker 2', 'llm'),
        makeNode('p3', 'Worker 3', 'llm'),
        makeNode('p4', 'Worker 4', 'llm'),
        makeNode('q1', 'Verifier A', 'validator'),
        makeNode('q2', 'Verifier B', 'validator'),
        makeNode('sink', 'Final Sink', 'output'),
      ],
      edges: [
        { source: 'hub', target: 'p1', label: 'route alpha' },
        { source: 'hub', target: 'p2', label: 'route beta' },
        { source: 'hub', target: 'p3', label: 'route gamma' },
        { source: 'hub', target: 'p4', label: 'route delta' },
        { source: 'p1', target: 'q2', label: 'cross 1->B' },
        { source: 'p2', target: 'q1', label: 'cross 2->A' },
        { source: 'p3', target: 'q1', label: 'merge 3->A' },
        { source: 'p4', target: 'q2', label: 'merge 4->B' },
        { source: 'q1', target: 'sink', label: 'verified A' },
        { source: 'q2', target: 'sink', label: 'verified B' },
      ],
    },
    diff: null,
  });

  // 10. Multiple obstructed back-edges + nested skip-edges (vertical & horizontal gutter test)
  cases.push({
    name: 'synth: nested_lanes_and_gutters',
    graph: {
      nodes: [
        makeNode('a0', 'A0 Top', 'input'),
        makeNode('a1', 'A1 Mid', 'input'),
        makeNode('a2', 'A2 Bot', 'input'),
        makeNode('b0', 'B0 Top', 'sanitizer'),
        makeNode('b1', 'B1 Mid', 'sanitizer'),
        makeNode('b2', 'B2 Bot', 'sanitizer'),
        makeNode('c0', 'C0 Top', 'llm'),
        makeNode('c1', 'C1 Mid', 'llm'),
        makeNode('c2', 'C2 Bot', 'llm'),
        makeNode('d0', 'D0 Top', 'validator'),
        makeNode('d1', 'D1 Mid', 'validator'),
        makeNode('d2', 'D2 Bot', 'validator'),
      ],
      edges: [
        { source: 'a0', target: 'b0' },
        { source: 'a1', target: 'b1' },
        { source: 'a2', target: 'b2' },
        { source: 'b0', target: 'c0' },
        { source: 'b1', target: 'c1' },
        { source: 'b2', target: 'c2' },
        { source: 'c0', target: 'd0' },
        { source: 'c1', target: 'd1' },
        { source: 'c2', target: 'd2' },
        { source: 'a2', target: 'c2', label: 'short skip' },
        { source: 'a2', target: 'd2', label: 'long skip bypass' },
        { source: 'c0', target: 'b0', label: 'short retry' },
        { source: 'd0', target: 'a0', label: 'outer retry loop' },
      ],
    },
    diff: null,
  });

  // 11. Same-layer 2-cycle (forces sLayer === tLayer on broken cycle edge)
  cases.push({
    name: 'synth: same_layer_2cycle',
    graph: {
      nodes: [
        makeNode('s', 'Start', 'input'),
        makeNode('x', 'Node X', 'llm'),
        makeNode('y', 'Node Y', 'validator'),
        makeNode('e', 'End', 'output'),
      ],
      edges: [
        { source: 's', target: 'x', label: 'to x' },
        { source: 's', target: 'y', label: 'to y' },
        { source: 'y', target: 'x', label: 'retry x', condition: 'retry' },
        { source: 'x', target: 'y', label: 'retry y', condition: 'loop' },
        { source: 'x', target: 'e', label: 'x done' },
        { source: 'y', target: 'e', label: 'y done' },
      ],
    },
    diff: null,
  });

  // 12. String-key ArchitectureDiff backward compatibility
  cases.push({
    name: 'synth: string_edge_keys_diff',
    graph: {
      nodes: [makeNode('A', 'A', 'input'), makeNode('B', 'B', 'output')],
      edges: [{ source: 'A', target: 'B', label: 'new link' }],
    },
    diff: {
      has_parent: true,
      added_nodes: ['B'],
      removed_nodes: ['C'],
      modified_nodes: ['A'],
      added_edges: ['A->B'],
      removed_edges: ['A->C'],
    },
    assertExtra(result, opts) {
      if (!opts.showDiff) return [];
      const errs = [];
      const ab = result.edges.find((e) => e.se.edge.source === 'A' && e.se.edge.target === 'B');
      if (ab?.se.status !== 'added') errs.push(`string-key A->B expected added, got ${ab?.se.status}`);
      if (opts.showRemoved) {
        const ac = result.edges.find((e) => e.se.edge.source === 'A' && e.se.edge.target === 'C');
        if (ac?.se.status !== 'removed') errs.push(`string-key A->C expected removed, got ${ac?.se.status}`);
      }
      return errs;
    },
  });

  return cases;
}

// ---------------------------------------------------------------------------
// Independent geometry helpers
// ---------------------------------------------------------------------------

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

/**
 * Chebyshev signed distance between two axis-aligned rects.
 * Negative if overlapping, 0 if touching, positive otherwise.
 * Equivalent to: rectsOverlap(a, b, pad)  <=>  rectChebyshevClearance(a, b) < pad.
 */
function rectChebyshevClearance(a, b) {
  const dx = Math.max(a.x - (b.x + b.width), b.x - (a.x + a.width));
  const dy = Math.max(a.y - (b.y + b.height), b.y - (a.y + a.height));
  return Math.max(dx, dy);
}

/**
 * Liang-Barsky closed-segment vs closed-AABB intersection test (strict interior
 * against `rect` expanded by `pad` when `pad > 0`, or closed `rect` when `pad = 0`).
 */
function segmentHitsRect(a, b, rect, pad = 0) {
  if (rect.width + 2 * pad < 0 || rect.height + 2 * pad < 0) return false;
  const minX = rect.x - pad;
  const maxX = rect.x + rect.width + pad;
  const minY = rect.y - pad;
  const maxY = rect.y + rect.height + pad;

  let t0 = 0;
  let t1 = 1;
  const dx = b.x - a.x;
  const dy = b.y - a.y;

  const checks = [
    [-dx, a.x - minX],
    [dx, maxX - a.x],
    [-dy, a.y - minY],
    [dy, maxY - a.y],
  ];

  for (const [p, q] of checks) {
    if (Math.abs(p) < 1e-12) {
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

function pointToRectEuclidean(p, rect) {
  const dx = Math.max(rect.x - p.x, 0, p.x - (rect.x + rect.width));
  const dy = Math.max(rect.y - p.y, 0, p.y - (rect.y + rect.height));
  return Math.hypot(dx, dy);
}

function pointToSegmentEuclidean(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-12) return Math.hypot(p.x - a.x, p.y - a.y);
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

function segmentToRectEuclidean(a, b, rect) {
  if (segmentHitsRect(a, b, rect, 0)) return 0;
  let best = Math.min(pointToRectEuclidean(a, rect), pointToRectEuclidean(b, rect));
  const corners = [
    { x: rect.x, y: rect.y },
    { x: rect.x + rect.width, y: rect.y },
    { x: rect.x, y: rect.y + rect.height },
    { x: rect.x + rect.width, y: rect.y + rect.height },
  ];
  for (const c of corners) {
    const d = pointToSegmentEuclidean(c, a, b);
    if (d < best) best = d;
  }
  return best;
}

/**
 * Parse absolute SVG path `d` supporting M, L, H, V, C, Q (plus lowercase relative).
 * Returns `{ ok, points, error }` where curves are finely sampled.
 */
function sampleSvgPath(d) {
  if (typeof d !== 'string' || !d.trim().startsWith('M ')) {
    return { ok: false, points: [], error: `path does not start with "M ": ${JSON.stringify(String(d).slice(0, 40))}` };
  }
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
  if (!tokens || tokens.length === 0) {
    return { ok: false, points: [], error: 'empty SVG path' };
  }
  // Verify no stray characters outside valid tokens/whitespace/commas
  const stripped = d.replace(/[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[\s,]+/g, '');
  if (stripped.length > 0) {
    return { ok: false, points: [], error: `invalid SVG path characters: ${JSON.stringify(stripped)}` };
  }

  let i = 0;
  let cx = 0;
  let cy = 0;
  let sx = 0;
  let sy = 0;
  let cmd = '';
  const points = [];

  const nextNum = () => {
    if (i >= tokens.length) throw new Error(`unexpected end of path after ${cmd}`);
    const v = Number(tokens[i++]);
    if (!Number.isFinite(v)) throw new Error(`non-finite number in path after ${cmd}`);
    return v;
  };

  try {
    while (i < tokens.length) {
      if (/^[a-zA-Z]$/.test(tokens[i])) {
        cmd = tokens[i++];
      } else if (!cmd) {
        return { ok: false, points: [], error: `expected command at token "${tokens[i]}"` };
      }

      const rel = cmd === cmd.toLowerCase();
      const op = cmd.toUpperCase();

      if (op === 'M') {
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        cx = sx = x;
        cy = sy = y;
        points.push({ x, y });
        cmd = rel ? 'l' : 'L';
      } else if (op === 'L') {
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        cx = x;
        cy = y;
        points.push({ x, y });
      } else if (op === 'H') {
        const x = nextNum() + (rel ? cx : 0);
        cx = x;
        points.push({ x: cx, y: cy });
      } else if (op === 'V') {
        const y = nextNum() + (rel ? cy : 0);
        cy = y;
        points.push({ x: cx, y: cy });
      } else if (op === 'Q') {
        const x1 = nextNum() + (rel ? cx : 0);
        const y1 = nextNum() + (rel ? cy : 0);
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        const steps = 10;
        for (let s = 1; s <= steps; s++) {
          const t = s / steps;
          const mt = 1 - t;
          points.push({
            x: mt * mt * cx + 2 * mt * t * x1 + t * t * x,
            y: mt * mt * cy + 2 * mt * t * y1 + t * t * y,
          });
        }
        cx = x;
        cy = y;
      } else if (op === 'C') {
        const x1 = nextNum() + (rel ? cx : 0);
        const y1 = nextNum() + (rel ? cy : 0);
        const x2 = nextNum() + (rel ? cx : 0);
        const y2 = nextNum() + (rel ? cy : 0);
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        const steps = 28;
        for (let s = 1; s <= steps; s++) {
          const t = s / steps;
          const mt = 1 - t;
          points.push({
            x: mt * mt * mt * cx + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x,
            y: mt * mt * mt * cy + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y,
          });
        }
        cx = x;
        cy = y;
      } else if (op === 'Z') {
        cx = sx;
        cy = sy;
        points.push({ x: cx, y: cy });
      } else {
        return { ok: false, points: [], error: `unsupported SVG path command "${cmd}"` };
      }
    }
  } catch (err) {
    return { ok: false, points: [], error: err.message };
  }

  if (points.length < 2) {
    return { ok: false, points, error: 'SVG path produced fewer than 2 points' };
  }
  return { ok: true, points, error: null };
}

function checkPortOnBorder(port, node) {
  const tol = 0.5;
  if (!isFiniteNum(port.x) || !isFiniteNum(port.y)) return 'non-finite port coord';
  if (port.side === 'left') {
    if (Math.abs(port.x - node.x) > tol) return `left port x=${port.x.toFixed(2)} != ${node.x.toFixed(2)}`;
    if (port.y < node.y - tol || port.y > node.y + node.height + tol) return `left port y=${port.y.toFixed(2)} outside [${node.y.toFixed(2)}, ${(node.y + node.height).toFixed(2)}]`;
  } else if (port.side === 'right') {
    if (Math.abs(port.x - (node.x + node.width)) > tol) return `right port x=${port.x.toFixed(2)} != ${(node.x + node.width).toFixed(2)}`;
    if (port.y < node.y - tol || port.y > node.y + node.height + tol) return `right port y=${port.y.toFixed(2)} outside [${node.y.toFixed(2)}, ${(node.y + node.height).toFixed(2)}]`;
  } else if (port.side === 'top') {
    if (Math.abs(port.y - node.y) > tol) return `top port y=${port.y.toFixed(2)} != ${node.y.toFixed(2)}`;
    if (port.x < node.x - tol || port.x > node.x + node.width + tol) return `top port x=${port.x.toFixed(2)} outside [${node.x.toFixed(2)}, ${(node.x + node.width).toFixed(2)}]`;
  } else if (port.side === 'bottom') {
    if (Math.abs(port.y - (node.y + node.height)) > tol) return `bottom port y=${port.y.toFixed(2)} != ${(node.y + node.height).toFixed(2)}`;
    if (port.x < node.x - tol || port.x > node.x + node.width + tol) return `bottom port x=${port.x.toFixed(2)} outside [${node.x.toFixed(2)}, ${(node.x + node.width).toFixed(2)}]`;
  } else {
    return `invalid port side ${JSON.stringify(port.side)}`;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Scenario verification
// ---------------------------------------------------------------------------

function makeMinTracker() {
  return {
    nodeNode: { val: Infinity, ctx: '' },
    labelNode: { val: Infinity, ctx: '' },
    labelNodeUnder10Count: 0,
    labelLabel: { val: Infinity, ctx: '' },
    edgeNode: { val: Infinity, ctx: '' },
    portSep: { val: Infinity, ctx: '' },
  };
}

function updateMin(slot, val, ctx) {
  if (val < slot.val) {
    slot.val = val;
    slot.ctx = ctx;
  }
}

function verifyScenario({ label, options, computeGraphLayout, assertExtra, stats, localMins }) {
  const failures = [];
  const res = computeGraphLayout(options);

  // Determinism check
  const res2 = computeGraphLayout(options);
  if (JSON.stringify(res) !== JSON.stringify(res2)) {
    failures.push('non-deterministic output (two calls differ under JSON.stringify)');
  }

  // Bounds sanity
  if (!isFiniteNum(res.width) || !isFiniteNum(res.height) || res.width < 0 || res.height < 0) {
    failures.push(`invalid canvas dimensions: ${res.width} x ${res.height}`);
    return failures;
  }
  if (
    !res.contentBounds ||
    !isFiniteNum(res.contentBounds.x) ||
    !isFiniteNum(res.contentBounds.y) ||
    !isFiniteNum(res.contentBounds.width) ||
    !isFiniteNum(res.contentBounds.height)
  ) {
    failures.push(`invalid contentBounds: ${JSON.stringify(res.contentBounds)}`);
  }

  const eps = 1e-4;
  const nodeById = new Map();
  stats.totalNodes += res.nodes.length;
  stats.totalEdges += res.edges.length;

  for (const n of res.nodes) {
    nodeById.set(n.node.id, n);
    if (!isFiniteNum(n.x) || !isFiniteNum(n.y) || !isFiniteNum(n.width) || !isFiniteNum(n.height)) {
      failures.push(`node "${n.node.id}" has non-finite geometry`);
      continue;
    }
    if (
      n.x < -eps ||
      n.y < -eps ||
      n.x + n.width > res.width + eps ||
      n.y + n.height > res.height + eps
    ) {
      failures.push(
        `node "${n.node.id}" out of bounds: [${n.x.toFixed(1)}, ${n.y.toFixed(1)}, ${(n.x + n.width).toFixed(1)}, ${(n.y + n.height).toFixed(1)}] vs ${res.width.toFixed(1)}x${res.height.toFixed(1)}`
      );
    }
  }

  // 1. Zero node-vs-node overlaps (margin >= 16px)
  for (let i = 0; i < res.nodes.length; i++) {
    for (let j = i + 1; j < res.nodes.length; j++) {
      const a = res.nodes[i];
      const b = res.nodes[j];
      const clr = rectChebyshevClearance(a, b);
      const ctx = `${label} | ${a.node.id} <-> ${b.node.id}`;
      updateMin(stats.mins.nodeNode, clr, ctx);
      if (localMins) updateMin(localMins.nodeNode, clr, ctx);
      if (clr < 16 - eps) {
        failures.push(`node-vs-node overlap/tight (${clr.toFixed(2)}px < 16px): ${a.node.id} <-> ${b.node.id}`);
      }
    }
  }

  // 2. Edge checks
  const seenKeys = new Set();
  const portsBySide = new Map(); // `${nodeId}|${side}` -> PortAnchor[]
  const placedLabels = [];

  for (const e of res.edges) {
    const key = e.se?.key;
    if (typeof key !== 'string' || key.length === 0) {
      failures.push(`edge ${e.se?.edge?.source}->${e.se?.edge?.target} has empty key`);
    } else if (seenKeys.has(key)) {
      failures.push(`duplicate edge.se.key: "${key}"`);
    } else {
      seenKeys.add(key);
    }

    const src = nodeById.get(e.se.edge.source);
    const dst = nodeById.get(e.se.edge.target);
    if (!src || !dst) {
      failures.push(`edge "${key}" references missing endpoint(s): ${e.se.edge.source} -> ${e.se.edge.target}`);
      continue;
    }

    // Dash independence
    if (e.se.isBackEdge && (typeof e.dash !== 'string' || e.dash.trim().length === 0)) {
      failures.push(`back-edge "${key}" (status=${e.se.status}) missing truthy dash`);
    }
    if (e.se.status === 'removed' && (typeof e.dash !== 'string' || e.dash.trim().length === 0)) {
      failures.push(`removed edge "${key}" missing truthy dash`);
    }

    // Port border check
    for (const [role, port, node] of [
      ['source', e.sourcePort, src],
      ['target', e.targetPort, dst],
    ]) {
      if (!port) {
        failures.push(`edge "${key}" missing ${role}Port`);
        continue;
      }
      const err = checkPortOnBorder(port, node);
      if (err) failures.push(`edge "${key}" ${role}Port border error: ${err}`);
      const bucketKey = `${node.node.id}|${port.side}`;
      if (!portsBySide.has(bucketKey)) portsBySide.set(bucketKey, []);
      portsBySide.get(bucketKey).push(port);
    }

    // Polyline validation & bounds
    const poly = e.polyline;
    if (!Array.isArray(poly) || poly.length < 2) {
      failures.push(`edge "${key}" polyline has fewer than 2 points`);
    } else {
      for (let pi = 0; pi < poly.length; pi++) {
        const pt = poly[pi];
        if (!isFiniteNum(pt.x) || !isFiniteNum(pt.y)) {
          failures.push(`edge "${key}" polyline[${pi}] non-finite`);
        } else if (pt.x < -eps || pt.y < -eps || pt.x > res.width + eps || pt.y > res.height + eps) {
          failures.push(
            `edge "${key}" polyline[${pi}] out of bounds: (${pt.x.toFixed(1)}, ${pt.y.toFixed(1)}) vs ${res.width.toFixed(1)}x${res.height.toFixed(1)}`
          );
          break;
        }
      }

      // Edge-path-vs-non-endpoint-node (padding = 2px)
      for (const n of res.nodes) {
        if (n.node.id === src.node.id || n.node.id === dst.node.id) continue;
        let minDist = Infinity;
        let hit = false;
        for (let si = 0; si + 1 < poly.length; si++) {
          const a = poly[si];
          const b = poly[si + 1];
          const d = segmentToRectEuclidean(a, b, n);
          if (d < minDist) minDist = d;
          if (!hit && segmentHitsRect(a, b, n, 2 - eps)) hit = true;
        }
        const ctx = `${label} | edge "${key}" -> node "${n.node.id}"`;
        updateMin(stats.mins.edgeNode, minDist, ctx);
        if (localMins) updateMin(localMins.edgeNode, minDist, ctx);
        if (hit) {
          failures.push(
            `edge "${key}" polyline intersects non-endpoint node "${n.node.id}" (pad=2px, euclid=${minDist.toFixed(2)}px)`
          );
        }
      }

      // Self-piercing of src / dst (shrunk by 2px)
      const endpoints = src.node.id === dst.node.id ? [src] : [src, dst];
      for (const ep of endpoints) {
        const shrunk = { x: ep.x + 2, y: ep.y + 2, width: ep.width - 4, height: ep.height - 4 };
        for (let si = 0; si + 1 < poly.length; si++) {
          if (segmentHitsRect(poly[si], poly[si + 1], shrunk, 0)) {
            failures.push(
              `edge "${key}" (${e.se.isBackEdge ? 'back' : e.se.isSkipEdge ? 'skip' : 'fwd'}) polyline pierces endpoint "${ep.node.id}" (shrunk 2px) at seg ${si}`
            );
            break;
          }
        }
      }
    }

    // SVG `d` check + endpoint proximity + independent sampled `d` vs non-endpoint nodes
    const parsed = sampleSvgPath(e.d);
    if (!parsed.ok) {
      failures.push(`edge "${key}" invalid SVG d: ${parsed.error}`);
    } else {
      const startPt = parsed.points[0];
      const endPt = parsed.points[parsed.points.length - 1];
      if (e.sourcePort) {
        const distFromSource = Math.hypot(startPt.x - e.sourcePort.x, startPt.y - e.sourcePort.y);
        if (distFromSource > 4) {
          failures.push(
            `edge "${key}" d start (${startPt.x.toFixed(1)}, ${startPt.y.toFixed(1)}) is ${distFromSource.toFixed(1)}px from sourcePort`
          );
        }
      }
      if (e.targetPort) {
        const distToTarget = Math.hypot(endPt.x - e.targetPort.x, endPt.y - e.targetPort.y);
        if (distToTarget > 8) {
          failures.push(
            `edge "${key}" d endpoint (${endPt.x.toFixed(1)}, ${endPt.y.toFixed(1)}) is ${distToTarget.toFixed(1)}px from targetPort (${e.targetPort.x.toFixed(1)}, ${e.targetPort.y.toFixed(1)})`
          );
        }
      }
      // Endpoint must not lie strictly inside target card border
      if (
        endPt.x > dst.x + 0.5 &&
        endPt.x < dst.x + dst.width - 0.5 &&
        endPt.y > dst.y + 0.5 &&
        endPt.y < dst.y + dst.height - 0.5
      ) {
        failures.push(
          `edge "${key}" d endpoint (${endPt.x.toFixed(1)}, ${endPt.y.toFixed(1)}) is inside target card "${dst.node.id}"`
        );
      }
      // Independent obstacle check on sampled `d`
      for (const n of res.nodes) {
        if (n.node.id === src.node.id || n.node.id === dst.node.id) continue;
        for (let si = 0; si + 1 < parsed.points.length; si++) {
          if (segmentHitsRect(parsed.points[si], parsed.points[si + 1], n, 2 - eps)) {
            failures.push(
              `edge "${key}" sampled SVG d intersects non-endpoint node "${n.node.id}" (pad=2px)`
            );
            break;
          }
        }
      }
      // Bounds check on sampled `d`
      for (let pi = 0; pi < parsed.points.length; pi++) {
        const pt = parsed.points[pi];
        if (pt.x < -eps || pt.y < -eps || pt.x > res.width + eps || pt.y > res.height + eps) {
          failures.push(
            `edge "${key}" sampled SVG d out of bounds at sample ${pi}: (${pt.x.toFixed(1)}, ${pt.y.toFixed(1)}) vs ${res.width.toFixed(1)}x${res.height.toFixed(1)}`
          );
          break;
        }
      }
      // Self-piercing check on sampled `d`
      const endpoints = src.node.id === dst.node.id ? [src] : [src, dst];
      for (const ep of endpoints) {
        const shrunk = { x: ep.x + 2, y: ep.y + 2, width: ep.width - 4, height: ep.height - 4 };
        for (let si = 0; si + 1 < parsed.points.length; si++) {
          if (segmentHitsRect(parsed.points[si], parsed.points[si + 1], shrunk, 0)) {
            failures.push(
              `edge "${key}" sampled SVG d pierces endpoint "${ep.node.id}" (shrunk 2px)`
            );
            break;
          }
        }
      }
    }

    // Label check
    const rawLabel = typeof e.se.edge.label === 'string' ? e.se.edge.label.trim() : '';
    const rawCond = typeof e.se.edge.condition === 'string' ? e.se.edge.condition.trim() : '';
    const rawText = rawLabel || rawCond;
    if (rawText.length > 0 && !e.label) {
      failures.push(`labeled edge "${key}" ("${rawText}") returned label=null`);
    }
    if (e.label) {
      stats.totalLabels += 1;
      const lbl = e.label;
      if (e.se.isBackEdge && !String(lbl.displayText ?? '').includes('↻')) {
        failures.push(`back-edge "${key}" label.displayText missing ↻: ${JSON.stringify(lbl.displayText)}`);
      }
      const r = lbl.rect;
      if (
        !r ||
        !isFiniteNum(r.x) ||
        !isFiniteNum(r.y) ||
        !isFiniteNum(r.width) ||
        !isFiniteNum(r.height) ||
        !isFiniteNum(lbl.x) ||
        !isFiniteNum(lbl.y) ||
        !isFiniteNum(lbl.anchorX) ||
        !isFiniteNum(lbl.anchorY)
      ) {
        failures.push(`edge "${key}" label has non-finite geometry`);
      } else {
        if (
          Math.abs(r.x - (lbl.x - lbl.width / 2)) > 0.5 ||
          Math.abs(r.y - (lbl.y - lbl.height / 2)) > 0.5 ||
          Math.abs(r.width - lbl.width) > 0.5 ||
          Math.abs(r.height - lbl.height) > 0.5
        ) {
          failures.push(`edge "${key}" label.rect inconsistent with center/size`);
        }
        if (
          r.x < -eps ||
          r.y < -eps ||
          r.x + r.width > res.width + eps ||
          r.y + r.height > res.height + eps
        ) {
          failures.push(
            `edge "${key}" label out of bounds: [${r.x.toFixed(1)}, ${r.y.toFixed(1)}, ${(r.x + r.width).toFixed(1)}, ${(r.y + r.height).toFixed(1)}] vs ${res.width.toFixed(1)}x${res.height.toFixed(1)}`
          );
        }
        placedLabels.push({ key, lbl });
      }
    }
  }

  // 3. Port separation (>= 6px on any (nodeId, side))
  let totalEdgePorts = 0;
  for (const [bucketKey, ports] of portsBySide.entries()) {
    totalEdgePorts += ports.length;
    if (ports.length < 2) continue;
    const [, side] = bucketKey.split('|');
    const axis = side === 'left' || side === 'right' ? 'y' : 'x';
    const sorted = [...ports].sort((a, b) => a[axis] - b[axis]);
    for (let i = 0; i + 1 < sorted.length; i++) {
      const sep = sorted[i + 1][axis] - sorted[i][axis];
      const ctx = `${label} | ${bucketKey}`;
      updateMin(stats.mins.portSep, sep, ctx);
      if (localMins) updateMin(localMins.portSep, sep, ctx);
      if (sep < 6 - eps) {
        failures.push(
          `ports too close on ${bucketKey}: ${sep.toFixed(2)}px < 6px (${sorted[i].edgeKey} vs ${sorted[i + 1].edgeKey})`
        );
      }
    }
  }
  const mapPortCount = Object.values(res.portsByNodeId ?? {}).reduce(
    (acc, arr) => acc + (Array.isArray(arr) ? arr.length : 0),
    0
  );
  if (mapPortCount !== totalEdgePorts) {
    failures.push(`portsByNodeId total (${mapPortCount}) != edge port total (${totalEdgePorts})`);
  }

  // 4. Label-vs-node overlaps (margin >= 8px; also count < 10px)
  for (const { key, lbl } of placedLabels) {
    for (const n of res.nodes) {
      const clr = rectChebyshevClearance(lbl.rect, n);
      const ctx = `${label} | label "${key}" <-> node "${n.node.id}"`;
      updateMin(stats.mins.labelNode, clr, ctx);
      if (localMins) updateMin(localMins.labelNode, clr, ctx);
      if (clr < 10 - eps) {
        stats.mins.labelNodeUnder10Count += 1;
        if (localMins) localMins.labelNodeUnder10Count += 1;
      }
      if (clr < 8 - eps) {
        failures.push(
          `label-vs-node overlap/tight (${clr.toFixed(2)}px < 8px): label "${key}" <-> node "${n.node.id}"`
        );
      }
    }
  }

  // 5. Label-vs-label overlaps (margin >= 4px)
  for (let i = 0; i < placedLabels.length; i++) {
    for (let j = i + 1; j < placedLabels.length; j++) {
      const a = placedLabels[i];
      const b = placedLabels[j];
      const clr = rectChebyshevClearance(a.lbl.rect, b.lbl.rect);
      const ctx = `${label} | label "${a.key}" <-> label "${b.key}"`;
      updateMin(stats.mins.labelLabel, clr, ctx);
      if (localMins) updateMin(localMins.labelLabel, clr, ctx);
      if (clr < 4 - eps) {
        failures.push(
          `label-vs-label overlap/tight (${clr.toFixed(2)}px < 4px): "${a.key}" <-> "${b.key}"`
        );
      }
    }
  }

  // 6. Label placement stability across labelDensity ('auto' and 'hover' must keep same label coords)
  if (options.labelDensity === 'all' && placedLabels.length > 0) {
    for (const density of ['auto', 'hover']) {
      const alt = computeGraphLayout({ ...options, labelDensity: density });
      if (alt.edges.length !== res.edges.length) {
        failures.push(`labelDensity="${density}" changed edge count (${alt.edges.length} vs ${res.edges.length})`);
        continue;
      }
      for (let i = 0; i < res.edges.length; i++) {
        const l1 = res.edges[i].label;
        const l2 = alt.edges[i].label;
        if (Boolean(l1) !== Boolean(l2)) {
          failures.push(`labelDensity="${density}" changed label presence on edge "${res.edges[i].se.key}"`);
          break;
        }
        if (l1 && l2 && (Math.abs(l1.x - l2.x) > 0.01 || Math.abs(l1.y - l2.y) > 0.01)) {
          failures.push(`labelDensity="${density}" shifted label on edge "${res.edges[i].se.key}"`);
          break;
        }
      }
    }
  }

  // 7. Scenario-specific assertions
  if (assertExtra) {
    const extra = assertExtra(res, options);
    if (Array.isArray(extra)) failures.push(...extra);
  }

  return failures;
}

// ---------------------------------------------------------------------------
// Formatting & main
// ---------------------------------------------------------------------------

function fmtMin(slot) {
  if (!Number.isFinite(slot.val)) return 'n/a';
  return `${slot.val.toFixed(2)}px`;
}

async function main() {
  const { graphLayout, diffUtil, cleanup } = await loadLayoutModules();
  try {
    const { computeGraphLayout, GRAPH_LAYOUT, measureWrappedLabel } = graphLayout;
    const { normalizeArchDiff } = diffUtil;

    const corpus = discoverRealCorpus();
    const synthetics = buildSyntheticCases();
    const emptyDiffNorm = normalizeArchDiff(null);

    const stats = {
      scenarios: 0,
      passedScenarios: 0,
      failedScenarios: 0,
      totalNodes: 0,
      totalEdges: 0,
      totalLabels: 0,
      mins: makeMinTracker(),
    };

    const allFailures = [];
    const highlights = new Map(); // name -> { scenarios, failures, mins }

    function runOne(groupName, graph, diff, opts, assertExtra, highlightKey = null) {
      const label = `${groupName} [${opts.direction}, diff=${opts.showDiff}, rem=${opts.showRemoved}]`;
      const diffNorm = diff ? normalizeArchDiff(diff) : emptyDiffNorm;
      let hl = null;
      if (highlightKey) {
        if (!highlights.has(highlightKey)) {
          highlights.set(highlightKey, { scenarios: 0, failures: 0, mins: makeMinTracker() });
        }
        hl = highlights.get(highlightKey);
        hl.scenarios += 1;
      }

      stats.scenarios += 1;
      let fails;
      try {
        fails = verifyScenario({
          label,
          options: {
            nodes: graph.nodes,
            edges: graph.edges,
            direction: opts.direction,
            diffNorm,
            showDiff: opts.showDiff,
            showRemoved: opts.showRemoved,
            labelDensity: 'all',
          },
          computeGraphLayout,
          assertExtra,
          stats,
          localMins: hl?.mins ?? null,
        });
      } catch (err) {
        fails = [`THREW: ${err?.stack || err}`];
      }

      if (fails.length === 0) {
        stats.passedScenarios += 1;
      } else {
        stats.failedScenarios += 1;
        if (hl) hl.failures += fails.length;
        allFailures.push({ label, fails });
      }
    }

    // 1. Standalone real graphs (both directions)
    for (const g of corpus.graphs) {
      const hlKey =
        g.name === 'ci_summary/gladiator_ci_v3'
          ? 'densest: ci_summary/gladiator_ci_v3 (11n/14e)'
          : null;
      for (const direction of ['horizontal', 'vertical']) {
        runOne(g.name, g.graph, null, { direction, showDiff: false, showRemoved: true }, null, hlKey);
      }
    }

    // 2. Real diff pairs (direction x showDiff x showRemoved)
    for (const pair of corpus.diffPairs) {
      let hlKey = null;
      if (pair.category === 'prompt_injection_safety') {
        const hasDiffAstDiff = [...pair.diff.added_nodes, ...pair.diff.removed_nodes].some((n) =>
          String(n.label ?? '').includes('Differential AST Security')
        );
        const hasCleanRoom = pair.child.graph.nodes.some((n) =>
          String(n.label ?? '').includes('Isolated Clean-Room')
        );
        if (hasDiffAstDiff && hasCleanRoom) {
          hlKey = `PI diff (AST+Clean-Room): ${pair.name}`;
        } else if (hasDiffAstDiff) {
          hlKey = `PI diff (AST): ${pair.name}`;
        }
      } else if (pair.child.name === 'ci_summary/gladiator_ci_v3') {
        hlKey = `densest diff: ${pair.name}`;
      }

      for (const direction of ['horizontal', 'vertical']) {
        for (const showDiff of [false, true]) {
          for (const showRemoved of [true, false]) {
            runOne(pair.name, pair.child.graph, pair.diff, { direction, showDiff, showRemoved }, null, hlKey);
          }
        }
      }
    }

    // 3. Synthetic stress cases
    for (const sc of synthetics) {
      const showDiffValues = sc.diff ? [false, true] : [false];
      for (const direction of ['horizontal', 'vertical']) {
        for (const showDiff of showDiffValues) {
          for (const showRemoved of [true, false]) {
            runOne(sc.name, sc.graph, sc.diff, { direction, showDiff, showRemoved }, sc.assertExtra ?? null);
          }
        }
      }
    }

    // 4. Quick sanity check on measureWrappedLabel
    if (typeof measureWrappedLabel === 'function') {
      const mShort = measureWrappedLabel('ok');
      const mBack = measureWrappedLabel('↻ retry');
      const mPlain = measureWrappedLabel('retry');
      const mLong = measureWrappedLabel('supercalifragilisticexpialidocious_unbreakable_token_with_many_characters_0123456789');
      const mErrs = [];
      if (mShort.width < GRAPH_LAYOUT.labelMinWidth) {
        mErrs.push(`short width ${mShort.width} < labelMinWidth ${GRAPH_LAYOUT.labelMinWidth}`);
      }
      if (mBack.width < mPlain.width && mPlain.width > GRAPH_LAYOUT.labelMinWidth) {
        mErrs.push(`"↻ retry" width (${mBack.width}) < "retry" width (${mPlain.width})`);
      }
      if (mLong.lines.length > GRAPH_LAYOUT.labelMaxLines) {
        mErrs.push(`long token wrapped to ${mLong.lines.length} > ${GRAPH_LAYOUT.labelMaxLines} lines`);
      }
      if (!mLong.truncated) {
        mErrs.push('very long token did not set truncated=true');
      }
      stats.scenarios += 1;
      if (mErrs.length === 0) {
        stats.passedScenarios += 1;
      } else {
        stats.failedScenarios += 1;
        allFailures.push({ label: 'unit: measureWrappedLabel', fails: mErrs });
      }
    }

    // Print summary
    const parentCount = corpus.diffPairs.filter((p) => p.kind === 'parent').length;
    const consecCount = corpus.diffPairs.filter((p) => p.kind === 'consecutive').length;

    console.log('=== DevFlow Arena Graph Layout Verification ===');
    console.log(
      `Corpus: ${corpus.fileCount} architecture.json files (${corpus.graphs.length} graphs) | ` +
        `${corpus.diffPairs.length} diff pairs (${parentCount} parent, ${consecCount} consecutive) | ` +
        `${synthetics.length} synthetic cases`
    );
    console.log(
      `Scenarios: ${stats.scenarios} total | ${stats.passedScenarios} passed | ${stats.failedScenarios} failed`
    );
    console.log(
      `Elements checked: ${stats.totalNodes} nodes | ${stats.totalEdges} edges | ${stats.totalLabels} labels`
    );
    console.log(
      `Constants: node=${GRAPH_LAYOUT.nodeWidth}x${GRAPH_LAYOUT.nodeHeight}, ` +
        `labelMaxW=${GRAPH_LAYOUT.labelMaxWidth}, labelPad=${GRAPH_LAYOUT.labelPadX}/${GRAPH_LAYOUT.labelPadY}, ` +
        `nodeClearance=${GRAPH_LAYOUT.nodeClearance}`
    );
    console.log('');
    console.log('Worst-case clearances (global):');
    const rows = [
      ['node vs node (>= 16px)', fmtMin(stats.mins.nodeNode), stats.mins.nodeNode.ctx],
      ['label vs node (>= 8px)', fmtMin(stats.mins.labelNode), stats.mins.labelNode.ctx],
      ['label vs node < 10px count', String(stats.mins.labelNodeUnder10Count), 'informational stricter check'],
      ['label vs label (>= 4px)', fmtMin(stats.mins.labelLabel), stats.mins.labelLabel.ctx],
      ['edge vs non-endpoint (pad 2px)', fmtMin(stats.mins.edgeNode), stats.mins.edgeNode.ctx],
      ['port separation (>= 6px)', fmtMin(stats.mins.portSep), stats.mins.portSep.ctx],
    ];
    for (const [metric, value, ctx] of rows) {
      console.log(`  ${metric.padEnd(32)} ${value.padStart(10)}   ${ctx}`);
    }

    if (highlights.size > 0) {
      console.log('');
      console.log('Highlighted targets:');
      for (const [name, hl] of highlights.entries()) {
        const status = hl.failures === 0 ? 'PASS' : `FAIL (${hl.failures})`;
        console.log(
          `  [${status}] ${name} (${hl.scenarios} scenarios) | ` +
            `n-n=${fmtMin(hl.mins.nodeNode)}, l-n=${fmtMin(hl.mins.labelNode)}, ` +
            `l-l=${fmtMin(hl.mins.labelLabel)}, e-n=${fmtMin(hl.mins.edgeNode)}, port=${fmtMin(hl.mins.portSep)}`
        );
      }
    }

    if (allFailures.length > 0) {
      console.log('');
      console.log(`Failures (${allFailures.length} failing scenarios):`);
      let printed = 0;
      const MAX_PRINT = 60;
      for (const item of allFailures) {
        console.log(`  FAIL: ${item.label}`);
        for (const f of item.fails) {
          console.log(`    - ${f}`);
          printed += 1;
          if (printed >= MAX_PRINT) break;
        }
        if (printed >= MAX_PRINT) {
          const totalErrs = allFailures.reduce((acc, x) => acc + x.fails.length, 0);
          if (totalErrs > MAX_PRINT) {
            console.log(`  ... (${totalErrs - MAX_PRINT} more failure lines truncated)`);
          }
          break;
        }
      }
      process.exitCode = 1;
    } else {
      console.log('');
      console.log('ALL CHECKS PASSED.');
      process.exitCode = 0;
    }
  } finally {
    cleanup();
  }
}

main().catch((err) => {
  console.error('verify-graph-layout error:', err?.stack || err);
  process.exit(1);
});
