import React, { useMemo, useState } from 'react';
import {
  Check,
  CheckCircle2,
  Columns2,
  Copy,
  FileCode2,
  FileJson,
  FileText,
  Rows3,
} from 'lucide-react';
import { computeLineDiff, type LineDiffRow } from '../utils/diff';

export interface CodeDiffViewerProps {
  title?: string;
  language?: 'python' | 'json' | 'text';
  aLabel?: string;
  bLabel?: string;
  aPath?: string | null;
  bPath?: string | null;
  aText?: string | null;
  bText?: string | null;
  unifiedDiff?: string | null;
  addedLines?: number;
  removedLines?: number;
  changed?: boolean;
  defaultMode?: 'unified' | 'split';
  maxHeightClass?: string;
  emptyMessage?: string;
  headerExtra?: React.ReactNode;
}

interface ParsedDiffRow {
  type: 'hunk' | 'equal' | 'removed' | 'added';
  lineA: number | null;
  lineB: number | null;
  text: string;
}

interface SideBySideRow {
  kind: 'hunk' | 'pair';
  hunkText?: string;
  left?: ParsedDiffRow | null;
  right?: ParsedDiffRow | null;
}

function parseUnifiedDiff(diffText: string): ParsedDiffRow[] {
  const lines = diffText.split(/\r?\n/);
  const rows: ParsedDiffRow[] = [];
  let lineA = 0;
  let lineB = 0;
  let inHunk = false;

  for (let idx = 0; idx < lines.length; idx++) {
    const line = lines[idx];
    // Skip trailing empty element caused by final newline
    if (idx === lines.length - 1 && line === '') continue;

    if (line.startsWith('--- ') || line.startsWith('+++ ')) {
      if (!inHunk) continue;
    }

    const hunkMatch = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$/);
    if (hunkMatch) {
      inHunk = true;
      lineA = parseInt(hunkMatch[1], 10);
      lineB = parseInt(hunkMatch[2], 10);
      rows.push({ type: 'hunk', lineA: null, lineB: null, text: line });
      continue;
    }

    if (!inHunk) continue;

    if (line.startsWith('+')) {
      rows.push({ type: 'added', lineA: null, lineB: lineB++, text: line.slice(1) });
    } else if (line.startsWith('-')) {
      rows.push({ type: 'removed', lineA: lineA++, lineB: null, text: line.slice(1) });
    } else if (line.startsWith(' ')) {
      rows.push({ type: 'equal', lineA: lineA++, lineB: lineB++, text: line.slice(1) });
    } else if (line.startsWith('\\')) {
      // e.g. "\ No newline at end of file"
      rows.push({ type: 'hunk', lineA: null, lineB: null, text: line });
    } else {
      rows.push({ type: 'equal', lineA: lineA++, lineB: lineB++, text: line });
    }
  }

  return rows;
}

function buildSideBySideRows(rows: ParsedDiffRow[]): SideBySideRow[] {
  const result: SideBySideRow[] = [];
  let i = 0;

  while (i < rows.length) {
    const r = rows[i];
    if (r.type === 'hunk') {
      result.push({ kind: 'hunk', hunkText: r.text });
      i++;
      continue;
    }
    if (r.type === 'equal') {
      result.push({ kind: 'pair', left: r, right: r });
      i++;
      continue;
    }

    const removedChunk: ParsedDiffRow[] = [];
    const addedChunk: ParsedDiffRow[] = [];

    while (i < rows.length && rows[i].type === 'removed') {
      removedChunk.push(rows[i]);
      i++;
    }
    while (i < rows.length && rows[i].type === 'added') {
      addedChunk.push(rows[i]);
      i++;
    }

    const maxLen = Math.max(removedChunk.length, addedChunk.length);
    for (let k = 0; k < maxLen; k++) {
      result.push({
        kind: 'pair',
        left: removedChunk[k] ?? null,
        right: addedChunk[k] ?? null,
      });
    }
  }

  return result;
}

function buildSynthesizedUnifiedDiff(
  rows: ParsedDiffRow[],
  aPath: string,
  bPath: string
): string {
  const header = `--- ${aPath}\n+++ ${bPath}\n`;
  const body = rows
    .map((r) => {
      if (r.type === 'hunk') return r.text;
      if (r.type === 'added') return `+${r.text}`;
      if (r.type === 'removed') return `-${r.text}`;
      return ` ${r.text}`;
    })
    .join('\n');
  return `${header}${body}`;
}

export const CodeDiffViewer: React.FC<CodeDiffViewerProps> = ({
  title,
  language = 'text',
  aLabel = 'Version A',
  bLabel = 'Version B',
  aPath,
  bPath,
  aText,
  bText,
  unifiedDiff,
  addedLines,
  removedLines,
  changed,
  defaultMode = 'unified',
  maxHeightClass = 'max-h-[460px]',
  emptyMessage = 'Both inputs are empty.',
  headerExtra,
}) => {
  const [mode, setMode] = useState<'unified' | 'split'>(defaultMode);
  const [copied, setCopied] = useState(false);

  const safeA = aText ?? '';
  const safeB = bText ?? '';
  const rawUnified = (unifiedDiff ?? '').trim();

  const { rows, addedCount, removedCount, isChanged, isEmpty } = useMemo(() => {
    const bothEmpty = safeA.length === 0 && safeB.length === 0 && rawUnified.length === 0;
    if (bothEmpty) {
      return {
        rows: [] as ParsedDiffRow[],
        addedCount: addedLines ?? 0,
        removedCount: removedLines ?? 0,
        isChanged: changed ?? false,
        isEmpty: true,
      };
    }

    let computedRows: ParsedDiffRow[] = [];
    if (rawUnified.length > 0) {
      computedRows = parseUnifiedDiff(rawUnified);
    }

    if (computedRows.length === 0) {
      if (safeA === safeB) {
        const lines = safeA ? safeA.split(/\r?\n/) : [];
        computedRows = lines.map((text, idx) => ({
          type: 'equal',
          lineA: idx + 1,
          lineB: idx + 1,
          text,
        }));
      } else {
        const lcsRows: LineDiffRow[] = computeLineDiff(safeA, safeB);
        computedRows = lcsRows.map((r) => ({
          type: r.type,
          lineA: r.lineA,
          lineB: r.lineB,
          text: r.text,
        }));
      }
    }

    let derivedAdded = 0;
    let derivedRemoved = 0;
    for (const r of computedRows) {
      if (r.type === 'added') derivedAdded++;
      else if (r.type === 'removed') derivedRemoved++;
    }

    const finalAdded = typeof addedLines === 'number' ? addedLines : derivedAdded;
    const finalRemoved = typeof removedLines === 'number' ? removedLines : derivedRemoved;
    const finalChanged =
      typeof changed === 'boolean' ? changed : finalAdded > 0 || finalRemoved > 0 || safeA !== safeB;

    return {
      rows: computedRows,
      addedCount: finalAdded,
      removedCount: finalRemoved,
      isChanged: finalChanged,
      isEmpty: false,
    };
  }, [safeA, safeB, rawUnified, addedLines, removedLines, changed]);

  const splitRows = useMemo(() => buildSideBySideRows(rows), [rows]);

  const copyPayload = useMemo(() => {
    if (rawUnified.length > 0) return rawUnified;
    return buildSynthesizedUnifiedDiff(rows, aPath || aLabel, bPath || bLabel);
  }, [rawUnified, rows, aPath, bPath, aLabel, bLabel]);

  const handleCopyDiff = async () => {
    if (!copyPayload) return;
    try {
      await navigator.clipboard.writeText(copyPayload);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const LanguageIcon =
    language === 'python' ? FileCode2 : language === 'json' ? FileJson : FileText;

  const showPathStrip = Boolean(aPath || bPath);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-card overflow-hidden">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-slate-200 bg-slate-50/80 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          {title && (
            <div className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <LanguageIcon className="h-4 w-4 text-indigo-600 shrink-0" />
              <span>{title}</span>
            </div>
          )}

          {headerExtra}

          {!isEmpty && (
            <div className="flex items-center gap-1.5 font-mono text-[11px] tabular-nums">
              {isChanged ? (
                <>
                  <span className="inline-flex items-center rounded-full bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
                    +{addedCount}
                  </span>
                  <span className="inline-flex items-center rounded-full bg-rose-50 px-2 py-0.5 font-semibold text-rose-700 ring-1 ring-inset ring-rose-200">
                    -{removedCount}
                  </span>
                </>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 font-sans text-[11px] font-medium text-slate-600 ring-1 ring-inset ring-slate-200">
                  <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                  Unchanged
                </span>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Unified / Side-by-Side Mode Switch */}
          <div className="inline-flex rounded-lg bg-white p-0.5 text-xs ring-1 ring-inset ring-slate-300">
            <button
              type="button"
              onClick={() => setMode('unified')}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                mode === 'unified'
                  ? 'bg-slate-900 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Rows3 className="h-3.5 w-3.5" />
              <span>Unified</span>
            </button>
            <button
              type="button"
              onClick={() => setMode('split')}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                mode === 'split'
                  ? 'bg-slate-900 text-white shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              <span>Side by Side</span>
            </button>
          </div>

          <button
            type="button"
            disabled={isEmpty}
            onClick={handleCopyDiff}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:opacity-45"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-600" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5 text-slate-500" />
                <span>Copy Diff</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* File Paths Strip */}
      {showPathStrip && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900 px-4 py-1.5 font-mono text-[11px] text-slate-300">
          <div className="flex items-center gap-2 min-w-0 truncate">
            <span className="rounded bg-rose-950/90 px-1.5 py-0.5 text-[10px] font-semibold text-rose-300 ring-1 ring-inset ring-rose-800/70">
              A
            </span>
            <span className="truncate text-slate-300" title={aPath ?? undefined}>
              {aPath || '(none)'}
            </span>
          </div>
          <span className="hidden sm:inline text-slate-600">→</span>
          <div className="flex items-center gap-2 min-w-0 truncate">
            <span className="rounded bg-emerald-950/90 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300 ring-1 ring-inset ring-emerald-800/70">
              B
            </span>
            <span className="truncate text-indigo-200" title={bPath ?? undefined}>
              {bPath || '(none)'}
            </span>
          </div>
        </div>
      )}

      {/* Unchanged Notice Banner (outside scroll area so sticky split thead never overlaps) */}
      {!isEmpty && !isChanged && (
        <div className="border-b border-slate-800 bg-slate-900/95 px-4 py-1.5 font-sans text-[11px] text-slate-400">
          No differences detected — showing identical source ({rows.length} line
          {rows.length === 1 ? '' : 's'}).
        </div>
      )}

      {/* Diff Viewport */}
      {isEmpty ? (
        <div className="bg-slate-950 px-5 py-8 text-center text-xs text-slate-400">
          {emptyMessage}
        </div>
      ) : mode === 'unified' ? (
        <div className={`${maxHeightClass} overflow-auto bg-slate-950 font-mono text-xs`}>
          <table className="w-full border-collapse">
            <tbody>
              {rows.map((row, idx) => {
                if (row.type === 'hunk') {
                  return (
                    <tr key={idx} className="bg-indigo-950/50 text-indigo-300">
                      <td
                        colSpan={3}
                        className="select-none border-y border-indigo-900/60 px-2 py-1 text-right text-[10px] text-indigo-400"
                      >
                        ···
                      </td>
                      <td className="border-y border-indigo-900/60 px-2.5 py-1 text-[11px] font-semibold">
                        {row.text}
                      </td>
                    </tr>
                  );
                }

                const rowBg =
                  row.type === 'added'
                    ? 'bg-emerald-950/55 text-emerald-100'
                    : row.type === 'removed'
                    ? 'bg-rose-950/55 text-rose-100'
                    : 'text-slate-300';
                const gutterColor =
                  row.type === 'added'
                    ? 'text-emerald-400'
                    : row.type === 'removed'
                    ? 'text-rose-400'
                    : 'text-slate-600';
                const prefix =
                  row.type === 'added' ? '+' : row.type === 'removed' ? '-' : ' ';

                return (
                  <tr key={idx} className={`${rowBg} hover:bg-white/[0.03]`}>
                    <td className="w-11 select-none border-r border-slate-800/80 px-2 py-0.5 text-right text-[10px] text-slate-500 tabular-nums align-top">
                      {row.lineA ?? ''}
                    </td>
                    <td className="w-11 select-none border-r border-slate-800/80 px-2 py-0.5 text-right text-[10px] text-slate-500 tabular-nums align-top">
                      {row.lineB ?? ''}
                    </td>
                    <td
                      className={`w-5 select-none px-1.5 py-0.5 text-center font-bold align-top ${gutterColor}`}
                    >
                      {prefix}
                    </td>
                    <td className="px-2 py-0.5 whitespace-pre-wrap break-words leading-relaxed">
                      {row.text}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        /* Side-by-Side Diff Table */
        <div className={`${maxHeightClass} overflow-auto bg-slate-950 font-mono text-xs`}>
          <table className="w-full table-fixed border-collapse">
            <thead>
              <tr className="sticky top-0 z-10 border-b border-slate-800 bg-slate-900 text-[10px] font-sans font-semibold uppercase tracking-wider">
                <th className="w-10 border-r border-slate-800 px-1.5 py-1.5 text-right text-slate-500">
                  #
                </th>
                <th className="w-5 px-1 py-1.5 text-center text-slate-500" />
                <th className="w-[calc(50%-3.75rem)] border-r border-slate-700 px-2 py-1.5 text-left text-slate-300 truncate">
                  {aLabel}
                </th>
                <th className="w-10 border-r border-slate-800 px-1.5 py-1.5 text-right text-slate-500">
                  #
                </th>
                <th className="w-5 px-1 py-1.5 text-center text-slate-500" />
                <th className="w-[calc(50%-3.75rem)] px-2 py-1.5 text-left text-indigo-300 truncate">
                  {bLabel}
                </th>
              </tr>
            </thead>
            <tbody>
              {splitRows.map((row, idx) => {
                if (row.kind === 'hunk') {
                  return (
                    <tr key={idx} className="bg-indigo-950/50 text-indigo-300">
                      <td
                        colSpan={6}
                        className="border-y border-indigo-900/60 px-3 py-1 text-[11px] font-semibold"
                      >
                        {row.hunkText}
                      </td>
                    </tr>
                  );
                }

                const left = row.left;
                const right = row.right;

                const leftBg = !left
                  ? 'bg-slate-900/45 text-slate-600'
                  : left.type === 'removed'
                  ? 'bg-rose-950/55 text-rose-100'
                  : 'text-slate-300';
                const rightBg = !right
                  ? 'bg-slate-900/45 text-slate-600'
                  : right.type === 'added'
                  ? 'bg-emerald-950/55 text-emerald-100'
                  : 'text-slate-300';

                return (
                  <tr key={idx} className="border-b border-slate-900/40">
                    {/* Left A */}
                    <td
                      className={`select-none border-r border-slate-800/80 px-1.5 py-0.5 text-right text-[10px] text-slate-500 tabular-nums align-top ${leftBg}`}
                    >
                      {left?.lineA ?? ''}
                    </td>
                    <td
                      className={`select-none px-1 py-0.5 text-center font-bold align-top ${
                        left?.type === 'removed' ? 'text-rose-400' : 'text-slate-600'
                      } ${leftBg}`}
                    >
                      {left?.type === 'removed' ? '-' : ' '}
                    </td>
                    <td
                      className={`border-r border-slate-700/80 px-2 py-0.5 whitespace-pre-wrap break-words leading-relaxed align-top ${leftBg}`}
                    >
                      {left ? left.text : ''}
                    </td>

                    {/* Right B */}
                    <td
                      className={`select-none border-r border-slate-800/80 px-1.5 py-0.5 text-right text-[10px] text-slate-500 tabular-nums align-top ${rightBg}`}
                    >
                      {right?.lineB ?? ''}
                    </td>
                    <td
                      className={`select-none px-1 py-0.5 text-center font-bold align-top ${
                        right?.type === 'added' ? 'text-emerald-400' : 'text-slate-600'
                      } ${rightBg}`}
                    >
                      {right?.type === 'added' ? '+' : ' '}
                    </td>
                    <td
                      className={`px-2 py-0.5 whitespace-pre-wrap break-words leading-relaxed align-top ${rightBg}`}
                    >
                      {right ? right.text : ''}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
