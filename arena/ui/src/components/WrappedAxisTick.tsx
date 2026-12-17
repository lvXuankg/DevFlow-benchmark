import React from 'react';

interface WrappedAxisTickProps {
  x?: number;
  y?: number;
  payload?: { value?: string };
  maxCharsPerLine?: number;
}

function wrapLabel(text: string, maxChars: number): string[] {
  const clean = text.trim();
  if (clean.length <= maxChars) return [clean];
  const words = clean.split(/\s+/);
  const lines: string[] = [];
  let current = '';

  for (const w of words) {
    if (!current) {
      current = w;
    } else if (current.length + 1 + w.length <= maxChars) {
      current = `${current} ${w}`;
    } else {
      lines.push(current);
      current = w;
    }
    if (lines.length === 2) {
      // Keep at most 2 concise lines
      break;
    }
  }
  if (current && lines.length < 2) {
    lines.push(current);
  }
  if (lines.length === 2) {
    const joined = lines.join(' ');
    if (joined.length < clean.length && !lines[1].endsWith('…')) {
      lines[1] =
        lines[1].length >= maxChars - 1
          ? `${lines[1].slice(0, maxChars - 1)}…`
          : `${lines[1]}…`;
    }
  }
  return lines;
}

export const WrappedAxisTick: React.FC<WrappedAxisTickProps> = ({
  x = 0,
  y = 0,
  payload,
  maxCharsPerLine = 16,
}) => {
  const raw = String(payload?.value ?? '');
  const lines = wrapLabel(raw, maxCharsPerLine);

  return (
    <g transform={`translate(${x},${y})`}>
      <text
        x={0}
        y={0}
        textAnchor="middle"
        fill="#475569"
        fontSize={11}
        fontFamily="Inter, system-ui, sans-serif"
      >
        {lines.map((line, i) => (
          <tspan key={i} x={0} dy={i === 0 ? 12 : 14}>
            {line}
          </tspan>
        ))}
      </text>
    </g>
  );
};
