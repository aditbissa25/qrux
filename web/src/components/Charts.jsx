import { useMemo, useState } from 'react';
import { cap, pct } from '../lib/store.jsx';

function arcPath(cx, cy, r0, r1, a0, a1) {
  const large = a1 - a0 > Math.PI ? 1 : 0;
  const p = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  const [x0, y0] = p(r1, a0);
  const [x1, y1] = p(r1, a1);
  const [x2, y2] = p(r0, a1);
  const [x3, y3] = p(r0, a0);
  return `M ${x0} ${y0} A ${r1} ${r1} 0 ${large} 1 ${x1} ${y1} L ${x2} ${y2} A ${r0} ${r0} 0 ${large} 0 ${x3} ${y3} Z`;
}

function ring(values, labels, r0, r1, cx, cy, gap) {
  const total = labels.reduce((s, l) => s + (values[l] || 0), 0) || 1;
  let a = -Math.PI / 2;
  const out = [];
  for (const l of labels) {
    const v = (values[l] || 0) / total;
    const span = v * Math.PI * 2;
    if (v > 0) {
      const g = Math.min(gap / r1, span / 3);
      const a0 = a + g / 2;
      const a1 = a + span - g / 2;
      out.push({ l, v, d: arcPath(cx, cy, r0, r1, a0, Math.max(a0 + 0.001, a1)) });
    }
    a += span;
  }
  return out;
}

// Donut: outer ring = actual, inner ring = target.
export function Donut({ actual, target, labels, size = 220, center }) {
  const [hover, setHover] = useState(null);
  const c = size / 2;
  const outer = ring(actual, labels, c * 0.72, c * 0.98, c, c, 3);
  const inner = target ? ring(target, labels, c * 0.56, c * 0.66, c, c, 3) : [];
  return (
    <div className="donut" style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Cognitive mix: outer ring is the paper, inner ring is your blueprint">
        <circle cx={c} cy={c} r={c * 0.85} className="donut-track" strokeWidth={c * 0.26} />
        {outer.map((s) => (
          <path key={`o-${s.l}`} d={s.d} className={`donut-seg cat-${s.l} ${hover && hover !== s.l ? 'dim' : ''}`} onMouseEnter={() => setHover(s.l)} onMouseLeave={() => setHover(null)}>
            <title>{`${cap(s.l)}: ${pct(s.v, 0)} of the paper`}</title>
          </path>
        ))}
        {inner.map((s) => (
          <path key={`i-${s.l}`} d={s.d} className={`donut-seg inner cat-${s.l} ${hover && hover !== s.l ? 'dim' : ''}`} onMouseEnter={() => setHover(s.l)} onMouseLeave={() => setHover(null)}>
            <title>{`${cap(s.l)}: ${pct(s.v, 0)} in your blueprint`}</title>
          </path>
        ))}
      </svg>
      <div className="donut-center">{center}</div>
    </div>
  );
}

// Horizontal bars for one series (neutral ink) or per-category colour.
export function BarList({ rows, max, format = (v) => v, colorBy, unit = '', highlight }) {
  const m = max || Math.max(1e-9, ...rows.map((r) => r.value));
  return (
    <div className="barlist" role="list">
      {rows.map((r) => (
        <div key={r.key} className={`bl-row ${colorBy ? `cat-${colorBy(r)}` : ''} ${highlight && highlight(r) ? 'hl' : ''}`} role="listitem">
          <span className="bl-name" title={r.title || r.label}>{r.label}</span>
          <span className="bl-track">
            <i style={{ width: `${Math.max(0, (r.value / m) * 100)}%` }} className={colorBy ? 'cc' : ''} />
            {r.ref != null && <b style={{ left: `${(r.ref / m) * 100}%` }} title={r.refLabel} />}
          </span>
          <span className="bl-val num">
            {format(r.value)}
            {unit}
          </span>
        </div>
      ))}
    </div>
  );
}

// Confusion matrix as a heatmap (rows = gold, columns = predicted). Single-hue ink scale.
export function Heatmap({ matrix, labels, onCell, selected }) {
  const rowSums = matrix.map((r) => r.reduce((a, b) => a + b, 0) || 1);
  return (
    <div className="heat-wrap">
      <div className="heat" style={{ gridTemplateColumns: `minmax(96px, auto) repeat(${labels.length}, minmax(52px, 1fr))` }} role="grid" aria-label="Confusion matrix">
        <div className="heat-corner tiny faint" role="columnheader">
          gold ↓ / predicted →
        </div>
        {labels.map((l) => (
          <div key={`h-${l}`} className={`heat-h cat-${l}`} role="columnheader">
            {cap(l)}
          </div>
        ))}
        {matrix.map((row, i) => (
          <div className="heat-row" role="row" key={`r-${labels[i]}`} style={{ display: 'contents' }}>
            <div className={`heat-rh cat-${labels[i]}`} role="rowheader">
              {cap(labels[i])}
            </div>
            {row.map((v, j) => {
              const share = v / rowSums[i];
              const isSel = selected && selected[0] === i && selected[1] === j;
              return (
                <button
                  key={`c-${i}-${j}`}
                  role="gridcell"
                  className={`heat-cell ${i === j ? 'diag' : ''} ${isSel ? 'sel' : ''} ${share > 0.55 ? 'dark' : ''}`}
                  style={{ '--a': share }}
                  onClick={() => onCell && onCell(i, j)}
                  aria-label={`${v} ${labels[i]} questions predicted as ${labels[j]}`}
                >
                  <span className="num">{v}</span>
                  <span className="heat-share num">{v ? pct(share, 0) : ''}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

// Simple line chart with crosshair tooltip. series: [{key, name, points:[{x,y}], cls}]
export function LineChart({ series, xLabel, yLabel, height = 220, yDomain, formatX = (x) => x, formatY = (y) => y }) {
  const [hx, setHx] = useState(null);
  const W = 560;
  const H = height;
  const m = { l: 44, r: 16, t: 12, b: 34 };
  const xs = useMemo(() => [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b), [series]);
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  const [y0, y1] = yDomain || [Math.min(...ys), Math.max(...ys)];
  const x0 = xs[0];
  const x1 = xs[xs.length - 1];
  const sx = (x) => m.l + ((x - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const sy = (y) => H - m.b - ((y - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const ticks = 4;
  const yt = Array.from({ length: ticks + 1 }, (_, i) => y0 + ((y1 - y0) * i) / ticks);
  const onMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    let best = xs[0];
    for (const x of xs) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
    setHx(best);
  };
  return (
    <div className="linechart">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${yLabel} by ${xLabel}`} onMouseMove={onMove} onMouseLeave={() => setHx(null)}>
        {yt.map((t) => (
          <g key={t}>
            <line x1={m.l} x2={W - m.r} y1={sy(t)} y2={sy(t)} className="grid" />
            <text x={m.l - 8} y={sy(t) + 4} textAnchor="end" className="axis-t">
              {formatY(t)}
            </text>
          </g>
        ))}
        {xs.map((x) => (
          <text key={x} x={sx(x)} y={H - m.b + 18} textAnchor="middle" className="axis-t">
            {formatX(x)}
          </text>
        ))}
        <text x={(W + m.l) / 2} y={H - 2} textAnchor="middle" className="axis-l">
          {xLabel}
        </text>
        {series.map((s) => (
          <g key={s.key} className={`series ${s.cls || ''}`}>
            <path d={s.points.map((p, i) => `${i ? 'L' : 'M'} ${sx(p.x)} ${sy(p.y)}`).join(' ')} className="line" />
            {s.points.map((p) => (
              <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={hx === p.x ? 5 : 3.2} className="pt" />
            ))}
          </g>
        ))}
        {hx != null && <line x1={sx(hx)} x2={sx(hx)} y1={m.t} y2={H - m.b} className="cross" />}
      </svg>
      {hx != null && (
        <div className="tip" style={{ left: `${(sx(hx) / W) * 100}%` }}>
          <div className="tiny faint">
            {xLabel} {formatX(hx)}
          </div>
          {series.map((s) => {
            const p = s.points.find((q) => q.x === hx);
            return p ? (
              <div key={s.key} className="row tiny" style={{ gap: 6 }}>
                <span className={`swatch ${s.cls || ''}`} />
                {s.name}: <strong className="num">{formatY(p.y)}</strong>
              </div>
            ) : null;
          })}
        </div>
      )}
      <div className="legend" style={{ marginTop: 6 }}>
        {series.map((s) => (
          <span key={s.key} className="legend-item">
            <span className={`swatch ${s.cls || ''}`} />
            {s.name}
          </span>
        ))}
      </div>
    </div>
  );
}
