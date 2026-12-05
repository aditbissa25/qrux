import { useMemo } from 'react';
import { textWidth, FONTS, useFontsReady, relFamily, FAMILY_NAMES } from '../lib/measure.js';

const GAP = 22;
const PAD = 18;

export function layoutArcs(tokens) {
  const xs = [];
  let x = PAD;
  for (const t of tokens) {
    const w = Math.max(textWidth(t.text, FONTS.word), textWidth(t.upos || '', FONTS.tag) + 10, 18);
    xs.push({ x, w, c: x + w / 2 });
    x += w + GAP;
  }
  const width = x - GAP + PAD;
  const arcs = [];
  tokens.forEach((t) => {
    if (t.head == null || t.head < 0 || t.head >= tokens.length) return;
    arcs.push({ dep: t.i, head: t.head, from: Math.min(t.i, t.head), to: Math.max(t.i, t.head), rel: t.deprel, fam: relFamily(t.deprel) });
  });
  arcs.sort((a, b) => a.to - a.from - (b.to - b.from) || a.from - b.from);
  for (const a of arcs) {
    let lvl = 0;
    for (const b of arcs) {
      if (b === a || b.level == null) continue;
      if (b.from >= a.from && b.to <= a.to) lvl = Math.max(lvl, b.level);
    }
    a.level = lvl + 1;
  }
  const maxLevel = arcs.reduce((m, a) => Math.max(m, a.level), 0);
  return { xs, width, arcs, maxLevel };
}

export default function DepArcs({ analysis, hover, setHover, focus }) {
  const fontsReady = useFontsReady();
  const tokens = analysis.tokens;
  const L = useMemo(() => layoutArcs(tokens), [tokens, fontsReady]); // eslint-disable-line react-hooks/exhaustive-deps
  const step = L.maxLevel > 6 ? Math.max(15, 150 / L.maxLevel) : 25;
  const top = 34;
  const base = top + (L.maxLevel + 0.6) * step + 10;
  const height = base + 54;

  const active = hover != null ? hover : null;
  const related = new Set();
  if (active != null) {
    related.add(active);
    const t = tokens[active];
    if (t && t.head >= 0) related.add(t.head);
    tokens.forEach((x) => x.head === active && related.add(x.i));
  }
  const focusSet = focus && focus.size ? focus : null;

  const ax = (i, other) => L.xs[i].c + (other > i ? 3.5 : -3.5);
  const rootIdx = tokens.findIndex((t) => t.head === -1);

  return (
    <div className="arcs-wrap">
      <div className="hscroll" tabIndex={0} aria-label="Dependency diagram, scrollable">
        <svg width={L.width} height={height} viewBox={`0 0 ${L.width} ${height}`} className="arcs" role="img" aria-label={`Dependency parse with ${L.arcs.length} relations`}>
          <defs>
            {['core', 'mod', 'clause', 'func'].map((f) => (
              <marker key={f} id={`ah-${f}`} viewBox="0 0 8 8" refX="4" refY="7" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M0.5 1 L4 7.5 L7.5 1" fill="none" stroke={`var(--r-${f})`} strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
              </marker>
            ))}
          </defs>
          {rootIdx >= 0 && (
            <g className={`arc root ${active != null && !related.has(rootIdx) ? 'dim' : ''}`}>
              <path d={`M ${L.xs[rootIdx].c} ${top - 18} L ${L.xs[rootIdx].c} ${base - 4}`} stroke="var(--r-core)" strokeWidth="1.6" fill="none" pathLength="1" className="arc-path" markerEnd="url(#ah-core)" />
              <text x={L.xs[rootIdx].c + 6} y={top - 10} className="arc-label-text root-text">root</text>
            </g>
          )}
          {L.arcs.map((a, k) => {
            const x1 = ax(a.from, a.to);
            const x2 = ax(a.to, a.from);
            const h = a.level * step;
            const cy = base - h / 0.75;
            const d = `M ${x1} ${base - 4} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${base - 4}`;
            const hot = active != null && (a.dep === active || a.head === active);
            const dim = (active != null && !hot) || (focusSet && !(focusSet.has(a.dep) || focusSet.has(a.head)));
            const mx = (x1 + x2) / 2;
            const my = base - h - 1;
            const lw = textWidth(a.rel || '', FONTS.tag) + 10;
            const reversed = a.dep === a.from; // arrow points to the dependent
            return (
              <g key={`${a.dep}-${a.head}-${a.rel}`} className={`arc fam-${a.fam} ${hot ? 'hot' : ''} ${dim ? 'dim' : ''}`} style={{ '--d': `${Math.min(k * 22, 400)}ms` }}>
                <path
                  d={d}
                  className="arc-path"
                  pathLength="1"
                  stroke={`var(--r-${a.fam})`}
                  strokeDasharray={a.fam === 'func' ? undefined : undefined}
                  fill="none"
                  markerStart={reversed ? `url(#ah-${a.fam})` : undefined}
                  markerEnd={reversed ? undefined : `url(#ah-${a.fam})`}
                />
                <rect x={mx - lw / 2} y={my - 8} width={lw} height={16} rx={5} className="arc-label-bg" />
                <text x={mx} y={my + 3.5} textAnchor="middle" className="arc-label-text">
                  {a.rel}
                </text>
              </g>
            );
          })}
          {tokens.map((t) => {
            const p = L.xs[t.i];
            const isHot = active === t.i;
            const isRel = related.has(t.i);
            const isFocus = focusSet && focusSet.has(t.i);
            return (
              <g
                key={t.i}
                className={`arc-word ${isHot ? 'hot' : ''} ${active != null && !isRel ? 'dim' : ''} ${isFocus ? 'focus' : ''}`}
                onMouseEnter={() => setHover(t.i)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(t.i)}
                onBlur={() => setHover(null)}
                tabIndex={0}
                role="button"
                aria-label={`${t.text}, ${t.upos}, ${t.deprel}${t.head >= 0 ? ` of ${tokens[t.head].text}` : ''}`}
              >
                <rect x={p.x - 6} y={base - 2} width={p.w + 12} height={52} rx={8} className="word-hit" />
                <text x={p.c} y={base + 18} textAnchor="middle" className="word-text">
                  {t.text}
                </text>
                <text x={p.c} y={base + 37} textAnchor="middle" className="word-tag">
                  {t.upos}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      <div className="legend">
        {['core', 'mod', 'clause', 'func'].map((f) => (
          <span key={f} className="legend-item">
            <svg width="22" height="10" aria-hidden="true">
              <path d="M1 9 C 1 1, 21 1, 21 9" fill="none" stroke={`var(--r-${f})`} strokeWidth="1.8" />
            </svg>
            {FAMILY_NAMES[f]}
          </span>
        ))}
      </div>
    </div>
  );
}
