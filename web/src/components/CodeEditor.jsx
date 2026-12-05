import { useMemo, useRef } from 'react';

// Grammar-aware highlighter for the Qrux CFG format.
const TOKEN_RE = /(#.*$)|(%\w+)|(@[A-Za-z_][\w]*)|('(?:[^'\\]|\\.)*')|(<[A-Za-z*$_.:-]+>)|(\{[a-z]+\})|(->|→)|(\|)|([?*+()=])|([A-Z][A-Z0-9_]*)/g;

function highlightLine(line, labels) {
  const out = [];
  let last = 0;
  let m;
  TOKEN_RE.lastIndex = 0;
  while ((m = TOKEN_RE.exec(line))) {
    if (m.index > last) out.push(line.slice(last, m.index));
    let cls = 'g-nt';
    if (m[1]) cls = 'g-com';
    else if (m[2]) cls = 'g-dir';
    else if (m[3]) cls = 'g-cls';
    else if (m[4]) cls = 'g-lit';
    else if (m[5]) cls = 'g-pos';
    else if (m[6]) {
      const lab = m[6].slice(1, -1);
      cls = labels.includes(lab) ? `g-lab cat-${lab}` : 'g-lab bad';
    } else if (m[7]) cls = 'g-arrow';
    else if (m[8]) cls = 'g-bar';
    else if (m[9]) cls = 'g-op';
    out.push(
      <span key={m.index} className={cls}>
        {m[0]}
      </span>,
    );
    last = m.index + m[0].length;
    if (m[0].length === 0) TOKEN_RE.lastIndex++;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
}

export default function CodeEditor({ value, onChange, errors = [], labels = [], ariaLabel = 'Grammar source', jumpLine }) {
  const taRef = useRef(null);
  const preRef = useRef(null);
  const gutRef = useRef(null);
  const lines = useMemo(() => value.split('\n'), [value]);
  const errLines = useMemo(() => {
    const m = new Map();
    for (const e of errors) if (e.line) m.set(e.line, e.message);
    return m;
  }, [errors]);
  const html = useMemo(
    () =>
      lines.map((l, i) => (
        <div key={i} className={`cl ${errLines.has(i + 1) ? 'err' : ''}`}>
          {highlightLine(l, labels)}
          {'​'}
        </div>
      )),
    [lines, labels, errLines],
  );
  const sync = () => {
    const t = taRef.current;
    if (!t) return;
    if (preRef.current) {
      preRef.current.scrollTop = t.scrollTop;
      preRef.current.scrollLeft = t.scrollLeft;
    }
    if (gutRef.current) gutRef.current.scrollTop = t.scrollTop;
  };
  if (jumpLine) jumpLine.current = (n) => {
    const t = taRef.current;
    if (!t) return;
    let pos = 0;
    for (let i = 0; i < n - 1 && i < lines.length; i++) pos += lines[i].length + 1;
    t.focus();
    t.setSelectionRange(pos, pos + (lines[n - 1] || '').length);
    const lh = parseFloat(getComputedStyle(t).lineHeight) || 20;
    t.scrollTop = Math.max(0, (n - 4) * lh);
    sync();
  };

  return (
    <div className="code">
      <div className="code-gutter mono" ref={gutRef} aria-hidden="true">
        {lines.map((_, i) => (
          <div key={i} className={errLines.has(i + 1) ? 'err' : ''} title={errLines.get(i + 1)}>
            {i + 1}
          </div>
        ))}
      </div>
      <div className="code-area">
        <pre className="code-pre mono" ref={preRef} aria-hidden="true">
          {html}
        </pre>
        <textarea
          ref={taRef}
          className="code-input mono"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onScroll={sync}
          spellCheck={false}
          autoCapitalize="off"
          autoCorrect="off"
          wrap="off"
          aria-label={ariaLabel}
          onKeyDown={(e) => {
            if (e.key === 'Tab' && !e.shiftKey) {
              e.preventDefault();
              const t = e.currentTarget;
              const s = t.selectionStart;
              const v = t.value;
              onChange(v.slice(0, s) + '  ' + v.slice(t.selectionEnd));
              requestAnimationFrame(() => t.setSelectionRange(s + 2, s + 2));
            }
          }}
        />
      </div>
    </div>
  );
}
