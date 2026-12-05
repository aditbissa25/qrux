import { forwardRef, useMemo } from 'react';

// The question as a specimen: an editable textarea over a mirror that carries annotations
// (hovered words, words behind a feature, clause underlines, key concepts).
const Specimen = forwardRef(function Specimen({ value, onChange, analysis, hover, focus, placeholder, onKeyDown, label = 'Question', size = 'lg' }, ref) {
  const valid = analysis && analysis.text === value;
  const segments = useMemo(() => {
    if (!valid) return null;
    const toks = analysis.tokens;
    const clauses = analysis.clauses && analysis.clauses.length > 1 ? analysis.clauses : null;
    const conceptSet = new Set((analysis.concepts || []).flatMap((c) => String(c).toLowerCase().split(/\s+/)));
    const out = [];
    let pos = 0;
    for (const t of toks) {
      if (t.start > pos) out.push({ text: value.slice(pos, t.start) });
      let cl = null;
      if (clauses) {
        const c = clauses.find((c) => t.start >= c.start && t.end <= c.end);
        if (c) cl = c.label;
      }
      const concept = !t.is_stop && (conceptSet.has((t.lemma || '').toLowerCase()) || conceptSet.has(t.text.toLowerCase()));
      out.push({ text: value.slice(t.start, t.end), i: t.i, cl, concept });
      pos = t.end;
    }
    if (pos < value.length) out.push({ text: value.slice(pos) });
    return out;
  }, [valid, analysis, value]);

  return (
    <div className={`specimen specimen-${size}`}>
      <div className="specimen-mirror serif" aria-hidden="true">
        {segments
          ? segments.map((s, k) =>
              s.i == null ? (
                <span key={k}>{s.text}</span>
              ) : (
                <span
                  key={k}
                  className={`sw ${hover === s.i ? 'hot' : ''} ${focus && focus.has(s.i) ? 'focus' : ''} ${s.cl ? `clause cat-${s.cl}` : ''} ${s.concept ? 'concept' : ''}`}
                >
                  {s.text}
                </span>
              ),
            )
          : value}
        {'​'}
      </div>
      <textarea
        ref={ref}
        className="specimen-input serif"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder={placeholder}
        aria-label={label}
        spellCheck={false}
        rows={1}
      />
    </div>
  );
});

export default Specimen;
