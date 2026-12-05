import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore, cap, pct, useDebounced } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { useAnalysis } from '../lib/useAnalysis.js';
import { go } from '../lib/nav.js';
import { diffWords, joinWords } from '../lib/diff.js';
import Specimen from '../components/Specimen.jsx';
import { CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

function Diff({ source, target }) {
  const d = useMemo(() => diffWords(source, target), [source, target]);
  return (
    <span className="diff serif">
      {d.runs.map((r, k) => (
        <span key={k} className={`d-${r.t}`}>
          {k > 0 && !/^[.,;:?!)]/.test(r.w[0]) ? ' ' : ''}
          {r.t === 'del' ? <del>{joinWords(r.w)}</del> : r.t === 'add' ? <ins>{joinWords(r.w)}</ins> : joinWords(r.w)}
        </span>
      ))}
    </span>
  );
}

function escapeRe(x) {
  return x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// The rewrite as a reader sees it, with the concepts carried over from the source marked.
function Clean({ text, slots }) {
  const vals = Object.entries(slots || {})
    .filter(([k, v]) => v && k !== 'DOMAIN')
    .map(([, v]) => v)
    .sort((a, b) => b.length - a.length);
  if (!vals.length) return <span className="serif">{text}</span>;
  const re = new RegExp(`(${vals.map(escapeRe).join('|')})`, 'gi');
  const parts = text.split(re);
  return (
    <span className="serif cand-clean">
      {parts.map((p, k) => (k % 2 === 1 ? <mark key={k} className="concept">{p}</mark> : <span key={k}>{p}</span>))}
    </span>
  );
}

export default function Shift() {
  const { engine, question, setQuestion, datasets } = useStore();
  const ready = engine.status === 'ready';
  const labels = (engine.info && engine.info.labels) || [];
  const bloom = (engine.info && engine.info.bloom) || {};
  const { analysis } = useAnalysis(question, { ready });
  const [target, setTarget] = useState(null);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [showDiff, setShowDiff] = useState(false);
  const dq = useDebounced(question, 300);
  const seq = useRef(0);

  useEffect(() => {
    if (!question && datasets && datasets.test.length) setQuestion(datasets.test[Math.floor(Math.random() * datasets.test.length)].text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  // Default target: one step up the Bloom ladder from the current reading.
  const current = analysis && analysis.text === question ? analysis.prediction.label : null;
  useEffect(() => {
    if (!current || target) return;
    const ladder = labels.slice().sort((a, b) => (bloom[a] ? bloom[a].level : 0) - (bloom[b] ? bloom[b].level : 0));
    const i = ladder.indexOf(current);
    setTarget(ladder[i + 1] || ladder[i - 1] || ladder[0]);
  }, [current]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!ready || !target || !dq.trim()) return;
    const id = ++seq.current;
    setBusy(true);
    setErr(null);
    call('transform', { text: dq, target })
      .then((r) => id === seq.current && setRes(r))
      .catch((e) => id === seq.current && setErr(e.message))
      .finally(() => id === seq.current && setBusy(false));
  }, [dq, target, ready]);

  const cands = res && res.target === target && res.source === dq ? res.candidates : null;
  const verified = cands ? cands.filter((c) => c.verified).length : 0;

  return (
    <div className="view shift">
      <header className="view-head">
        <div>
          <h1 className="h-view">Shift</h1>
          <p className="lede">
            Rewrite a question so it asks for a different kind of thinking. Each rewrite is read back by the same classifier, and only the ones
            it agrees with earn a check mark.
          </p>
        </div>
      </header>

      <section className="sheet specimen-sheet shift-source" aria-label="Source question">
        <div className="sheet-margin" aria-hidden="true" />
        <Specimen value={question} onChange={setQuestion} analysis={analysis} size="md" placeholder="Type a question to rewrite…" label="Source question" />
        <div className="specimen-bar">
          <span className="row small muted" style={{ gap: 8 }}>
            Currently reads as {current ? <CatChip label={current} small /> : <span className="dot wait" />}
            {current && analysis && <span className="num">{pct(analysis.prediction.confidence, 0)}</span>}
          </span>
        </div>
      </section>

      <div className="shift-controls">
        <span className="small muted">Shift it toward</span>
        <div className="seg" role="radiogroup" aria-label="Target category">
          {labels.map((l) => (
            <button key={l} role="radio" aria-checked={target === l} aria-pressed={target === l} className={`cat-${l}`} onClick={() => setTarget(l)}>
              <span style={{ color: 'var(--cc)' }}><CatGlyph label={l} /></span>
              {cap(l)}
              {l === current && <span className="tiny faint">now</span>}
            </button>
          ))}
        </div>
        {cands && (
          <span className="small muted num">
            {verified} of {cands.length} verified
          </span>
        )}
        <label className="toggle small" style={{ marginLeft: 'auto' }}>
          <input type="checkbox" checked={showDiff} onChange={(e) => setShowDiff(e.target.checked)} />
          <span className="toggle-track" aria-hidden="true"><i /></span>
          Show changes
        </label>
      </div>
      {res && res.slots && Object.keys(res.slots).length > 0 && (
        <p className="small muted shift-slots">
          Concepts kept from your question:{' '}
          {['C1', 'C2'].filter((k) => res.slots[k]).map((k) => <mark key={k} className="concept">{res.slots[k]}</mark>)}
          {res.partner_source === 'corpus comparison pairs' && <span className="tiny faint"> (second concept: the one it is most often compared with in the training corpus)</span>}
          {res.partner_source === 'placeholder' && <span className="tiny faint"> (no comparison partner in the corpus: replace “a related concept” with your own)</span>}
          {res.domain && <span> · subject detected: <strong>{res.domain.name}</strong></span>}
        </p>
      )}

      {err && <div className="notice danger"><Icon.warn size={16} />{err}</div>}
      {busy && !cands && (
        <div className="stack">
          <div className="skeleton" style={{ height: 88 }} />
          <div className="skeleton" style={{ height: 88 }} />
        </div>
      )}
      {cands && cands.length === 0 && (
        <div className="notice"><Icon.info size={18} />No rewrite pattern fits this wording yet. Try a shorter, single-intent question.</div>
      )}
      {cands && cands.length > 0 && (
        <ol className={`cands ${busy ? 'busy' : ''}`}>
          {cands.map((c, k) => (
            <li key={`${c.question}-${k}`} className={`cand panel ${c.verified ? 'ok' : 'no'} cat-${target}`} style={{ '--i': k }}>
              <div className="cand-mark" aria-hidden="true">
                {c.verified ? (
                  <svg width="34" height="34" viewBox="0 0 34 34">
                    <circle cx="17" cy="17" r="15" className="cm-ring" pathLength="1" />
                    <path d="M10 17.5l4.6 4.6L24.5 12" className="cm-tick" pathLength="1" />
                  </svg>
                ) : (
                  <svg width="34" height="34" viewBox="0 0 34 34">
                    <circle cx="17" cy="17" r="15" className="cm-ring off" />
                    <path d="M12 12l10 10M22 12 12 22" className="cm-x" />
                  </svg>
                )}
              </div>
              <div className="cand-body">
                {showDiff ? <Diff source={dq} target={c.question} /> : <Clean text={c.question} slots={res.slots} />}
                <div className="cand-meta row wrap">
                  <span className="tiny faint cand-src">{c.source === 'annotation guidelines' ? 'frame from the annotation guidelines' : `frame seen ${c.support}× in the training corpus`}</span>
                  {c.verified ? (
                    <span className="small">
                      Verified: the classifier reads it as <strong>{cap(c.predicted)}</strong> at {pct(c.probs[c.predicted], 0)}
                    </span>
                  ) : (
                    <span className="small muted">
                      Not verified: the classifier reads it as <CatChip label={c.predicted} small /> ({pct(c.probs[target], 0)} {cap(target)})
                    </span>
                  )}
                </div>
                <div className="cand-bar" aria-hidden="true">
                  {labels.map((l) => (
                    <i key={l} className={`cat-${l}`} style={{ flexGrow: c.probs[l] || 0.0001 }} title={`${cap(l)} ${pct(c.probs[l], 0)}`} />
                  ))}
                </div>
              </div>
              <div className="cand-actions">
                <button className="btn btn-ghost" onClick={() => { setQuestion(c.question); go('lens'); }}>
                  <Icon.lens size={16} /> Lens
                </button>
                <button className="btn btn-ghost" onClick={() => { setQuestion(c.question); setTarget(null); }}>
                  Use as source
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
