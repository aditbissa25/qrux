import { useEffect, useRef, useState } from 'react';
import { useStore, cap, pct, useDebounced } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { useAnalysis } from '../lib/useAnalysis.js';
import CodeEditor from '../components/CodeEditor.jsx';
import CfgTree from '../components/CfgTree.jsx';
import { CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

const session = { text: null, shipped: null };

function CoverageBars({ cov, labels, name }) {
  if (!cov)
    return (
      <div className="cov-wait">
        <div className="skeleton" style={{ height: 140 }} />
        <span className="tiny faint">{name}: the Python engine is parsing every question with this grammar…</span>
      </div>
    );
  return (
    <div className="cov">
      <div className="row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
        <span className="small" style={{ fontWeight: 650 }}>{name}</span>
        <span className="small num muted">
          {cov.covered} of {cov.total} parsed, {pct(cov.covered / Math.max(1, cov.total), 1)}
        </span>
      </div>
      {labels.map((l) => {
        const b = (cov.by_label && cov.by_label[l]) || {};
        const covered = b.covered ?? 0;
        const total = b.total ?? 0;
        const correct = b.correct ?? null;
        const frac = total ? covered / total : 0;
        return (
          <div key={l} className={`cov-row cat-${l}`}>
            <span className="row small" style={{ gap: 6 }}>
              <span style={{ color: 'var(--cc)' }}><CatGlyph label={l} /></span>
              {cap(l)}
            </span>
            <span className="cov-track" title={`${covered} of ${total} covered`}>
              <i style={{ width: `${frac * 100}%` }} />
              {correct != null && total > 0 && <b style={{ width: `${(correct / total) * 100}%` }} />}
            </span>
            <span className="tiny num muted">{pct(frac, 0)}</span>
          </div>
        );
      })}
    </div>
  );
}

export default function Grammar() {
  const { engine, datasets, question, setQuestion } = useStore();
  const ready = engine.status === 'ready';
  const labels = (engine.info && engine.info.labels) || [];
  if (session.shipped == null && engine.grammar) session.shipped = engine.grammar;
  const [text, setText] = useState(() => session.text ?? session.shipped ?? '');
  const [status, setStatus] = useState(null);
  const [cov, setCov] = useState({ train: null, test: null });
  const [version, setVersion] = useState(0);
  const [probe, setProbe] = useState(question || '');
  const jump = useRef(null);
  const dt = useDebounced(text, 380);
  const seq = useRef(0);

  // The shipped grammar arrives with the engine; fill the editor once it does.
  useEffect(() => {
    if (engine.grammar && session.shipped == null) session.shipped = engine.grammar;
    if (engine.grammar && session.text == null && !text) setText(engine.grammar);
  }, [engine.grammar]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!probe && datasets && datasets.test.length) setProbe(datasets.test[Math.floor(Math.random() * datasets.test.length)].text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!ready || !datasets || !dt) return;
    session.text = dt;
    const id = ++seq.current;
    call('grammarSet', { text: dt })
      .then(async (r) => {
        if (id !== seq.current) return;
        setStatus(r);
        if (!r.ok) return;
        setVersion((v) => v + 1);
        setCov({ train: null, test: null });
        const [tr, te] = await Promise.all([call('grammarCoverage', { items: { split: 'train' } }), call('grammarCoverage', { items: { split: 'test' } })]);
        if (id === seq.current) setCov({ train: tr, test: te });
      })
      .catch((e) => id === seq.current && setStatus({ ok: false, errors: [{ line: 0, message: e.message }] }));
  }, [dt, ready, datasets]);

  const { analysis } = useAnalysis(probe, { ready, version });
  const dirty = session.shipped != null && text !== session.shipped;
  const conflicts = (cov.test && cov.test.conflicts) || [];

  return (
    <div className="view grammar">
      <header className="view-head">
        <div>
          <h1 className="h-view">Grammar studio</h1>
          <p className="lede">
            The question grammar is a context-free grammar parsed with an Earley parser. Edit it here: it recompiles as you type, and coverage on
            the training and test sets is recomputed live.
          </p>
        </div>
        <div className="row wrap" style={{ gap: 8 }}>
          {dirty && <span className="tag">Edited</span>}
          <button className="btn" onClick={() => setText(session.shipped || '')} disabled={!dirty}>
            <Icon.reset size={16} /> Restore shipped grammar
          </button>
        </div>
      </header>

      <div className="grammar-grid">
        <section className="panel editor-panel" aria-labelledby="h-src">
          <div className="sec-head panel-pad" style={{ marginBottom: 0, paddingBottom: 10 }}>
            <h2 className="h-sec" id="h-src">Source</h2>
            <span className={`note row ${status && !status.ok ? 'err-text' : ''}`} style={{ gap: 6 }}>
              {status ? (
                status.ok ? (
                  <>
                    <Icon.check size={14} /> Compiled: {status.rules} productions, {status.nonterminals} nonterminals
                  </>
                ) : (
                  <>
                    <Icon.warn size={14} /> {status.errors.length} error{status.errors.length === 1 ? '' : 's'}
                  </>
                )
              ) : (
                'Compiling…'
              )}
            </span>
          </div>
          <CodeEditor value={text} onChange={setText} errors={status && !status.ok ? status.errors : []} labels={labels} jumpLine={jump} />
          {status && !status.ok && (
            <ul className="errors">
              {status.errors.map((e, i) => (
                <li key={i}>
                  <button className="btn btn-ghost err-btn" onClick={() => jump.current && e.line && jump.current(e.line)}>
                    <span className="mono tiny">line {e.line}</span>
                    <span className="small">{e.message}</span>
                  </button>
                </li>
              ))}
              <li className="tiny faint" style={{ padding: '4px 12px 10px' }}>The engine keeps using the last grammar that compiled.</li>
            </ul>
          )}
        </section>

        <div className="stack">
          <section className="panel panel-pad" aria-labelledby="h-cov">
            <div className="sec-head">
              <h2 className="h-sec" id="h-cov">Coverage</h2>
              <span className="note">Share of each category the grammar can parse</span>
            </div>
            <div className="cov-grid">
              <CoverageBars cov={cov.train} labels={labels} name="Training set" />
              <CoverageBars cov={cov.test} labels={labels} name="Test set" />
            </div>
            {conflicts.length > 0 && (
              <details className="conflicts">
                <summary className="small">
                  {conflicts.length} test question{conflicts.length === 1 ? '' : 's'} where the grammar's category disagrees with the annotation
                </summary>
                <ul>
                  {conflicts.slice(0, 40).map((c, i) => (
                    <li key={i}>
                      <button className="q-btn serif" onClick={() => setProbe(c.text)}>{c.text}</button>
                      <span className="row tiny muted" style={{ gap: 6 }}>
                        gold <CatChip label={c.gold || c.label} small /> grammar <CatChip label={c.cfg || c.pred || c.category} small />
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </section>

          <section className="panel panel-pad" aria-labelledby="h-probe">
            <div className="sec-head">
              <h2 className="h-sec" id="h-probe">Parse a question with this grammar</h2>
            </div>
            <input className="field serif probe" value={probe} onChange={(e) => setProbe(e.target.value)} aria-label="Question to parse" />
            {analysis && analysis.text === probe && (
              <div style={{ marginTop: 14 }}>
                {analysis.cfg && analysis.cfg.matched ? (
                  <>
                    <div className={`rule-line cat-${analysis.cfg.category}`}>
                      <CatChip label={analysis.cfg.category} small />
                      <code className="mono">{analysis.cfg.rule}</code>
                    </div>
                    <CfgTree cfg={analysis.cfg} tokens={analysis.tokens} category={analysis.cfg.category} compact />
                  </>
                ) : (
                  <div className="notice"><Icon.info size={18} />No parse. No production in this grammar covers the whole question.</div>
                )}
                <div className="row wrap tiny faint" style={{ gap: 8, marginTop: 10 }}>
                  Tags: {analysis.tokens.map((t) => `${t.text}/${t.xpos}`).join('  ')}
                </div>
                <button className="btn btn-ghost" style={{ marginTop: 8 }} onClick={() => { setQuestion(probe); window.location.hash = 'lens'; }}>
                  <Icon.lens size={16} /> Open in Lens
                </button>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
