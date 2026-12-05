import { useCallback, useEffect, useState } from 'react';
import { useStore, cap, pct } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { useAnalysis } from '../lib/useAnalysis.js';
import Specimen from '../components/Specimen.jsx';
import { ProbBars, CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

// Session-wide teaching state survives view switches.
const session = { log: [], baseline: null, updates: 0 };

function isTyping(el) {
  return el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable);
}

export default function Teach() {
  const { engine, question, setQuestion, datasets, notify } = useStore();
  const ready = engine.status === 'ready';
  const labels = (engine.info && engine.info.labels) || [];
  const [version, setVersion] = useState(0);
  const { analysis } = useAnalysis(question, { ready, version });
  const [shift, setShift] = useState(null); // {before, after, shown, label}
  const [log, setLog] = useState(session.log);
  const [busy, setBusy] = useState(false);
  const [baseline, setBaseline] = useState(session.baseline);
  const [current, setCurrent] = useState(null);
  const [evalProg, setEvalProg] = useState(null);

  useEffect(() => {
    if (!question && datasets && datasets.test.length) setQuestion(datasets.test[Math.floor(Math.random() * datasets.test.length)].text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => setShift(null), [question]);

  const measure = useCallback(
    async (kind) => {
      setEvalProg({ loaded: 0, total: 1 });
      try {
        const r = await call('evaluate', { items: { split: 'test' } }, (p) => setEvalProg({ loaded: p.loaded, total: p.total }));
        if (kind === 'baseline') {
          session.baseline = r;
          setBaseline(r);
        } else setCurrent(r);
      } catch (e) {
        notify(e.message, 'error');
      } finally {
        setEvalProg(null);
      }
    },
    [notify],
  );

  // Measure the untouched model once, before any correction, so later numbers have a reference.
  useEffect(() => {
    if (ready && datasets && !session.baseline && session.updates === 0) measure('baseline');
  }, [ready, datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  const teach = useCallback(
    async (label) => {
      if (!question.trim() || busy) return;
      setBusy(true);
      try {
        const predicted = analysis ? analysis.prediction.label : null;
        const r = await call('learn', { text: question, label });
        session.updates = r.updates;
        const after = Object.keys(r.after).reduce((b, k) => (r.after[k] > r.after[b] ? k : b), labels[0]);
        setShift({ before: r.before, after: r.after, shown: r.before, label, predictedAfter: after, updates: r.updates });
        requestAnimationFrame(() => requestAnimationFrame(() => setShift((s) => s && { ...s, shown: s.after })));
        const entry = { text: question, label, from: predicted, to: after, updates: r.updates, t: Date.now() };
        session.log = [entry, ...session.log].slice(0, 30);
        setLog(session.log);
        setCurrent(null);
        setVersion((v) => v + 1);
      } catch (e) {
        notify(e.message, 'error');
      } finally {
        setBusy(false);
      }
    },
    [question, busy, analysis, labels, notify],
  );

  const reset = async () => {
    await call('resetLearning');
    session.log = [];
    session.updates = 0;
    setLog([]);
    setShift(null);
    setCurrent(null);
    setVersion((v) => v + 1);
    notify('Model restored to its trained weights');
  };

  useEffect(() => {
    const keys = { d: 'definition', e: 'explanation', c: 'comparison', a: 'application' };
    const onKey = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey || isTyping(document.activeElement)) return;
      const l = keys[e.key.toLowerCase()];
      if (l && labels.includes(l)) {
        e.preventDefault();
        teach(l);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [teach, labels]);

  const pred = analysis && analysis.text === question ? analysis.prediction : null;
  const gold = datasets && question ? [...datasets.test, ...datasets.train].find((x) => x.text === question.trim()) : null;

  return (
    <div className="view teach">
      <header className="view-head">
        <div>
          <h1 className="h-view">Teach</h1>
          <p className="lede">
            Disagree with a label? Tell the model the right one. It takes an online gradient step on this question for your session only,
            and you can watch the probabilities move.
          </p>
        </div>
        <button className="btn" onClick={reset} disabled={!log.length}>
          <Icon.reset size={16} /> Restore trained model
        </button>
      </header>

      <div className="teach-grid">
        <div className="stack">
          <section className="sheet specimen-sheet" aria-label="Question">
            <div className="sheet-margin" aria-hidden="true" />
            <Specimen value={question} onChange={setQuestion} analysis={analysis} size="md" placeholder="Type a question the model gets wrong…" />
            <div className="specimen-bar">
              <span className="row small muted" style={{ gap: 8 }}>
                Model says {pred ? <CatChip label={pred.label} small /> : <span className="dot wait" />}
                {gold && (
                  <>
                    annotators said <CatChip label={gold.label} small />
                  </>
                )}
              </span>
            </div>
          </section>

          <section className="panel panel-pad" aria-labelledby="h-correct">
            <div className="sec-head">
              <h2 className="h-sec" id="h-correct">What should it be?</h2>
              <span className="note">Keys D, E, C, A</span>
            </div>
            <div className="teach-buttons">
              {labels.map((l) => (
                <button key={l} className={`teach-btn cat-${l} ${pred && pred.label === l ? 'is-pred' : ''}`} onClick={() => teach(l)} disabled={busy || !question.trim()}>
                  <span className="tb-glyph"><CatGlyph label={l} size={18} /></span>
                  <span className="tb-name">{cap(l)}</span>
                  <span className="kbd">{l[0].toUpperCase()}</span>
                </button>
              ))}
            </div>
          </section>

          <section className="panel panel-pad" aria-labelledby="h-shift" aria-live="polite">
            <div className="sec-head">
              <h2 className="h-sec" id="h-shift">{shift ? `After teaching ${cap(shift.label)}` : 'Current probabilities'}</h2>
              {shift && <span className="note num">{shift.updates} update{shift.updates === 1 ? '' : 's'} this session</span>}
            </div>
            {shift ? (
              <>
                <ProbBars probs={shift.shown} compareTo={shift.before} labels={labels} predicted={shift.predictedAfter} />
                <p className="small muted" style={{ marginTop: 12 }}>
                  Dashed outlines show the probabilities before the update.{' '}
                  {shift.predictedAfter === shift.label ? `The model now reads it as ${cap(shift.label)}.` : `One step was not enough to flip it; teach again to push further.`}
                </p>
              </>
            ) : pred ? (
              <ProbBars probs={pred.probs} labels={labels} predicted={pred.label} />
            ) : (
              <div className="skeleton" style={{ height: 120 }} />
            )}
          </section>
        </div>

        <div className="stack">
          <section className="panel panel-pad" aria-labelledby="h-impact">
            <div className="sec-head">
              <h2 className="h-sec" id="h-impact">Effect on the held-out test set</h2>
            </div>
            <p className="small muted" style={{ marginBottom: 14 }}>
              A correction that fixes one question can break others. Re-score the whole test set to see the net effect.
            </p>
            <dl className="impact">
              <div>
                <dt>Trained model</dt>
                <dd className="num">{baseline ? pct(baseline.accuracy, 1) : '–'}</dd>
                <dd className="tiny faint num">{baseline ? `macro-F1 ${baseline.macro_f1.toFixed(3)}` : evalProg ? 'measuring…' : ''}</dd>
              </div>
              <div>
                <dt>With your corrections</dt>
                <dd className="num">{current ? pct(current.accuracy, 1) : '–'}</dd>
                <dd className="tiny faint num">
                  {current && baseline ? `${current.accuracy - baseline.accuracy >= 0 ? '+' : '−'}${Math.abs((current.accuracy - baseline.accuracy) * 100).toFixed(1)} points` : ''}
                </dd>
              </div>
            </dl>
            {evalProg && (
              <div className="meter" style={{ marginTop: 12 }}>
                <i style={{ width: `${(evalProg.loaded / Math.max(1, evalProg.total)) * 100}%` }} />
              </div>
            )}
            <button className="btn" style={{ marginTop: 14 }} onClick={() => measure('current')} disabled={!!evalProg || !log.length}>
              <Icon.play size={15} /> Re-score test set
            </button>
          </section>

          <section className="panel panel-pad" aria-labelledby="h-log">
            <div className="sec-head">
              <h2 className="h-sec" id="h-log">Corrections this session</h2>
              <span className="note num">{log.length}</span>
            </div>
            {log.length ? (
              <ul className="teach-log">
                {log.map((x) => (
                  <li key={x.t}>
                    <button className="q-btn serif" onClick={() => setQuestion(x.text)}>{x.text}</button>
                    <span className="row tiny muted wrap" style={{ gap: 6 }}>
                      {x.from && <CatChip label={x.from} small />}
                      <Icon.arrowRight size={13} />
                      <CatChip label={x.to} small />
                      <span>taught {cap(x.label)}</span>
                    </span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="small muted">None yet. Corrections stay in this browser tab and vanish when you restore the trained model or reload.</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
