import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useStore, sample, pct, cap } from '../lib/store.jsx';
import { useAnalysis } from '../lib/useAnalysis.js';
import { go } from '../lib/nav.js';
import Specimen from '../components/Specimen.jsx';
import DepArcs from '../components/DepArcs.jsx';
import CfgTree from '../components/CfgTree.jsx';
import { Verdict, ProbBars, WhyPanel, Clauses, Timings, TokenStrip, CatChip } from '../components/Readout.jsx';
import { Icon } from '../components/Icons.jsx';
import { headlineMetrics } from '../lib/reports.js';

let introPlayed = false;

const reduceMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export default function Lens() {
  const { engine, datasets, reports, question, setQuestion, python } = useStore();
  const ready = engine.status === 'ready';
  const labels = (engine.info && engine.info.labels) || [];
  const { analysis, roundTrip, busy, error } = useAnalysis(question, { ready });
  const [hover, setHover] = useState(null);
  const [focus, setFocus] = useState(null);
  const inputRef = useRef(null);
  const typer = useRef(null);

  const stopTyping = () => {
    if (typer.current) clearInterval(typer.current);
    typer.current = null;
  };

  const typeIn = useCallback(
    (text) => {
      stopTyping();
      if (reduceMotion()) {
        setQuestion(text);
        return;
      }
      const parts = text.split(/(\s+)/);
      let i = 0;
      let acc = '';
      setQuestion('');
      typer.current = setInterval(() => {
        acc += parts[i++] || '';
        if (parts[i] && /^\s+$/.test(parts[i])) acc += parts[i++];
        setQuestion(acc);
        if (i >= parts.length) stopTyping();
      }, 95);
    },
    [setQuestion],
  );

  useEffect(() => () => stopTyping(), []);

  useEffect(() => {
    if (!datasets || introPlayed) return;
    introPlayed = true;
    if (question) return;
    const pick = sample(datasets.test, 1)[0];
    if (pick) typeIn(pick.text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  const another = useCallback(() => {
    if (!datasets) return;
    stopTyping();
    const pool = datasets.test.filter((x) => x.text !== question);
    const pick = sample(pool, 1)[0];
    if (pick) setQuestion(pick.text);
  }, [datasets, question, setQuestion]);

  useEffect(() => {
    const onSample = () => another();
    const onFocus = () => inputRef.current && inputRef.current.focus();
    window.addEventListener('qrux:sample', onSample);
    window.addEventListener('qrux:focus', onFocus);
    return () => {
      window.removeEventListener('qrux:sample', onSample);
      window.removeEventListener('qrux:focus', onFocus);
    };
  }, [another]);

  const suggestions = useMemo(() => (datasets ? sample(datasets.test, 3) : []), [datasets]);
  const goldItem = useMemo(() => {
    if (!datasets || !question) return null;
    const q = question.trim();
    return datasets.test.find((x) => x.text === q) || datasets.train.find((x) => x.text === q) || null;
  }, [datasets, question]);

  const metrics = headlineMetrics(reports.eval, engine.info);
  const valid = analysis && analysis.text === question;
  const a = analysis;
  const threshold = engine.info && engine.info.models && engine.info.models.classifier ? engine.info.models.classifier.ambiguity_threshold ?? engine.info.models.classifier.margin_threshold : null;

  return (
    <div className="view lens">
      <header className="lens-hero">
        <div className="lens-hero-text">
          <h1 className="h-display">Find the crux of a question.</h1>
          <p className="lede">
            Qrux reads an exam question the way an examiner does. It tags and parses the words, checks them against a question grammar, and
            decides whether the question asks you to define, explain, compare or apply. Then it shows why. Every stage runs in the Python NLP engine behind this page.
          </p>
        </div>
        <dl className="hero-stats" aria-label="Model at a glance">
          {metrics.accuracy != null && (
            <div>
              <dt>Held-out accuracy</dt>
              <dd className="num">{pct(metrics.accuracy, 1)}</dd>
            </div>
          )}
          {metrics.macro_f1 != null && (
            <div>
              <dt>Macro-F1</dt>
              <dd className="num">{metrics.macro_f1.toFixed(3)}</dd>
            </div>
          )}
          {datasets && (
            <div>
              <dt>Labelled questions</dt>
              <dd className="num">{(datasets.train.length + datasets.test.length).toLocaleString()}</dd>
            </div>
          )}
          {!datasets && <div className="skeleton" style={{ width: 260, height: 48 }} />}
        </dl>
      </header>

      <div className="lens-grid">
        <div className="lens-col lens-left">
          <section className="sheet specimen-sheet" style={{ order: 1 }} aria-label="Question">
            <div className="sheet-margin" aria-hidden="true" />
            <Specimen
              ref={inputRef}
              value={question}
              onChange={(v) => {
                stopTyping();
                setQuestion(v);
              }}
              analysis={analysis}
              hover={hover}
              focus={focus}
              placeholder="Type or paste an exam question…"
            />
            <div className="specimen-bar">
              <div className="row wrap" style={{ gap: 8 }}>
                <button className="btn" onClick={another} disabled={!datasets}>
                  <Icon.dice size={17} />
                  Another test question
                  <span className="kbd">R</span>
                </button>
                {question && (
                  <button
                    className="btn btn-ghost"
                    onClick={() => {
                      stopTyping();
                      setQuestion('');
                      inputRef.current && inputRef.current.focus();
                    }}
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="row wrap small muted" style={{ gap: 10 }}>
                {busy && <span className="row" style={{ gap: 6 }}><span className="dot wait" />Reading</span>}
                {goldItem && (
                  <span className="row" style={{ gap: 6 }}>
                    Annotators said <CatChip label={goldItem.label} small />
                    {valid &&
                      (a.prediction.label === goldItem.label ? (
                        <span className="match ok"><Icon.check size={14} /> match</span>
                      ) : (
                        <span className="match bad"><Icon.cross size={14} /> differs</span>
                      ))}
                  </span>
                )}
              </div>
            </div>
            {!question && suggestions.length > 0 && (
              <div className="suggest">
                <span className="small muted">Try one from the held-out test set</span>
                {suggestions.map((s) => (
                  <button key={s.id} className="suggest-item serif" onClick={() => setQuestion(s.text)}>
                    {s.text}
                  </button>
                ))}
              </div>
            )}
          </section>

          {valid && (
            <>
              <section className="panel panel-pad lens-mobile-order" style={{ order: 5 }} aria-labelledby="h-tokens">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-tokens">Tokens, lemmas and parts of speech</h2>
                  <span className="note num">{a.tokens.length} tokens</span>
                </div>
                <TokenStrip tokens={a.tokens} hover={hover} setHover={setHover} focus={focus} />
              </section>
              <section className="panel panel-pad" style={{ order: 6 }} aria-labelledby="h-deps">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-deps">Dependency parse</h2>
                  <span className="note">Hover a word to light up its head and dependents</span>
                </div>
                <DepArcs analysis={a} hover={hover} setHover={setHover} focus={focus} />
              </section>
              <section className="panel panel-pad" style={{ order: 7 }} aria-labelledby="h-cfg">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-cfg">Question grammar</h2>
                  <span className="note">{a.cfg && a.cfg.matched ? 'Click a constituent to fold it' : ''}</span>
                </div>
                {a.cfg && a.cfg.matched && a.cfg.tree ? (
                  <>
                    <div className={`rule-line cat-${a.cfg.category || a.prediction.label}`}>
                      <span className="small muted">Rule that fired</span>
                      <code className="mono">{a.cfg.rule}</code>
                    </div>
                    <CfgTree cfg={a.cfg} tokens={a.tokens} category={a.cfg.category} hover={hover} setHover={setHover} />
                  </>
                ) : (
                  <div className="notice">
                    <Icon.info size={18} />
                    <div>
                      No rule in the question grammar covers this wording. The classifier still decides from lexical and syntactic features.{' '}
                      <a href="#grammar">Open the grammar studio</a> to add a rule.
                    </div>
                  </div>
                )}
              </section>
            </>
          )}
          {!valid && question && ready && <div className="skeleton" style={{ height: 220, order: 5 }} />}
        </div>

        <div className="lens-col lens-right">
          {valid ? (
            <>
              <section className="panel panel-pad" style={{ order: 2 }}>
                <Verdict analysis={a} labels={labels} threshold={threshold} />
                <div className="hair" style={{ margin: '18px 0 16px' }} />
                <ProbBars probs={a.prediction.probs} labels={labels} predicted={a.prediction.label} />
              </section>
              <section className={`panel panel-pad why-panel cat-${a.prediction.label}`} style={{ order: 3 }} aria-labelledby="h-why">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-why">Why {cap(a.prediction.label)}?</h2>
                  <span className="note">Hover a reason to see its words</span>
                </div>
                <p className="small muted why-intro">
                  Each bar is one feature's exact contribution to the {cap(a.prediction.label)} score (weight times value). Bars to the right
                  pushed toward it, bars to the left pushed away.
                </p>
                <WhyPanel analysis={a} onFocus={setFocus} />
              </section>
              <section className="panel panel-pad" style={{ order: 4 }} aria-labelledby="h-intent">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-intent">Intents</h2>
                  <span className="note num">{(a.clauses || []).length || 1}</span>
                </div>
                <Clauses analysis={a} />
                <div className="row wrap" style={{ gap: 8, marginTop: 14 }}>
                  <button className="btn" onClick={() => go('shift')}>
                    <Icon.shift size={16} /> Rewrite it
                  </button>
                  <button className="btn" onClick={() => go('blueprint')}>
                    <Icon.blueprint size={16} /> Plan an answer
                  </button>
                  <button className="btn" onClick={() => go('teach')}>
                    <Icon.teach size={16} /> Correct the label
                  </button>
                </div>
              </section>
              <section className="panel panel-pad" style={{ order: 8 }} aria-labelledby="h-time">
                <div className="sec-head">
                  <h2 className="h-sec" id="h-time">Where the time went</h2>
                  <span className="note">Measured on this run</span>
                </div>
                <Timings timings={a.timings} roundTrip={roundTrip} />
              </section>
            </>
          ) : (
            <section className="panel panel-pad" style={{ order: 2 }}>
              {error ? (
                <div className="notice danger"><Icon.warn size={18} />{error}</div>
              ) : question || !ready ? (
                <div className="stack">
                  <div className="skeleton" style={{ height: 22, width: '50%' }} />
                  <div className="skeleton" style={{ height: 64 }} />
                  <div className="skeleton" style={{ height: 120 }} />
                </div>
              ) : (
                <p className="muted">Type a question and the analysis appears here as you write.</p>
              )}
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
