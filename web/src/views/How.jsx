import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore, cap, pct, sample } from '../lib/store.jsx';
import { useAnalysis } from '../lib/useAnalysis.js';
import DepArcs from '../components/DepArcs.jsx';
import { ProbBars, CatChip, BloomBadge, glossFeature } from '../components/Readout.jsx';
import { Icon } from '../components/Icons.jsx';

const reduce = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function Stage({ name, method, ms, lit, children, last }) {
  return (
    <li className={`stage ${lit ? 'lit' : ''} ${last ? 'last' : ''}`}>
      <div className="stage-rail" aria-hidden="true">
        <span className="stage-node" />
      </div>
      <div className="stage-card panel">
        <div className="stage-head">
          <h3 className="h-sec">{name}</h3>
          {ms != null && <span className="mono tiny num faint">{ms < 0.1 ? ms.toFixed(3) : ms.toFixed(2)} ms</span>}
        </div>
        <p className="small muted stage-method">{method}</p>
        <div className="stage-out">{lit ? children : <div className="skeleton" style={{ height: 34 }} />}</div>
      </div>
    </li>
  );
}

export default function How() {
  const { engine, datasets, question, setQuestion, reports } = useStore();
  const ready = engine.status === 'ready';
  const labels = (engine.info && engine.info.labels) || [];
  const [text, setText] = useState(question);
  const { analysis: a } = useAnalysis(text, { ready, delay: 0 });
  const [step, setStep] = useState(0);
  const [hover, setHover] = useState(null);
  const timer = useRef(null);
  const core = reports.core || {};

  useEffect(() => {
    if (!text && datasets) setText(sample(datasets.test, 1)[0].text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  const valid = a && a.text === text;
  const STAGES = 9;
  const play = () => {
    clearInterval(timer.current);
    if (reduce()) {
      setStep(STAGES);
      return;
    }
    setStep(1);
    let s = 1;
    timer.current = setInterval(() => {
      s += 1;
      setStep(s);
      if (s >= STAGES) clearInterval(timer.current);
    }, 520);
  };
  useEffect(() => {
    if (valid) play();
    return () => clearInterval(timer.current);
  }, [valid ? a : null]); // eslint-disable-line react-hooks/exhaustive-deps

  const another = () => {
    if (!datasets) return;
    setText(sample(datasets.test.filter((x) => x.text !== text), 1)[0].text);
  };

  const lemmaChanges = useMemo(() => (valid ? a.tokens.filter((t) => (t.lemma || '').toLowerCase() !== t.text.toLowerCase()) : []), [valid, a]);
  const feats = useMemo(() => (valid ? Object.entries(a.features || {}) : []), [valid, a]);
  const t = valid ? a.timings : {};
  const lem = core.lemmatizer || {};

  return (
    <div className="view how">
      <header className="view-head">
        <div>
          <h1 className="h-view">How it works</h1>
          <p className="lede">
            One question, followed through every stage of the pipeline. Each box shows that stage's real output for this question, and how long it
            took in the Python engine.
          </p>
        </div>
        <div className="row wrap" style={{ gap: 8 }}>
          <button className="btn" onClick={another} disabled={!datasets}>
            <Icon.dice size={16} /> Another question
          </button>
          <button className="btn btn-primary" onClick={play} disabled={!valid}>
            <Icon.play size={15} /> Replay
          </button>
        </div>
      </header>

      <div className="how-input sheet">
        <input className="how-q serif" value={text} onChange={(e) => setText(e.target.value)} aria-label="Question to trace" />
        {valid && (
          <button className="btn btn-ghost" onClick={() => { setQuestion(text); window.location.hash = 'lens'; }}>
            <Icon.lens size={16} /> Open in Lens
          </button>
        )}
      </div>

      {valid && (
        <ol className="pipeline" style={{ '--progress': Math.min(1, step / STAGES) }}>
          <Stage name="Raw text" method="The question exactly as typed. Every later stage keeps character offsets back into this string." lit={step >= 1}>
            <code className="mono small">{JSON.stringify(a.text)}</code>
            <span className="tiny faint" style={{ marginLeft: 8 }}>{a.text.length} characters</span>
          </Stage>
          <Stage name="Tokenise" method="Rule-based splitting on whitespace, then prefixes, suffixes and infixes, with protected patterns for numbers, abbreviations and URLs." ms={t.tokenize} lit={step >= 2}>
            <div className="flow-tokens">
              {a.tokens.map((x) => (
                <span key={x.i} className="ft serif">{x.text}<sub className="mono">{x.start}</sub></span>
              ))}
            </div>
          </Stage>
          <Stage
            name="Lemmatise"
            method={`Suffix rules and an exception list learned from Universal Dependencies English${lem.rules ? ` (${lem.rules} rules, ${lem.exceptions} exceptions)` : ''}.`}
            ms={t.lemmatize}
            lit={step >= 3}
          >
            {lemmaChanges.length ? (
              <div className="flow-pairs">
                {lemmaChanges.map((x) => (
                  <span key={x.i} className="pair">
                    <span className="serif">{x.text}</span>
                    <Icon.arrowRight size={12} />
                    <span className="mono small">{x.lemma}</span>
                  </span>
                ))}
              </div>
            ) : (
              <span className="small muted">Every word is already in its dictionary form.</span>
            )}
          </Stage>
          <Stage name="Part-of-speech tagging" method="Averaged perceptron trained on the UD English EWT and GUM treebanks, predicting Universal and Penn tags." ms={t.tag} lit={step >= 4}>
            <div className="flow-tokens">
              {a.tokens.map((x) => (
                <span key={x.i} className="ft tagged">
                  <span className="serif">{x.text}</span>
                  <span className="mono">{x.upos}</span>
                  <span className="mono faint">{x.xpos}</span>
                </span>
              ))}
            </div>
          </Stage>
          <Stage name="Dependency parse" method="Labelled arc-hybrid transition parser, averaged perceptron trained with a dynamic oracle." ms={t.parse} lit={step >= 5}>
            <DepArcs analysis={a} hover={hover} setHover={setHover} />
          </Stage>
          <Stage name="Question grammar" method="An Earley chart parser matches the tagged tokens against a hand-written context-free grammar of question frames." ms={t.cfg} lit={step >= 6}>
            {a.cfg && a.cfg.matched ? (
              <div className="row wrap" style={{ gap: 10 }}>
                <CatChip label={a.cfg.category} small />
                <code className="mono small">{a.cfg.rule}</code>
              </div>
            ) : (
              <span className="small muted">No frame covers this question; the classifier relies on the other features.</span>
            )}
          </Stage>
          <Stage name="Features" method="Sparse binary and real-valued features: words, lemmas, tag pairs, dependency relations around the head, the grammar frame, and cue lexicons." ms={t.features} lit={step >= 7}>
            <div className="feat-cloud">
              {feats.slice(0, 40).map(([f, v]) => (
                <span key={f} className="feat mono" title={`${glossFeature(f).gloss} = ${v}`}>
                  {f}
                  {v !== 1 && <span className="faint">×{Number(v).toFixed(2)}</span>}
                </span>
              ))}
              {feats.length > 40 && <span className="tiny faint">and {feats.length - 40} more</span>}
            </div>
            <span className="tiny faint">{feats.length} active features</span>
          </Stage>
          <Stage name="Classify" method="Multinomial logistic regression (softmax) over the four categories; the same weights run in Python and here." ms={t.classify} lit={step >= 8}>
            <ProbBars probs={a.prediction.probs} labels={labels} predicted={a.prediction.label} />
          </Stage>
          <Stage name="Verdict" method="The top category, its Bloom level, an ambiguity check against a learned margin, and any second intent found by coordination." lit={step >= 9} last>
            <div className="row wrap" style={{ gap: 12 }}>
              <CatChip label={a.prediction.label} />
              <BloomBadge bloom={a.bloom} label={a.prediction.label} />
              <span className="small num">{pct(a.prediction.confidence, 1)} confident</span>
              {a.prediction.ambiguous && <span className="tag">ambiguous</span>}
              <span className="small muted">
                {(a.clauses || []).length > 1 ? `${a.clauses.length} intents` : 'one intent'}, {t.total ? `${t.total.toFixed(2)} ms in total` : ''}
              </span>
            </div>
            <p className="small muted" style={{ marginTop: 8 }}>
              {cap(a.prediction.label)} questions ask the student to {
                { definition: 'state what something is or means', explanation: 'describe how or why something happens', comparison: 'relate two or more things to each other', application: 'use knowledge in a concrete situation' }[a.prediction.label] || 'answer'
              }.
            </p>
          </Stage>
        </ol>
      )}
      {!valid && <div className="skeleton" style={{ height: 400, marginTop: 20 }} />}
    </div>
  );
}
