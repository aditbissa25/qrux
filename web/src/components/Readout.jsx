import { useMemo } from 'react';
import { CatGlyph, Icon } from './Icons.jsx';
import { cap, pct, fmt } from '../lib/store.jsx';

export function CatChip({ label, small, children }) {
  if (!label) return <span className="tag">none</span>;
  return (
    <span className={`chip cat-${label} ${small ? 'chip-sm' : ''}`}>
      <CatGlyph label={label} size={small ? 12 : 13} />
      {children || cap(label)}
    </span>
  );
}

// Bloom staircase: four steps, filled to the level.
export function BloomBadge({ bloom, label }) {
  if (!bloom) return null;
  const lv = bloom.level || 0;
  return (
    <span className={`bloom cat-${label}`} title={`Bloom's taxonomy level ${lv}: ${bloom.name}`}>
      <svg width="30" height="20" viewBox="0 0 30 20" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <rect key={i} x={i * 7.5} y={20 - (i + 1) * 5} width="6" height={(i + 1) * 5} rx="1.2" className={i < lv ? 'on' : 'off'} />
        ))}
      </svg>
      <span>
        <span className="bloom-level">Bloom L{lv}</span> <span className="bloom-name">{bloom.name}</span>
      </span>
    </span>
  );
}

// A hand-drawn examiner's ring around the verdict.
function Ring({ w = 260, h = 78 }) {
  const d = `M ${w * 0.52} ${h * 0.06} C ${w * 0.86} ${h * 0.02}, ${w * 1.0} ${h * 0.32}, ${w * 0.97} ${h * 0.58} C ${w * 0.93} ${h * 0.92}, ${w * 0.5} ${h * 1.0}, ${w * 0.22} ${h * 0.9} C ${w * 0.0} ${h * 0.8}, ${w * 0.0} ${h * 0.34}, ${w * 0.2} ${h * 0.16} C ${w * 0.34} ${h * 0.05}, ${w * 0.6} ${h * 0.04}, ${w * 0.74} ${h * 0.1}`;
  return (
    <svg className="ring" width={w} height={h} viewBox={`-6 -6 ${w + 12} ${h + 12}`} aria-hidden="true" preserveAspectRatio="none">
      <path d={d} pathLength="1" />
    </svg>
  );
}

export function Verdict({ analysis, labels, threshold }) {
  const p = analysis.prediction;
  const sorted = labels.slice().sort((a, b) => p.probs[b] - p.probs[a]);
  const runner = sorted[1];
  const src = p.sources || {};
  let sourceNote;
  if (!analysis.cfg || !analysis.cfg.matched || !src.cfg) {
    sourceNote = { icon: Icon.info, text: 'No grammar rule covers this wording, so the statistical model decides alone.' };
  } else if (src.agreement) {
    sourceNote = { icon: Icon.check, text: `The question grammar agrees: a ${cap(src.cfg)} rule matched.` };
  } else {
    sourceNote = { icon: Icon.warn, text: `The grammar matched a ${cap(src.cfg)} rule, but the model's evidence points to ${cap(src.ml)}.` };
  }
  const SI = sourceNote.icon;
  return (
    <section className={`verdict cat-${p.label}`} aria-label="Prediction">
      <div className="verdict-top">
        <span className="small muted">This question asks for</span>
        <BloomBadge bloom={analysis.bloom} label={p.label} />
      </div>
      <div className="verdict-main" key={p.label}>
        <Ring />
        <span className="verdict-glyph">
          <CatGlyph label={p.label} size={26} sw={1.9} />
        </span>
        <span className="verdict-label">{cap(p.label)}</span>
      </div>
      <dl className="verdict-stats">
        <div>
          <dt>Confidence</dt>
          <dd className="num">{pct(p.confidence, 1)}</dd>
        </div>
        <div>
          <dt>Margin over {cap(runner)}</dt>
          <dd className="num">{fmt(p.margin, 3)}</dd>
        </div>
        <div>
          <dt>Grammar</dt>
          <dd>{analysis.cfg && analysis.cfg.matched ? 'Matched' : 'No rule'}</dd>
        </div>
      </dl>
      {p.ambiguous && (
        <div className="ambig" role="note">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <path d="M3 9h12M9 3v12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" opacity=".5" />
            <circle cx="9" cy="9" r="7.2" fill="none" stroke="currentColor" strokeWidth="1.6" strokeDasharray="2.5 2.5" />
          </svg>
          <div>
            <strong>Close call between {cap(p.label)} and {cap(runner)}.</strong>{' '}
            <span className="muted">
              The margin of {fmt(p.margin, 3)} is below the ambiguity threshold
              {threshold != null ? ` of ${fmt(threshold, 3)}` : ''} learned from the training data. A teacher may want to reword it.
            </span>
          </div>
        </div>
      )}
      <p className="source-note small">
        <SI size={15} />
        <span>{sourceNote.text}</span>
      </p>
    </section>
  );
}

export function ProbBars({ probs, labels, predicted, compareTo, animateKey }) {
  return (
    <div className="probs" role="list" aria-label="Probability for each category">
      {labels.map((l) => {
        const v = probs[l] || 0;
        const before = compareTo ? compareTo[l] || 0 : null;
        return (
          <div key={l} className={`prob cat-${l} ${l === predicted ? 'top' : ''}`} role="listitem" aria-label={`${cap(l)} ${pct(v, 1)}`}>
            <span className="prob-name">
              <CatGlyph label={l} size={13} />
              {cap(l)}
            </span>
            <span className="prob-track">
              {before != null && <i className="prob-ghost" style={{ width: `${before * 100}%` }} />}
              <i className="prob-fill" key={animateKey} style={{ width: `${v * 100}%` }} />
            </span>
            <span className="prob-val num">
              {pct(v, 1)}
              {before != null && (
                <span className={`delta ${v - before >= 0 ? 'up' : 'down'}`}>
                  {v - before >= 0 ? '+' : '−'}
                  {Math.abs((v - before) * 100).toFixed(1)}
                </span>
              )}
            </span>
          </div>
        );
      })}
    </div>
  );
}

// Human-readable gloss for the engine's feature names (see engine/js/features.js).
const GLOSS = {
  w: 'word', w2: 'word pair', l: 'lemma', l2: 'lemma pair', first: 'first word', wh: 'question word', wh_at: 'question word position',
  modal: 'modal verb', len: 'length', num_n: 'numbers in it', p1: 'first tag', p2: 'tag pair', root: 'head word', root_pos: 'head tag',
  root_at: 'head position', rd: 'relation under the head', rrel: 'relation under the head', dt: 'head, relation, dependent', prep: 'preposition',
  prep_head: 'preposition and what it attaches to', wh_rel: 'role of the question word', wh_head: 'question word and its head', cfg: 'grammar frame',
  cfg_multi: 'several grammar frames', cue_v: 'cue verb for', cue_n: 'cue noun for', cue_z: 'cue strength for', cue_root: 'head is a cue for',
  cue_first: 'first word is a cue for', qmark: 'ends with a question mark', num: 'contains a number', math: 'contains maths symbols',
  num_unit: 'number with a unit', imperative: 'imperative form', coord_np: 'coordinated noun phrases', coord_obj: 'coordinated objects',
  coord_adj: 'coordinated adjectives', coord_verb: 'coordinated verbs', passive: 'passive voice', copular: 'copular structure', bias: 'base rate',
};
export function glossFeature(f) {
  const s = String(f);
  const eq = s.indexOf('=');
  const key = eq >= 0 ? s.slice(0, eq) : s;
  const val = eq >= 0 ? s.slice(eq + 1) : '';
  return { key, val, gloss: GLOSS[key] || key.replace(/[_:]/g, ' ') };
}

export function featureTokens(feature, tokens, root) {
  const { key, val } = glossFeature(feature);
  const set = new Set();
  const words = `${val}`.toLowerCase().split(/[\s_+|:>,/()]+/).filter(Boolean);
  const isWh = (t) => ['WP', 'WDT', 'WRB', 'WP$'].includes(t.xpos);
  if (/^(root|cue_root|imperative|copular|rd|rrel|dt)/.test(key) && root != null && root >= 0) set.add(root);
  if (/^wh/.test(key)) tokens.forEach((t) => isWh(t) && set.add(t.i));
  if (key === 'qmark') tokens.forEach((t) => t.text === '?' && set.add(t.i));
  if (/^(num|num_n|num_unit)$/.test(key)) tokens.forEach((t) => /\d/.test(t.text) && set.add(t.i));
  if (/^coord/.test(key)) tokens.forEach((t) => /^(conj|cc)/.test(t.deprel || '') && set.add(t.i));
  if (key === 'passive') tokens.forEach((t) => /:pass$/.test(t.deprel || '') && set.add(t.i));
  if (key === 'first' || key === 'p1' || key === 'cue_first') {
    const f = tokens.find((t) => t.upos !== 'PUNCT');
    if (f) set.add(f.i);
  }
  if (key === 'modal') tokens.forEach((t) => t.xpos === 'MD' && set.add(t.i));
  if (/^(w|w2|l|l2|prep|prep_head|wh_head|dt|root)$/.test(key)) {
    tokens.forEach((t) => {
      const lw = t.text.toLowerCase();
      const lm = (t.lemma || '').toLowerCase();
      if (words.includes(lw) || words.includes(lm)) set.add(t.i);
    });
  }
  if (key === 'p2' || key === 'root_pos') {
    const tags = val.split('_');
    tokens.forEach((t, i) => {
      if (key === 'p2' && t.xpos === tags[0] && tokens[i + 1] && tokens[i + 1].xpos === tags[1]) { set.add(i); set.add(i + 1); }
    });
  }
  return set;
}

export function WhyPanel({ analysis, onFocus, limit = 10 }) {
  const p = analysis.prediction;
  const items = useMemo(() => (p.explanation || []).slice().sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, limit), [p, limit]);
  const max = Math.max(1e-9, ...items.map((x) => Math.abs(x.contribution)));
  if (!items.length) return <p className="small muted">The model reported no feature contributions for this question.</p>;
  return (
    <ul className="why" aria-label="Feature contributions">
      {items.map((x, i) => {
        const g = glossFeature(x.feature);
        const w = (Math.abs(x.contribution) / max) * 50;
        const pos = x.contribution >= 0;
        return (
          <li
            key={`${x.feature}-${i}`}
            className={`why-row cat-${x.label || p.label} ${pos ? 'pos' : 'neg'}`}
            tabIndex={0}
            onMouseEnter={() => onFocus && onFocus(featureTokens(x.feature, analysis.tokens, analysis.root))}
            onMouseLeave={() => onFocus && onFocus(null)}
            onFocus={() => onFocus && onFocus(featureTokens(x.feature, analysis.tokens, analysis.root))}
            onBlur={() => onFocus && onFocus(null)}
            style={{ '--i': i }}
          >
            <span className="why-feat">
              <span className="why-gloss">{g.gloss}</span>
              {g.val ? <code className="mono why-val">{g.val}</code> : <code className="mono why-val">{g.key}</code>}
            </span>
            <span className="why-bar" aria-hidden="true">
              <span className="why-axis" />
              <i style={pos ? { left: '50%', width: `${w}%` } : { right: '50%', width: `${w}%` }} />
            </span>
            <span className="why-num num mono">
              {pos ? '+' : '−'}
              {Math.abs(x.contribution).toFixed(2)}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function Clauses({ analysis }) {
  const cl = analysis.clauses || [];
  if (cl.length <= 1) {
    return (
      <p className="small muted">
        One intent. The parse found no coordinated second question, so the whole text is judged as a single task.
      </p>
    );
  }
  return (
    <div className="clauses">
      <p className="small muted" style={{ marginBottom: 10 }}>
        {cl.length} intents found through coordination in the parse. A compound question takes the label of its highest Bloom level.
      </p>
      {cl.map((c, i) => (
        <div key={i} className={`clause cat-${c.label}`}>
          <span className="clause-text serif">{c.text}</span>
          <CatChip label={c.label} small />
          <span className="num small muted">{c.probs ? pct(c.probs[c.label], 0) : ''}</span>
        </div>
      ))}
    </div>
  );
}

const STAGES = [
  ['tokenize', 'Tokenise'],
  ['lemmatize', 'Lemmatise'],
  ['tag', 'POS tag'],
  ['parse', 'Dependency parse'],
  ['cfg', 'Grammar (Earley)'],
  ['features', 'Features'],
  ['classify', 'Classify'],
];

export function Timings({ timings, roundTrip }) {
  if (!timings) return null;
  const stages = STAGES.filter(([k]) => timings[k] != null);
  const sum = stages.reduce((s, [k]) => s + timings[k], 0);
  const total = Math.max(timings.total || 0, sum, 1e-6);
  let acc = 0;
  return (
    <div className="timings">
      {stages.map(([k, name]) => {
        const v = timings[k];
        const left = (acc / total) * 100;
        acc += v;
        return (
          <div key={k} className="t-row">
            <span className="t-name small">{name}</span>
            <span className="t-track">
              <i style={{ left: `${left}%`, width: `${Math.max(0.6, (v / total) * 100)}%` }} />
            </span>
            <span className="t-val num mono tiny">{v < 0.1 ? v.toFixed(3) : v.toFixed(2)} ms</span>
          </div>
        );
      })}
      <div className="t-total small">
        <span>Engine total</span>
        <span className="num mono">{total.toFixed(2)} ms</span>
      </div>
      {roundTrip != null && (
        <div className="t-total small faint">
          <span>Round trip to the Python API</span>
          <span className="num mono">{roundTrip.toFixed(1)} ms</span>
        </div>
      )}
    </div>
  );
}

export function TokenStrip({ tokens, hover, setHover, focus }) {
  return (
    <ol className="tokens" aria-label="Tokens with lemmas and parts of speech">
      {tokens.map((t) => {
        const same = (t.lemma || '').toLowerCase() === t.text.toLowerCase();
        return (
          <li
            key={t.i}
            className={`tok ${t.is_stop ? 'stop' : ''} ${hover === t.i ? 'hot' : ''} ${focus && focus.has(t.i) ? 'focus' : ''} ${t.upos === 'PUNCT' ? 'punct' : ''}`}
            onMouseEnter={() => setHover(t.i)}
            onMouseLeave={() => setHover(null)}
            title={`${t.text}: lemma “${t.lemma}”, ${t.upos} (${t.xpos})${t.is_stop ? ', stop word' : ''}`}
          >
            <span className="tok-text serif">{t.text}</span>
            <span className={`tok-lemma mono ${same ? 'same' : ''}`}>{t.lemma}</span>
            <span className="tok-pos mono">{t.upos}</span>
          </li>
        );
      })}
    </ol>
  );
}
