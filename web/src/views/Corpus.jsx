import { useMemo, useState } from 'react';
import { useStore, cap, pct, useDebounced } from '../lib/store.jsx';
import { go } from '../lib/nav.js';
import { BarList } from '../components/Charts.jsx';
import { CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

const PAGE = 60;

function countBy(arr, key) {
  const m = new Map();
  for (const x of arr) {
    const k = x[key] ?? 'unknown';
    m.set(k, (m.get(k) || 0) + 1);
  }
  return [...m.entries()].sort((a, b) => b[1] - a[1]);
}

// Render whatever extra statistics corpus_stats.json carries (lists of [term, count] or {term: count}).
function ExtraStats({ stats, labels }) {
  if (!stats) return null;
  const blocks = [];
  const visit = (obj, path) => {
    if (!obj || typeof obj !== 'object') return;
    for (const [k, v] of Object.entries(obj)) {
      const name = [...path, k];
      if (labels.includes(k) && v && typeof v === 'object' && !Array.isArray(v) && Object.values(v).every((x) => typeof x === 'number')) continue;
      if (Array.isArray(v) && v.length && Array.isArray(v[0]) && v[0].length === 2 && typeof v[0][1] === 'number') blocks.push({ name, rows: v.slice(0, 8).map(([t, c]) => ({ key: String(t), label: String(t), value: c })) });
      else if (Array.isArray(v) && v.length && v[0] && typeof v[0] === 'object' && ('count' in v[0] || 'n' in v[0])) blocks.push({ name, rows: v.slice(0, 8).map((r) => ({ key: String(r.term || r.lemma || r.word || r.name || r.label), label: String(r.term || r.lemma || r.word || r.name || r.label), value: r.count ?? r.n })) });
      else if (v && typeof v === 'object' && !Array.isArray(v) && path.length < 2) visit(v, name);
    }
  };
  visit(stats, []);
  const per = blocks.filter((b) => b.name.some((n) => labels.includes(n)));
  if (!per.length) return null;
  return (
    <section className="panel panel-pad" style={{ marginTop: 18 }} aria-labelledby="h-extra">
      <div className="sec-head">
        <h2 className="h-sec" id="h-extra">Signature words per category</h2>
        <span className="note">corpus_stats.json</span>
      </div>
      <div className="extra-grid">
        {per.slice(0, 8).map((b) => {
          const lab = b.name.find((n) => labels.includes(n));
          return (
            <div key={b.name.join('.')}>
              <div className="row small" style={{ gap: 6, marginBottom: 8, fontWeight: 650 }}>
                <span className={`cat-${lab}`} style={{ color: 'var(--cc)' }}><CatGlyph label={lab} /></span>
                {cap(lab)} <span className="faint tiny">{describeBlock(b.name.filter((n) => n !== lab))}</span>
              </div>
              <BarList rows={b.rows} colorBy={() => lab} />
            </div>
          );
        })}
      </div>
    </section>
  );
}

const BLOCK_NAMES = { top_wh: 'question words', top_root_lemmas: 'main verbs (parse root)', pos_distribution: 'parts of speech' };
function describeBlock(parts) {
  const key = parts.filter((p) => p !== 'per_label').join('_');
  return BLOCK_NAMES[key] || key.replace(/_/g, ' ');
}

export default function Corpus() {
  const { engine, datasets, reports, setQuestion } = useStore();
  const labels = (engine.info && engine.info.labels) || [];
  const [q, setQ] = useState('');
  const [split, setSplit] = useState('all');
  const [lab, setLab] = useState(() => new Set());
  const [subject, setSubject] = useState('');
  const [form, setForm] = useState('');
  const [diff, setDiff] = useState('');
  const [challenge, setChallenge] = useState(false);
  const [page, setPage] = useState(1);
  const dq = useDebounced(q, 150);

  const all = useMemo(() => (datasets ? [...datasets.train.map((x) => ({ ...x, split: 'train' })), ...datasets.test.map((x) => ({ ...x, split: 'test' }))] : []), [datasets]);
  const subjects = useMemo(() => countBy(all, 'subject'), [all]);
  const forms = useMemo(() => countBy(all, 'form'), [all]);
  const diffs = useMemo(() => countBy(all, 'difficulty'), [all]);

  const filtered = useMemo(() => {
    const words = dq.toLowerCase().split(/\s+/).filter(Boolean);
    return all.filter(
      (x) =>
        (split === 'all' || x.split === split) &&
        (!lab.size || lab.has(x.label)) &&
        (!subject || x.subject === subject) &&
        (!form || x.form === form) &&
        (!diff || x.difficulty === diff) &&
        (!challenge || x.challenge) &&
        words.every((w) => x.text.toLowerCase().includes(w)),
    );
  }, [all, dq, split, lab, subject, form, diff, challenge]);

  const byLabel = useMemo(() => labels.map((l) => ({ key: l, label: cap(l), value: filtered.filter((x) => x.label === l).length })), [filtered, labels]);
  const reset = () => {
    setQ('');
    setSplit('all');
    setLab(new Set());
    setSubject('');
    setForm('');
    setDiff('');
    setChallenge(false);
    setPage(1);
  };

  if (!datasets) {
    return (
      <div className="view">
        <h1 className="h-view">Corpus</h1>
        <div className="skeleton" style={{ height: 300, marginTop: 20 }} />
      </div>
    );
  }
  const nChallenge = datasets.test.filter((x) => x.challenge).length;

  return (
    <div className="view corpus">
      <header className="view-head">
        <div>
          <h1 className="h-view">Corpus</h1>
          <p className="lede">
            {datasets.train.length.toLocaleString()} training and {datasets.test.length.toLocaleString()} held-out test questions across{' '}
            {subjects.length} subjects, each labelled with the cognitive operation its answer must perform.
          </p>
        </div>
      </header>

      <div className="corpus-stats">
        <section className="panel panel-pad">
          <div className="sec-head">
            <h2 className="h-sec">Categories</h2>
            <span className="note num">{filtered.length.toLocaleString()} shown</span>
          </div>
          <BarList rows={byLabel} colorBy={(r) => r.key} format={(v) => `${v} (${pct(v / Math.max(1, filtered.length), 0)})`} />
        </section>
        <section className="panel panel-pad">
          <div className="sec-head">
            <h2 className="h-sec">Subjects</h2>
            <span className="note num">{subjects.length}</span>
          </div>
          <BarList rows={subjects.slice(0, 8).map(([k, v]) => ({ key: k, label: k, value: filtered.filter((x) => x.subject === k).length }))} />
        </section>
        <section className="panel panel-pad">
          <div className="sec-head">
            <h2 className="h-sec">Question forms</h2>
          </div>
          <BarList rows={forms.map(([k]) => ({ key: k, label: k, value: filtered.filter((x) => x.form === k).length }))} />
        </section>
        <section className="panel panel-pad">
          <div className="sec-head">
            <h2 className="h-sec">Difficulty</h2>
            {nChallenge > 0 && <span className="note num">{nChallenge} adversarial test items</span>}
          </div>
          <BarList rows={diffs.map(([k]) => ({ key: k, label: k, value: filtered.filter((x) => x.difficulty === k).length }))} />
        </section>
      </div>

      <ExtraStats stats={reports.corpus} labels={labels} />

      <section className="panel" style={{ marginTop: 18 }} aria-labelledby="h-browse">
        <div className="panel-pad corpus-filters">
          <h2 className="sr-only" id="h-browse">Browse questions</h2>
          <div className="search-field">
            <Icon.search size={17} />
            <input className="field" value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} placeholder="Search question text" aria-label="Search question text" />
          </div>
          <div className="seg" role="radiogroup" aria-label="Split">
            {['all', 'train', 'test'].map((s) => (
              <button key={s} role="radio" aria-checked={split === s} aria-pressed={split === s} onClick={() => { setSplit(s); setPage(1); }}>
                {cap(s)}
              </button>
            ))}
          </div>
          <div className="row wrap" style={{ gap: 6 }}>
            {labels.map((l) => (
              <button
                key={l}
                className={`chip-toggle cat-${l}`}
                aria-pressed={lab.has(l)}
                onClick={() => {
                  setLab((s) => {
                    const n = new Set(s);
                    if (n.has(l)) n.delete(l);
                    else n.add(l);
                    return n;
                  });
                  setPage(1);
                }}
              >
                <CatGlyph label={l} size={13} /> {cap(l)}
              </button>
            ))}
          </div>
          <div className="row wrap" style={{ gap: 8 }}>
            <select className="field sel" value={subject} onChange={(e) => { setSubject(e.target.value); setPage(1); }} aria-label="Subject">
              <option value="">All subjects</option>
              {subjects.map(([k, v]) => (
                <option key={k} value={k}>{k} ({v})</option>
              ))}
            </select>
            <select className="field sel" value={form} onChange={(e) => { setForm(e.target.value); setPage(1); }} aria-label="Form">
              <option value="">All forms</option>
              {forms.map(([k, v]) => (
                <option key={k} value={k}>{k} ({v})</option>
              ))}
            </select>
            <select className="field sel" value={diff} onChange={(e) => { setDiff(e.target.value); setPage(1); }} aria-label="Difficulty">
              <option value="">Any difficulty</option>
              {diffs.map(([k, v]) => (
                <option key={k} value={k}>{k} ({v})</option>
              ))}
            </select>
            {nChallenge > 0 && (
              <label className="check small">
                <input type="checkbox" checked={challenge} onChange={(e) => { setChallenge(e.target.checked); setPage(1); }} /> Adversarial only
              </label>
            )}
            <button className="btn btn-ghost" onClick={reset}>Reset filters</button>
          </div>
        </div>
        <ul className="corpus-list">
          {filtered.slice(0, page * PAGE).map((x) => (
            <li key={`${x.split}-${x.id}`}>
              <button className="corpus-q serif" onClick={() => { setQuestion(x.text); go('lens'); }} title="Open in Lens">
                {x.text}
              </button>
              <div className="corpus-meta">
                <CatChip label={x.label} small />
                <span className="tag">{x.subject}</span>
                <span className="tag">{x.form}</span>
                <span className="tag">{x.difficulty}</span>
                {x.challenge && <span className="tag">adversarial</span>}
                <span className="tiny faint mono">{x.id}</span>
              </div>
            </li>
          ))}
        </ul>
        {filtered.length > page * PAGE && (
          <div className="panel-pad" style={{ paddingTop: 0 }}>
            <button className="btn" onClick={() => setPage((p) => p + 1)}>
              Show {Math.min(PAGE, filtered.length - page * PAGE)} more of {filtered.length - page * PAGE}
            </button>
          </div>
        )}
        {!filtered.length && <p className="panel-pad muted">No questions match these filters.</p>}
      </section>
    </div>
  );
}
