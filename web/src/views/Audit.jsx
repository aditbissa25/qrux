import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useStore, sample, cap, pct, fmt, copyText, downloadText, isSandboxed } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { go } from '../lib/nav.js';
import { fileToText } from '../lib/fileText.js';
import { Donut } from '../components/Charts.jsx';
import { CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

const ISSUE_NAMES = {
  duplicate: 'Duplicate',
  'near-duplicate': 'Near duplicate',
  double_barreled: 'Double-barrelled',
  'double-barreled': 'Double-barrelled',
  double_barrelled: 'Double-barrelled',
  ambiguous: 'Ambiguous',
  vague: 'Vague',
};
const issueName = (t) => ISSUE_NAMES[t] || cap(String(t).replace(/[_-]/g, ' '));

// Build a realistic numbered paper from held-out test questions (sampled, not typed in).
function buildSamplePaper(test) {
  const pick = sample(test, 11);
  const lines = ['PART A'];
  let n = 1;
  let k = 0;
  while (k < 4 && k < pick.length) lines.push(`${n++}. ${pick[k++].text}`);
  lines.push('', 'PART B');
  if (k + 1 < pick.length) {
    lines.push(`${n}. (a) ${pick[k++].text}`);
    lines.push(`   (b) ${pick[k++].text}`);
    n++;
  }
  while (k < pick.length - 2) lines.push(`${n++}. ${pick[k++].text}`);
  if (k + 1 < pick.length) {
    lines.push(`Q${n}. (a) ${pick[k++].text}`);
    lines.push(`    (b) ${pick[k++].text}`);
  }
  return lines.join('\n');
}

function normTarget(t, labels) {
  const s = labels.reduce((a, l) => a + (t[l] || 0), 0) || 1;
  return Object.fromEntries(labels.map((l) => [l, (t[l] || 0) / s]));
}

function exportsFor(res, labels) {
  const rows = res.items.map((it) => {
    const p = it.analysis.prediction;
    const iss = res.issues.filter((x) => x.index === it.index).map((x) => issueName(x.type));
    return { number: it.number, text: it.text, label: p.label, confidence: p.confidence, bloom: it.analysis.bloom, issues: iss, marks: it.marks };
  });
  const md = [
    '# Paper audit (Qrux)',
    '',
    `Balance score: **${Math.round(res.balance.score0to100)} / 100** (Jensen-Shannon divergence ${fmt(res.balance.jsd, 4)} from the blueprint)`,
    '',
    '| Category | Paper | Blueprint |',
    '|---|---:|---:|',
    ...labels.map((l) => `| ${cap(l)} | ${pct(res.mix[l] || 0, 0)} | ${pct(res.target[l] || 0, 0)} |`),
    '',
    '| No. | Question | Category | Confidence | Bloom | Issues |',
    '|---|---|---|---:|---|---|',
    ...rows.map((r) => `| ${r.number} | ${r.text.replace(/\|/g, '\\|')} | ${cap(r.label)} | ${pct(r.confidence, 0)} | L${r.bloom.level} ${r.bloom.name} | ${r.issues.join(', ')} |`),
    '',
    ...(res.issues.length ? ['## Issues', '', ...res.issues.map((x) => `- Q${(res.items.find((i) => i.index === x.index) || {}).number}: ${issueName(x.type)}. ${x.message}`)] : []),
  ].join('\n');
  const esc = (s) => `"${String(s).replace(/"/g, '""')}"`;
  const csv = ['number,question,category,confidence,bloom_level,bloom_name,issues', ...rows.map((r) => [esc(r.number), esc(r.text), r.label, r.confidence.toFixed(4), r.bloom.level, r.bloom.name, esc(r.issues.join('; '))].join(','))].join('\n');
  const json = JSON.stringify({ balance: res.balance, mix: res.mix, target: res.target, items: rows, issues: res.issues }, null, 2);
  return { md, csv, json };
}

export default function Audit() {
  const { engine, datasets, setQuestion, notify } = useStore();
  const labels = (engine.info && engine.info.labels) || [];
  const [text, setText] = useState('');
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [target, setTarget] = useState(null);
  const [drag, setDrag] = useState(false);
  const [fileMsg, setFileMsg] = useState(null);
  const [open, setOpen] = useState(null);
  const fileRef = useRef(null);
  const seq = useRef(0);
  const sandboxed = useMemo(() => isSandboxed(), []);

  const run = useCallback(
    (t, tgt) => {
      if (!t.trim()) {
        setRes(null);
        return;
      }
      const id = ++seq.current;
      setBusy(true);
      setErr(null);
      call('auditPaper', { text: t, target: tgt ? normTarget(tgt, labels) : undefined })
        .then((r) => {
          if (id !== seq.current) return;
          setRes(r);
          if (!tgt && r.target) setTarget(Object.fromEntries(labels.map((l) => [l, Math.round((r.target[l] || 0) * 100)])));
        })
        .catch((e) => id === seq.current && setErr(e.message))
        .finally(() => id === seq.current && setBusy(false));
    },
    [labels],
  );

  useEffect(() => {
    if (engine.status !== 'ready') return;
    const t = setTimeout(() => run(text, target), 280);
    return () => clearTimeout(t);
  }, [text, target, engine.status]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (datasets && !text) setText(buildSamplePaper(datasets.test));
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  const onFile = async (file) => {
    if (!file) return;
    setFileMsg(`Reading ${file.name}…`);
    try {
      const t = await fileToText(file);
      setText(t);
      setFileMsg(`Read ${file.name}: ${t.split('\n').filter((l) => l.trim()).length} lines of text.`);
    } catch (e) {
      setFileMsg(null);
      notify(`Could not read ${file.name}: ${e.message}`, 'error');
    }
  };

  const ex = useMemo(() => (res && res.items.length ? exportsFor(res, labels) : null), [res, labels]);
  const issuesByIndex = useMemo(() => {
    const m = new Map();
    if (res) for (const x of res.issues) m.set(x.index, [...(m.get(x.index) || []), x]);
    return m;
  }, [res]);

  const score = res ? Math.round(res.balance.score0to100) : null;
  const tNorm = target ? normTarget(target, labels) : res && res.target;

  return (
    <div className="view audit">
      <header className="view-head">
        <div>
          <h1 className="h-view">Paper audit</h1>
          <p className="lede">
            Paste a question paper or drop a file. Qrux finds each question, classifies it, and measures the paper's cognitive mix against the
            blueprint you set.
          </p>
        </div>
      </header>

      <div className="audit-grid">
        <section
          className={`panel panel-pad drop ${drag ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            onFile(e.dataTransfer.files && e.dataTransfer.files[0]);
          }}
          aria-labelledby="h-paper"
        >
          <div className="sec-head">
            <h2 className="h-sec" id="h-paper">Question paper</h2>
            <span className="note">{busy ? 'Auditing…' : res ? `${res.items.length} questions found` : ''}</span>
          </div>
          <textarea className="field paper-input" value={text} onChange={(e) => setText(e.target.value)} aria-label="Question paper text" spellCheck={false} placeholder="Paste a numbered question paper here, or drop a .txt, .docx or .pdf file." />
          <div className="row wrap" style={{ gap: 8, marginTop: 12 }}>
            <button className="btn" onClick={() => datasets && setText(buildSamplePaper(datasets.test))} disabled={!datasets}>
              <Icon.dice size={16} /> New sample paper
            </button>
            <button className="btn" onClick={() => fileRef.current && fileRef.current.click()}>
              <Icon.upload size={16} /> Open a file
            </button>
            <input ref={fileRef} type="file" accept=".txt,.docx,.pdf,text/plain,application/pdf" hidden onChange={(e) => onFile(e.target.files[0])} />
            <span className="tiny faint grow">Sample papers draw questions from the held-out test set. Files: .txt, .docx, .pdf</span>
          </div>
          {fileMsg && <p className="small muted" style={{ marginTop: 8 }}>{fileMsg}</p>}
          {err && <div className="notice danger" style={{ marginTop: 10 }}><Icon.warn size={16} />{err}</div>}
        </section>

        <section className="panel panel-pad mix-panel" aria-labelledby="h-mix">
          <div className="sec-head">
            <h2 className="h-sec" id="h-mix">Cognitive mix</h2>
            <span className="note">Outer ring: this paper. Inner ring: your blueprint.</span>
          </div>
          <div className="mix-body">
            <Donut
              actual={res ? res.mix : {}}
              target={tNorm}
              labels={labels}
              size={212}
              center={
                <>
                  <span className="donut-num num">{score != null ? score : '–'}</span>
                  <span className="tiny faint">balance / 100</span>
                </>
              }
            />
            <div className="blueprint">
              {labels.map((l) => {
                const val = target ? target[l] : 0;
                const share = tNorm ? tNorm[l] : 0;
                const actual = res ? res.mix[l] || 0 : 0;
                return (
                  <div key={l} className={`bp-row cat-${l}`}>
                    <div className="row" style={{ justifyContent: 'space-between' }}>
                      <label htmlFor={`bp-${l}`} className="row small" style={{ gap: 6, fontWeight: 600 }}>
                        <span style={{ color: 'var(--cc)' }}><CatGlyph label={l} /></span>
                        {cap(l)}
                      </label>
                      <span className="tiny num muted">
                        paper {pct(actual, 0)}, target {pct(share, 0)}
                      </span>
                    </div>
                    <input
                      id={`bp-${l}`}
                      type="range"
                      min="0"
                      max="100"
                      step="1"
                      value={val}
                      disabled={!target}
                      style={{ '--pct': `${val}%`, '--fill': 'var(--cc)' }}
                      onChange={(e) => setTarget((t) => ({ ...t, [l]: Number(e.target.value) }))}
                      aria-valuetext={`${pct(share, 0)} of the blueprint`}
                    />
                  </div>
                );
              })}
              {res && (
                <p className="tiny faint" style={{ marginTop: 6 }}>
                  Balance is 100 minus the scaled Jensen-Shannon divergence between the two rings (JSD {fmt(res.balance.jsd, 4)}). Sliders are
                  normalised to sum to 100%.
                </p>
              )}
            </div>
          </div>
        </section>
      </div>

      {res && res.issues.length > 0 && (
        <section className="panel panel-pad" style={{ marginTop: 18 }} aria-labelledby="h-issues">
          <div className="sec-head">
            <h2 className="h-sec" id="h-issues">Things to fix before the exam</h2>
            <span className="note num">{res.issues.length} flagged</span>
          </div>
          <ul className="issues">
            {res.issues.map((x, k) => {
              const it = res.items.find((i) => i.index === x.index);
              return (
                <li key={k}>
                  <span className={`tag issue-${x.type}`}>{issueName(x.type)}</span>
                  <span className="small">
                    <strong>Q{it ? it.number : x.index + 1}.</strong> {x.message}
                  </span>
                  {it && (
                    <button className="btn btn-ghost" onClick={() => { setQuestion(it.text); go('lens'); }}>
                      Open in Lens
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {res && res.items.length > 0 && (
        <section className="panel" style={{ marginTop: 18 }} aria-labelledby="h-items">
          <div className="sec-head panel-pad" style={{ marginBottom: 0, paddingBottom: 6 }}>
            <h2 className="h-sec" id="h-items">Questions</h2>
            <div className="row wrap" style={{ gap: 6 }}>
              {ex && (
                <>
                  <span className="tiny faint">Copy as</span>
                  {[['Markdown', ex.md], ['CSV', ex.csv], ['JSON', ex.json]].map(([n, body]) => (
                    <button key={n} className="btn" onClick={async () => notify((await copyText(body)) ? `Copied ${n}` : 'Copy failed', 'info')}>
                      <Icon.copy size={15} /> {n}
                    </button>
                  ))}
                  {!sandboxed && (
                    <button className="btn" onClick={() => downloadText('qrux-paper-audit.csv', ex.csv, 'text/csv')}>
                      <Icon.download size={15} /> CSV file
                    </button>
                  )}
                </>
              )}
            </div>
          </div>
          <div className="table-wrap">
            <table className="table audit-table">
              <thead>
                <tr>
                  <th>No.</th>
                  <th>Question</th>
                  <th>Category</th>
                  <th className="r">Confidence</th>
                  <th>Bloom</th>
                  <th>Flags</th>
                  <th><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {res.items.map((it) => {
                  const p = it.analysis.prediction;
                  const iss = issuesByIndex.get(it.index) || [];
                  const isOpen = open === it.index;
                  return (
                    <tr key={it.index} className={isOpen ? 'open' : ''}>
                      <td className="mono num nowrap">{it.number || it.index + 1}</td>
                      <td className="q-cell">
                        <button className="q-btn serif" onClick={() => setOpen(isOpen ? null : it.index)} aria-expanded={isOpen}>
                          {it.context && <span className="faint">{it.context} </span>}
                          {it.text}
                          {it.marks != null && <span className="tiny faint mono"> [{it.marks}]</span>}
                        </button>
                        {isOpen && (
                          <div className="q-probs">
                            {labels.map((l) => (
                              <span key={l} className={`mini-prob cat-${l}`}>
                                <i style={{ width: `${(p.probs[l] || 0) * 100}%` }} />
                                <span className="tiny">{cap(l)} {pct(p.probs[l], 0)}</span>
                              </span>
                            ))}
                          </div>
                        )}
                      </td>
                      <td>
                        <CatChip label={p.label} small />
                      </td>
                      <td className="r num">{pct(p.confidence, 0)}</td>
                      <td className="small nowrap">
                        L{it.analysis.bloom.level} {it.analysis.bloom.name}
                      </td>
                      <td>
                        <div className="row wrap" style={{ gap: 4 }}>
                          {iss.map((x, k) => (
                            <span key={k} className={`tag issue-${x.type}`} title={x.message}>
                              {issueName(x.type)}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="r">
                        <button className="btn btn-ghost btn-icon" onClick={() => { setQuestion(it.text); go('lens'); }} aria-label={`Open question ${it.number} in Lens`} title="Open in Lens">
                          <Icon.lens size={17} />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {res && !res.items.length && !busy && (
        <div className="notice" style={{ marginTop: 18 }}>
          <Icon.info size={18} />
          No numbered questions found. Number each question (1., 2., Q3., (a), (b)) so the segmenter can split the paper.
        </div>
      )}
    </div>
  );
}
