import { useEffect, useRef, useState } from 'react';
import { useStore, cap, useDebounced, copyText } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { useAnalysis } from '../lib/useAnalysis.js';
import Specimen from '../components/Specimen.jsx';
import { CatChip, BloomBadge } from '../components/Readout.jsx';
import { Icon } from '../components/Icons.jsx';

function slotText(slot) {
  if (slot == null) return '';
  if (typeof slot === 'string') return slot;
  if (typeof slot === 'number') return `${slot}`;
  if (Array.isArray(slot)) return slot.join(', ');
  return Object.entries(slot)
    .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(', ') : v}`)
    .join('; ');
}

export default function Blueprint() {
  const { engine, question, setQuestion, datasets, notify } = useStore();
  const ready = engine.status === 'ready';
  const { analysis } = useAnalysis(question, { ready });
  const dq = useDebounced(question, 300);
  const [bp, setBp] = useState(null);
  const [err, setErr] = useState(null);
  const [drafts, setDrafts] = useState({});
  const seq = useRef(0);

  useEffect(() => {
    if (!question && datasets && datasets.test.length) setQuestion(datasets.test[Math.floor(Math.random() * datasets.test.length)].text);
  }, [datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!ready || !dq.trim()) return;
    const id = ++seq.current;
    setErr(null);
    call('blueprint', { text: dq })
      .then((r) => {
        if (id !== seq.current) return;
        setBp(r);
        setDrafts({});
      })
      .catch((e) => id === seq.current && setErr(e.message));
  }, [dq, ready]);

  const sections = (bp && bp.sections) || [];
  const marksBySection = sections.map((s) => (typeof s.marks === 'number' ? s.marks : null));
  const hasSectionMarks = marksBySection.some((m) => m != null);

  const md = bp
    ? [
        `# Answer plan`,
        '',
        `**Question:** ${dq}`,
        '',
        `**Category:** ${cap(bp.label)} (Bloom L${bp.bloom.level}, ${bp.bloom.name})${bp.suggested_marks != null ? `  \n**Suggested marks:** ${bp.suggested_marks}` : ''}`,
        '',
        bp.concepts && bp.concepts.length ? `**Key concepts:** ${bp.concepts.join(', ')}` : '',
        '',
        ...sections.flatMap((s, i) => [`## ${i + 1}. ${s.title}${s.marks != null ? ` (${s.marks} marks)` : ''}`, '', s.guidance, slotText(s.slot) ? `\n_${slotText(s.slot)}_` : '', drafts[i] ? `\n${drafts[i]}` : '', '']),
      ].join('\n')
    : '';

  return (
    <div className="view blueprint-view">
      <header className="view-head">
        <div>
          <h1 className="h-view">Blueprint</h1>
          <p className="lede">An answer scaffold for any question: the structure its category calls for, the concepts it names, and how to spend the marks.</p>
        </div>
        {bp && (
          <button className="btn" onClick={async () => notify((await copyText(md)) ? 'Copied the plan as Markdown' : 'Copy failed')}>
            <Icon.copy size={16} /> Copy plan
          </button>
        )}
      </header>

      <section className="sheet specimen-sheet" aria-label="Question">
        <div className="sheet-margin" aria-hidden="true" />
        <Specimen value={question} onChange={setQuestion} analysis={analysis} size="md" placeholder="Type the question you need to answer…" />
      </section>

      {err && <div className="notice danger" style={{ marginTop: 16 }}><Icon.warn size={16} />{err}</div>}

      {bp && (
        <div className="bp-grid">
          <aside className="panel panel-pad bp-meta">
            <div className="stack">
              <div>
                <div className="tiny faint">Category</div>
                <div style={{ marginTop: 6 }}><CatChip label={bp.label} /></div>
              </div>
              <div>
                <div className="tiny faint">Thinking level</div>
                <div style={{ marginTop: 6 }}><BloomBadge bloom={bp.bloom} label={bp.label} /></div>
              </div>
              {bp.suggested_marks != null && (
                <div>
                  <div className="tiny faint">Suggested marks</div>
                  <div className="serif num" style={{ fontSize: 40, lineHeight: 1.1 }}>{typeof bp.suggested_marks === 'object' ? slotText(bp.suggested_marks) : bp.suggested_marks}</div>
                </div>
              )}
              {bp.concepts && bp.concepts.length > 0 && (
                <div>
                  <div className="tiny faint">Concepts to use</div>
                  <div className="row wrap" style={{ gap: 6, marginTop: 8 }}>
                    {bp.concepts.map((c) => (
                      <span key={c} className="tag concept-tag serif">{c}</span>
                    ))}
                  </div>
                </div>
              )}
              {hasSectionMarks && (
                <div>
                  <div className="tiny faint">Marks by part</div>
                  <div className={`marks-bar cat-${bp.label}`}>
                    {sections.map((s, i) => (
                      <i key={i} style={{ flexGrow: s.marks || 0.001 }} title={`${s.title}: ${s.marks} marks`}>
                        <span className="tiny num">{s.marks}</span>
                      </i>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </aside>

          <ol className={`answer-sheet sheet cat-${bp.label}`} aria-label="Answer plan">
            {sections.map((s, i) => (
              <li key={i} className="as-sec" style={{ '--i': i }}>
                <span className="as-num num" aria-hidden="true">{i + 1}</span>
                <div className="as-body">
                  <div className="row" style={{ justifyContent: 'space-between', alignItems: 'baseline', gap: 10 }}>
                    <h3 className="as-title serif">{s.title}</h3>
                    {s.marks != null && <span className="tiny num muted">{s.marks} marks</span>}
                  </div>
                  <p className="as-guide">{s.guidance}</p>
                  {slotText(s.slot) && <p className="as-slot small">{slotText(s.slot)}</p>}
                  <textarea
                    className="as-draft serif"
                    rows={2}
                    value={drafts[i] || ''}
                    onChange={(e) => setDrafts((d) => ({ ...d, [i]: e.target.value }))}
                    placeholder="Draft this part here…"
                    aria-label={`Draft for ${s.title}`}
                  />
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
