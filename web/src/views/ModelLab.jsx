import { useMemo, useState } from 'react';
import { useStore, cap, pct, fmt } from '../lib/store.jsx';
import { call } from '../lib/engine.js';
import { go } from '../lib/nav.js';
import { dig, headlineMetrics } from '../lib/reports.js';
import { Heatmap, BarList, LineChart } from '../components/Charts.jsx';
import { CatChip } from '../components/Readout.jsx';
import { Icon, CatGlyph } from '../components/Icons.jsx';

const human = (k) =>
  String(k)
    .replace(/_/g, ' ')
    .replace(/\bacc\b/g, 'accuracy')
    .replace(/\bupos\b/gi, 'UPOS')
    .replace(/\bxpos\b/gi, 'XPOS')
    .replace(/\buas\b/gi, 'UAS')
    .replace(/\blas\b/gi, 'LAS')
    .replace(/\bewt\b/gi, 'EWT')
    .replace(/\bgum\b/gi, 'GUM')
    .replace(/\bcfg\b/gi, 'CFG')
    .replace(/\bf1\b/gi, 'F1')
    .replace(/^./, (c) => c.toUpperCase());

// Accept either an array of rows or an object of name -> metrics.
function toRows(x) {
  if (!x) return [];
  if (Array.isArray(x)) return x.map((r, i) => ({ name: r.name || r.model || r.variant || r.label || `#${i + 1}`, ...r }));
  if (typeof x === 'object') return Object.entries(x).map(([name, v]) => (typeof v === 'number' ? { name, accuracy: v } : { name, ...v }));
  return [];
}

function metricOf(r) {
  for (const k of ['macro_f1', 'accuracy', 'acc', 'f1']) if (typeof r[k] === 'number') return [k, r[k]];
  const test = r.test || r.metrics;
  if (test) return metricOf(test);
  return [null, null];
}

function isMetricKey(k) {
  return /(acc|uas|las|f1|precision|recall)$/i.test(k) || /^(acc|uas|las)/i.test(k);
}

function CoreCards({ core }) {
  if (!core) return null;
  const parts = Object.entries(core).filter(([, v]) => v && typeof v === 'object' && !Array.isArray(v));
  return (
    <div className="core-grid">
      {parts.map(([name, v]) => {
        const metrics = Object.entries(v).filter(([k, x]) => typeof x === 'number' && isMetricKey(k));
        const counts = Object.entries(v).filter(([k, x]) => typeof x === 'number' && !isMetricKey(k) && /(sentences|tokens|rules|features|exceptions|epoch|iterations|labels|size)/i.test(k));
        const hist = Array.isArray(v.history) ? v.history : null;
        const histKeys = hist && hist.length ? Object.keys(hist[0]).filter((k) => k !== 'epoch' && typeof hist[0][k] === 'number') : [];
        return (
          <section key={name} className="panel panel-pad core-card">
            <h3 className="h-sec">{human(name)}</h3>
            <dl className="kv">
              {metrics.map(([k, x]) => (
                <div key={k}>
                  <dt>{human(k)}</dt>
                  <dd className="num">{x <= 1 ? pct(x, 2) : fmt(x, 2)}</dd>
                </div>
              ))}
              {counts.map(([k, x]) => (
                <div key={k} className="muted">
                  <dt>{human(k)}</dt>
                  <dd className="num">{x.toLocaleString()}</dd>
                </div>
              ))}
            </dl>
            {hist && histKeys.length > 0 && (
              <LineChart
                height={180}
                xLabel="epoch"
                yLabel="accuracy"
                series={histKeys.map((k, i) => ({ key: k, name: human(k), cls: `s${i + 1}`, points: hist.map((h) => ({ x: h.epoch, y: h[k] })) }))}
                formatY={(y) => pct(y, 1)}
              />
            )}
          </section>
        );
      })}
    </div>
  );
}

export default function ModelLab() {
  const { engine, reports, setQuestion, notify } = useStore();
  const labels = (engine.info && engine.info.labels) || [];
  const rep = reports.eval;
  const [live, setLive] = useState(null);
  const [prog, setProg] = useState(null);
  const [which, setWhich] = useState('reported');
  const [cell, setCell] = useState(null);
  const [cellItems, setCellItems] = useState(null);

  const head = headlineMetrics(rep, engine.info);
  const repPer = dig(rep || {}, 'test.per_class', 'per_class', 'classifier.per_class');
  const repConf = dig(rep || {}, 'test.confusion', 'confusion', 'classifier.confusion');
  const ablation = toRows(dig(rep || {}, 'ablation', 'ablations', 'test.ablation'));
  const baselines = toRows(dig(rep || {}, 'baselines', 'baseline', 'test.baselines'));
  const curve = toRows(dig(rep || {}, 'learning_curve', 'learning_curves', 'curve'));
  const repN = dig(rep || {}, 'test.n', 'n_test', 'test_size', 'test.support');

  const per = which === 'live' && live ? live.per_class : repPer;
  const conf = which === 'live' && live ? live.confusion : repConf;

  const rerun = async () => {
    setProg({ loaded: 0, total: 1 });
    try {
      const r = await call('evaluate', { items: { split: 'test' } }, (p) => setProg({ loaded: p.loaded, total: p.total }));
      setLive(r);
      setWhich('live');
    } catch (e) {
      notify(e.message, 'error');
    } finally {
      setProg(null);
    }
  };

  const openCell = async (i, j) => {
    setCell([i, j]);
    setCellItems(null);
    try {
      setCellItems(await call('confusionCell', { split: 'test', gold: labels[i], pred: labels[j] }));
    } catch (e) {
      notify(e.message, 'error');
    }
  };

  const curvePts = useMemo(() => {
    if (!curve.length) return null;
    const xKey = ['n', 'size', 'n_train', 'train_size', 'fraction', 'frac'].find((k) => typeof curve[0][k] === 'number');
    if (!xKey) return null;
    const yKeys = ['accuracy', 'macro_f1', 'test_accuracy', 'test_macro_f1', 'train_accuracy'].filter((k) => typeof curve[0][k] === 'number');
    return { xKey, series: yKeys.map((k, i) => ({ key: k, name: human(k), cls: `s${i + 1}`, points: curve.map((r) => ({ x: r[xKey], y: r[k] })) })) };
  }, [curve]);

  const delta = live && head.accuracy != null ? live.accuracy - head.accuracy : null;

  return (
    <div className="view lab">
      <header className="view-head">
        <div>
          <h1 className="h-view">Model lab</h1>
          <p className="lede">
            How well the classifier does on questions it never saw while training, read from the exported evaluation report, and re-measured live
            by the Python engine on demand.
          </p>
        </div>
      </header>

      <section className="panel panel-pad lab-head">
        <div className="lab-metrics">
          <div className="lm">
            <span className="small muted">Reported accuracy</span>
            <span className="lm-num num">{head.accuracy != null ? pct(head.accuracy, 1) : '–'}</span>
            <span className="tiny faint">eval_report.json{repN ? `, ${repN} questions` : ''}</span>
          </div>
          <div className="lm">
            <span className="small muted">Reported macro-F1</span>
            <span className="lm-num num">{head.macro_f1 != null ? head.macro_f1.toFixed(3) : '–'}</span>
          </div>
          <div className={`lm live ${live ? 'has' : ''}`}>
            <span className="small muted">Measured now</span>
            <span className="lm-num num">{live ? pct(live.accuracy, 1) : '–'}</span>
            <span className="tiny faint num">
              {live ? `macro-F1 ${live.macro_f1.toFixed(3)}, ${live.n} questions, ${(live.ms / 1000).toFixed(2)} s` : 'Not run yet'}
              {delta != null && Math.abs(delta) < 5e-4 ? ', matches the report' : delta != null ? `, ${delta > 0 ? '+' : '−'}${Math.abs(delta * 100).toFixed(2)} points vs report` : ''}
            </span>
          </div>
          <div className="lm-action">
            <button className="btn btn-primary btn-lg" onClick={rerun} disabled={!!prog || engine.status !== 'ready'}>
              <Icon.play size={16} /> {live ? 'Run again' : 'Re-run evaluation now'}
            </button>
            {prog && (
              <div style={{ marginTop: 10 }}>
                <div className="meter">
                  <i style={{ width: `${(prog.loaded / Math.max(1, prog.total)) * 100}%` }} />
                </div>
                <span className="tiny faint num">
                  {prog.loaded} of {prog.total} questions
                </span>
              </div>
            )}
          </div>
        </div>
      </section>

      <div className="lab-grid">
        <section className="panel panel-pad" aria-labelledby="h-conf">
          <div className="sec-head">
            <h2 className="h-sec" id="h-conf">Confusion matrix</h2>
            {live && (
              <div className="seg" role="tablist" aria-label="Source of numbers">
                <button role="tab" aria-selected={which === 'reported'} onClick={() => setWhich('reported')}>Reported</button>
                <button role="tab" aria-selected={which === 'live'} onClick={() => setWhich('live')}>Live</button>
              </div>
            )}
          </div>
          {conf ? (
            <>
              <Heatmap matrix={conf} labels={labels} onCell={openCell} selected={cell} />
              <p className="tiny faint" style={{ marginTop: 10 }}>Rows are the annotated category, columns the prediction. Click a cell to see its questions.</p>
            </>
          ) : (
            <p className="small muted">No confusion matrix yet. Re-run the evaluation to compute one.</p>
          )}
          {cell && (
            <div className="cell-list">
              <div className="row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
                <span className="small row wrap" style={{ gap: 6 }}>
                  Annotated <CatChip label={labels[cell[0]]} small /> predicted <CatChip label={labels[cell[1]]} small />
                </span>
                <button className="btn btn-ghost btn-icon" onClick={() => setCell(null)} aria-label="Close list"><Icon.close size={16} /></button>
              </div>
              {!cellItems ? (
                <div className="skeleton" style={{ height: 80 }} />
              ) : cellItems.length ? (
                <ul className="qlist">
                  {cellItems.map((x) => (
                    <li key={x.id}>
                      <button className="q-btn serif" onClick={() => { setQuestion(x.text); go('lens'); }}>{x.text}</button>
                      <span className="tiny faint num">{pct(x.confidence, 0)}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="small muted">No questions in this cell with the current model.</p>
              )}
            </div>
          )}
        </section>

        <section className="panel panel-pad" aria-labelledby="h-per">
          <div className="sec-head">
            <h2 className="h-sec" id="h-per">Per category</h2>
            <span className="note">{which === 'live' && live ? 'Live' : 'Reported'}</span>
          </div>
          {per ? (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Category</th>
                    <th className="r">Precision</th>
                    <th className="r">Recall</th>
                    <th className="r">F1</th>
                    <th className="r">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {labels.map((l) => {
                    const r = per[l] || {};
                    return (
                      <tr key={l}>
                        <td><CatChip label={l} small /></td>
                        <td className="r num">{fmt(r.precision, 3)}</td>
                        <td className="r num">{fmt(r.recall, 3)}</td>
                        <td className="r num">
                          <span className={`f1cell cat-${l}`}>
                            <i style={{ width: `${(r.f1 || 0) * 100}%` }} />
                            <span>{fmt(r.f1, 3)}</span>
                          </span>
                        </td>
                        <td className="r num muted">{r.support ?? '–'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="small muted">Not in the report.</p>
          )}
        </section>

        {ablation.length > 0 && (
          <section className="panel panel-pad" aria-labelledby="h-abl">
            <div className="sec-head">
              <h2 className="h-sec" id="h-abl">Ablation</h2>
              <span className="note">{human(metricOf(ablation[0])[0] || 'score')} on the test set when a feature group is removed</span>
            </div>
            <BarList
              rows={ablation.map((r) => ({ key: r.name, label: human(r.name), value: metricOf(r)[1] || 0 }))}
              max={1}
              format={(v) => v.toFixed(3)}
              highlight={(r) => /full|all/i.test(r.key)}
            />
          </section>
        )}

        {baselines.length > 0 && (
          <section className="panel panel-pad" aria-labelledby="h-base">
            <div className="sec-head">
              <h2 className="h-sec" id="h-base">Baselines</h2>
              <span className="note">Same test set</span>
            </div>
            <BarList rows={baselines.map((r) => ({ key: r.name, label: human(r.name), value: metricOf(r)[1] || 0 }))} max={1} format={(v) => v.toFixed(3)} highlight={(r) => /qrux|ours|full/i.test(r.key)} />
          </section>
        )}

        {curvePts && curvePts.series.length > 0 && (
          <section className="panel panel-pad" aria-labelledby="h-curve">
            <div className="sec-head">
              <h2 className="h-sec" id="h-curve">Learning curve</h2>
              <span className="note">Test score as the training set grows</span>
            </div>
            <LineChart series={curvePts.series} xLabel={human(curvePts.xKey)} yLabel="score" formatY={(y) => y.toFixed(2)} />
          </section>
        )}

        {live && live.errors && live.errors.length > 0 && (
          <section className="panel panel-pad lab-errors" aria-labelledby="h-err">
            <div className="sec-head">
              <h2 className="h-sec" id="h-err">Misclassified in the live run</h2>
              <span className="note num">{live.errors.length}</span>
            </div>
            <ul className="qlist">
              {live.errors.map((e, i) => (
                <li key={i}>
                  <button className="q-btn serif" onClick={() => { setQuestion(e.text); go('lens'); }}>{e.text}</button>
                  <span className="row tiny" style={{ gap: 6 }}>
                    <CatChip label={e.gold} small />
                    <Icon.arrowRight size={12} />
                    <CatChip label={e.pred} small />
                  </span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>

      <h2 className="h-view" style={{ fontSize: 24, margin: '34px 0 6px' }}>Under the classifier</h2>
      <p className="lede" style={{ marginBottom: 16 }}>Accuracy of the preprocessing models it stands on, from core_report.json (Universal Dependencies English treebanks).</p>
      {reports.core ? <CoreCards core={reports.core} /> : <p className="small muted">core_report.json is not available.</p>}
    </div>
  );
}
