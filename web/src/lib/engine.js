// API client for the Qrux Python engine (Flask: server.py locally, api/index.py on Vercel).
// All NLP runs in Python on the server; this file only sends requests and keeps the
// user's per-browser context (an edited grammar, taught corrections), which travels
// with every request so the API itself stays stateless.

const CTX_KEY = 'qrux-ctx-v1';
let defaultGrammar = '';
let ctx = loadCtx();

function loadCtx() {
  try {
    const raw = window.sessionStorage.getItem(CTX_KEY);
    if (raw) return JSON.parse(raw);
  } catch (e) { /* storage unavailable */ }
  return { grammar: null, corrections: [] };
}
function saveCtx() {
  try { window.sessionStorage.setItem(CTX_KEY, JSON.stringify(ctx)); } catch (e) { /* storage unavailable */ }
}
const wireCtx = () => (ctx.grammar || ctx.corrections.length ? ctx : undefined);

export function resolveUrl(rel) {
  return new URL(rel, document.baseURI).href;
}

async function api(path, payload) {
  const opts = payload === undefined
    ? { cache: 'no-store' }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) };
  let res;
  try {
    res = await fetch(resolveUrl('./api/' + path), opts);
  } catch (e) {
    throw new Error('Cannot reach the Qrux Python API. Start it with: python server.py');
  }
  let j = null;
  try { j = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok || (j && j.ok === false)) throw new Error((j && j.error) || `The Python API answered HTTP ${res.status}`);
  return j;
}

export async function fetchJson(name) {
  return api('reports/' + name);
}

function metricsFromConfusion(labels, confusion) {
  const k = labels.length;
  let correct = 0, total = 0, f1sum = 0;
  const per_class = {};
  for (let i = 0; i < k; i++) {
    let row = 0, col = 0;
    for (let j = 0; j < k; j++) { row += confusion[i][j]; col += confusion[j][i]; }
    const tp = confusion[i][i];
    correct += tp; total += row;
    const precision = col ? tp / col : 0, recall = row ? tp / row : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    per_class[labels[i]] = { precision, recall, f1, support: row };
    f1sum += f1;
  }
  return { accuracy: total ? correct / total : 0, macro_f1: k ? f1sum / k : 0, per_class, confusion, n: total };
}

const splitOf = (items) => (items && items.split) || (typeof items === 'string' ? items : 'test');

const methods = {
  async init(_args, onProgress) {
    onProgress && onProgress({ stage: 'connect', loaded: 0, total: 1 });
    const r = await api('info');
    defaultGrammar = r.grammar;
    onProgress && onProgress({ stage: 'connect', loaded: 1, total: 1 });
    return { info: r.info, grammar: ctx.grammar || r.grammar };
  },
  datasets: () => api('datasets'),
  analyze: ({ text }) => api('analyze', { text, ctx: wireCtx() }),
  analyzeMany: ({ texts }) => api('analyze-many', { texts, ctx: wireCtx() }),
  segmentPaper: ({ text }) => api('segment', { text }),
  auditPaper: ({ text, target }) => api('audit', { text, target, ctx: wireCtx() }),
  transform: ({ text, target }) => api('transform', { text, target, ctx: wireCtx() }),
  blueprint: ({ text }) => api('blueprint', { text, ctx: wireCtx() }),
  async learn({ text, label }) {
    const r = await api('learn', { text, label, ctx: wireCtx() });
    ctx.corrections = ctx.corrections.concat([{ text, label }]);
    saveCtx();
    return { ...r, total_corrections: ctx.corrections.length };
  },
  async resetLearning() {
    ctx.corrections = [];
    saveCtx();
    return { ok: true };
  },
  grammarText: async () => ctx.grammar || defaultGrammar,
  async grammarSet({ text }) {
    const r = await api('grammar/compile', { text });
    if (r.ok) { ctx.grammar = text === defaultGrammar ? null : text; saveCtx(); }
    return r;
  },
  grammarCoverage: ({ items }) => api('grammar/coverage', { split: splitOf(items), ctx: wireCtx() }),
  async evaluate({ items, chunk = 40 }, onProgress) {
    const split = splitOf(items);
    let total = null, start = 0, labels = null, confusion = null;
    const errors = [];
    const t0 = performance.now();
    while (total === null || start < total) {
      const r = await api('evaluate', { split, start, end: start + chunk, ctx: wireCtx() });
      total = r.total;
      labels = labels || r.labels;
      confusion = confusion || labels.map(() => labels.map(() => 0));
      r.confusion.forEach((row, i) => row.forEach((v, j) => { confusion[i][j] += v; }));
      errors.push(...(r.errors || []));
      start = r.end;
      onProgress && onProgress({ stage: 'evaluate', loaded: start, total });
      if (r.end <= r.start) break;
    }
    return { ...metricsFromConfusion(labels, confusion), errors, labels, ms: performance.now() - t0 };
  },
  confusionCell: ({ split, gold, pred }) => api('confusion-cell', { split, gold, pred, ctx: wireCtx() }),
};

export function call(method, args = {}, onProgress) {
  const fn = methods[method];
  if (!fn) return Promise.reject(new Error(`Unknown engine method ${method}`));
  return fn(args, onProgress);
}

export function contextSummary() {
  return { customGrammar: Boolean(ctx.grammar), corrections: ctx.corrections.length };
}
