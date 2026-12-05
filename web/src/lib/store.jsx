import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { call, fetchJson } from './engine.js';

const Ctx = createContext(null);

export const safeStorage = {
  get(k) {
    try {
      return window.localStorage.getItem(k);
    } catch (e) {
      return null;
    }
  },
  set(k, v) {
    try {
      window.localStorage.setItem(k, v);
    } catch (e) {
      /* sandboxed: ignore */
    }
  },
};

function sumProgress(map) {
  let loaded = 0;
  let total = 0;
  for (const v of Object.values(map)) {
    loaded += v.loaded || 0;
    total += v.total || 0;
  }
  return { loaded, total };
}

export function StoreProvider({ children }) {
  const [engine, setEngine] = useState({ status: 'loading', info: null, error: null, stages: {}, grammar: '' });
  const [datasets, setDatasets] = useState(null);
  const [reports, setReports] = useState({ eval: undefined, core: undefined, corpus: undefined });
  const [question, setQuestion] = useState('');
  const [python, setPython] = useState({ connected: false, health: null });
  const [theme, setThemeState] = useState(() => document.documentElement.getAttribute('data-theme') || 'dark');
  const [toast, setToast] = useState(null);
  const toastTimer = useRef(null);
  const started = useRef(false);

  const setTheme = useCallback((t) => {
    document.documentElement.setAttribute('data-theme', t);
    safeStorage.set('qrux-theme', t);
    setThemeState(t);
  }, []);

  const notify = useCallback((message, tone = 'info') => {
    clearTimeout(toastTimer.current);
    setToast({ message, tone, key: Date.now() });
    toastTimer.current = setTimeout(() => setToast(null), 2600);
  }, []);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    const stages = {};
    const t0 = performance.now();
    call('init', {}, (p) => {
      stages[p.stage || 'models'] = { loaded: p.loaded || 0, total: p.total || 0 };
      setEngine((e) => ({ ...e, stages: { ...stages } }));
    })
      .then((r) => {
        setEngine((e) => ({ ...e, status: 'ready', info: r.info, grammar: r.grammar, loadMs: performance.now() - t0 }));
        setPython({ connected: true, health: { engine: 'python' } });
        return call('datasets');
      })
      .then((ds) => setDatasets(ds))
      .catch((err) => {
        console.error(err);
        setEngine((e) => ({ ...e, status: e.status === 'ready' ? 'ready' : 'error', error: err.message }));
      });

    const load = (key, file) =>
      fetchJson(file)
        .then((j) => setReports((r) => ({ ...r, [key]: j })))
        .catch(() => setReports((r) => ({ ...r, [key]: null })));
    load('eval', 'eval_report');
    load('core', 'core_report');
    load('corpus', 'corpus_stats');
  }, []);

  const progress = useMemo(() => sumProgress(engine.stages), [engine.stages]);

  const value = useMemo(
    () => ({ engine, progress, datasets, reports, question, setQuestion, python, theme, setTheme, toast, notify }),
    [engine, progress, datasets, reports, question, python, theme, setTheme, toast, notify],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore() {
  return useContext(Ctx);
}

export function labelsOf(info) {
  return (info && info.labels) || [];
}

export function cap(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : '';
}

export function pct(x, d = 0) {
  if (x == null || Number.isNaN(x)) return '–';
  return `${(x * 100).toFixed(d)}%`;
}

export function fmt(x, d = 3) {
  if (x == null || Number.isNaN(x)) return '–';
  return Number(x).toFixed(d);
}

export function sample(arr, n, rng = Math.random) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a.slice(0, n);
}

export function useDebounced(value, ms) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export function isSandboxed() {
  try {
    if (window.self !== window.top) return true;
    const a = document.createElement('a');
    return !('download' in a);
  } catch (e) {
    return true;
  }
}

export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      return ok;
    } catch (e2) {
      return false;
    }
  }
}

export function downloadText(name, text, type = 'text/plain') {
  try {
    const blob = new Blob([text], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  } catch (e) {
    return false;
  }
}
