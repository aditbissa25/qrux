import { useEffect, useRef, useState } from 'react';
import { call } from './engine.js';

// Debounced, stale-safe live analysis through the worker.
export function useAnalysis(text, { ready, delay = 110, version = 0 } = {}) {
  const [state, setState] = useState({ analysis: null, roundTrip: null, busy: false, error: null });
  const seq = useRef(0);
  useEffect(() => {
    if (!ready) return;
    const t = (text || '').trim();
    if (!t) {
      setState({ analysis: null, roundTrip: null, busy: false, error: null });
      return;
    }
    const id = ++seq.current;
    setState((s) => ({ ...s, busy: true }));
    const timer = setTimeout(() => {
      const t0 = performance.now();
      call('analyze', { text })
        .then((a) => {
          if (id !== seq.current) return;
          setState({ analysis: a, roundTrip: performance.now() - t0, busy: false, error: null });
        })
        .catch((err) => {
          if (id !== seq.current) return;
          setState((s) => ({ ...s, busy: false, error: err.message }));
        });
    }, delay);
    return () => clearTimeout(timer);
  }, [text, ready, delay, version]);
  return state;
}
