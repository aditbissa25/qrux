import { useEffect, useState } from 'react';

let ctx = null;
const cache = new Map();

export function textWidth(text, font) {
  const key = font + '|' + text;
  const hit = cache.get(key);
  if (hit != null) return hit;
  if (!ctx) ctx = document.createElement('canvas').getContext('2d');
  ctx.font = font;
  const w = ctx.measureText(text).width;
  if (cache.size > 5000) cache.clear();
  cache.set(key, w);
  return w;
}

export const FONTS = {
  word: '420 17px "Newsreader Variable", Georgia, serif',
  wordSm: '420 15px "Newsreader Variable", Georgia, serif',
  tag: '500 10.5px "JetBrains Mono Variable", ui-monospace, monospace',
  node: '600 11px "JetBrains Mono Variable", ui-monospace, monospace',
};

// Re-render once webfonts are ready so measurements use the real metrics.
export function useFontsReady() {
  const [ready, setReady] = useState(() => (document.fonts ? document.fonts.status === 'loaded' : true));
  useEffect(() => {
    if (!document.fonts || ready) return;
    let alive = true;
    document.fonts.ready.then(() => {
      cache.clear();
      if (alive) setReady(true);
    });
    return () => {
      alive = false;
    };
  }, [ready]);
  return ready;
}

// Relation families for the dependency diagram.
const FAMILY = {
  core: ['nsubj', 'nsubj:pass', 'obj', 'iobj', 'expl'],
  clause: ['conj', 'parataxis', 'advcl', 'acl', 'acl:relcl', 'ccomp', 'xcomp', 'csubj', 'csubj:pass', 'list'],
  func: ['det', 'case', 'aux', 'aux:pass', 'cop', 'mark', 'punct', 'cc', 'cc:preconj', 'discourse', 'dep', 'det:predet', 'goeswith', 'reparandum', 'vocative', 'dislocated', 'orphan', 'fixed'],
};
export function relFamily(rel) {
  const r = (rel || '').toLowerCase();
  for (const [fam, list] of Object.entries(FAMILY)) if (list.includes(r)) return fam;
  const base = r.split(':')[0];
  for (const [fam, list] of Object.entries(FAMILY)) if (list.includes(base)) return fam;
  return 'mod';
}
export const FAMILY_NAMES = {
  core: 'Core argument',
  mod: 'Modifier',
  clause: 'Clause or coordination',
  func: 'Function word',
};
