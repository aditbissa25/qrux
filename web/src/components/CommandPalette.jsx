import { useEffect, useMemo, useRef, useState } from 'react';
import { useStore } from '../lib/store.jsx';
import { go } from '../lib/nav.js';
import { Icon, CatGlyph } from './Icons.jsx';

const SHORTCUTS = [
  ['Ctrl/⌘ K', 'Open this palette'],
  ['1 to 9', 'Switch view'],
  ['/', 'Focus the question'],
  ['R', 'Load another test-set question'],
  ['T', 'Toggle light and dark theme'],
  ['?', 'Show shortcuts'],
];

function score(text, q) {
  const t = text.toLowerCase();
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  let s = 0;
  for (const w of words) {
    const i = t.indexOf(w);
    if (i < 0) return -1;
    s += i === 0 ? 3 : 1;
  }
  return s;
}

export default function CommandPalette({ open, onClose, views, toggleTheme }) {
  const { datasets, setQuestion } = useStore();
  const [q, setQ] = useState('');
  const [sel, setSel] = useState(0);
  const inputRef = useRef(null);
  const listRef = useRef(null);
  const lastFocus = useRef(null);

  useEffect(() => {
    if (open) {
      lastFocus.current = document.activeElement;
      setQ('');
      setSel(0);
      setTimeout(() => inputRef.current && inputRef.current.focus(), 0);
    } else if (lastFocus.current && lastFocus.current.focus) {
      lastFocus.current.focus();
    }
  }, [open]);

  const items = useMemo(() => {
    const out = [];
    const ql = q.trim();
    if (ql.length > 3) {
      out.push({ id: 'analyze', group: 'Analyse', label: `Analyse “${ql}”`, icon: Icon.lens, run: () => { setQuestion(ql); go('lens'); } });
    }
    for (const v of views) {
      if (!ql || score(`${v.name} ${v.desc}`, ql) >= 0) {
        out.push({ id: `v-${v.id}`, group: 'Go to', label: v.name, hint: v.desc, icon: v.icon, key: v.key, run: () => go(v.id) });
      }
    }
    const actions = [
      { id: 'a-theme', label: 'Toggle light and dark theme', icon: Icon.sun, key: 'T', run: toggleTheme },
      { id: 'a-sample', label: 'Load another test-set question', icon: Icon.dice, key: 'R', run: () => { go('lens'); setTimeout(() => window.dispatchEvent(new CustomEvent('qrux:sample')), 30); } },
      { id: 'a-focus', label: 'Focus the question', icon: Icon.lens, key: '/', run: () => { go('lens'); setTimeout(() => window.dispatchEvent(new CustomEvent('qrux:focus')), 30); } },
    ];
    for (const a of actions) if (!ql || score(a.label, ql) >= 0) out.push({ ...a, group: 'Actions' });
    if (ql.length >= 2 && datasets) {
      const pool = [...datasets.test.map((x) => ({ ...x, split: 'test' })), ...datasets.train.map((x) => ({ ...x, split: 'train' }))];
      const hits = [];
      for (const x of pool) {
        const s = score(x.text, ql);
        if (s >= 0) hits.push([s, x]);
        if (hits.length > 400) break;
      }
      hits.sort((a, b) => b[0] - a[0]);
      for (const [, x] of hits.slice(0, 8)) {
        out.push({ id: `d-${x.id}`, group: 'Questions in the corpus', label: x.text, cat: x.label, hint: `${x.split} set, ${x.subject}`, run: () => { setQuestion(x.text); go('lens'); } });
      }
    }
    return out;
  }, [q, views, datasets, setQuestion, toggleTheme]);

  useEffect(() => {
    if (sel >= items.length) setSel(Math.max(0, items.length - 1));
  }, [items.length, sel]);

  useEffect(() => {
    const el = listRef.current && listRef.current.querySelector(`[data-idx="${sel}"]`);
    if (el) el.scrollIntoView({ block: 'nearest' });
  }, [sel]);

  if (!open) return null;

  const run = (it) => {
    onClose();
    setTimeout(() => it.run(), 0);
  };

  const onKey = (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSel((s) => Math.min(items.length - 1, s + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSel((s) => Math.max(0, s - 1));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (items[sel]) run(items[sel]);
    } else if (e.key === 'Tab') {
      e.preventDefault();
    }
  };

  let lastGroup = null;
  return (
    <div className="palette-scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Command palette" onKeyDown={onKey}>
        <div className="palette-input">
          <Icon.search size={18} />
          <input
            ref={inputRef}
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setSel(0);
            }}
            placeholder="Type a view, an action, or words from a question"
            aria-label="Search commands and questions"
            role="combobox"
            aria-expanded="true"
            aria-controls="palette-list"
            aria-activedescendant={items[sel] ? `pi-${sel}` : undefined}
          />
          <span className="kbd">Esc</span>
        </div>
        <div className="palette-list" id="palette-list" role="listbox" ref={listRef}>
          {items.map((it, i) => {
            const head = it.group !== lastGroup ? it.group : null;
            lastGroup = it.group;
            const I = it.icon;
            return (
              <div key={it.id}>
                {head && <div className="palette-group">{head}</div>}
                <div
                  id={`pi-${i}`}
                  data-idx={i}
                  role="option"
                  aria-selected={i === sel}
                  className="palette-item"
                  onMouseMove={() => setSel(i)}
                  onClick={() => run(it)}
                >
                  {it.cat ? (
                    <span className={`cat-${it.cat}`} style={{ color: 'var(--cc)' }}><CatGlyph label={it.cat} size={16} /></span>
                  ) : I ? (
                    <I size={17} />
                  ) : null}
                  <span className="grow palette-label">
                    <span className={it.cat ? 'serif' : ''}>{it.label}</span>
                    {it.hint && <span className="faint tiny palette-hint">{it.hint}</span>}
                  </span>
                  {it.key && <span className="kbd">{it.key}</span>}
                </div>
              </div>
            );
          })}
          {!items.length && <div className="palette-empty small muted">Nothing matches “{q}”. Press Enter on a longer phrase to analyse it.</div>}
        </div>
        <div className="palette-foot">
          {SHORTCUTS.map(([k, d]) => (
            <span key={k} className="row tiny faint" style={{ gap: 6 }}>
              <span className="kbd">{k}</span>
              {d}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
