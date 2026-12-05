import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react';
import { useStore } from './lib/store.jsx';
import { Icon } from './components/Icons.jsx';
import CommandPalette from './components/CommandPalette.jsx';
import { Logo, EngineStatus, LoadingVeil, Toast, Footer } from './components/Chrome.jsx';
import Lens from './views/Lens.jsx';
import { go } from './lib/nav.js';

const Audit = lazy(() => import('./views/Audit.jsx'));
const Shift = lazy(() => import('./views/Shift.jsx'));
const Blueprint = lazy(() => import('./views/Blueprint.jsx'));
const Teach = lazy(() => import('./views/Teach.jsx'));
const Grammar = lazy(() => import('./views/Grammar.jsx'));
const ModelLab = lazy(() => import('./views/ModelLab.jsx'));
const Corpus = lazy(() => import('./views/Corpus.jsx'));
const How = lazy(() => import('./views/How.jsx'));

export const VIEWS = [
  { id: 'lens', name: 'Lens', icon: Icon.lens, group: 'Question', desc: 'Dissect one question, live', C: Lens },
  { id: 'shift', name: 'Shift', icon: Icon.shift, group: 'Question', desc: 'Rewrite it toward another category', C: Shift },
  { id: 'blueprint', name: 'Blueprint', icon: Icon.blueprint, group: 'Question', desc: 'Plan an answer to it', C: Blueprint },
  { id: 'audit', name: 'Paper audit', icon: Icon.audit, group: 'Classroom', desc: 'Check a whole question paper', C: Audit },
  { id: 'teach', name: 'Teach', icon: Icon.teach, group: 'Classroom', desc: 'Correct the model, watch it learn', C: Teach },
  { id: 'grammar', name: 'Grammar studio', icon: Icon.grammar, group: 'Inside the model', desc: 'Edit the question grammar', C: Grammar },
  { id: 'lab', name: 'Model lab', icon: Icon.lab, group: 'Inside the model', desc: 'Accuracy, errors, ablations', C: ModelLab },
  { id: 'corpus', name: 'Corpus', icon: Icon.corpus, group: 'Inside the model', desc: 'Browse the labelled questions', C: Corpus },
  { id: 'how', name: 'How it works', icon: Icon.how, group: 'Inside the model', desc: 'Follow a question through the pipeline', C: How },
].map((v, i) => ({ ...v, key: String(i + 1) }));

const byId = Object.fromEntries(VIEWS.map((v) => [v.id, v]));

function readHash() {
  const h = (window.location.hash || '').replace(/^#/, '');
  return byId[h] ? h : 'lens';
}

function isTyping(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}

export default function App() {
  const { engine, theme, setTheme } = useStore();
  const [view, setView] = useState(readHash);
  const [palette, setPalette] = useState(false);
  const [navOpen, setNavOpen] = useState(false);

  useEffect(() => {
    const on = () => {
      setView(readHash());
      setNavOpen(false);
      window.scrollTo({ top: 0 });
    };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);

  const toggleTheme = useCallback(() => setTheme(theme === 'dark' ? 'light' : 'dark'), [theme, setTheme]);

  useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
        e.preventDefault();
        setPalette((p) => !p);
        return;
      }
      if (palette || e.metaKey || e.ctrlKey || e.altKey) return;
      if (isTyping(document.activeElement)) return;
      if (/^[1-9]$/.test(e.key)) {
        const v = VIEWS[Number(e.key) - 1];
        if (v) {
          e.preventDefault();
          go(v.id);
        }
      } else if (e.key === '/') {
        e.preventDefault();
        window.dispatchEvent(new CustomEvent('qrux:focus'));
      } else if (e.key === 'r' || e.key === 'R') {
        window.dispatchEvent(new CustomEvent('qrux:sample'));
      } else if (e.key === 't' || e.key === 'T') {
        toggleTheme();
      } else if (e.key === '?') {
        setPalette(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [palette, toggleTheme]);

  const current = byId[view];
  const View = current.C;
  const groups = useMemo(() => {
    const g = [];
    for (const v of VIEWS) {
      let grp = g.find((x) => x.name === v.group);
      if (!grp) g.push((grp = { name: v.group, items: [] }));
      grp.items.push(v);
    }
    return g;
  }, []);

  const nav = (
    <nav aria-label="Views" className="nav">
      {groups.map((g) => (
        <div className="nav-group" key={g.name}>
          <div className="nav-group-name">{g.name}</div>
          {g.items.map((v) => {
            const I = v.icon;
            return (
              <a key={v.id} href={`#${v.id}`} className="nav-item" aria-current={v.id === view ? 'page' : undefined}>
                <I size={18} />
                <span className="grow">{v.name}</span>
                <span className="kbd" aria-hidden="true">{v.key}</span>
              </a>
            );
          })}
        </div>
      ))}
    </nav>
  );

  return (
    <div className="app">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="rail" aria-label="Qrux">
        <a href="#lens" className="brand" aria-label="Qrux home">
          <Logo />
          <span className="brand-name">Qrux</span>
        </a>
        <button className="palette-trigger" onClick={() => setPalette(true)} aria-label="Open command palette">
          <Icon.search size={16} />
          <span className="grow">Search or jump</span>
          <span className="kbd">{navigator.platform && /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl'}</span>
          <span className="kbd">K</span>
        </button>
        {nav}
        <div className="rail-foot">
          <EngineStatus />
          <button className="btn btn-ghost theme-btn" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
            {theme === 'dark' ? <Icon.sun size={17} /> : <Icon.moon size={17} />}
            <span>{theme === 'dark' ? 'Light theme' : 'Dark theme'}</span>
            <span className="kbd">T</span>
          </button>
        </div>
      </aside>

      <header className="topbar">
        <a href="#lens" className="brand" aria-label="Qrux home">
          <Logo />
          <span className="brand-name">Qrux</span>
        </a>
        <span className="topbar-view">{current.name}</span>
        <div className="row" style={{ gap: 4 }}>
          <button className="btn btn-ghost btn-icon" onClick={() => setPalette(true)} aria-label="Search or jump">
            <Icon.search size={19} />
          </button>
          <button className="btn btn-ghost btn-icon" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
            {theme === 'dark' ? <Icon.sun size={19} /> : <Icon.moon size={19} />}
          </button>
          <button className="btn btn-ghost btn-icon" onClick={() => setNavOpen((o) => !o)} aria-expanded={navOpen} aria-controls="mobile-nav" aria-label="Views menu">
            {navOpen ? <Icon.close size={19} /> : <Icon.menu size={19} />}
          </button>
        </div>
      </header>
      {navOpen && (
        <div className="mobile-nav" id="mobile-nav">
          {nav}
          <div style={{ padding: '8px 4px 0' }}>
            <EngineStatus />
          </div>
        </div>
      )}

      <main id="main" className="main" tabIndex={-1}>
        {engine.status === 'error' ? (
          <div className="view">
            <div className="notice danger" role="alert">
              <Icon.warn size={18} />
              <div>
                <strong>The engine could not start.</strong> {engine.error}
                <div className="small muted" style={{ marginTop: 4 }}>
                  Qrux loads its models from <code className="mono">./models/</code>. Serve the built site over HTTP (for example <code className="mono">python3 -m http.server</code> inside <code className="mono">web/dist</code>) rather than opening the file directly.
                </div>
              </div>
            </div>
          </div>
        ) : (
          <Suspense fallback={<div className="view"><div className="skeleton" style={{ height: 320 }} /></div>}>
            <View key={view} />
          </Suspense>
        )}
        <Footer />
      </main>

      {engine.status === 'loading' && <LoadingVeil />}
      <CommandPalette open={palette} onClose={() => setPalette(false)} views={VIEWS} toggleTheme={toggleTheme} />
      <Toast />
    </div>
  );
}
