import { useStore } from '../lib/store.jsx';
import { Icon } from './Icons.jsx';

export function Logo({ size = 26 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="logo">
      <circle cx="14.5" cy="14.5" r="9" fill="none" stroke="currentColor" strokeWidth="2.4" />
      <path d="M19.6 19.6 26 26" stroke="var(--c-application)" strokeWidth="2.8" strokeLinecap="round" />
      <path d="M10.5 14.5h8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" opacity="0.55" />
    </svg>
  );
}

export function bytes(n) {
  if (!n) return '0 KB';
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

export function EngineStatus() {
  const { engine, python, datasets } = useStore();
  const ready = engine.status === 'ready';
  return (
    <div className="engine-status" aria-live="polite">
      <div className="row" style={{ gap: 8 }}>
        <span className={`dot ${ready ? 'on' : engine.status === 'error' ? 'err' : 'wait'}`} aria-hidden="true" />
        <span className="small">
          {ready ? 'Python engine ready' : engine.status === 'error' ? 'Engine failed to load' : 'Loading engine'}
        </span>
      </div>
      {ready && (
        <div className="tiny faint" style={{ paddingLeft: 16 }}>
          {engine.loadMs ? `Loaded in ${(engine.loadMs / 1000).toFixed(2)} s` : ''}
          {datasets ? `, ${datasets.train.length + datasets.test.length} questions on hand` : ''}
        </div>
      )}
    </div>
  );
}

export function LoadingVeil() {
  const { engine, progress } = useStore();
  const stages = Object.entries(engine.stages);
  const frac = progress.total ? progress.loaded / progress.total : 0;
  return (
    <>
      <div className="topline" aria-hidden="true">
        <i style={{ width: `${Math.max(4, frac * 100)}%` }} />
      </div>
      <div className="loading-card panel" role="status" aria-live="polite">
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <strong className="small">Connecting to the Python NLP engine</strong>
          <span className="small num muted">
            {bytes(progress.loaded)}
            {progress.total ? ` of ${bytes(progress.total)}` : ''}
          </span>
        </div>
        <div className="meter" style={{ marginTop: 10 }}>
          <i style={{ width: `${frac * 100}%` }} />
        </div>
        {stages.length > 0 && (
          <ul className="stage-list">
            {stages.map(([name, s]) => (
              <li key={name} className="row tiny">
                <span className={`dot ${s.total && s.loaded >= s.total ? 'on' : 'wait'}`} aria-hidden="true" />
                <span className="grow mono">{name}</span>
                <span className="num faint">{bytes(s.loaded)}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}

export function Toast() {
  const { toast } = useStore();
  return (
    <div className="toast-region" aria-live="polite" role="status">
      {toast && (
        <div key={toast.key} className={`toast ${toast.tone}`}>
          {toast.tone === 'error' ? <Icon.warn size={16} /> : <Icon.check size={16} />}
          <span>{toast.message}</span>
        </div>
      )}
    </div>
  );
}

export function Footer() {
  return (
    <footer className="footer">
      <div className="footer-main">
        <div className="row" style={{ gap: 10 }}>
          <Logo size={22} />
          <span className="serif" style={{ fontSize: 18 }}>Qrux</span>
          <span className="faint small">the crux of every question</span>
        </div>
        <p className="small muted" style={{ marginTop: 10, maxWidth: '62ch' }}>
          Automated Educational Question Classification. A project for Natural Language Processing (23AD72), Department of Artificial
          Intelligence and Data Science, Ramaiah Institute of Technology, in support of UN Sustainable Development Goal 4, Quality Education.
        </p>
      </div>
      <dl className="credits">
        <div>
          <dt>Team</dt>
          <dd>Adit Bissa <span className="faint mono">1MS23AD006</span></dd>
          <dd>Prajyot Kotekar <span className="faint mono">1MS23AD043</span></dd>
          <dd>Varadaraj Borkar <span className="faint mono">1MS23AD062</span></dd>
        </div>
        <div>
          <dt>Supervised by</dt>
          <dd>Dr. Vaneeta M</dd>
        </div>
      </dl>
    </footer>
  );
}
