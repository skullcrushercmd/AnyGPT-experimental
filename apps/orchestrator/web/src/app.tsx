import { render } from 'hono/jsx/dom';
import { api, KINDS, onSignedOut, onToast, useAction, useData, type Kind, type Overview } from './api.ts';
import { Build, Definition, Tests } from './build.tsx';
import { Connect, isConnectTab } from './connect.tsx';
import { Home } from './home.tsx';
import { useEffect, useState } from './hooks.ts';
import { Engine, Settings } from './more.tsx';
import { RunPage, Runs } from './runs.tsx';
import { Button, Empty, Link, Loading } from './ui.tsx';

const ICONS = {
  home: 'M3 11.5 12 4l9 7.5M5.5 10v9h13v-9',
  runs: 'M5 6h14M5 12h14M5 18h9',
  build: 'M5 5h5v5H5zM14 14h5v5h-5zM10 7.5h4a2.5 2.5 0 0 1 2.5 2.5v4',
  connect: 'M9 7V3M15 7V3M6.5 7h11v4a5.5 5.5 0 0 1-11 0zM12 16.5V21',
  engine: 'M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7ZM12 3v2.5M12 18.5V21M3 12h2.5M18.5 12H21M5.6 5.6l1.8 1.8M16.6 16.6l1.8 1.8M18.4 5.6l-1.8 1.8M7.4 16.6l-1.8 1.8',
};
const Icon = ({ path }: { path: string }) => <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d={path} /></svg>;

function usePath(): string[] {
  const [path, setPath] = useState(location.pathname);
  useEffect(() => {
    const changed = () => setPath(location.pathname);
    addEventListener('popstate', changed);
    return () => removeEventListener('popstate', changed);
  }, []);
  return path.split('/').filter(Boolean).map(decodeURIComponent);
}

function SignIn({ onDone }: { onDone: () => void }) {
  const [key, setKey] = useState('');
  const [busy, act] = useAction();
  return (
    <main class="login">
      <form onSubmit={(event: Event) => { event.preventDefault(); void act(async () => { await api('POST', '/api/session', { key }); onDone(); }); }}>
        <img src="/icon.svg" width="44" height="44" alt="" />
        <h1>Orchestrator</h1>
        <label>Your key<small>It was shown once when the platform first started, or an admin gave it to you</small><input type="password" autocomplete="current-password" autofocus value={key} onInput={(event) => setKey((event.target as HTMLInputElement).value)} /></label>
        <Button type="submit" kind="main" disabled={busy || !key}>Sign in</Button>
      </form>
    </main>
  );
}

function Toasts() {
  const [toast, setToast] = useState<{ text: string; bad: boolean }>();
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    onToast((next) => {
      setToast(next);
      clearTimeout(timer);
      timer = setTimeout(() => setToast(undefined), next?.bad ? 7_000 : 2_500);
    });
  }, []);
  return toast ? <div class={`toast ${toast.bad ? 'bad' : ''}`} role={toast.bad ? 'alert' : 'status'}>{toast.text}</div> : null;
}

function App() {
  const path = usePath();
  const [signedIn, setSignedIn] = useState<boolean | undefined>();
  const { data: overview, error, reload } = useData<Overview>(signedIn === false ? null : '/api/overview', 4_000);
  useEffect(() => onSignedOut(() => setSignedIn(false)), []);
  if (signedIn === false) return <><SignIn onDone={() => setSignedIn(undefined)} /><Toasts /></>;
  if (!overview) return <Loading error={error} />;
  const [section = 'home', second, third] = path;
  const signOut = () => void api('DELETE', '/api/session').finally(() => setSignedIn(false));
  const links: Array<[string, string, keyof typeof ICONS, string]> = [['/', 'Home', 'home', 'home'], ['/runs', 'Runs', 'runs', 'runs'], ['/build', 'Build', 'build', 'build'], ['/connect', 'Connect', 'connect', 'connect'], ['/engine', 'Engine', 'engine', 'engine']];
  return (
    <div class="shell">
      <main class="main">{page()}</main>
      <nav class="nav" aria-label="Main">
        <div class="brand"><img src="/icon.svg" alt="" />Orchestrator</div>
        {links.map(([to, label, icon, name]) => (
          <Link to={to} current={section === name || (name === 'engine' && section === 'settings')}>
            <Icon path={ICONS[icon]} />
            {label}
            {name === 'home' && overview.questions > 0 && <span class="dot" aria-label={`${overview.questions} questions`}>{overview.questions}</span>}
          </Link>
        ))}
      </nav>
      <Toasts />
    </div>
  );

  function page() {
    const now = overview!;
    switch (section) {
      case 'home':
        return <Home overview={now} reload={() => void reload()} />;
      case 'runs':
        return second ? <RunPage key={second} id={second} overview={now} /> : <Runs />;
      case 'build': {
        if (second === 'tests') return <Tests overview={now} />;
        const kind = (second && second in KINDS ? second : 'workflow') as Kind;
        return third ? <Definition key={`${kind}/${third}`} kind={kind} name={third} overview={now} /> : <Build key={kind} kind={kind} overview={now} />;
      }
      case 'connect':
        return <Connect tab={isConnectTab(second) ? second : 'ready'} overview={now} />;
      case 'engine':
      case 'settings':
        return (
          <div class="stack">
            <div class="row between"><h1>{section === 'engine' ? 'Engine' : 'Settings'}</h1>{section === 'settings' && <Button onClick={signOut}>Sign out</Button>}</div>
            <div class="tabs"><Link to="/engine" current={section === 'engine'}>Repairs</Link><Link to="/settings" current={section === 'settings'}>Settings</Link></div>
            {section === 'engine' ? <Engine overview={now} /> : <Settings overview={now} reload={() => void reload()} />}
          </div>
        );
      default:
        return <Empty>There is nothing here. <Link to="/">Go to the first page</Link></Empty>;
    }
  }
}

render(<App />, document.getElementById('app')!);
