import { useState } from 'hono/jsx/dom';
import { api, get, post, useAction, useData, type Overview } from './api.ts';
import { Button, count, Empty, Link, Loading, Meter, money, Section, Sheet, Tag, Text, when } from './ui.tsx';

// --------------------------------------------------- how the engine changes itself

interface Fault { id: string; kind: 'repair' | 'improve' | 'wish'; title: string; evidence: string; count: number; lastAt: number; state: 'new' | 'working' | 'changed' | 'failed' | 'ignored'; runId?: string; note?: string }
interface Change { id: string; title: string; summary: string; commit: string; branch: string; files: Array<{ path: string; added: number; removed: number }>; proof: string[]; state: 'suggested' | 'trial' | 'active' | 'taken-back' | 'dropped'; note?: string; changedAt: number }
interface CareView { mode: 'off' | 'suggest' | 'auto'; today: { spentUsd: number; budgetUsd: number }; faults: Fault[]; changes: Change[]; current: { changeId: string } | null; trial: { changeId: string; counts: { trialGood: number; trialBad: number } } | null; canSwitch: boolean; sandbox: boolean }

export function Engine({ overview }: { overview: Overview }) {
  const { data, error, reload } = useData<CareView>('/api/care', 5_000);
  const [wish, setWish] = useState('');
  const [patch, setPatch] = useState<string>();
  const [busy, act] = useAction();
  if (!data) return <Loading error={error} />;
  const admin = overview.caller.role === 'admin';
  const change = (id: string, action: string, word: string) => act(async () => { await post(`/api/care/changes/${id}/${action}`); await reload(); }, word);
  const states: Record<Change['state'], [string, string]> = { suggested: ['Waits for you', 'wait'], trial: ['On trial', 'run'], active: ['In use', 'good'], 'taken-back': ['Taken back', ''], dropped: ['Dropped', ''] };
  const faults: Record<Fault['state'], [string, string]> = { new: ['Next up', 'wait'], working: ['Being fixed', 'run'], changed: ['Fixed', 'good'], failed: ['Not solved', 'bad'], ignored: ['Left alone', ''] };
  return (
    <div class="stack wide">
      <div class="stack">
        <div class="row between"><h1>The engine itself</h1><Tag tone={data.mode === 'off' ? '' : 'good'}>{{ off: 'Repairs are off', suggest: 'Suggests repairs', auto: 'Repairs itself' }[data.mode]}</Tag></div>
        <p class="soft">When the engine makes a mistake, it works out a fix on a copy of its own code, proves it with a test that fails on the old code, and tries it on a few runs before it takes it up. It can't change its own protection, limits or tests.</p>
        {data.mode === 'off' && <p class="notice">Set ORCH_CARE to "suggest" or "auto" to switch it on.</p>}
        {data.mode !== 'off' && !data.sandbox && <p class="notice wait">It only writes up what goes wrong, because there is no sandbox to try a fix in.</p>}
        {data.mode === 'auto' && !data.canSwitch && <p class="notice wait">It can't switch versions by itself, because the platform was started with "start". Use "supervise" instead.</p>}
        {data.mode !== 'off' && <div><p class="faint num">{money(data.today.spentUsd)} of {money(data.today.budgetUsd)} spent on repairs today</p><Meter value={data.today.spentUsd} max={data.today.budgetUsd} label="Spent on repairs today" /></div>}
      </div>
      {admin && data.mode !== 'off' && (
        <form class="panel stack" onSubmit={(event: Event) => { event.preventDefault(); void act(async () => { await post('/api/care/wishes', { text: wish }); setWish(''); await reload(); }, 'Noted'); }}>
          <label>What should the engine do better?<textarea value={wish} onInput={(event) => setWish((event.target as HTMLTextAreaElement).value)} /></label>
          <div><Button type="submit" kind="main" disabled={busy || !wish.trim()}>Ask for it</Button></div>
        </form>
      )}
      <Section title="Changes it made">
        <div class="panel flush list">
          {data.changes.map((each) => (
            <div class="item" key={each.id}>
              <span class="title">{each.title}</span><Tag tone={states[each.state][1]}>{states[each.state][0]}</Tag>
              <span class="sub">{when(each.changedAt)}. {count(each.files.length, 'file')}, {each.files.reduce((sum, file) => sum + file.added, 0)} lines added, {each.files.reduce((sum, file) => sum + file.removed, 0)} removed.{each.note ? ` ${each.note}` : ''}</span>
              {data.trial?.changeId === each.id && <span class="sub">{count(data.trial.counts.trialGood, 'good run')}, {data.trial.counts.trialBad} bad so far</span>}
              <details class="sub"><summary>What it did and how it proved it</summary><div class="stack"><Text>{each.summary}</Text><ul>{each.proof.map((line) => <li>{line}</li>)}</ul></div></details>
              <span class="sub row">
                <Button small onClick={() => void act(async () => setPatch((await get<{ patch: string }>(`/api/care/changes/${each.id}/patch`)).patch))}>Show the change</Button>
                {admin && (each.state === 'suggested' || each.state === 'taken-back') && <Button small kind="main" disabled={busy || !data.canSwitch} onClick={() => void change(each.id, 'take', 'It is on trial now')}>Try it out</Button>}
                {admin && each.state === 'suggested' && <Button small disabled={busy} onClick={() => void change(each.id, 'drop', 'Dropped')}>Drop it</Button>}
                {admin && (each.state === 'trial' || (each.state === 'active' && data.current?.changeId === each.id)) && <Button small kind="stop" disabled={busy} onClick={() => void change(each.id, 'undo', 'Going back')}>Undo</Button>}
              </span>
            </div>
          ))}
          {!data.changes.length && <Empty>It hasn't changed anything yet.</Empty>}
        </div>
      </Section>
      <Section title="What it noticed">
        <div class="panel flush list">
          {data.faults.map((fault) => (
            <div class="item" key={fault.id}>
              <span class="title">{fault.title}</span><Tag tone={faults[fault.state][1]}>{faults[fault.state][0]}</Tag>
              <span class="sub">{{ repair: 'A mistake', improve: 'Could be better', wish: 'You asked for it' }[fault.kind]}, seen {count(fault.count, 'time')}, last {when(fault.lastAt)}.{fault.note ? ` ${fault.note}` : ''} {fault.runId && <Link to={`/runs/${fault.runId}`}>Its run</Link>}</span>
              <details class="sub"><summary>Evidence</summary><pre class="box">{fault.evidence}</pre></details>
              {admin && ['new', 'failed'].includes(fault.state) && <span class="sub"><Button small disabled={busy} onClick={() => void act(async () => { await post(`/api/care/faults/${fault.id}/ignore`); await reload(); })}>Leave it</Button></span>}
            </div>
          ))}
          {!data.faults.length && <Empty>No mistakes so far.</Empty>}
        </div>
      </Section>
      {patch !== undefined && <Sheet title="The change" onClose={() => setPatch(undefined)}><pre class="box diff">{patch.split('\n').map((line) => <div class={/^\+(?!\+\+)/.test(line) ? 'add' : /^-(?!--)/.test(line) ? 'del' : ''}>{line || ' '}</div>)}</pre></Sheet>}
    </div>
  );
}

// ------------------------------------------------------------------- settings

export function Settings({ overview, reload, signOut }: { overview: Overview; reload: () => void; signOut: () => void }) {
  const admin = overview.caller.role === 'admin';
  return (
    <div class="stack wide">
      <div class="row between"><h1>Settings</h1><Button onClick={signOut}>Sign out</Button></div>
      <Cap overview={overview} admin={admin} reload={reload} />
      <Spending />
      {admin && <Access />}
      {admin && <Backups />}
      {admin && <Audit />}
      <p class="faint">Version {overview.version}. Signed in as {overview.caller.name}. The whole API is described at <a href="/api/openapi.json">openapi.json</a>. Code editors connect to <code>{location.origin}/mcp</code>, and apps that talk to a model can use <code>{location.origin}/v1</code>.</p>
    </div>
  );
}

function Cap({ overview, admin, reload }: { overview: Overview; admin: boolean; reload: () => void }) {
  const [value, setValue] = useState(overview.today.capUsd === null ? '' : String(overview.today.capUsd));
  const [busy, act] = useAction();
  return (
    <Section title="Daily spending cap">
      <form class="panel stack" onSubmit={(event: Event) => { event.preventDefault(); void act(async () => { await api('PUT', '/api/settings', { dailyUsd: value.trim() ? Number(value) : null }); reload(); }, 'Saved'); }}>
        <label>Dollars a day, for everything together<small>At the cap, runs pause and go on the next day or once you raise it. Days are counted in UTC. Leave it empty for no cap</small><input type="number" min="0.01" step="0.01" inputmode="decimal" disabled={!admin} value={value} onInput={(event) => setValue((event.target as HTMLInputElement).value)} /></label>
        {admin && <div><Button type="submit" kind="main" disabled={busy}>Save</Button></div>}
      </form>
    </Section>
  );
}

function Spending() {
  const { data } = useData<Array<{ day: string; total: number; by: Record<string, number> }>>('/api/spending?days=14');
  if (!data?.some((day) => day.total)) return null;
  const most = Math.max(...data.map((day) => day.total));
  const by = new Map<string, number>();
  for (const day of data) for (const [name, usd] of Object.entries(day.by)) by.set(name, (by.get(name) ?? 0) + usd);
  const top = (kind: string) => [...by].filter(([name]) => name.startsWith(`${kind}:`)).sort((a, b) => b[1] - a[1]).slice(0, 5);
  return (
    <Section title="Last two weeks">
      <div class="panel stack">
        <div class="waterfall">{data.map((day) => <div><span>{new Date(`${day.day}T12:00:00Z`).toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}</span><span class="track"><i style={`left:0;width:${(day.total / most) * 100}%`} /></span><span class="num faint">{money(day.total)}</span></div>)}</div>
        <div class="cards">{([['workflow', 'By workflow'], ['model', 'By model']] as const).map(([kind, title]) => <div><h3>{title}</h3>{top(kind).map(([name, usd]) => <p class="row between"><span class="clip grow">{name.slice(kind.length + 1)}</span><span class="num">{money(usd)}</span></p>)}</div>)}</div>
      </div>
    </Section>
  );
}

function Access() {
  const { data, reload } = useData<{ keys: Array<{ id: string; name: string; role: string; createdAt: number; lastUsedAt?: number }> }>('/api/keys');
  const [name, setName] = useState('');
  const [role, setRole] = useState('operator');
  const [made, setMade] = useState<string>();
  const [busy, act] = useAction();
  return (
    <Section title="Who can use it">
      <div class="panel flush list">
        {data?.keys.map((key) => <div class="item"><span class="title">{key.name}</span><span class="row"><Tag>{key.role}</Tag><Button small kind="stop" disabled={busy} onClick={() => { if (confirm(`Take access away from "${key.name}"?`)) void act(async () => { await api('DELETE', `/api/keys/${key.id}`); await reload(); }); }}>Remove</Button></span><span class="sub">Used {when(key.lastUsedAt)}</span></div>)}
      </div>
      <form class="panel row" onSubmit={(event: Event) => { event.preventDefault(); void act(async () => { const { key } = await post<{ key: string }>('/api/keys', { name, role }); setMade(key); setName(''); await reload(); }); }}>
        <input class="grow" required placeholder="Name of the person or app" aria-label="Name" value={name} onInput={(event) => setName((event.target as HTMLInputElement).value)} />
        <select style="width:auto" aria-label="Role" value={role} onChange={(event) => setRole((event.target as HTMLSelectElement).value)}><option value="viewer">Can look</option><option value="operator">Can run things</option><option value="admin">Can change everything</option></select>
        <Button type="submit" kind="main" disabled={busy}>Give access</Button>
      </form>
      {made && <Sheet title="The new key" onClose={() => setMade(undefined)}><p>Copy it now. It isn't shown again.</p><pre class="box">{made}</pre><Button kind="main" onClick={() => void navigator.clipboard.writeText(made)}>Copy</Button></Sheet>}
    </Section>
  );
}

function Backups() {
  const { data, reload } = useData<{ folder: string | null; keep: number; backups: Array<{ file: string; bytes: number; at: number }> }>('/api/backups');
  const [busy, act] = useAction();
  if (!data) return null;
  return (
    <Section title="Backups" side={data.folder ? <Button small disabled={busy} onClick={() => void act(async () => { await post('/api/backups'); await reload(); }, 'Backup written')}>Back up now</Button> : undefined}>
      {!data.folder ? <p class="notice wait">Backups are off. Set ORCH_BACKUP_DIR to a folder, best on another disk.</p> : (
        <div class="panel flush list">
          {data.backups.slice(0, 5).map((backup) => <div class="item"><span class="mono clip">{backup.file}</span><span class="faint num">{Math.ceil(backup.bytes / 1_024)} KB, {when(backup.at)}</span></div>)}
          {!data.backups.length && <Empty>The first one is written within the next minutes.</Empty>}
          <p class="item faint">One a day, the last {data.keep} are kept. To bring one back, run "restore" with its file on the server.</p>
        </div>
      )}
    </Section>
  );
}

function Audit() {
  const { data } = useData<{ entries: Array<{ id: string; at: number; actor: string; action: string; target: string }> }>('/api/audit');
  if (!data) return null;
  return (
    <Section title="Who did what">
      <div class="panel flush list">{data.entries.slice(0, 30).map((entry) => <div class="item"><span class="clip"><strong>{entry.actor}</strong> {entry.action} <span class="soft">{entry.target}</span></span><span class="faint">{when(entry.at)}</span></div>)}{!data.entries.length && <Empty>Nothing yet.</Empty>}</div>
    </Section>
  );
}
