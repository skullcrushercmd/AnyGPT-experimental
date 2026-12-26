import { api, post, useAction, useData, type Overview, type Stored } from './api.ts';
import { useState } from './hooks.ts';
import { Button, count, Empty, go, lasting, Link, Loading, Meter, money, pretty, Sheet, Tag, when } from './ui.tsx';

const TABS = { ready: 'Ready-made', apis: 'APIs', monitors: 'Monitors', schedules: 'Schedules', hooks: 'Webhooks', keys: 'Keys' } as const;
export type ConnectTab = keyof typeof TABS;
export const isConnectTab = (value: string | undefined): value is ConnectTab => value !== undefined && value in TABS;

export function Connect({ tab, overview }: { tab: ConnectTab; overview: Overview }) {
  const admin = overview.caller.role === 'admin';
  return (
    <div class="stack">
      <h1>Connect</h1>
      <div class="tabs">{(Object.keys(TABS) as ConnectTab[]).filter((each) => each !== 'keys' || admin).map((each) => <Link to={`/connect${each === 'ready' ? '' : `/${each}`}`} current={each === tab}>{TABS[each]}</Link>)}</div>
      {{ ready: <Templates admin={admin} />, apis: <Apis admin={admin} />, monitors: <Monitors overview={overview} />, schedules: <Schedules admin={admin} />, hooks: <Hooks admin={admin} />, keys: <Keys /> }[tab]}
    </div>
  );
}

// ----------------------------------------------------------------- templates

interface Template { id: string; name: string; description: string; group: string; fields: Array<{ name: string; label: string; help: string; secret: boolean; optional?: boolean; example?: string }>; items: Array<{ kind: string; spec: { name: string } }> }
const GROUPS: Record<string, string> = { connect: 'Connect an app', code: 'Work on code', watch: 'Watch something', write: 'Find out and write' };

function Templates({ admin }: { admin: boolean }) {
  const { data, error } = useData<{ templates: Template[] }>('/api/templates');
  const [open, setOpen] = useState<Template>();
  if (!data) return <Loading error={error} />;
  return (
    <div class="stack wide">
      {Object.entries(GROUPS).map(([group, title]) => (
        <section class="stack" key={group}>
          <h2>{title}</h2>
          <div class="cards">
            {data.templates.filter((template) => template.group === group).map((template) => (
              <div class="panel" key={template.id}>
                <div><h3>{template.name}</h3><p class="soft">{template.description}</p></div>
                {admin && <div><Button small onClick={() => setOpen(template)}>Add</Button></div>}
              </div>
            ))}
          </div>
        </section>
      ))}
      {open && <AddTemplate template={open} onClose={() => setOpen(undefined)} />}
    </div>
  );
}

function AddTemplate({ template, onClose }: { template: Template; onClose: () => void }) {
  const [fields, setFields] = useState<Record<string, string>>({});
  const [added, setAdded] = useState<{ hook?: { url: string; next: string } }>();
  const [busy, act] = useAction();
  const main = template.items.filter(({ kind }) => kind === 'workflow').at(-1);
  if (added) {
    return (
      <Sheet title={`${template.name} is added`} onClose={onClose}>
        {added.hook && <><p>One step is left. {added.hook.next}</p><pre class="box">{added.hook.url}</pre></>}
        <Button kind="main" onClick={() => { onClose(); if (main) go(`/build/workflow/${main.spec.name}`); }}>{main ? 'Look at the workflow' : 'Done'}</Button>
      </Sheet>
    );
  }
  return (
    <Sheet title={`Add ${template.name}`} onClose={onClose}>
      <form class="stack" onSubmit={(event: Event) => { event.preventDefault(); void act(async () => setAdded(await post(`/api/templates/${template.id}`, { fields, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone }))); }}>
        <p class="soft">{template.description}</p>
        {template.fields.map((field) => (
          <label>
            {field.label}{field.optional ? ' (optional)' : ''}
            <small>{field.help}{field.secret ? '. Saved encrypted, and leave it empty if it is saved already' : ''}</small>
            <input type={field.secret ? 'password' : 'text'} autocomplete="off" placeholder={field.example} value={fields[field.name] ?? ''} onInput={(event) => setFields({ ...fields, [field.name]: (event.target as HTMLInputElement).value })} />
          </label>
        ))}
        <p class="faint">Adds {template.items.map(({ kind, spec }) => `the ${kind} "${spec.name}"`).join(', ')}.</p>
        <Button type="submit" kind="main" disabled={busy}>Add it</Button>
      </form>
    </Sheet>
  );
}

// ---------------------------------------------------------------------- APIs

interface Resource { name: string; label: string; inUse: number; waiting: number; lastMinute: number; today: { calls: number; costUsd: number }; month: { calls: number; costUsd: number }; latencyMs: number | null; health: 'good' | 'shaky' | 'resting'; restingUntil: number | null; lastError: string | null; lastCallAt: number | null; limits: Record<string, number | undefined> }

function Apis({ admin }: { admin: boolean }) {
  const { data, error, reload } = useData<{ resources: Resource[] }>('/api/resources', 3_000);
  const [adding, setAdding] = useState(false);
  const [, act] = useAction();
  if (!data) return <Loading error={error} />;
  return (
    <div class="stack">
      <div class="row between"><p class="soft grow wide">Every run shares these. The engine waits its turn, spreads the load, and rests what fails.</p>{admin && <Button kind="main" onClick={() => setAdding(true)}>Plug in an API</Button>}</div>
      <div class="cards">
        {data.resources.map((each) => {
          const uses: Array<[string, number, number]> = [];
          if (each.limits.concurrent) uses.push(['at once', each.inUse, each.limits.concurrent]);
          if (each.limits.perMinute) uses.push(['this minute', each.lastMinute, each.limits.perMinute]);
          if (each.limits.perDay) uses.push(['today', each.today.calls, each.limits.perDay]);
          if (each.limits.dailyUsd) uses.push(['spent today', each.today.costUsd, each.limits.dailyUsd]);
          return (
            <div class="panel" key={each.name}>
              <div class="stack">
                <div class="row between"><h3>{each.name.startsWith('api:') ? <Link to={`/build/api/${each.label}`}>{each.label}</Link> : each.label}</h3><Tag tone={{ good: 'good', shaky: 'wait', resting: 'bad' }[each.health]}>{{ good: 'Fine', shaky: 'Shaky', resting: 'Resting' }[each.health]}</Tag></div>
                {uses.map(([label, value, max]) => <div><p class="faint num">{label === 'spent today' ? `${money(value)} of ${money(max)}` : `${value} of ${max}`} {label}</p><Meter value={value} max={max} label={`${each.label} ${label}`} /></div>)}
                <p class="faint num">{count(each.today.calls, 'call')} today{each.today.costUsd ? `, ${money(each.today.costUsd)}` : ''}{each.latencyMs ? `, ${lasting(each.latencyMs)} each` : ''}{each.waiting ? `, ${each.waiting} waiting` : ''}</p>
                {each.lastError && each.health !== 'good' && <p class="notice bad">{each.lastError}</p>}
              </div>
              {each.health === 'resting' && <Button small onClick={() => void act(async () => { await post(`/api/resources/${encodeURIComponent(each.name)}/wake`); await reload(); })}>Try it again now</Button>}
            </div>
          );
        })}
      </div>
      {adding && <ImportApi onClose={() => { setAdding(false); void reload(); }} />}
    </div>
  );
}

function ImportApi({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState('');
  const [url, setUrl] = useState('');
  const [key, setKey] = useState('');
  const [seen, setSeen] = useState<{ api: { operations: Record<string, { method: string; path: string; description: string }> }; notes: string[] }>();
  const [busy, act] = useAction();
  const read = (save: boolean) => act(async () => {
    const secret = `${name.toUpperCase().replace(/-/g, '_')}_KEY`;
    if (save && key) await api('PUT', `/api/secrets/${secret}`, { value: key });
    const result = await post<NonNullable<typeof seen>>('/api/apis/import', { name, url, save, ...(key ? { headers: { authorization: `Bearer {{secrets.${secret}}}` } } : {}) });
    if (save) { onClose(); go(`/build/api/${name}`); } else setSeen(result);
  }, save ? 'Plugged in' : undefined);
  return (
    <Sheet title="Plug in an API" onClose={onClose}>
      <form class="stack" onSubmit={(event: Event) => { event.preventDefault(); void read(false); }}>
        <label>Name<small>Small letters, digits and dashes</small><input required pattern="[a-z][a-z0-9\-]*" value={name} onInput={(event) => setName((event.target as HTMLInputElement).value)} /></label>
        <label>Address of its OpenAPI file<input required type="url" value={url} onInput={(event) => setUrl((event.target as HTMLInputElement).value)} placeholder="https://api.example.com/openapi.json" /></label>
        <label>Key, if it needs one<small>Sent as "Authorization: Bearer". You can change that afterwards</small><input type="password" autocomplete="off" value={key} onInput={(event) => setKey((event.target as HTMLInputElement).value)} /></label>
        {seen ? (
          <>
            <p>{count(Object.keys(seen.api.operations).length, 'operation')} found.</p>
            {seen.notes.map((note) => <p class="notice wait">{note}</p>)}
            <pre class="box">{Object.entries(seen.api.operations).map(([id, operation]) => `${id}  ${operation.method} ${operation.path}`).join('\n')}</pre>
            <Button kind="main" disabled={busy} onClick={() => void read(true)}>Plug it in</Button>
          </>
        ) : <Button type="submit" kind="main" disabled={busy}>Read the file</Button>}
        <p class="faint">No such file? <Link to="/build/api/+">Write the API down yourself</Link>, or describe it on the first page.</p>
      </form>
    </Sheet>
  );
}

// ------------------------------------------------------------------- monitors

interface MonitorRow { name: string; spec: { enabled: boolean; description: string; on: string; every: number | string; source: { type: string; url?: string; tool?: string } }; next: number | null; state?: { lastCheckAt?: number; lastOk?: boolean; lastMessage?: string; latencyMs?: number; lastRunId?: string; lastResponseAt?: number; responses: number; recent: Array<{ at: number; ok: boolean; latencyMs: number; message?: string }> } }

function Monitors({ overview }: { overview: Overview }) {
  const { data, error, reload } = useData<{ monitors: MonitorRow[] }>('/api/monitors', 5_000);
  const [seen, setSeen] = useState<unknown>();
  const [busy, act] = useAction();
  if (!data) return <Loading error={error} />;
  return (
    <div class="stack">
      <div class="panel flush list">
        {data.monitors.map(({ name, spec, state, next }) => (
          <div class="item" key={name}>
            <span class="title"><Link to={`/build/monitor/${name}`}>{name}</Link></span>
            <Tag tone={!spec.enabled ? '' : state?.lastOk === false ? 'bad' : state ? 'good' : ''}>{!spec.enabled ? 'Off' : state?.lastOk === false ? 'Trouble' : state ? 'Fine' : 'Starting'}</Tag>
            <span class="sub clip">{spec.source.url ?? spec.source.tool}</span>
            <span class="sub row between">
              <span class="checks" aria-hidden="true">{(state?.recent ?? []).slice(-30).map((each) => <i class={each.ok ? '' : 'bad'} title={each.message ?? lasting(each.latencyMs)} />)}</span>
              <span class="faint num">{state?.lastCheckAt ? `Looked ${when(state.lastCheckAt)}` : ''}{state?.latencyMs !== undefined ? `, ${lasting(state.latencyMs)}` : ''}{next && spec.enabled ? `, again ${when(next)}` : ''}</span>
            </span>
            {state?.lastMessage && <span class="sub">{state.lastMessage}</span>}
            <span class="sub row">
              {overview.caller.role !== 'viewer' && <Button small disabled={busy} onClick={() => void act(async () => { setSeen(await post(`/api/monitors/${name}/check`, { dryRun: true })); await reload(); })}>Look now</Button>}
              {state?.lastRunId && <Link to={`/runs/${state.lastRunId}`}>Last response, {when(state.lastResponseAt)}</Link>}
            </span>
          </div>
        ))}
        {!data.monitors.length && <Empty>Nothing is watched yet. <Link to="/connect">Add a ready-made monitor</Link> or <Link to="/build/monitor/+">write one</Link>.</Empty>}
      </div>
      {seen !== undefined && <Sheet title="What it sees now" onClose={() => setSeen(undefined)}><pre class="box">{pretty(seen)}</pre></Sheet>}
    </div>
  );
}

// ------------------------------------------------------------------ schedules

interface Schedule { id: string; name: string; workflow: string; cron: string; timezone: string; input: unknown; enabled: boolean; skipIfRunning: boolean; lastRunId?: string; lastError?: string; next: number | null }

function Schedules({ admin }: { admin: boolean }) {
  const { data, error, reload } = useData<{ schedules: Schedule[] }>('/api/schedules', 10_000);
  const [editing, setEditing] = useState<Partial<Schedule>>();
  const [busy, act] = useAction();
  const flows = useData<{ items: Stored[] }>('/api/definitions/workflow');
  if (!data) return <Loading error={error} />;
  const body = (each: Partial<Schedule>) => ({ name: each.name, workflow: each.workflow, cron: each.cron, timezone: each.timezone, input: each.input ?? '', enabled: each.enabled ?? true, skipIfRunning: each.skipIfRunning ?? true });
  const set = (change: Partial<Schedule>) => setEditing({ ...editing, ...change });
  return (
    <div class="stack">
      {admin && <div><Button kind="main" onClick={() => setEditing({ name: '', workflow: flows.data?.items[0]?.name ?? '', cron: '0 7 * * *', timezone: Intl.DateTimeFormat().resolvedOptions().timeZone, input: '' })}>New schedule</Button></div>}
      <div class="panel flush list">
        {data.schedules.map((each) => (
          <div class="item" key={each.id}>
            <span class="title">{each.name}</span>
            <Tag tone={each.enabled ? 'good' : ''}>{each.enabled ? when(each.next) : 'Off'}</Tag>
            <span class="sub">Runs <Link to={`/build/workflow/${each.workflow}`}>{each.workflow}</Link> at <span class="mono">{each.cron}</span>, {each.timezone}{each.lastRunId ? <>. <Link to={`/runs/${each.lastRunId}`}>Last run</Link></> : null}</span>
            {each.lastError && <span class="sub notice bad">{each.lastError}</span>}
            {admin && <span class="sub row"><Button small onClick={() => setEditing(each)}>Edit</Button><Button small disabled={busy} onClick={() => void act(async () => { await api('PUT', `/api/schedules/${each.id}`, body({ ...each, enabled: !each.enabled })); await reload(); })}>{each.enabled ? 'Switch off' : 'Switch on'}</Button><Button small kind="stop" disabled={busy} onClick={() => { if (confirm(`Remove "${each.name}"?`)) void act(async () => { await api('DELETE', `/api/schedules/${each.id}`); await reload(); }); }}>Remove</Button></span>}
          </div>
        ))}
        {!data.schedules.length && <Empty>Nothing runs at set times yet.</Empty>}
      </div>
      {editing && (
        <Sheet title={editing.id ? 'Schedule' : 'New schedule'} onClose={() => setEditing(undefined)}>
          <label>Name<input value={editing.name} onInput={(event) => set({ name: (event.target as HTMLInputElement).value })} /></label>
          <label>Workflow<select value={editing.workflow} onChange={(event) => set({ workflow: (event.target as HTMLSelectElement).value })}>{flows.data?.items.map(({ name }) => <option value={name}>{name}</option>)}</select></label>
          <label>When<small>Minute, hour, day, month, weekday. "0 7 * * 1-5" is every working day at 7</small><input class="mono" value={editing.cron} onInput={(event) => set({ cron: (event.target as HTMLInputElement).value })} /></label>
          <label>Time zone<input value={editing.timezone} onInput={(event) => set({ timezone: (event.target as HTMLInputElement).value })} /></label>
          <label>Input<textarea value={pretty(editing.input ?? '')} onInput={(event) => set({ input: (event.target as HTMLTextAreaElement).value })} /></label>
          <Button kind="main" disabled={busy} onClick={() => void act(async () => { await api(editing.id ? 'PUT' : 'POST', `/api/schedules${editing.id ? `/${editing.id}` : ''}`, body(editing)); setEditing(undefined); await reload(); }, 'Saved')}>Save</Button>
        </Sheet>
      )}
    </div>
  );
}

// ------------------------------------------------------------------- webhooks

interface Hook { id: string; name: string; workflow: string; verify: string; enabled: boolean; input: string }

function Hooks({ admin }: { admin: boolean }) {
  const { data, error, reload } = useData<{ hooks: Hook[] }>('/api/hooks');
  const flows = useData<{ items: Stored[] }>('/api/definitions/workflow');
  const [draft, setDraft] = useState<{ name: string; workflow: string; verify: string; secret: string; input: string }>();
  const [busy, act] = useAction();
  if (!data) return <Loading error={error} />;
  return (
    <div class="stack">
      {admin && <div><Button kind="main" onClick={() => setDraft({ name: '', workflow: flows.data?.items[0]?.name ?? '', verify: 'token', secret: [...crypto.getRandomValues(new Uint8Array(20))].map((byte) => byte.toString(16).padStart(2, '0')).join(''), input: '{{body | json}}' })}>New webhook</Button></div>}
      <div class="panel flush list">
        {data.hooks.map((hook) => (
          <div class="item" key={hook.id}>
            <span class="title">{hook.name}</span><Tag>{hook.verify}</Tag>
            <span class="sub">Starts <Link to={`/build/workflow/${hook.workflow}`}>{hook.workflow}</Link></span>
            <span class="sub"><code>{location.origin}/hooks/{hook.id}</code></span>
            {admin && <span class="sub"><Button small kind="stop" disabled={busy} onClick={() => { if (confirm(`Remove "${hook.name}"?`)) void act(async () => { await api('DELETE', `/api/hooks/${hook.id}`); await reload(); }); }}>Remove</Button></span>}
          </div>
        ))}
        {!data.hooks.length && <Empty>No app can start a workflow yet.</Empty>}
      </div>
      {draft && (
        <Sheet title="New webhook" onClose={() => setDraft(undefined)}>
          <label>Name<input value={draft.name} onInput={(event) => setDraft({ ...draft, name: (event.target as HTMLInputElement).value })} /></label>
          <label>Workflow to start<select value={draft.workflow} onChange={(event) => setDraft({ ...draft, workflow: (event.target as HTMLSelectElement).value })}>{flows.data?.items.map(({ name }) => <option value={name}>{name}</option>)}</select></label>
          <label>How the app proves who it is<select value={draft.verify} onChange={(event) => setDraft({ ...draft, verify: (event.target as HTMLSelectElement).value })}><option value="token">A token it sends along</option><option value="github">GitHub's signature</option><option value="slack">Slack's signature</option><option value="discord">Discord's signature</option></select></label>
          <label>Secret<small>Give the same one to the app. It isn't shown again</small><input class="mono" value={draft.secret} onInput={(event) => setDraft({ ...draft, secret: (event.target as HTMLInputElement).value })} /></label>
          <label>Input for the workflow<small>Reads body, query and event</small><textarea class="mono" value={draft.input} onInput={(event) => setDraft({ ...draft, input: (event.target as HTMLTextAreaElement).value })} /></label>
          <Button kind="main" disabled={busy} onClick={() => void act(async () => { await post('/api/hooks', draft); setDraft(undefined); await reload(); }, 'Added')}>Add it</Button>
        </Sheet>
      )}
    </div>
  );
}

// ----------------------------------------------------------------------- keys

function Keys() {
  const { data, error, reload } = useData<{ secrets: Array<{ name: string; updatedAt: number }> }>('/api/secrets');
  const [name, setName] = useState('');
  const [value, setValue] = useState('');
  const [busy, act] = useAction();
  if (!data) return <Loading error={error} />;
  return (
    <div class="stack">
      <p class="soft">Saved encrypted, and never shown again. No model ever sees them, and a call that would give one away is stopped.</p>
      <div class="panel flush list">
        {data.secrets.map((each) => <div class="item"><span class="title mono">{each.name}</span><span class="row"><span class="faint">{when(each.updatedAt)}</span><Button small kind="stop" disabled={busy} onClick={() => { if (confirm(`Remove ${each.name}? What uses it stops working.`)) void act(async () => { await api('DELETE', `/api/secrets/${each.name}`); await reload(); }); }}>Remove</Button></span></div>)}
        {!data.secrets.length && <Empty>No keys yet.</Empty>}
      </div>
      <form class="panel stack" onSubmit={(event: Event) => { event.preventDefault(); void act(async () => { await api('PUT', `/api/secrets/${name}`, { value }); setName(''); setValue(''); await reload(); }, 'Saved'); }}>
        <label>Name<small>Capital letters and underscores. Definitions use it as {'{{secrets.NAME}}'}</small><input class="mono" required pattern="[A-Z][A-Z0-9_]*" value={name} onInput={(event) => setName((event.target as HTMLInputElement).value.toUpperCase())} /></label>
        <label>Value<input required type="password" autocomplete="off" value={value} onInput={(event) => setValue((event.target as HTMLInputElement).value)} /></label>
        <div><Button type="submit" kind="main" disabled={busy}>Save key</Button></div>
      </form>
    </div>
  );
}
