import { complain, get, post, useAction, useData, type Overview, type Question, type Run, type RunEvent, type RunRow } from './api.ts';
import { Graph, type GraphData } from './graph.tsx';
import { QuestionCard, RunItem } from './home.tsx';
import { useCallback, useEffect, useRef, useState } from './hooks.ts';
import { Button, count, Empty, go, lasting, Link, Loading, money, pretty, Sheet, State, Tag, Text, when } from './ui.tsx';

export function Runs() {
  const [status, setStatus] = useState('');
  const [more, setMore] = useState<RunRow[]>([]);
  const path = `/api/runs?limit=40${status ? `&status=${status}` : ''}`;
  const { data, error } = useData<{ runs: RunRow[] }>(path, 4_000);
  const [busy, act] = useAction();
  useEffect(() => setMore([]), [status]);
  const first = data?.runs ?? [];
  const known = new Set(first.map((run) => run.id));
  const all = [...first, ...more.filter((run) => !known.has(run.id))];
  const choices = [['', 'All'], ['running,queued', 'Under way'], ['waiting', 'Needs you'], ['failed', 'Failed'], ['succeeded', 'Done']] as const;
  return (
    <div class="stack">
      <h1>Runs</h1>
      <div class="tabs" role="tablist">
        {choices.map(([value, label]) => <button role="tab" aria-selected={status === value ? 'true' : 'false'} onClick={() => setStatus(value)}>{label}</button>)}
      </div>
      {!data ? <Loading error={error} /> : (
        <div class="panel flush list">
          {all.map((run) => <RunItem key={run.id} run={run} />)}
          {!all.length && <Empty>No runs here.</Empty>}
        </div>
      )}
      {all.length >= 40 && <div class="row"><Button disabled={busy} onClick={() => void act(async () => { const next = await get<{ runs: RunRow[] }>(`${path}&before=${all.at(-1)!.id}`); setMore([...more, ...next.runs]); })}>Show older</Button></div>}
    </div>
  );
}

interface RunView {
  run: Run;
  questions: Question[];
  graph: GraphData;
  build?: { summary: string; items: Array<{ kind: string; spec: { name: string } }>; schedules: Array<{ name: string; cron: string; workflow: string }>; needs: Array<{ secret: string; why: string }> };
}

const OVER = ['succeeded', 'failed', 'cancelled'];

export function RunPage({ id, overview }: { id: string; overview: Overview }) {
  const view = useData<RunView>(`/api/runs/${id}`);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [live, setLive] = useState<Record<string, string>>({});
  const [tab, setTab] = useState<'story' | 'tools' | 'time' | 'input'>('story');
  const [branching, setBranching] = useState(false);
  const [busy, act] = useAction();
  const reload = useRef(view.reload);
  reload.current = view.reload;
  const status = view.data?.run.status;
  const listening = Boolean(status && !OVER.includes(status));

  useEffect(() => {
    setEvents([]);
    setLive({});
    get<{ events: RunEvent[] }>(`/api/runs/${id}/events?format=json`).then(({ events: past }) => setEvents((now) => merge(past, now)), complain);
  }, [id]);
  useEffect(() => {
    if (!listening) return;
    const source = new EventSource(`/api/runs/${id}/events`);
    const seen = (event: MessageEvent) => {
      if (!event.data) return;
      const item = JSON.parse(event.data as string) as RunEvent;
      if (item.type === 'delta') {
        const path = String(item.data.path);
        setLive((now) => ({ ...now, [path]: `${now[path] ?? ''}${String(item.data.text)}`.slice(-4_000) }));
        return;
      }
      setEvents((now) => merge(now, [item]));
      if (item.type === 'model.answered') setLive((now) => Object.fromEntries(Object.entries(now).filter(([path]) => path !== item.data.path)));
      if (/^(run|step|question|builder)\./.test(item.type)) setTimeout(() => void reload.current?.(), 120);
    };
    for (const type of ['delta', ...Object.keys(STORY)]) source.addEventListener(type, seen as EventListener);
    source.addEventListener('end', () => { source.close(); void reload.current?.(); });
    return () => source.close();
  }, [id, listening]);

  if (!view.data) return <Loading error={view.error} />;
  const { run, graph, questions, build } = view.data;
  const may = overview.caller.role !== 'viewer';
  const open = questions.filter((question) => !question.answer);
  const saved = events.find((event) => event.type === 'builder.saved');
  const again = (path: string, body: unknown = {}, word?: string) => act(async () => { await post(`/api/runs/${id}/${path}`, body); await view.reload(); }, word);

  return (
    <div class="stack wide">
      <div class="stack">
        <p class="faint"><Link to="/runs">Runs</Link></p>
        <div class="row between">
          <h1>{run.trigger === 'builder' ? 'Building a workflow' : run.workflow}</h1>
          <State status={run.status} />
        </div>
        <p class="soft num">
          Started by {run.createdBy}, {when(run.createdAt)}. {lasting(run.activeMs)} of work, {count(run.modelCalls, 'model call')}, {count(run.toolCalls, 'tool call')}, {money(run.costUsd)}.
          {run.parentRunId ? <> Branched from <Link to={`/runs/${run.parentRunId}`}>another run</Link>.</> : null}
        </p>
        {may && (
          <div class="row">
            {!OVER.includes(run.status) && <Button kind="stop" small disabled={busy} onClick={() => void again('cancel', {}, 'Cancelled')}>Cancel</Button>}
            {(run.status === 'failed' || run.status === 'cancelled') && <Button small disabled={busy} onClick={() => void again('retry')}>Go on from here</Button>}
            {OVER.includes(run.status) && run.trigger !== 'builder' && <Button small onClick={() => setBranching(true)}>Branch from a step</Button>}
            {run.status === 'succeeded' && !['builder', 'care', 'eval'].includes(run.trigger) && <Button small disabled={busy} onClick={() => void again('example', { set: `${run.workflow}-examples`.slice(0, 63) }, 'Kept as an example for tests')}>Keep as an example</Button>}
          </div>
        )}
      </div>
      {run.error && run.status !== 'succeeded' && <p class={`notice ${run.status === 'failed' ? 'bad' : 'wait'}`}>{run.error.message}</p>}
      {open.map((question) => <QuestionCard key={question.id} question={question} bare onDone={() => void view.reload()} />)}
      {build && (
        <section class="panel stack">
          <h2>{saved ? 'Saved and ready' : 'Ready to save'}</h2>
          <Text>{build.summary}</Text>
          <div class="row">{build.items.map(({ kind, spec }) => (saved ? <Link to={`/build/${kind}/${spec.name}`}><Tag tone="good">{kind} {spec.name}</Tag></Link> : <Tag>{kind} {spec.name}</Tag>))}{build.schedules.map((schedule) => <Tag>{schedule.name}: {schedule.cron}</Tag>)}</div>
          {build.needs.length > 0 && <p class="notice wait">It still needs {build.needs.map((need) => `${need.secret} (${need.why})`).join(', ')}. <Link to="/connect/keys">Add keys</Link></p>}
          {!saved && overview.caller.role === 'admin' && run.status === 'succeeded' && (
            <>
              <details><summary>Look at the definitions</summary><pre class="box">{pretty(build.items)}</pre></details>
              <div class="row"><Button kind="main" disabled={busy} onClick={() => void act(async () => { await post(`/api/build/${id}/save`); const { events: now } = await get<{ events: RunEvent[] }>(`/api/runs/${id}/events?format=json`); setEvents(now); }, 'Saved')}>Save it</Button></div>
            </>
          )}
        </section>
      )}
      {run.output && !build && <section class="panel"><Text>{run.output.data === undefined ? run.output.text : `\`\`\`\n${pretty(run.output.data)}\n\`\`\``}</Text></section>}
      <Graph graph={graph} states={stepStates(events)} />
      {Object.entries(live).map(([path, text]) => <section key={path} class="panel"><p class="faint">Writing now</p><div class="text">{text}</div></section>)}
      <div class="stack">
        <div class="tabs" role="tablist">
          {([['story', 'What happened'], ['tools', 'Tool calls'], ['time', 'Time'], ['input', 'Input']] as const).map(([value, label]) => <button role="tab" aria-selected={tab === value ? 'true' : 'false'} onClick={() => setTab(value)}>{label}</button>)}
        </div>
        {tab === 'story' && <Story events={events} />}
        {tab === 'tools' && <Tools id={id} live={listening} />}
        {tab === 'time' && <Waterfall id={id} live={listening} />}
        {tab === 'input' && <pre class="box">{pretty(run.input)}</pre>}
      </div>
      {branching && <Branch id={id} onClose={() => setBranching(false)} />}
    </div>
  );
}

const merge = (a: RunEvent[], b: RunEvent[]) => [...new Map([...a, ...b].filter((event) => event.id !== '-').map((event) => [event.id, event])).values()].sort((x, y) => Number(x.id.split('-')[0]) - Number(y.id.split('-')[0]) || Number(x.id.split('-')[1]) - Number(y.id.split('-')[1]));

function stepStates(events: RunEvent[]): Record<string, string> {
  const states: Record<string, string> = {};
  for (const event of events) {
    if (event.type === 'step.started' && event.node) states[event.node] = 'run';
    if (event.type === 'step.finished' && event.node) states[event.node] = 'good';
    if (event.type === 'step.waiting' && event.node) states[event.node] = 'wait';
    if (event.type === 'run.failed') for (const [id, state] of Object.entries(states)) if (state === 'run') states[id] = 'bad';
    if (event.type === 'run.cancelled') for (const [id, state] of Object.entries(states)) if (state === 'run') delete states[id];
  }
  return states;
}

type Line = { text: string; tone?: string; more?: unknown };
/** What each event means in plain words. */
const STORY: Record<string, (event: RunEvent) => Line | undefined> = {
  'run.started': () => ({ text: 'Started' }),
  'run.resumed': () => ({ text: 'Went on where it was' }),
  'run.paused': ({ data }) => ({ text: data.error?.message ?? 'Paused', tone: 'wait' }),
  'run.retrying': ({ data }) => ({ text: `Tries again ${when(data.again)}: ${data.error?.message ?? ''}`, tone: 'wait' }),
  'run.waiting': () => ({ text: 'Waits for an answer', tone: 'wait' }),
  'run.succeeded': () => ({ text: 'Done', tone: 'good' }),
  'run.failed': ({ data }) => ({ text: `Failed: ${data.error?.message ?? ''}`, tone: 'bad' }),
  'run.cancelled': () => ({ text: 'Cancelled', tone: 'bad' }),
  'step.started': ({ node }) => ({ text: `${node} started`, tone: 'run' }),
  'step.finished': ({ node, data }) => ({ text: `${node} finished`, tone: 'good', more: data.text }),
  'step.waiting': ({ node }) => ({ text: `${node} waits for an answer`, tone: 'wait' }),
  'question.answered': ({ data }) => ({ text: `${data.by} answered "${data.choice}"${data.note ? `: ${data.note}` : ''}`, tone: 'good' }),
  'model.answered': ({ data }) => ({ text: `${data.agent} ${data.tools?.length ? `uses ${data.tools.join(', ')}` : 'answered'} (${data.model})`, more: data.text || undefined }),
  'tool.started': () => undefined,
  'tool.finished': ({ data }) => ({ text: `${data.tool} ${data.ok ? 'worked' : 'failed'} in ${lasting(data.ms)}`, tone: data.ok ? undefined : 'bad', more: data.result }),
  'tool.unknown': ({ data }) => ({ text: `Nobody knows whether ${data.tool} went through before the restart`, tone: 'wait' }),
  'protection.stopped': ({ data }) => ({ text: `${data.tool} was held back: ${data.reason}`, tone: 'bad', more: data.args }),
  'board.post': ({ data }) => ({ text: `${data.from} wrote to ${data.to ?? 'everyone'}`, more: data.text }),
  decision: ({ data }) => ({ text: `The model ${data.allow ? 'allowed' : 'refused'} ${data.tool}: ${data.reason}`, tone: data.allow ? 'good' : 'bad', more: data.args }),
  choice: ({ data }) => ({ text: `Chose "${data.choice}": ${data.reason}`, tone: 'good' }),
  'checks.finished': ({ data }) => ({ text: data.passed ? 'The checks pass' : 'The checks fail', tone: data.passed ? 'good' : 'bad', more: data.report }),
  'relay.plan': ({ data }) => ({ text: `${data.by} made a plan`, more: data.plan }),
  'relay.back': ({ data }) => ({ text: `${data.by} gave the work back`, tone: 'wait', more: data.reason }),
  'context.summarised': ({ data }) => ({ text: `${data.agent} summed up a long conversation` }),
  'builder.saved': ({ data }) => ({ text: `Saved ${count(data.saved?.length ?? 0, 'definition')}`, tone: 'good' }),
  'builder.waits': ({ data }) => ({ text: `Not saved by itself, because it names addresses you didn't: ${[...(data.hosts ?? []), ...(data.loosens ?? [])].join(', ')}`, tone: 'wait' }),
  'notification.failed': ({ data }) => ({ text: `Nobody could be told: ${data.error}`, tone: 'bad' }),
};

function Story({ events }: { events: RunEvent[] }) {
  const lines = events.map((event): { event: RunEvent; line: Line | undefined } => ({ event, line: (STORY[event.type] ?? (({ type }: RunEvent): Line => ({ text: type.replace(/\./g, ' ') })))(event) })).filter(({ line }) => line);
  if (!lines.length) return <Empty>Nothing yet.</Empty>;
  return (
    <ol class="story">
      {lines.map(({ event, line }) => (
        <li key={event.id} class={line!.tone ?? ''}>
          <span class="text">{line!.text}</span>
          <time class="faint num">{new Date(event.at).toLocaleTimeString([], { timeStyle: 'medium' })}</time>
          {line!.more ? <details><summary>Show</summary><pre class="box">{pretty(line!.more)}</pre></details> : null}
        </li>
      ))}
    </ol>
  );
}

interface Call { key: string; tool: string; status: string; args: unknown; result?: string; error?: string; startedAt: number; finishedAt?: number; outside?: boolean }

function Tools({ id, live }: { id: string; live: boolean }) {
  const { data, error } = useData<{ calls: Call[] }>(`/api/runs/${id}/tools`, live ? 3_000 : 0);
  if (!data) return <Loading error={error} />;
  if (!data.calls.length) return <Empty>No tools were used.</Empty>;
  return (
    <div class="panel flush list">
      {data.calls.map((call) => (
        <details key={call.key} class="item">
          <summary class="row between"><span class="title mono">{call.tool}</span><span class="row">{call.outside && <Tag>outside text</Tag>}<Tag tone={{ succeeded: 'good', failed: 'bad' }[call.status] ?? 'run'}>{{ succeeded: 'Worked', failed: 'Failed' }[call.status] ?? 'Working'}</Tag></span></summary>
          <div class="stack" style="padding-top:10px"><pre class="box">{pretty(call.args)}</pre>{(call.error ?? call.result) && <pre class="box">{call.error ?? call.result}</pre>}</div>
        </details>
      ))}
    </div>
  );
}

interface Span { id: string; parent: string; name: string; startedAt: number; endedAt: number; attributes: Record<string, unknown>; error: string | null }

function Waterfall({ id, live }: { id: string; live: boolean }) {
  const { data, error } = useData<{ spans: Span[] }>(`/api/runs/${id}/trace`, live ? 4_000 : 0);
  if (!data) return <Loading error={error} />;
  const { spans } = data;
  if (!spans.length) return <Empty>Nothing was measured yet.</Empty>;
  const from = Math.min(...spans.map((span) => span.startedAt));
  const total = Math.max(1, Math.max(...spans.map((span) => span.endedAt)) - from);
  // Every step stands below the one it belongs to, in the order they started.
  const known = new Set(spans.map((span) => span.id));
  const under = new Map<string, Span[]>();
  for (const span of spans) under.set(known.has(span.parent) ? span.parent : '', [...(under.get(known.has(span.parent) ? span.parent : '') ?? []), span]);
  const inOrder = (parent: string, depth: number): Array<Span & { depth: number }> => (under.get(parent) ?? []).sort((a, b) => a.startedAt - b.startedAt).flatMap((span) => [{ ...span, depth }, ...inOrder(span.id, depth + 1)]);
  return (
    <div class="waterfall panel">
      {inOrder('', 0).slice(0, 400).map((span) => (
        <div key={span.id} title={span.error ?? pretty(span.attributes)}>
          <span class="clip" style={`padding-left:${Math.min(span.depth, 6) * 9}px`}>{span.name.replace(/^(invoke_agent|execute_tool|invoke_workflow) /, '')}</span>
          <span class="track"><i class={span.error ? 'bad' : span.name.startsWith('chat ') ? 'model' : ''} style={`left:${((span.startedAt - from) / total) * 100}%;width:${((span.endedAt - span.startedAt) / total) * 100}%`} /></span>
          <span class="num faint">{lasting(span.endedAt - span.startedAt)}</span>
        </div>
      ))}
    </div>
  );
}

function Branch({ id, onClose }: { id: string; onClose: () => void }) {
  const { data, error } = useData<{ steps: Array<{ checkpoint: string; at: string; done: string[]; next: string[] }> }>(`/api/runs/${id}/steps`);
  const [latest, setLatest] = useState(true);
  const [busy, act] = useAction();
  const fork = useCallback((checkpoint: string) => act(async () => {
    const { run } = await post<{ run: { id: string } }>(`/api/runs/${id}/fork`, { checkpoint, latest });
    onClose();
    go(`/runs/${run.id}`);
  }), [id, latest]);
  return (
    <Sheet title="Branch from a step" onClose={onClose}>
      <p class="soft">A new run takes over everything up to that step and does the rest again.</p>
      <label class="row"><input type="checkbox" checked={latest} onChange={(event) => setLatest((event.target as HTMLInputElement).checked)} /> Use the workflow as it is now</label>
      {!data ? <Loading error={error} /> : (
        <div class="panel flush list">
          {data.steps.map((step) => <button class="item" disabled={busy} onClick={() => void fork(step.checkpoint)}><span class="title">After {step.next.join(' and ')}</span><span class="faint">{when(step.at)}</span></button>)}
          {!data.steps.length && <Empty>There is no saved step to branch from.</Empty>}
        </div>
      )}
    </Sheet>
  );
}
