import { post, useAction, useData, type Overview, type Question, type RunRow, type Stored } from './api.ts';
import { useState } from './hooks.ts';
import { Button, count, Empty, go, Link, Meter, money, pretty, Section, State, when } from './ui.tsx';

export function QuestionCard({ question, onDone, bare = false }: { question: Question; onDone: () => void; bare?: boolean }) {
  const [note, setNote] = useState('');
  const [busy, act] = useAction();
  const answer = (choice: string) => act(async () => {
    await post(`/api/questions/${question.id}/answer`, { choice, ...(note.trim() ? { note: note.trim() } : {}) });
    onDone();
    // The run goes on now, and a short one is over in a moment.
    setTimeout(onDone, 800);
  });
  const label = (id: string) => ({ allow: 'Do it', deny: 'Don\'t do it' })[id] ?? `${id.slice(0, 1).toUpperCase()}${id.slice(1).replace(/[_-]/g, ' ')}`;
  return (
    <div class="panel ask stack">
      <div>
        <h3>{question.title}</h3>
        {!bare && (
          <p class="faint">
            <Link to={`/runs/${question.runId}`}>{question.workflow}</Link>, {when(question.createdAt)}
            {question.expiresAt ? `. The model decides ${when(question.expiresAt)}` : ''}
          </p>
        )}
      </div>
      {question.details && <p class="soft">{question.details}</p>}
      {question.tool && <pre class="box">{pretty(question.args)}</pre>}
      <input placeholder="Add a note, if you like" value={note} onInput={(event) => setNote((event.target as HTMLInputElement).value)} aria-label="Note" />
      <div class="row">
        {question.options.map((option, index) => (
          <Button key={option.id} kind={index === 0 ? 'main' : undefined} disabled={busy} title={option.description} onClick={() => void answer(option.id)}>{label(option.id)}</Button>
        ))}
        <Button disabled={busy} onClick={() => void answer('decide')}>Let the model decide</Button>
      </div>
    </div>
  );
}

export function RunItem({ run }: { run: RunRow }) {
  return (
    <Link to={`/runs/${run.id}`} class="item">
      <span class="title clip">{run.workflow}</span>
      <State status={run.status} />
      <span class="sub row between">
        <span class="clip grow">{run.error?.message ?? run.input ?? ''}</span>
        <span class="num faint">{when(run.createdAt)}{run.costUsd ? `, ${money(run.costUsd)}` : ''}</span>
      </span>
    </Link>
  );
}

function Start({ canBuild, canRun }: { canBuild: boolean; canRun: boolean }) {
  const { data } = useData<{ items: Stored[] }>('/api/definitions/workflow');
  const [target, setTarget] = useState('');
  const [text, setText] = useState('');
  const [busy, act] = useAction();
  if (!canRun || !data) return null;
  const chosen = target || (canBuild ? '+' : (data.items[0]?.name ?? ''));
  const building = chosen === '+';
  const start = () => act(async () => {
    const { run } = await post<{ run: { id: string } }>(building ? '/api/build' : '/api/runs', building ? { wish: text } : { workflow: chosen, input: asInput(text) });
    go(`/runs/${run.id}`);
  });
  return (
    <form class="panel stack" onSubmit={(event: Event) => { event.preventDefault(); void start(); }}>
      <label>
        What should happen?
        <textarea value={text} onInput={(event) => setText((event.target as HTMLTextAreaElement).value)} placeholder={building ? 'Every morning at 7, look up what is new about my projects and send me the three things that matter' : 'What the workflow should work on'} />
      </label>
      <div class="row">
        <select class="grow wide" aria-label="What to use" value={chosen} onChange={(event) => setTarget((event.target as HTMLSelectElement).value)}>
          {canBuild && <option value="+">Build a new workflow for it</option>}
          {data.items.map(({ name }) => <option value={name}>Run {name}</option>)}
        </select>
        <Button type="submit" kind="main" disabled={busy || (building && !text.trim())}>{building ? 'Build it' : 'Run it'}</Button>
      </div>
    </form>
  );
}

/** Text that is a JSON object or list goes in as data. */
export const asInput = (text: string): unknown => {
  if (!/^\s*[[{]/.test(text)) return text;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
};

export function Home({ overview, reload }: { overview: Overview; reload: () => void }) {
  const questions = useData<{ questions: Question[] }>('/api/questions', 5_000);
  const runs = useData<{ runs: RunRow[] }>('/api/runs?limit=8', 4_000);
  const [busy, act] = useAction();
  const { role } = overview.caller;
  const { today, halted, runs: totals } = overview;
  const open = questions.data?.questions ?? [];
  const working = totals.running + totals.queued;
  const headline = halted ? 'Everything is stopped' : open.length ? `${count(open.length, 'question')} for you` : working ? `${count(working, 'run')} under way` : 'All quiet';
  return (
    <div class="stack wide">
      <div class="row between">
        <h1>{headline}</h1>
        {role !== 'viewer' && (halted
          ? <Button kind="main" disabled={busy} onClick={() => void act(async () => { await post('/api/go-on'); reload(); }, 'Going on')}>Go on</Button>
          : <Button kind="stop" disabled={busy} onClick={() => void act(async () => { await post('/api/stop-all'); reload(); }, 'Everything is stopped')}>Stop everything</Button>)}
      </div>
      {halted && <p class="notice wait">Stopped by {halted.by}, {when(halted.at)}. Runs keep their place and go on from there.</p>}
      {open.length > 0 && <div class="stack">{open.map((question) => <QuestionCard key={question.id} question={question} onDone={() => { void questions.reload(); void runs.reload(); reload(); }} />)}</div>}
      <Start canBuild={role === 'admin'} canRun={role !== 'viewer'} />
      <dl class="figures">
        <div>
          <dt>Spent today</dt>
          <dd>{money(today.spentUsd)} {today.capUsd ? <small>of {money(today.capUsd)}</small> : <small>no cap</small>}</dd>
          {today.capUsd ? <Meter value={today.spentUsd} max={today.capUsd} label="Spent today" /> : null}
        </div>
        <div><dt>Working now</dt><dd>{totals.running}</dd></div>
        <div><dt>In line</dt><dd>{totals.queued}</dd></div>
        <div><dt>Failed lately</dt><dd>{totals.failed}</dd></div>
      </dl>
      {!overview.pricing && <p class="notice wait">Costs can't be counted yet, so the daily cap can't work. Set ANYGPT_PRICING_FILE to AnyGPT's price list.</p>}
      <Section title="Latest runs" side={<Link to="/runs">All runs</Link>}>
        <div class="panel flush list">
          {runs.data?.runs.map((run) => <RunItem key={run.id} run={run} />)}
          {runs.data?.runs.length === 0 && <Empty>Nothing has run yet. Say above what should happen, or <Link to="/connect">add something ready-made</Link>.</Empty>}
        </div>
      </Section>
    </div>
  );
}
