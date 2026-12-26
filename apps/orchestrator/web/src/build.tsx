import { useEffect, useState } from 'hono/jsx/dom';
import { api, KINDS, post, useAction, useData, type Kind, type Overview, type Stored } from './api.ts';
import { asInput } from './home.tsx';
import { Graph, type GraphData } from './graph.tsx';
import { Button, count, Empty, go, Link, Loading, money, pretty, Sheet, Tag, when } from './ui.tsx';

const BLANK: Record<Kind, object> = {
  workflow: { name: 'my-workflow', description: '', pattern: { type: 'single', agent: 'helper' } },
  agent: { name: 'helper', description: '', instructions: 'What it does, how, and what good work looks like.', tools: ['web.search', 'web.fetch'] },
  skill: { name: 'my-skill', description: 'When this helps', guidance: ['Do this'], match: ['a word that shows it fits'] },
  api: { name: 'my-api', description: '', baseUrl: 'https://api.example.com', headers: { authorization: 'Bearer {{secrets.MY_API_KEY}}' }, operations: { list: { description: 'What it gives back', path: '/things', parameters: { type: 'object', properties: {} } } }, limits: { perMinute: 60 } },
  ability: { name: 'my-ability', description: 'What several tools can do', parameters: { type: 'object', properties: {} }, providers: [{ tool: 'api:my-api/list' }] },
  'mcp-server': { name: 'my-server', description: '', transport: { type: 'http', url: 'https://example.com/mcp' } },
  monitor: { name: 'my-monitor', description: '', source: { type: 'http', url: 'https://example.com' }, every: 60, on: 'failure', respond: { workflow: 'my-workflow' } },
};

export function Build({ kind, overview }: { kind: Kind; overview: Overview }) {
  const { data, error } = useData<{ items: Stored[] }>(`/api/definitions/${kind}`);
  const tests = useData<{ sets: Array<{ name: string }> }>('/api/evals');
  return (
    <div class="stack">
      <div class="row between">
        <h1>Build</h1>
        {overview.caller.role === 'admin' && <Button kind="main" onClick={() => go(`/build/${kind}/+`)}>New {KINDS[kind].toLowerCase().replace(/ies$/, 'y').replace(/s$/, '').replace('api', 'API').replace('mcp', 'MCP')}</Button>}
      </div>
      <div class="tabs">
        {(Object.keys(KINDS) as Kind[]).map((each) => <Link to={`/build/${each}`} current={each === kind}>{KINDS[each]}</Link>)}
        <Link to="/build/tests">Tests{tests.data?.sets.length ? ` (${tests.data.sets.length})` : ''}</Link>
      </div>
      {!data ? <Loading error={error} /> : (
        <div class="panel flush list">
          {data.items.map((item) => (
            <Link key={item.name} to={`/build/${kind}/${item.name}`} class="item">
              <span class="title clip">{item.name}</span>
              <span class="faint">{when(item.updatedAt)}</span>
              {item.spec.description && <span class="sub">{item.spec.description}</span>}
            </Link>
          ))}
          {!data.items.length && <Empty>None yet. Describe what you want on the <Link to="/">first page</Link>, <Link to="/connect">add something ready-made</Link>, or write one yourself.</Empty>}
        </div>
      )}
    </div>
  );
}

export function Definition({ kind, name, overview }: { kind: Kind; name: string; overview: Overview }) {
  const fresh = name === '+';
  const saved = useData<Stored>(fresh ? null : `/api/definitions/${kind}/${name}`);
  const [text, setText] = useState(fresh ? pretty(BLANK[kind]) : '');
  const [problems, setProblems] = useState<Array<{ at: string; message: string }>>([]);
  const [sheet, setSheet] = useState<'run' | 'versions' | 'guide' | ''>('');
  const [busy, act] = useAction();
  const may = overview.caller.role === 'admin';
  const original = saved.data ? pretty(saved.data.spec) : '';
  useEffect(() => { if (saved.data) setText(pretty(saved.data.spec)); }, [saved.data?.version, name]);

  let spec: Record<string, any> | undefined;
  let broken = '';
  try {
    spec = JSON.parse(text || '{}') as Record<string, any>;
  } catch (error) {
    broken = (error as Error).message;
  }
  useEffect(() => {
    if (!spec || !text || text === original) return setProblems([]);
    const timer = setTimeout(() => void post<{ problems: typeof problems }>(`/api/definitions/${kind}/check`, { spec }).then(({ problems: found }) => setProblems(found), () => undefined), 500);
    return () => clearTimeout(timer);
  }, [text, original]);

  if (!fresh && !saved.data) return <Loading error={saved.error} />;
  const changed = fresh || text !== original;
  const save = () => act(async () => {
    const target = String(spec!.name);
    await api('PUT', `/api/definitions/${kind}/${target}`, { spec, ...(saved.data && target === name ? { expectedVersion: saved.data.version } : {}) });
    if (target === name) await saved.reload();
    else go(`/build/${kind}/${target}`, true);
  }, 'Saved');
  return (
    <div class="stack">
      <p class="faint"><Link to={`/build/${kind}`}>{KINDS[kind]}</Link></p>
      <div class="row between">
        <h1>{fresh ? `New ${kind}` : name}</h1>
        <div class="row">
          {saved.data && <Button small onClick={() => setSheet('versions')}>Version {saved.data.version}</Button>}
          {(kind === 'workflow' || kind === 'agent') && !fresh && overview.caller.role !== 'viewer' && <Button small kind="main" onClick={() => setSheet('run')}>Run</Button>}
        </div>
      </div>
      {spec?.pattern?.type === 'graph' && spec.pattern.nodes && <Graph graph={{ nodes: Object.entries(spec.pattern.nodes as Record<string, any>).map(([id, node]) => ({ id, type: node.type, label: node.label ?? id, agent: node.agent, tool: node.tool })), edges: (spec.pattern.edges ?? []) as GraphData['edges'] }} states={{}} />}
      <textarea class="code" spellcheck={false} readOnly={!may} value={text} aria-label="Definition" onInput={(event) => setText((event.target as HTMLTextAreaElement).value)} />
      {broken && <p class="notice bad">{broken}</p>}
      {problems.map((problem) => <p class="notice bad"><strong>{problem.at}</strong> {problem.message}</p>)}
      <div class="row between">
        <div class="row">
          {may && <Button kind="main" disabled={busy || !changed || !spec || problems.length > 0} onClick={() => void save()}>Save</Button>}
          <Button onClick={() => setSheet('guide')}>How to write this</Button>
        </div>
        {may && !fresh && <Button kind="stop" disabled={busy} onClick={() => { if (confirm(`Remove "${name}"?`)) void act(async () => { await api('DELETE', `/api/definitions/${kind}/${name}`); go(`/build/${kind}`); }, 'Removed'); }}>Remove</Button>}
      </div>
      {sheet === 'run' && <RunSheet kind={kind} name={name} onClose={() => setSheet('')} />}
      {sheet === 'versions' && <Versions kind={kind} name={name} onPick={(old) => { setText(pretty(old)); setSheet(''); }} onClose={() => setSheet('')} />}
      {sheet === 'guide' && <Guide onClose={() => setSheet('')} />}
    </div>
  );
}

function RunSheet({ kind, name, onClose }: { kind: Kind; name: string; onClose: () => void }) {
  const [input, setInput] = useState('');
  const [busy, act] = useAction();
  return (
    <Sheet title={`Run ${name}`} onClose={onClose}>
      <label>Input<small>Plain text, or JSON when the workflow reads single parts</small><textarea value={input} onInput={(event) => setInput((event.target as HTMLTextAreaElement).value)} /></label>
      <Button kind="main" disabled={busy} onClick={() => void act(async () => { const { run } = await post<{ run: { id: string } }>('/api/runs', { [kind]: name, input: asInput(input) }); onClose(); go(`/runs/${run.id}`); })}>Run it</Button>
    </Sheet>
  );
}

function Versions({ kind, name, onPick, onClose }: { kind: Kind; name: string; onPick: (spec: unknown) => void; onClose: () => void }) {
  const { data, error } = useData<{ versions: Array<{ version: number; spec: unknown; createdBy: string; createdAt: string }> }>(`/api/definitions/${kind}/${name}/versions`);
  return (
    <Sheet title="Earlier versions" onClose={onClose}>
      {!data ? <Loading error={error} /> : <div class="panel flush list">{data.versions.map((each) => <button class="item" onClick={() => onPick(each.spec)}><span class="title">Version {each.version}</span><span class="faint">{each.createdBy}, {when(each.createdAt)}</span></button>)}</div>}
      <p class="faint">Picking one puts it in the editor. It counts once you save it.</p>
    </Sheet>
  );
}

function Guide({ onClose }: { onClose: () => void }) {
  const { data, error } = useData<{ guide: string }>('/api/guide');
  return <Sheet title="How definitions look" onClose={onClose}>{data ? <pre class="box">{data.guide}</pre> : <Loading error={error} />}</Sheet>;
}

// ---------------------------------------------------------------------- tests

interface EvalSet { name: string; workflow?: string; agent?: string; passRate: number; cases: Array<{ id: string; input: unknown; checks: unknown[] }> }
interface EvalRun { id: string; set: string; model: string | null; status: 'running' | 'finished'; passed: boolean | null; passRate: number | null; costUsd: number; createdAt: number; results: Array<{ caseId: string; runId: string; passed: boolean | null; checks: Array<{ passed: boolean; detail: string }> }> }

export function Tests({ overview }: { overview: Overview }) {
  const { data, error, reload } = useData<{ sets: EvalSet[]; runs: EvalRun[] }>('/api/evals', 3_000);
  const models = useData<{ choices: Array<{ agent: string; state: string; order: string[]; dropped: string[]; results: Record<string, { passed: boolean | null; passRate: number | null; costUsd: number }> }> }>('/api/models');
  const [editing, setEditing] = useState<string | undefined>();
  const [busy, act] = useAction();
  const may = overview.caller.role;
  const start = async () => setEditing(pretty({ name: 'my-tests', agent: 'helper', passRate: 1, cases: [{ id: 'first', input: 'What to ask', checks: [{ type: 'contains', value: 'a word that has to be in the answer' }, { type: 'judge', value: 'What a good answer does', minScore: 7 }] }] }));
  return (
    <div class="stack">
      <div class="row between"><h1>Tests</h1>{may === 'admin' && <Button kind="main" onClick={() => void start()}>New test set</Button>}</div>
      <div class="tabs">{(Object.keys(KINDS) as Kind[]).map((each) => <Link to={`/build/${each}`}>{KINDS[each]}</Link>)}<Link to="/build/tests" current>Tests</Link></div>
      <p class="soft">Test sets show whether something still works after a change. An agent whose model is "auto" also uses them to find the cheapest model that passes.</p>
      {!data ? <Loading error={error} /> : (
        <div class="panel flush list">
          {data.sets.map((set) => {
            const last = data.runs.find((run) => run.set === set.name);
            return (
              <div class="item" key={set.name}>
                <span class="title">{set.name}</span>
                {last ? <Tag tone={last.status === 'running' ? 'run' : last.passed ? 'good' : 'bad'}>{last.status === 'running' ? 'Running' : `${Math.round((last.passRate ?? 0) * 100)}% passed`}</Tag> : <Tag>Not run yet</Tag>}
                <span class="sub">{count(set.cases.length, 'case')} for {set.agent ?? set.workflow}{last ? `. Last run ${when(last.createdAt)}${last.model ? ` on ${last.model}` : ''}, ${money(last.costUsd)}` : ''}</span>
                {last?.results.some((result) => result.passed === false) && <span class="sub stack">{last.results.filter((result) => result.passed === false).map((result) => <span><Link to={`/runs/${result.runId}`}>{result.caseId}</Link>: {result.checks.filter((check) => !check.passed).map((check) => check.detail).join('; ')}</span>)}</span>}
                <span class="sub row">
                  {may !== 'viewer' && <Button small disabled={busy || last?.status === 'running'} onClick={() => void act(async () => { await post(`/api/evals/${set.name}/run`); await reload(); })}>Run</Button>}
                  {may === 'admin' && <Button small onClick={() => setEditing(pretty({ name: set.name, ...(set.agent ? { agent: set.agent } : { workflow: set.workflow }), passRate: set.passRate, cases: set.cases }))}>Edit</Button>}
                </span>
              </div>
            );
          })}
          {!data.sets.length && <Empty>No test sets yet. Open a run that went well and keep it as an example, or write a set yourself.</Empty>}
        </div>
      )}
      {models.data && models.data.choices.length > 0 && (
        <>
          <h2>Models picked by tests</h2>
          <div class="panel flush list">
            {models.data.choices.map((choice) => (
              <div class="item">
                <span class="title">{choice.agent}</span><Tag tone={choice.state === 'ready' ? 'good' : 'run'}>{choice.state === 'ready' ? 'Settled' : 'Testing'}</Tag>
                <span class="sub row">{choice.order.map((model) => { const result = choice.results[model]; return <Tag tone={choice.dropped.includes(model) || result?.passed === false ? 'bad' : result?.passed ? 'good' : ''}>{model}{result?.passRate != null ? ` ${Math.round(result.passRate * 100)}%` : ''}</Tag>; })}</span>
              </div>
            ))}
          </div>
        </>
      )}
      {editing !== undefined && (
        <Sheet title="Test set" onClose={() => setEditing(undefined)}>
          <textarea class="code" spellcheck={false} value={editing} aria-label="Test set" onInput={(event) => setEditing((event.target as HTMLTextAreaElement).value)} />
          <p class="faint">Checks: contains, not_contains, equals, matches, expression (reads text, data, input and calls), and judge, where a model scores the answer. Test runs never change anything outside.</p>
          <Button kind="main" disabled={busy} onClick={() => void act(async () => { await post('/api/evals', JSON.parse(editing)); setEditing(undefined); await reload(); }, 'Saved')}>Save</Button>
        </Sheet>
      )}
    </div>
  );
}

