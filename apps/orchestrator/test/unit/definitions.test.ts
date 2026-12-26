import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, it } from 'node:test';
import { parseEnv } from 'node:util';
import { loadConfig } from '../../src/config.ts';
import { evaluate, parseExpression, test as check } from '../../src/definitions/expression.ts';
import { toGraph } from '../../src/definitions/patterns.ts';
import { AgentSchema, WorkflowSchema, type WorkflowInput } from '../../src/definitions/schema.ts';
import { render, renderValue } from '../../src/definitions/template.ts';
import { joins, notThere, teamCycle, validateGraph, validateWorkflow, type Known } from '../../src/definitions/validate.ts';

const workflow = (pattern: WorkflowInput['pattern']) => WorkflowSchema.parse({ name: 'test', pattern });
const known = (agents: string[], workflows: ReturnType<typeof workflow>[] = []): Known => ({
  agents: new Map(agents.map((name) => [name, { team: [] }])),
  workflows: new Map(workflows.map((item) => [item.name, item])),
  hasTool: (name) => name === 'web.fetch',
});

describe('formats for answers', () => {
  const problems = (schema: object) => (AgentSchema.safeParse({ name: 'a', instructions: 'x', output: { type: 'json', schema } }).error?.issues ?? []).map((issue) => issue.message).join();

  it('takes good ones', () => {
    assert.equal(problems({ type: 'object', properties: { rows: { type: 'array', items: { type: ['string', 'null'], enum: ['a', null] } }, any: {}, one: { anyOf: [{ type: 'number' }, true] } }, required: ['rows'], additionalProperties: false }), '');
  });

  it('says what is wrong with others, before a model has to refuse them', () => {
    assert.match(problems({ type: 'object', properties: { rows: { type: 'array' }, required: ['rows'] } }), /properties\.required: "required" belongs next to "properties"/);
    assert.match(problems({ type: 'object', properties: { rows: 'string' } }), /properties\.rows has to be a schema/);
    assert.match(problems({ type: 'list' }), /type can be string/);
    assert.match(problems({ type: 'object', properties: { a: { type: 'array', items: { type: 'object', required: true } } } }), /properties\.a\.items\.required has to be a list of names/);
  });
});

describe('expressions', () => {
  const scope = { nodes: { review: { data: { approved: false, score: 7 }, text: 'needs work' } }, visits: { review: 2 }, list: ['a', 'b'] };

  it('compares, combines and negates', () => {
    assert.equal(check('nodes.review.data.approved == true || visits.review >= 3', scope), false);
    assert.equal(check('nodes.review.data.score > 5 && !nodes.review.data.approved', scope), true);
    assert.equal(check('nodes.review.text contains "work"', scope), true);
    assert.equal(check('nodes.review.text matches "^needs"', scope), true);
    assert.equal(check('"a" in list && !("z" in list)', scope), true);
    assert.equal(check('missing.value == null', scope), true);
  });

  it('gives && a higher rank than ||', () => {
    assert.equal(evaluate(parseExpression('true || false && false'), {}), true);
  });

  it('does not reach inherited properties', () => {
    assert.equal(check('constructor != null', {}), false);
    assert.equal(check('nodes.__proto__ != null', { nodes: {} }), false);
  });

  it('explains mistakes', () => {
    assert.throws(() => parseExpression('nodes.a =='), /Expected a value/);
    assert.throws(() => parseExpression('a ; b'), /Unexpected ";"/);
    assert.throws(() => parseExpression('"open'), /Unclosed text/);
    assert.throws(() => parseExpression('a matches "(a+)+"'), /Repeats inside repeats/);
  });
});

describe('templates', () => {
  it('fills in values, blocks and nested blocks', () => {
    const text = 'Do {{input}}.{{#if nodes.a}} After {{nodes.a.text}}{{#if nodes.b}} and {{nodes.b.text}}{{else}} only{{/if}}.{{/if}}';
    assert.equal(render(text, { input: 'it', nodes: {} }), 'Do it.');
    assert.equal(render(text, { input: 'it', nodes: { a: { text: 'A' } } }), 'Do it. After A only.');
    assert.equal(render(text, { input: 'it', nodes: { a: { text: 'A' }, b: { text: 'B' } } }), 'Do it. After A and B.');
  });

  it('does not run a template that comes from a value', () => {
    assert.equal(render('{{input}}', { input: '{{secrets.KEY}}', secrets: { KEY: 'x' } }), '{{secrets.KEY}}');
  });

  it('keeps types when a text is only one value', () => {
    assert.deepEqual(renderValue({ n: '{{input.count}}', s: 'n={{input.count}}' }, { input: { count: 3 } }), { n: 3, s: 'n=3' });
  });

  it('refuses broken blocks', () => {
    assert.throws(() => render('{{#if a}}x', {}), /never closed/);
    assert.throws(() => render('{{/if}}', {}), /no matching/);
    assert.throws(() => render('{{a | upper}}', {}), /Unknown filter/);
  });
});

describe('patterns', () => {
  const cases: Record<string, WorkflowInput['pattern']> = {
    single: { type: 'single', agent: 'writer' },
    supervisor: { type: 'supervisor', supervisor: 'lead', team: ['writer', 'critic'] },
    pipeline: { type: 'pipeline', steps: ['writer', { agent: 'critic', prompt: 'Check {{nodes.writer.text}}' }, 'writer'] },
    parallel: { type: 'parallel', branches: ['writer', 'critic'], merge: 'lead' },
    router: {
      type: 'router',
      routes: [
        { id: 'write', description: 'Writing', agent: 'writer' },
        { id: 'check', description: 'Checking', agent: 'critic' },
      ],
      fallback: 'write',
    },
    review: { type: 'review', writer: 'writer', reviewer: 'critic', maxRounds: 2 },
  };
  for (const [name, pattern] of Object.entries(cases)) {
    it(`${name} becomes a valid graph`, () => {
      assert.deepEqual(validateWorkflow(workflow(pattern), known(['writer', 'critic', 'lead'])), []);
    });
  }

  it('waits for branches that meet, not for loops', () => {
    assert.deepEqual([...joins(toGraph(workflow(cases.parallel!).pattern))], ['lead']);
    assert.deepEqual([...joins(toGraph(workflow(cases.review!).pattern))], []);
  });

  it('numbers an agent used twice', () => {
    assert.deepEqual(Object.keys(toGraph(workflow(cases.pipeline!).pattern).nodes), ['writer', 'critic', 'writer_2']);
  });
});

describe('validation', () => {
  it('finds missing steps, dead ends and unknown names', () => {
    const graph = workflow({
      type: 'graph',
      nodes: { a: { type: 'agent', agent: 'ghost', prompt: '{{nodes.zzz.text}} {{foo}}' }, b: { type: 'set', values: { x: 1 } } },
      edges: [{ from: 'start', to: 'a' }, { from: 'a', to: 'c' }],
    }).pattern;
    const messages = validateGraph(toGraph(graph), known([])).map((problem) => problem.message);
    for (const expected of ['no step "c"', 'Nothing leads', 'never reaches the end', 'no agent "ghost"', 'no step "zzz"', 'Nothing is called "foo"']) {
      assert.ok(messages.some((message) => message.includes(expected)), `missing: ${expected} in ${messages.join(' | ')}`);
    }
  });

  it('refuses workflows and teams that call themselves', () => {
    const loop = workflow({
      type: 'graph',
      nodes: { again: { type: 'workflow', workflow: 'test' } },
      edges: [{ from: 'start', to: 'again' }, { from: 'again', to: 'end' }],
    });
    assert.match(validateWorkflow(loop, known([], [loop])).map((problem) => problem.message).join(), /circle/);
    assert.equal(validateWorkflow(workflow({ type: 'single', agent: 'fetcher' }), known(['writer', 'order-fetcher']))[0]!.message, 'There is no agent "fetcher". Did you mean "order-fetcher"?');
    assert.equal(notThere('agent', 'fetcher', ['writer', 'critic']), 'There is no agent "fetcher", only "writer", "critic"');
    assert.equal(notThere('agent', 'fetcher', []), 'There is no agent "fetcher"');
    const teams: Record<string, string[]> = { a: ['b'], b: ['c'], c: ['a'] };
    assert.deepEqual(teamCycle('a', (name) => teams[name] ?? []), ['a', 'b', 'c', 'a']);
  });

  it('refuses unknown fields and bad names', () => {
    assert.equal(AgentSchema.safeParse({ name: 'Bad Name', instructions: 'x' }).success, false);
    assert.equal(AgentSchema.safeParse({ name: 'ok', instructions: 'x', tols: [] }).success, false);
  });
});

describe('settings', () => {
  it('takes the example file once its first three lines are filled in', () => {
    const example = parseEnv(readFileSync(new URL('../../.env.example', import.meta.url), 'utf8'));
    assert.throws(() => loadConfig(example as NodeJS.ProcessEnv), /ORCH_SECRET[\s\S]*ANYGPT_API_KEY/);
    const config = loadConfig({ ...example, ORCH_SECRET: 'x'.repeat(32), ANYGPT_API_KEY: 'key' });
    assert.equal(config.ORCH_PUBLIC_URL, undefined);
    assert.equal(config.ORCH_DAILY_USD, 10);
    assert.equal(config.ORCH_SANDBOX, 'none');
    assert.equal(config.ORCH_CARE, 'off');
    assert.equal(loadConfig({ ...example, ORCH_SECRET: 'x'.repeat(32), ANYGPT_API_KEY: 'key', ORCH_CARE_REPO: '/srv/anygpt' }).ORCH_CARE, 'auto');
  });
});
