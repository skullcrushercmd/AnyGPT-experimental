import { AgentSchema, WorkflowSchema, SandboxProfileSchema } from '../definitions/schema.ts';
import { sandboxProfile } from '../engine/checks.ts';
import type { Tool, ToolCallContext } from '../engine/tool.ts';
import { AppError, conflict, errorMessage, invalid, notFound } from '../errors.ts';
import { newId, sha256 } from '../ids.ts';
import type { Platform } from '../platform.ts';
import { redactText, truncate } from '../redact.ts';
import type { Sandbox } from '../sandbox/manager.ts';
import { stable, type Bundle } from '../store/definitions.ts';
import { isFinished, type Run } from '../store/runs.ts';
import { CareStore, type Change, type Fault } from './records.ts';
import { CareRepo, isProtected } from './repo.ts';

const WORKFLOW = 'engine-care';
const ROOT = '/workspace';
const BEFORE = '/tmp/before';
const MEASURE = 'measure.mjs';
/** An improvement has to be at least this much better. */
const GAIN = 0.05;
const MAX_TRIES = 2;
const STUCK_MS = 15 * 60_000;

const quote = (text: string) => `'${text.replace(/'/g, `'\\''`)}'`;

/** Things the loop needs in a sandbox before the first command. */
const HELP = `The code is an agent orchestration platform in TypeScript that runs on Node without a build step. Erasable syntax only: no enums, no parameter properties. Relative imports end in .ts.
src/engine runs agents and workflows, src/pool shares out APIs, src/store keeps everything in Dragonfly, src/tools holds the tools, src/app what happens around runs, src/http the API. Tests are in test/unit and test/integration, with helpers in test/support.
You can't change src/care, src/sandbox, src/net, the protection and spending code, the configuration, the packages or the web page. A change that touches them is thrown away. Tests that exist may only be added to.`;

/**
 * The loop that looks after the engine itself: it collects what goes wrong, lets agents work out a change
 * on a copy, proves the change without trusting the agents, and hands it over to be tried on a few runs.
 */
export class Care {
  readonly store: CareStore;
  private readonly platform: Platform;
  readonly repo: CareRepo | undefined;

  constructor(platform: Platform) {
    this.platform = platform;
    this.store = new CareStore(platform.kv);
    const { ORCH_CARE_REPO: folder, ORCH_CARE_PATH: path } = platform.settings;
    this.repo = folder ? new CareRepo(folder, path) : undefined;
  }

  private get mode() {
    return this.platform.settings.ORCH_CARE;
  }

  // ------------------------------------------------------------ what is wrong

  /** Called when a run failed through a mistake in the engine. The same mistake counts once. */
  async faulted(error: unknown, run: Run): Promise<void> {
    if (this.mode === 'off' || run.trigger === 'care') return;
    const stack = error instanceof Error ? (error.stack ?? '') : String(error);
    const own = stack.split('\n').filter((line) => /\/src\/[\w/.-]+\.ts/.test(line)).map((line) => line.replace(/.*?(src\/[\w/.-]+\.ts)(:\d+)?.*/, '$1'));
    const name = error instanceof Error ? error.name : 'Error';
    // Numbers, names and addresses in the message differ from time to time. The place does not.
    const id = `f_${sha256(`${name} ${own.slice(0, 3).join(' ')}`).slice(0, 16)}`;
    const secrets = Object.values(await this.platform.store.secrets.all());
    const events = (await this.platform.store.runs.events(run.id)).slice(-15).map((event) => `${event.type} ${event.node ?? ''} ${truncate(JSON.stringify(event.data), 300)}`);
    await this.report({
      id,
      kind: 'repair',
      title: `${name} in ${own[0] ?? 'the engine'}`,
      evidence: redactText(`${truncate(stack, 5_000)}\n\nThe run: workflow "${run.workflow}", started by ${run.trigger}, attempt ${run.attempt}.\nWhat happened just before:\n${events.join('\n')}`, secrets),
      outside: true,
    });
    const trial = await this.store.trial();
    if (trial) await this.store.count(trial.changeId, this.platform.settings.ORCH_TRIAL ? 'trialBad' : 'mainBad');
  }

  async report(input: Pick<Fault, 'id' | 'kind' | 'title' | 'evidence' | 'outside'>): Promise<Fault> {
    const now = Date.now();
    const old = await this.store.faults.find(input.id);
    // It came back although a change was meant to fix it.
    const again = old?.state === 'changed' && now - old.lastAt > 3_600_000;
    const fault: Fault = old
      ? { ...old, evidence: input.evidence, count: old.count + 1, lastAt: now, ...(again ? { state: 'new' as const, tries: 0 } : {}) }
      : { ...input, count: 1, firstAt: now, lastAt: now, state: 'new', tries: 0 };
    return this.store.faults.put(fault.id, fault);
  }

  /** A person asks for a change to the engine. */
  async wish(text: string): Promise<Fault> {
    if (!text.trim()) throw invalid('Say what should be different');
    return this.report({ id: newId('f'), kind: 'wish', title: truncate(text.trim().split('\n')[0]!, 120), evidence: text.trim(), outside: false });
  }

  async ignore(id: string): Promise<Fault> {
    const fault = await this.store.faults.find(id);
    if (!fault) throw notFound('The fault');
    if (fault.state === 'working') throw conflict('It is being worked on. Cancel its run first');
    return this.store.faults.put(id, { ...fault, state: 'ignored' });
  }

  // ---------------------------------------------------------------- the loop

  async spentToday(): Promise<number> {
    const [day] = await this.platform.store.control.spending(1);
    return day?.by[`workflow:${WORKFLOW}`] ?? 0;
  }

  /** One look around. Works on one thing at a time. */
  async tick(): Promise<void> {
    if (this.mode === 'off') return;
    const { platform } = this;
    const { store, settings } = platform;

    const queue = await store.runs.queueState();
    if (queue.oldestMs > STUCK_MS) {
      const counts = await store.runs.counts();
      await this.report({ id: 'f_queue', kind: 'repair', title: 'Runs wait although they are due', evidence: `${queue.depth} runs are due and the oldest has waited ${Math.round(queue.oldestMs / 60_000)} minutes. Runs by state: ${JSON.stringify(counts)}`, outside: false });
    }

    const faults = await this.store.faults.list();
    const working = faults.find((fault) => fault.state === 'working');
    if (working) return this.followUp(working);
    if (!this.repo || (await this.store.trial())) return;
    const left = settings.ORCH_CARE_DAILY_USD - (await this.spentToday());
    if (left <= 0.05) return;

    const rank = { wish: 0, repair: 1, improve: 2 };
    const [next] = faults.filter((fault) => fault.state === 'new').sort((a, b) => rank[a.kind] - rank[b.kind] || b.count - a.count || a.firstAt - b.firstAt);
    if (!next) return this.lookForImprovement(faults);
    if (!platform.sandboxes.available) {
      await this.store.faults.put(next.id, { ...next, state: 'failed', note: 'Written up only. Without a sandbox it can\'t try out a change, because code from a model must not run on your server unchecked' });
      return;
    }
    await this.begin(next, left);
  }

  private async begin(fault: Fault, budget: number): Promise<void> {
    const { platform } = this;
    const { settings, config } = platform;
    const base = (await this.store.current())?.commit ?? (await this.repo!.head());
    const builderModel = settings.ORCH_CARE_BUILDER_MODEL ?? config.defaultModel;
    const agent = (name: string, model: string | undefined, instructions: string, tools: string[], maxSteps: number) => AgentSchema.parse({ name, model: model ?? config.defaultModel, instructions: `${instructions}\n\n${HELP}`, tools, skills: [], maxSteps, memory: 'engine-care', contextTokens: 120_000 });
    const look = ['code.list', 'code.search', 'code.read', 'code.diff'];
    const agents = {
      'care-planner': agent('care-planner', settings.ORCH_CARE_PLANNER_MODEL, 'You look after an engine that runs unattended. Find the real cause before you plan, and plan the smallest change that removes it. If the evidence shows that the engine did nothing wrong, say so plainly and plan no change.', [...look, 'web.search', 'web.fetch'], 40),
      'care-builder': agent('care-builder', builderModel, 'You change the engine by following a plan. Write the test first and see it fail, then make it pass. Leave everything else as it is.', [...look, 'code.write', 'code.edit', 'code.undo', 'sandbox.run'], 80),
      // Another model sees other mistakes.
      'care-reviewer': agent('care-reviewer', settings.ORCH_CARE_REVIEWER_MODEL, 'You review changes to an engine that runs unattended. Look for wrong behaviour, races, lost data and holes in its protection. Approve only what you would put into production tonight.', [...look, 'sandbox.run'], 40),
    };
    const demand = {
      repair: 'Something in the engine is broken. Write a test that fails because of it, then fix the cause. The test is run against the old code too, and has to fail there.',
      improve: `Find the one change that helps most and make it. Write ${ROOT}/${MEASURE}: a script that measures what you improve and prints one number, where lower is better. It is run on the old and the new code, and the new one has to be at least ${GAIN * 100} percent better. Add a test for what you change.`,
      wish: 'The owner of the engine asks for this change. Make it, and add tests for it.',
    }[fault.kind];
    const workflow = WorkflowSchema.parse({
      name: WORKFLOW,
      description: 'Looks after the engine itself',
      exposeAsModel: false,
      sandbox: { ...SandboxProfileSchema.parse({}), cpus: 2, memoryMb: 4_096, diskGb: 10, network: 'internet', commandTimeoutMs: 900_000, setup: settings.ORCH_CARE_SETUP },
      limits: { maxModelCalls: 400, maxToolCalls: 1_000, maxCostUsd: budget, timeoutMs: 3 * 3_600_000 },
      pattern: {
        type: 'graph',
        nodes: {
          get: { type: 'tool', tool: 'care.checkout', args: { commit: base } },
          build: {
            type: 'relay',
            planner: 'care-planner',
            builder: 'care-builder',
            checker: 'care-reviewer',
            checks: settings.ORCH_CARE_CHECKS,
            maxHandoffs: 3,
            join: 'any',
            prompt: `${demand}\n\n` + '{{input.title}}\n\nWhat is known:\n{{input.evidence}}{{#if nodes.prove}}\n\nYour last change was not accepted:\n{{nodes.prove.text}}{{/if}}',
          },
          prove: { type: 'tool', tool: 'care.prove', args: { kind: fault.kind } },
          keep: { type: 'tool', tool: 'care.keep', args: { fault: fault.id, summary: '{{nodes.build.text}}' } },
        },
        edges: [
          { from: 'start', to: 'get' },
          { from: 'get', to: 'build' },
          { from: 'build', to: 'prove' },
          { from: 'prove', to: 'keep', when: 'nodes.prove.data.ok == true' },
          { from: 'prove', to: 'build', when: 'nodes.prove.data.ok == false && visits.build < 3' },
          { from: 'prove', to: 'end', when: 'else' },
          { from: 'keep', to: 'end' },
        ],
      },
    });
    const bundle: Bundle = { workflow, agents, workflows: {}, apis: {}, abilities: {}, mcpServers: {}, skills: {} };
    const { run } = await platform.runs.start({ bundle: { bundle, hash: sha256(stable(bundle)), version: null }, input: { title: fault.title, evidence: fault.evidence }, trigger: 'care', triggerRef: fault.id, outside: fault.outside, metadata: { base }, priority: 0, by: 'the engine' });
    await this.store.faults.put(fault.id, { ...fault, state: 'working', tries: fault.tries + 1, runId: run.id });
    platform.log('info', 'Started to look after the engine', { fault: fault.title, run: run.id });
  }

  /** The run about a fault may have ended. */
  private async followUp(fault: Fault): Promise<void> {
    const run = fault.runId ? await this.platform.store.runs.find(fault.runId) : undefined;
    if (run && !isFinished(run.status)) return;
    const now = (await this.store.faults.find(fault.id)) ?? fault;
    if (now.state !== 'working') return; // It was kept in the meantime.
    const note = run?.error?.message ?? 'It found no change that holds up';
    await this.store.faults.put(fault.id, { ...now, state: fault.tries < MAX_TRIES && run?.status !== 'cancelled' ? 'new' : 'failed', note: truncate(note, 500) });
  }

  /** With nothing broken it looks once a day for what could be better. */
  private async lookForImprovement(faults: Fault[]): Promise<void> {
    if (!this.platform.sandboxes.available) return;
    const last = Math.max(0, ...faults.filter((fault) => fault.kind === 'improve').map((fault) => fault.firstAt));
    if (Date.now() - last < 86_400_000) return;
    const { runs, telemetry } = { runs: this.platform.store.runs, telemetry: this.platform.telemetry };
    const recent = (await runs.list({ status: ['succeeded', 'failed'], limit: 100 })).filter((run) => run.trigger !== 'care');
    if (recent.length < 20) return;
    const steps = new Map<string, { calls: number; ms: number; errors: number }>();
    for (const run of recent) {
      for (const span of await telemetry.spans(run.id)) {
        const entry = steps.get(span.name) ?? { calls: 0, ms: 0, errors: 0 };
        entry.calls++;
        entry.ms += span.endedAt - span.startedAt;
        if (span.error) entry.errors++;
        steps.set(span.name, entry);
      }
    }
    const table = [...steps].sort(([, a], [, b]) => b.ms - a.ms).slice(0, 30).map(([name, entry]) => `${name}: ${entry.calls} times, ${Math.round(entry.ms / entry.calls)} ms each, ${entry.errors} errors`);
    const codes = new Map<string, number>();
    for (const { error } of recent) if (error) codes.set(error.code, (codes.get(error.code) ?? 0) + 1);
    const failures = [...codes].map(([code, count]) => `${code}: ${count}`);
    await this.report({ id: newId('f'), kind: 'improve', title: 'Make the engine quicker, cheaper or steadier', evidence: `The last ${recent.length} runs.\nTime by step:\n${table.join('\n')}\n\nWhy runs failed:\n${failures.join('\n') || 'none failed'}`, outside: true });
  }

  // ---------------------------------------------------------------- changes

  /** Tries a change on a share of the runs, and takes it up if it does well. */
  async take(id: string): Promise<Change> {
    const change = await this.change(id);
    if (change.state !== 'suggested' && change.state !== 'taken-back') throw conflict(`This change is ${change.state}`);
    if (await this.store.trial()) throw conflict('Another change is being tried right now');
    const current = (await this.store.current())?.commit ?? (await this.repo!.head());
    if (change.base !== current) throw conflict('The engine has changed since. Let it work out the change again');
    if (!(await this.store.switcherRuns())) throw conflict('Start the platform with "supervise" instead of "start", so that it can switch versions');
    const now = Date.now();
    await this.store.setTrial({ changeId: id, commit: change.commit, since: now });
    return this.store.changes.put(id, { ...change, state: 'trial', changedAt: now });
  }

  /** Goes back to the version before this change. */
  async undo(id: string, reason: string): Promise<Change> {
    const change = await this.change(id);
    const now = Date.now();
    if (change.state === 'trial') await this.store.setTrial(undefined);
    else if (change.state === 'active') {
      const current = await this.store.current();
      if (current?.changeId !== id) throw conflict('Take back the newer changes first');
      const before = (await this.store.changes.list()).find((each) => each.commit === change.base);
      await this.store.setCurrent(before ? { commit: before.commit, changeId: before.id, since: now } : undefined);
    } else throw conflict(`This change is ${change.state}`);
    return this.store.changes.put(id, { ...change, state: 'taken-back', note: reason, changedAt: now });
  }

  async drop(id: string): Promise<Change> {
    const change = await this.change(id);
    if (change.state !== 'suggested') throw conflict(`This change is ${change.state}`);
    return this.store.changes.put(id, { ...change, state: 'dropped', changedAt: Date.now() });
  }

  async change(id: string): Promise<Change> {
    const change = await this.store.changes.find(id);
    if (!change) throw notFound('The change');
    return change;
  }

  patch = async (id: string) => {
    const change = await this.change(id);
    return this.repo!.patch(change.base, change.commit);
  };

  // ------------------------------------------------------------- its tools

  tools(): Tool[] {
    const only = (work: (args: Record<string, unknown>, call: ToolCallContext, sandbox: Sandbox) => ReturnType<Tool['run']>): Tool['run'] => async (args, call) => {
      if (call.ctx.run.trigger !== 'care' || !this.repo) throw new AppError('forbidden', 'Only the loop that looks after the engine can use this', 403);
      const profile = sandboxProfile(call.ctx, call.frame);
      return work(args, call, await call.ctx.services.sandboxes.open(call.ctx.run.id, 'run', profile));
    };
    const parameters = (properties: Record<string, unknown>) => ({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false });
    return [
      {
        name: 'care.checkout',
        description: 'Puts a copy of the engine into the sandbox.',
        parameters: parameters({ commit: { type: 'string' } }),
        hidden: true,
        inside: true,
        repeatable: true,
        timeoutMs: 1_200_000,
        run: only(async (args, call, sandbox) => {
          const commit = String(args.commit);
          await sandbox.write('/tmp/engine.tar', await this.repo!.archive(commit));
          const { settings } = this.platform;
          const steps = [
            `find ${ROOT} -mindepth 1 -maxdepth 1 -exec rm -rf {} +`,
            `tar -xf /tmp/engine.tar -C ${ROOT}`,
            `cd ${ROOT} && git init -q && printf 'node_modules\\n${MEASURE}\\n' > .git/info/exclude && git add -A && git -c user.name=care -c user.email=care@localhost commit -q -m engine`,
            ...settings.ORCH_CARE_INSTALL,
          ];
          for (const step of steps) {
            const result = await sandbox.exec(step, { cwd: ROOT, timeoutMs: 900_000, signal: call.signal });
            if (result.code !== 0) return { text: `The copy could not be made ready. "${truncate(step, 200)}": ${truncate(result.stderr || result.stdout, 2_000)}`, failed: true };
          }
          return { text: `The engine at ${commit.slice(0, 10)} is in ${ROOT}.` };
        }),
      },
      {
        name: 'care.prove',
        description: 'Checks a change to the engine without trusting whoever made it.',
        parameters: parameters({ kind: { type: 'string', enum: ['repair', 'improve', 'wish'] } }),
        hidden: true,
        inside: true,
        reads: true,
        timeoutMs: 1_800_000,
        run: only(async (args, call, sandbox) => {
          const { problems, proof } = await this.prove(sandbox, args.kind as Fault['kind'], call.signal);
          return problems.length ? { text: problems.join('\n'), data: { ok: false } } : { text: proof.join('\n'), data: { ok: true, proof } };
        }),
      },
      {
        name: 'care.keep',
        description: 'Keeps a proven change as a commit.',
        parameters: parameters({ fault: { type: 'string' }, summary: { type: 'string' } }),
        hidden: true,
        repeatable: true,
        timeoutMs: 300_000,
        run: only(async (args, call, sandbox) => {
          const change = await this.keep(call.ctx.run, sandbox, String(args.fault), String(args.summary), call.signal);
          return { text: `Kept as ${change.branch}. ${change.state === 'trial' ? 'It is now being tried on some of the runs.' : (change.note ?? 'It waits for you.')}`, data: { change: change.id, state: change.state } };
        }),
      },
    ];
  }

  /** Every step here is a command with a clear yes or no. No model has a say in it. */
  private async prove(sandbox: Sandbox, kind: Fault['kind'], signal: AbortSignal): Promise<{ problems: string[]; proof: string[] }> {
    const { settings } = this.platform;
    const run = (command: string, cwd = ROOT, timeoutMs = 900_000) => sandbox.exec(command, { cwd, timeoutMs, signal });
    const files = await listChanges(sandbox, signal);
    const problems: string[] = [];
    const proof: string[] = [];
    if (!files.length) return { problems: ['Nothing was changed.'], proof };
    const locked = files.filter(({ path }) => isProtected(path)).map(({ path }) => path);
    if (locked.length) problems.push(`These files may not be changed: ${locked.join(', ')}`);
    const loosened = files.filter(({ path, status, removed }) => path.startsWith('test/') && status !== 'A' && (status === 'D' || removed > 0)).map(({ path }) => path);
    if (loosened.length) problems.push(`Tests that exist may only be added to, not changed or removed: ${loosened.join(', ')}`);
    const tests = files.filter(({ path, status }) => /^test\/.+\.test\.ts$/.test(path) && status !== 'D').map(({ path }) => path);
    if (!tests.length) problems.push('There is no test for the change.');
    if (!files.some(({ path }) => path.startsWith('src/'))) problems.push('No code was changed.');
    if (problems.length) return { problems, proof };

    for (const check of settings.ORCH_CARE_CHECKS) {
      const result = await run(check);
      if (result.code !== 0) return { problems: [`"${check}" fails:\n${truncate((result.stdout + result.stderr).slice(-5_000), 5_000)}`], proof };
      proof.push(`"${check}" passes`);
    }
    const testCommand = `${settings.ORCH_CARE_TEST} ${tests.map(quote).join(' ')}`;
    const now = await run(testCommand);
    if (now.code !== 0) return { problems: [`The new tests fail:\n${(now.stdout + now.stderr).slice(-5_000)}`], proof };

    // The old code beside the new one, with the new tests put in.
    const old = await run(`rm -rf ${BEFORE} && mkdir -p ${BEFORE} && git archive HEAD | tar -x -C ${BEFORE} && if [ -d node_modules ]; then ln -s ${ROOT}/node_modules ${BEFORE}/node_modules; fi && for file in $(git diff --cached --name-only --diff-filter=AM HEAD -- test); do mkdir -p "${BEFORE}/$(dirname "$file")" && cp "$file" "${BEFORE}/$file"; done`);
    if (old.code !== 0) return { problems: [`The old code could not be set up: ${truncate(old.stderr, 1_000)}`], proof };
    if (kind === 'repair') {
      const before = await run(testCommand, BEFORE);
      if (before.code === 0) return { problems: ['The new test passes on the old code too, so it doesn\'t show the fault.'], proof };
      if (before.timedOut) return { problems: ['The new test only runs out of time on the old code. Make it fail for the reason that matters.'], proof };
      proof.push('The new test fails on the old code and passes on the new one');
    }
    if (kind === 'improve') {
      const measure = async (cwd: string) => {
        const values: number[] = [];
        for (let i = 0; i < 5; i++) {
          const result = await run(`cp -f ${ROOT}/${MEASURE} ${cwd}/${MEASURE} 2>/dev/null; node ${MEASURE}`, cwd, 120_000);
          const value = Number(result.stdout.trim().split('\n').at(-1));
          if (result.code !== 0 || !Number.isFinite(value) || value <= 0) throw new AppError('no_measure', `${MEASURE} did not print a number: ${truncate(result.stdout + result.stderr, 1_000)}`);
          values.push(value);
        }
        return values.sort((a, b) => a - b)[2]!;
      };
      try {
        const [was, is] = [await measure(BEFORE), await measure(ROOT)];
        if (is > was * (1 - GAIN)) return { problems: [`It is not clearly better: ${was} before, ${is} now.`], proof };
        proof.push(`Measured: ${was} before, ${is} now (lower is better)`);
      } catch (error) {
        return { problems: [errorMessage(error)], proof };
      }
    }
    return { problems, proof };
  }

  private async keep(run: Run, sandbox: Sandbox, faultId: string, summary: string, signal: AbortSignal): Promise<Change> {
    const id = `chg_${sha256(`${run.id}/${faultId}`).slice(0, 12)}`;
    const existing = await this.store.changes.find(id);
    if (existing) return existing;
    const fault = await this.store.faults.find(faultId);
    if (!fault) throw notFound('The fault');
    const base = String(run.metadata.base);
    const diff = await sandbox.exec('git add -A && git diff --cached --binary --no-renames HEAD > /tmp/change.patch', { cwd: ROOT, timeoutMs: 60_000, signal });
    if (diff.code !== 0) throw new AppError('no_change', truncate(diff.stderr, 500));
    const proven = (await this.platform.store.tools.list(run.id)).filter((call) => call.tool === 'care.prove').at(-1)?.data as { proof?: string[] } | undefined;
    const branch = `care/${id.slice(4)}`;
    const text = truncate(redactText(summary, Object.values(await this.platform.store.secrets.all())), 6_000);
    // From here on nothing of the sandbox is believed: the host works out itself what the patch changes.
    const { commit, files } = await this.repo!.commit({ base, branch, patch: await sandbox.read('/tmp/change.patch', 20_000_000), message: `${fault.title}\n\n${text}\n\n${(proven?.proof ?? []).map((line) => `- ${line}`).join('\n')}\n\nEvidence: ${fault.id}, seen ${fault.count} times. Run: ${run.id}` });
    const now = Date.now();
    let change: Change = { id, faultId, title: fault.title, summary: text, base, commit, branch, files, proof: proven?.proof ?? [], state: 'suggested', createdAt: now, changedAt: now };
    await this.store.changes.put(id, change);
    await this.store.faults.put(faultId, { ...fault, state: 'changed', changeId: id });
    await this.platform.store.audit.add('the engine', 'change itself', id, { title: fault.title, commit });
    if (this.mode === 'auto') {
      change = await this.take(id).catch(async (error: unknown) => this.store.changes.put(id, { ...change, note: errorMessage(error) }));
    }
    return change;
  }

  // ----------------------------------------------------- trying a version out

  /** May this worker take the next run? A version on trial gets one in ten. */
  async mayClaim(): Promise<boolean> {
    const id = this.platform.settings.ORCH_TRIAL;
    if (!id) return true;
    const counts = await this.store.counts(id);
    return counts.trialClaims * 9 <= counts.allClaims - counts.trialClaims;
  }

  async noteEnd(run: Run): Promise<void> {
    const trial = await this.store.trial();
    if (!trial || run.trigger === 'care') return;
    const mine = this.platform.settings.ORCH_TRIAL === trial.changeId;
    await this.store.count(trial.changeId, 'allClaims');
    if (mine) await this.store.count(trial.changeId, 'trialClaims');
    if (isFinished(run.status) && run.error?.code !== 'internal_error') await this.store.count(trial.changeId, mine ? 'trialGood' : 'mainGood');
  }
}

async function listChanges(sandbox: Sandbox, signal: AbortSignal): Promise<Array<{ path: string; status: string; removed: number }>> {
  const names = await sandbox.exec('git add -A && git diff --cached --name-status --no-renames -z HEAD', { cwd: ROOT, timeoutMs: 60_000, signal });
  const counts = await sandbox.exec('git diff --cached --numstat --no-renames -z HEAD', { cwd: ROOT, timeoutMs: 60_000, signal });
  const removed = new Map(counts.stdout.split('\0').filter(Boolean).map((line) => {
    const [, gone, path] = line.split('\t');
    return [path!, Number(gone) || 0] as const;
  }));
  const fields = names.stdout.split('\0').filter(Boolean);
  const files = [];
  for (let i = 0; i + 1 < fields.length; i += 2) files.push({ status: fields[i]!, path: fields[i + 1]!, removed: removed.get(fields[i + 1]!) ?? 0 });
  return files;
}
