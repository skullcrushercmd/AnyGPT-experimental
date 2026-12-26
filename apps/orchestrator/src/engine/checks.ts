import { SandboxProfileSchema, type SandboxProfile } from '../definitions/schema.ts';
import { redactText, truncate } from '../redact.ts';
import { runAgent, type Output } from './agent.ts';
import type { Frame, RunContext } from './context.ts';
import { wrapOutside } from './protect.ts';

export const REVIEW: Output = {
  type: 'json',
  schema: {
    type: 'object',
    properties: {
      approved: { type: 'boolean', description: 'True when the work does what was asked and nothing needs to change' },
      feedback: { type: 'string', description: 'What to change and why, or what makes it good' },
    },
    required: ['approved', 'feedback'],
    additionalProperties: false,
  },
};

export interface Verdict {
  passed: boolean;
  report: string;
}

const DEFAULT_PROFILE = SandboxProfileSchema.parse({});

/** The agent's own sandbox settings, else the workflow's, else a small one without a network. */
export const sandboxProfile = (ctx: RunContext, frame: Frame, agent?: string): SandboxProfile =>
  (agent ? ctx.bundle.agents[agent]?.sandbox : undefined) ?? frame.workflow.sandbox ?? DEFAULT_PROFILE;

/** Runs the commands that decide whether work is done. Every one has to end with exit code 0. */
export async function runChecks(ctx: RunContext, frame: Frame, commands: string[], agent: string): Promise<Verdict> {
  return ctx.once(`${frame.path}/checks`, async () => {
    const profile = sandboxProfile(ctx, frame, agent);
    const sandbox = await ctx.services.sandboxes.open(ctx.run.id, profile.scope === 'agent' ? agent : 'run', profile);
    const lines: string[] = [];
    let passed = true;
    for (const command of commands) {
      const result = await ctx.span(frame, 'check', { 'orch.check': command }, async (span) => {
        const done = await sandbox.exec(command, { timeoutMs: profile.commandTimeoutMs, signal: ctx.signal });
        if (done.code !== 0) span.fail(`exit code ${done.code}`);
        return done;
      });
      const output = tail(redactText([result.stdout, result.stderr].filter(Boolean).join('\n'), ctx.secretValues), 6_000);
      lines.push(result.code === 0 ? `passed: ${command}` : `failed (${result.timedOut ? 'took too long' : `exit code ${result.code}`}): ${command}\n${output}`);
      if (result.code !== 0) {
        passed = false;
        break;
      }
    }
    await ctx.emit('checks.finished', { path: frame.path, passed, report: truncate(lines.join('\n'), 6_000) }, frame.node);
    return { passed, report: lines.join('\n') };
  });
}

/** Errors stand at the end, so that is the part to keep. */
const tail = (text: string, max: number) => (text.length <= max ? text : `[cut: ${text.length - max} characters]\n${text.slice(-max)}`);

/** An agent that did not do the work looks at the result. */
export async function review(ctx: RunContext, frame: Frame, input: { checker: string; task: string; report: string; outside: boolean }): Promise<Verdict & { outside: boolean }> {
  const agent = ctx.agent(input.checker);
  const result = await runAgent(ctx, {
    agent,
    frame: { ...frame, path: `${frame.path}/review`, depth: frame.depth + 1 },
    prompt: [
      'Check this work. You did not do it, so look for yourself: open the files, read the changes and test what you doubt. Approve only what really does what was asked.',
      `The task:\n${input.task}`,
      `What the one who did it says:\n${input.outside ? wrapOutside(input.report, 'the agent that did the work') : input.report}`,
    ].join('\n\n'),
    outside: input.outside,
    output: REVIEW,
  });
  const { approved, feedback } = result.data as { approved: boolean; feedback: string };
  return { passed: approved, report: feedback, outside: result.outside };
}
