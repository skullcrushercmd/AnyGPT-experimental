import type { WorkflowNode } from '../definitions/schema.ts';
import { pairs } from '../kv/client.ts';
import { runAgent, type AgentResult, type Conversation } from './agent.ts';
import { review, runChecks } from './checks.ts';
import type { Frame, RunContext } from './context.ts';
import { wrapOutside } from './protect.ts';
import type { Tool } from './tool.ts';

type Team = Extract<WorkflowNode, { type: 'team' }>;

interface Post {
  /** Briefs, reports and corrections reach the one they are for by themselves. Only notes are news. */
  kind: 'note' | 'brief' | 'report' | 'correction';
  from: string;
  to: string;
  text: string;
  outside: boolean;
  at: number;
}

const COORDINATES = `You lead a team and do none of the work yourself. Split the task into pieces that don't get in each other's way, one owner for each file or system.
Hand out pieces that don't depend on each other at the same time, by calling team.assign several times in one go.
Give every worker all it needs to know: it starts with nothing but its brief.
Judge what comes back, assign what is still missing, and finish with one answer that covers the whole task.`;

/** The team's shared board. Every post is kept with the run. */
class Board {
  private readonly ctx: RunContext;
  private readonly path: string;
  constructor(ctx: RunContext, path: string) {
    this.ctx = ctx;
    this.path = path;
  }
  private get key() {
    return this.ctx.services.store.kv.key('board', this.ctx.run.id);
  }

  async post(key: string, post: Omit<Post, 'at'>, node: string): Promise<void> {
    await this.ctx.once(key, async () => {
      const entry: Post = { ...post, at: Date.now() };
      await this.ctx.services.store.kv.cmd('HSET', this.key, `${this.path}|${String(entry.at).padStart(15, '0')}|${key}`, JSON.stringify(entry));
      await this.ctx.emit('board.post', { from: post.from, to: post.to, text: post.text }, node);
      return true;
    });
  }

  async read(): Promise<Post[]> {
    return Object.entries(pairs(await this.ctx.services.store.kv.cmd('HGETALL', this.key)))
      .filter(([field]) => field.startsWith(`${this.path}|`))
      .sort(([a], [b]) => (a < b ? -1 : 1))
      .map(([, text]) => JSON.parse(text) as Post);
  }
}

const show = (posts: Post[]) => posts.map((post) => `${post.from} to ${post.to}: ${post.outside ? wrapOutside(post.text, post.from) : post.text}`).join('\n');

/** A coordinator that assigns and judges, workers that each own one piece, and a checker with fresh eyes. */
export async function runTeam(ctx: RunContext, frame: Frame, node: Team, task: string, outside: boolean): Promise<AgentResult> {
  const board = new Board(ctx, frame.path);

  const postTool = (from: string): Tool => ({
    name: 'board.post',
    inside: true,
    description: 'Write on the team\'s shared board, for something others need to know now. Name one member, or "all".',
    parameters: {
      type: 'object',
      properties: { to: { type: 'string', enum: ['all', 'coordinator', ...node.workers] }, text: { type: 'string' } },
      required: ['to', 'text'],
      additionalProperties: false,
    },
    reads: true,
    composite: true,
    run: async (args, call) => {
      await board.post(`${call.frame.path}/post`, { kind: 'note', from, to: String(args.to), text: String(args.text), outside: call.outside }, frame.node);
      return { text: 'Posted.' };
    },
  });

  /** What was written to someone since they last looked. */
  const inbox = (name: string, path: string, since: number) => {
    let seen = since;
    return (step: number) =>
      ctx
        .once(`${path}/inbox${step}`, async () => {
          const fresh = (await board.read()).filter((post) => post.kind === 'note' && post.at > seen && post.from !== name && (post.to === name || post.to === 'all'));
          return { text: show(fresh), outside: fresh.some((post) => post.outside), until: fresh.at(-1)?.at ?? seen };
        })
        .then((news) => {
          seen = Math.max(seen, news.until);
          return news.text ? { text: `New on the team's board:\n${news.text}`, outside: news.outside } : undefined;
        });
  };

  const assign: Tool = {
    name: 'team.assign',
    description: `Give one piece of work to a worker and get its checked result back. Call it several times at once for pieces that can run side by side.\n${node.workers.map((name) => `- ${name}: ${ctx.agent(name).description || 'worker'}`).join('\n')}`,
    parameters: {
      type: 'object',
      properties: {
        worker: { type: 'string', enum: node.workers },
        task: { type: 'string', description: 'What to do, with every fact it needs' },
        owns: { type: 'string', description: 'Files or systems only this worker may change' },
        avoid: { type: 'string', description: 'What it must not touch' },
        done: { type: 'string', description: 'How to tell that it is finished' },
      },
      required: ['worker', 'task', 'done'],
      additionalProperties: false,
    },
    composite: true,
    run: async (args, call) => {
      const worker = String(args.worker);
      const brief = [
        `Your piece of the work:\n${String(args.task)}`,
        args.owns ? `Only you change: ${String(args.owns)}` : '',
        args.avoid ? `Don't touch: ${String(args.avoid)}` : '',
        `It is done when: ${String(args.done)}`,
      ]
        .filter(Boolean)
        .join('\n\n');
      const at = call.frame;
      const since = await ctx.once(`${at.path}/since`, async () => Date.now());
      await board.post(`${at.path}/assigned`, { kind: 'brief', from: 'coordinator', to: worker, text: brief, outside: call.outside }, frame.node);
      let marked = call.outside;
      let conversation: Conversation | undefined;
      let prompt = marked ? wrapOutside(brief, 'the coordinator, after reading outside text') : brief;
      const news = inbox(worker, at.path, since);
      for (let round = 0; ; round++) {
        const spot = { ...at, path: `${at.path}/work${round}`, depth: at.depth + 1 };
        const result = await runAgent(ctx, {
          agent: ctx.agent(worker),
          frame: spot,
          prompt,
          outside: marked,
          conversation,
          guidance: 'You are one of several workers on a shared task. Stay within your piece. When you are done, report what you did, what you checked and what is left.',
          extraTools: [postTool(worker)],
          inbox: (step) => news(round * 1_000 + step),
        });
        conversation = result.conversation;
        marked ||= result.outside;
        let verdict = node.checks.length ? await runChecks(ctx, spot, node.checks, worker) : { passed: true, report: '' };
        if (verdict.passed && node.checker) {
          const seen = await review(ctx, spot, { checker: node.checker, task: brief, report: result.text, outside: marked });
          verdict = seen;
          marked ||= seen.outside;
        }
        if (verdict.passed || round >= node.maxCorrections) {
          const text = verdict.passed ? result.text : `NOT DONE. ${worker} could not get it to pass.\n${verdict.report}\n\nIts last report:\n${result.text}`;
          await board.post(`${at.path}/reported`, { kind: 'report', from: worker, to: 'coordinator', text, outside: marked }, frame.node);
          return { text, outside: marked, failed: !verdict.passed };
        }
        await board.post(`${spot.path}/sentback`, { kind: 'correction', from: node.checker ?? 'checks', to: worker, text: verdict.report, outside: marked }, frame.node);
        prompt = `Your work did not pass yet:\n${verdict.report}\n\nFix it and report again.`;
      }
    },
  };

  const readBoard: Tool = {
    name: 'board.read',
    description: 'Read the whole board.',
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    reads: true,
    run: async () => {
      const posts = await board.read();
      return { text: show(posts) || 'The board is empty.', outside: posts.some((post) => post.outside) };
    },
  };

  const start = await ctx.once(`${frame.path}/started`, async () => Date.now());
  return runAgent(ctx, {
    agent: ctx.agent(node.coordinator),
    frame: { ...frame, path: `${frame.path}/lead` },
    prompt: task,
    outside,
    onlyReads: true,
    guidance: COORDINATES,
    extraTools: [assign, postTool('coordinator'), readBoard],
    inbox: inbox('coordinator', `${frame.path}/lead`, start),
  });
}
