import type { Tool } from '../engine/tool.ts';

const OUTSIDE = 'outside';

export const memoryTools = (): Tool[] => [
  {
    name: 'memory.save',
    description: 'Keep a note for later work: a fact, a decision, or what did and didn\'t work. One thing per note, written so that it makes sense on its own.',
    parameters: {
      type: 'object',
      properties: { text: { type: 'string', maxLength: 4_000 }, tags: { type: 'array', items: { type: 'string' }, maxItems: 10 } },
      required: ['text'],
      additionalProperties: false,
    },
    repeatable: true,
    run: async (args, { ctx, agent, outside, frame }) => {
      const note = await ctx.services.store.memory.save({
        namespace: agent?.memory ?? frame.workflow.name,
        text: String(args.text),
        // A note written after reading outside text stays marked, so it can't smuggle anything into a later run.
        tags: [...((args.tags as string[] | undefined) ?? []).filter((tag) => tag !== OUTSIDE), ...(outside ? [OUTSIDE] : [])],
        runId: ctx.run.id,
        agent: agent?.name,
      });
      return { text: note.seen > 1 ? 'That was already noted. Its count went up.' : 'Noted.' };
    },
  },
  {
    name: 'memory.search',
    description: 'Look through the notes from earlier work.',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string' }, limit: { type: 'integer', minimum: 1, maximum: 30 } },
      required: ['query'],
      additionalProperties: false,
    },
    reads: true,
    run: async (args, { ctx, agent, frame }) => {
      const found = await ctx.services.store.memory.search(agent?.memory ?? frame.workflow.name, String(args.query), Number(args.limit ?? 8));
      return {
        text: found.length ? found.map((note) => `- ${note.text} (${new Date(note.lastAt).toISOString().slice(0, 10)})`).join('\n') : 'No note fits.',
        data: found,
        outside: found.some((note) => note.tags.includes(OUTSIDE)),
      };
    },
  },
];
