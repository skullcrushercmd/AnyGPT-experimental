import { AgentSchema } from '../../definitions/schema.ts';
import { runAgent } from '../../engine/agent.ts';
import type { RunContext } from '../../engine/context.ts';
import type { Tool } from '../../engine/tool.ts';
import type { NetGuard } from '../../net/guard.ts';
import { http } from '../../net/http.ts';
import { isCheck, isSignIn, readPage } from './page.ts';
import { SOURCE_KINDS, type SourceKind, type WebSearch } from './search.ts';

const PAGE_CHARS = 20_000;

export function webTools(options: { search: WebSearch; guard: NetGuard }): Tool[] {
  const { search, guard } = options;

  const find: Tool = {
    name: 'web.search',
    description: 'Search the web. Gives titles, addresses and short descriptions. Open a page with web.fetch before you rely on what it says.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'A few telling words, not a whole sentence' },
        kind: { type: 'string', enum: [...SOURCE_KINDS], description: 'Where to look. Default: web' },
        count: { type: 'integer', minimum: 1, maximum: 20, description: 'How many results. Default: 8' },
      },
      required: ['query'],
      additionalProperties: false,
    },
    reads: true,
    outside: true,
    timeoutMs: 90_000,
    run: async (args, { ctx, signal }) => {
      const { provider, results } = await search.search(String(args.query), {
        kind: args.kind as SourceKind | undefined,
        count: args.count as number | undefined,
        context: { owner: ctx.run.id, priority: ctx.run.priority, signal },
      });
      return {
        text: results.length ? results.map((row, index) => `${index + 1}. ${row.title}\n   ${row.url}\n   ${row.description}`).join('\n') : 'Nothing found. Try other words.',
        data: { provider, results },
      };
    },
  };

  const read: Tool = {
    name: 'web.fetch',
    description: 'Read a web page, or a text or JSON file, at an address. Long pages come in parts: use `from` to read on.',
    parameters: {
      type: 'object',
      properties: {
        url: { type: 'string', description: 'The full address' },
        from: { type: 'integer', minimum: 0, description: 'Start at this character' },
        links: { type: 'boolean', description: 'Also list the links on the page' },
      },
      required: ['url'],
      additionalProperties: false,
    },
    reads: true,
    outside: true,
    timeoutMs: 60_000,
    run: async (args, { signal }) => {
      const url = String(args.url);
      if (!URL.canParse(url)) return { text: `"${url}" is not a full web address.`, failed: true, outside: false };
      const reply = await http(guard, { url, signal, timeoutMs: 30_000, maxBytes: 4_000_000, headers: { accept: 'text/html,application/xhtml+xml,application/json,text/*;q=0.9,*/*;q=0.5', 'accept-language': 'en-US,en;q=0.9' } });
      if (reply.status >= 400) return { text: `The page answered with an error (${reply.status}).`, failed: true, outside: false };
      const type = reply.headers['content-type'] ?? '';
      if (/^(image|audio|video|font)\/|octet-stream|zip|pdf/i.test(type)) return { text: `This is a file (${type}), not a page that can be read as text.`, failed: true, outside: false };
      const body = reply.body.toString('utf8');
      const isPage = /html/i.test(type) || /^\s*<(!doctype|html)/i.test(body);
      const page = isPage ? readPage(body, reply.url) : { title: '', description: '', text: body, links: [] };
      if (isPage && isSignIn(reply.url, page)) return { text: 'This page asks to sign in, so its content can\'t be read.', failed: true, outside: false };
      if (isPage && isCheck(page)) return { text: 'This page only checks the visitor\'s browser and shows nothing else, so its content can\'t be read. Take another page.', failed: true, outside: false };
      const from = Number(args.from ?? 0);
      const part = page.text.slice(from, from + PAGE_CHARS);
      const rest = page.text.length - from - part.length;
      const lines = [
        page.title && `# ${page.title}`,
        `Address: ${reply.url}`,
        '',
        part || '(no text)',
        rest > 0 ? `\n[${rest} more characters. Read on with from=${from + PAGE_CHARS}]` : '',
        args.links ? `\nLinks:\n${page.links.slice(0, 100).map((link) => `- ${link.text}: ${link.url}`).join('\n')}` : '',
      ];
      return { text: lines.join('\n').trim(), data: { url: reply.url, title: page.title, text: part, ...(args.links ? { links: page.links.slice(0, 200) } : {}) } };
    },
  };

  const research: Tool = {
    name: 'web.research',
    description: 'Have a question looked into properly: several searches, reading the pages, comparing them. Gives a short answer with its sources. Takes longer than one search.',
    parameters: {
      type: 'object',
      properties: { question: { type: 'string', description: 'The whole question, with what you already know and what the answer is for' } },
      required: ['question'],
      additionalProperties: false,
    },
    reads: true,
    outside: true,
    composite: true,
    run: async (args, { ctx, frame, agent }) => {
      const path = `${frame.path}/research`;
      const result = await runAgent(ctx, {
        agent: researcher(agent?.model),
        frame: { ...frame, path, depth: frame.depth + 1 },
        prompt: String(args.question),
        outside: false,
        check: async (text) => {
          const { opened, unread } = await grounds(ctx, path, text);
          if (!opened) return { text: 'You have not opened a single page, so this is only what you remember, and that may be wrong or old. Search the web, open the pages that matter, and answer from what they say.', mustAct: true };
          if (unread.length) return { text: `You name these pages, but you never opened them:\n${unread.join('\n')}\nOpen them and check that they say what you claim, or leave them out. Then give your whole answer again.` };
          if (!addresses(text).length) return { text: 'Give your whole answer again, this time with the address of the page that each fact comes from.' };
          return undefined;
        },
      });
      // Whoever reads this has to know when it stands on nothing.
      const { opened, unread } = await grounds(ctx, path, result.text);
      const note = !opened ? 'Careful: no page was opened for this. It is only what the model remembers.' : unread.length ? `Careful: these pages are named above, but were not opened: ${unread.join(', ')}` : '';
      return { text: note ? `${result.text}\n\n${note}` : result.text, outside: true };
    },
  };
  return [find, read, research];
}

/** The web addresses in a text, without what the sentence around them adds. */
export function addresses(text: string): string[] {
  const found = [...text.matchAll(/https?:\/\/[^\s<>"'`|\\\]]+/g)].map(([match]) => {
    let url = match.replace(/[.,;:!?*_]+$/, '');
    // "(see https://a.test/x)" ends before the bracket, "https://a.test/x_(y)" has its own.
    while (url.endsWith(')') && url.split('(').length < url.split(')').length) url = url.slice(0, -1).replace(/[.,;:!?*_]+$/, '');
    return url;
  });
  return [...new Set(found)];
}

const plain = (url: string) => url.replace(/^https?:\/\/(www\.)?/i, '').replace(/#.*$/, '').replace(/\/$/, '').toLowerCase();

/** What an answer stands on: how many pages were opened for it, and which it names without that. */
async function grounds(ctx: RunContext, path: string, text: string): Promise<{ opened: number; unread: string[] }> {
  const calls = (await ctx.services.store.tools.list(ctx.run.id)).filter((call) => call.tool === 'web.fetch' && call.status === 'succeeded' && call.key.startsWith(`${path}/`));
  const read = new Set(calls.flatMap((call) => [(call.args as { url?: string }).url, (call.data as { url?: string } | undefined)?.url]).filter((url) => url !== undefined).map(plain));
  return { opened: calls.length, unread: addresses(text).filter((url) => !read.has(plain(url))) };
}

const researcher = (model?: string) =>
  AgentSchema.parse({
    name: 'researcher',
    description: 'Looks things up on the web',
    model: model === 'auto' ? undefined : model,
    instructions: `You research a question on the web and answer it.

- Search with several different wordings. Ask for docs, papers or GitHub when that fits the question better than the whole web.
- Open the pages that matter. A search result's description is not a source.
- Go to who knows first-hand: the maker's own documentation, the original paper, the official announcement. Use others to check them.
- Look at dates. Say when something may be out of date.
- When sources disagree, say so and say which one you trust more and why.
- Stop when new pages only repeat what you have.

Answer first, in a few sentences. Then the facts that carry it, each with the address of the page it came from. Then what you could not find out.
Never state something as a fact if you didn't read it on a page.`,
    tools: ['web.search', 'web.fetch'],
    skills: [],
    maxSteps: 20,
  });

