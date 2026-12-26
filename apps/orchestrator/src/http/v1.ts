import { Hono } from 'hono';
import { streamSSE } from 'hono/streaming';
import { z } from 'zod';
import { answerFromChat, askInChat } from '../app/chat.ts';
import { AppError, invalid, notFound } from '../errors.ts';
import type { Platform } from '../platform.ts';
import { isFinished, type Run } from '../store/runs.ts';
import type { Env } from './router.ts';

const PREFIX = 'workflow/';

const Part = z.object({ type: z.string(), text: z.string().optional() }).loose();
const ChatBody = z
  .object({
    model: z.string().min(1),
    messages: z.array(z.object({ role: z.string(), content: z.union([z.string(), z.array(Part), z.null()]).optional() }).loose()).min(1),
    stream: z.boolean().optional(),
    stream_options: z.object({ include_usage: z.boolean().optional() }).loose().optional(),
  })
  .loose();

const textOf = (content: string | Array<{ text?: string }> | null | undefined) => (typeof content === 'string' ? content : (content ?? []).map((part) => part.text ?? '').join('\n'));

/** Workflows look like models here, so any app that talks to a model can use them. */
export function modelApi(platform: Platform): Hono<Env> {
  const app = new Hono<Env>();
  const { store, runs } = platform;

  app.get('/v1/models', async (c) => {
    const list = (await store.definitions.list('workflow')).filter(({ spec }) => spec.exposeAsModel);
    return c.json({ object: 'list', data: list.map(({ name, updatedAt }) => ({ id: `${PREFIX}${name}`, object: 'model', created: Math.floor(updatedAt.getTime() / 1_000), owned_by: 'orchestrator' })) });
  });

  app.post('/v1/chat/completions', async (c) => {
    const caller = c.get('caller');
    if (caller.role === 'viewer') throw new AppError('forbidden', 'This needs the role "operator"', 403);
    const parsed = ChatBody.safeParse(await c.req.json().catch(() => null));
    if (!parsed.success) throw invalid(parsed.error.issues.map((issue) => `${issue.path.join('.') || 'body'}: ${issue.message}`).join('; '));
    const { model, messages, stream, stream_options: streamOptions } = parsed.data;
    const name = model.startsWith(PREFIX) ? model.slice(PREFIX.length) : model;
    const workflow = await store.definitions.find('workflow', name);
    if (!workflow?.spec.exposeAsModel) throw notFound(`The model "${model}"`);
    const turns = messages.filter((message) => message.role === 'user' || message.role === 'assistant').map((message) => ({ role: message.role as 'user' | 'assistant', content: textOf(message.content) }));
    const last = turns.pop();
    if (last?.role !== 'user') throw invalid('The last message has to come from the user');

    // "yes 7k2m9q" answers the question a run asked earlier in this chat.
    const answered = await answerFromChat(platform, last.content, caller.name);
    const run = answered
      ? await store.runs.get(answered.runId)
      : (await runs.start({ workflow: name, input: last.content, history: turns, trigger: 'chat', priority: 2, by: caller.name })).run;

    const id = `chatcmpl-${run.id}`;
    const created = Math.floor(Date.now() / 1_000);
    const usage = (ended: Run) => ({ prompt_tokens: ended.inputTokens, completion_tokens: ended.outputTokens, total_tokens: ended.inputTokens + ended.outputTokens });
    const answer = async (ended: Run) => {
      if (ended.status === 'waiting') return askInChat(await store.questions.openFor(ended.id));
      if (ended.status === 'succeeded') return ended.output?.text ?? '';
      throw new AppError(ended.error?.code ?? ended.status, ended.error?.message ?? `The run ${ended.status}`, 502);
    };
    c.header('x-run-id', run.id);

    if (!stream) {
      const ended = await runs.wait(run.id, { signal: c.req.raw.signal });
      return c.json({ id, object: 'chat.completion', created, model, choices: [{ index: 0, message: { role: 'assistant', content: await answer(ended) }, finish_reason: 'stop' }], usage: usage(ended) });
    }

    return streamSSE(c, async (sse) => {
      const send = (delta: object, finish: string | null = null) => sse.writeSSE({ data: JSON.stringify({ id, object: 'chat.completion.chunk', created, model, choices: [{ index: 0, delta, finish_reason: finish }] }) });
      await send({ role: 'assistant', content: '' });
      // Keeps proxies and impatient clients from hanging up while the run works.
      const pulse = setInterval(() => void sse.write(': still working\n\n'), 10_000);
      const gone = new AbortController();
      sse.onAbort(() => gone.abort());
      try {
        const ended = await runs.wait(run.id, { signal: gone.signal });
        const text = await answer(ended);
        for (let at = 0; at < text.length; at += 2_000) await send({ content: text.slice(at, at + 2_000) });
        await send({}, 'stop');
        if (streamOptions?.include_usage) await sse.writeSSE({ data: JSON.stringify({ id, object: 'chat.completion.chunk', created, model, choices: [], usage: usage(ended) }) });
        await sse.writeSSE({ data: '[DONE]' });
      } catch (error) {
        if (gone.signal.aborted) {
          // Nobody listens any more, so the rest would be wasted.
          const now = await store.runs.get(run.id);
          if (!isFinished(now.status) && now.status !== 'waiting') await runs.cancel(run.id);
          return;
        }
        await sse.writeSSE({ data: JSON.stringify({ error: { message: error instanceof AppError ? error.message : 'Something went wrong', code: error instanceof AppError ? error.code : 'internal_error' } }) });
      } finally {
        clearInterval(pulse);
      }
    });
  });
  return app;
}
