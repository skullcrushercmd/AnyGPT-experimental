import { createHmac, createPublicKey, verify } from 'node:crypto';
import { lookup, splitPath } from '../definitions/expression.ts';
import { render } from '../definitions/template.ts';
import { AppError, notFound } from '../errors.ts';
import { newId, safeEqual, sha256 } from '../ids.ts';
import type { Platform } from '../platform.ts';
import type { Hook } from '../store/records.ts';
import { answerFromChat } from './chat.ts';

export interface HookRequest {
  headers: Record<string, string>;
  query: Record<string, string>;
  body: string;
}

export type HookAnswer = { kind: 'run'; runId: string; created: boolean } | { kind: 'reply'; body: unknown } | { kind: 'ignored'; reason: string };

const FRESH_S = 300;

/** Checks that a request really comes from the app it claims to come from. */
export function verifyHook(kind: Hook['verify'], secret: string, request: HookRequest, now = Date.now()): boolean {
  const { headers, body } = request;
  const hmac = (text: string) => createHmac('sha256', secret).update(text).digest('hex');
  const fresh = (seconds: string | undefined) => seconds !== undefined && Math.abs(now / 1_000 - Number(seconds)) <= FRESH_S;
  switch (kind) {
    case 'github':
      return safeEqual(headers['x-hub-signature-256'] ?? '', `sha256=${hmac(body)}`);
    case 'slack': {
      const at = headers['x-slack-request-timestamp'];
      return fresh(at) && safeEqual(headers['x-slack-signature'] ?? '', `v0=${hmac(`v0:${at}:${body}`)}`);
    }
    case 'discord': {
      const at = headers['x-signature-timestamp'];
      const signature = headers['x-signature-ed25519'];
      if (!fresh(at) || !signature || !/^[0-9a-f]{128}$/i.test(signature) || !/^[0-9a-f]{64}$/i.test(secret)) return false;
      // An Ed25519 key in the form Node reads is this fixed beginning followed by the 32 bytes.
      const key = createPublicKey({ key: Buffer.concat([Buffer.from('302a300506032b6570032100', 'hex'), Buffer.from(secret, 'hex')]), format: 'der', type: 'spki' });
      return verify(null, Buffer.from(at + body), key, Buffer.from(signature, 'hex'));
    }
    case 'token': {
      const given = headers['x-telegram-bot-api-secret-token'] ?? headers['x-webhook-token'] ?? headers['x-gitlab-token'] ?? headers.authorization?.replace(/^Bearer /i, '') ?? '';
      return given !== '' && safeEqual(given, secret);
    }
  }
}

/** Requests from other apps that start a workflow. */
export class Hooks {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  async create(input: Pick<Hook, 'name' | 'workflow' | 'verify' | 'only' | 'answers'> & { secret: string; input?: string; by: string }): Promise<Hook> {
    const { store } = this.platform;
    await store.definitions.get('workflow', input.workflow);
    render(input.input ?? '', {});
    const hook: Hook = {
      id: newId('hook'),
      name: input.name,
      workflow: input.workflow,
      verify: input.verify,
      sealedSecret: store.secrets.seal(input.secret),
      input: input.input ?? '{{body | json}}',
      ...(input.only ? { only: input.only } : {}),
      ...(input.answers ? { answers: true } : {}),
      enabled: true,
      createdBy: input.by,
      createdAt: Date.now(),
    };
    return store.hooks.put(hook.id, hook);
  }

  async receive(id: string, request: HookRequest): Promise<HookAnswer> {
    const { store, runs, telemetry } = this.platform;
    const hook = await store.hooks.find(id);
    if (!hook) throw notFound('The webhook');
    if (!verifyHook(hook.verify, store.secrets.unseal(hook.sealedSecret), request)) {
      telemetry.hooks.add(1, { hook: hook.name, ok: false });
      throw new AppError('bad_signature', 'The signature does not fit', 401);
    }
    telemetry.hooks.add(1, { hook: hook.name, ok: true });
    let body: unknown = request.body;
    const type = request.headers['content-type'] ?? '';
    if (/x-www-form-urlencoded/i.test(type)) {
      const form = Object.fromEntries(new URLSearchParams(request.body));
      body = form.payload ? parse(form.payload) : form;
    } else body = parse(request.body);
    const event = body as Record<string, unknown> | null;

    // Slack and Discord first ask whether anyone is there.
    if (hook.verify === 'slack' && event?.type === 'url_verification') return { kind: 'reply', body: { challenge: event.challenge } };
    if (hook.verify === 'discord' && event?.type === 1) return { kind: 'reply', body: { type: 1 } };
    if (hook.verify === 'github' && request.headers['x-github-event'] === 'ping') return { kind: 'reply', body: { ok: true } };
    if (!hook.enabled) return { kind: 'ignored', reason: 'The webhook is switched off' };
    // A bot that answers its own messages would never stop.
    const message = event?.event as Record<string, unknown> | undefined;
    if (hook.verify === 'slack' && (message?.bot_id || message?.subtype === 'bot_message')) return { kind: 'ignored', reason: 'The message comes from a bot' };

    if (hook.only && String(lookup(body, splitPath(hook.only.path)) ?? '') !== hook.only.value) return { kind: 'ignored', reason: 'This event is not for us' };
    if (hook.answers) {
      const said = textOf(event);
      const question = said && (await answerFromChat(this.platform, said, `someone in ${hook.name}`).catch((error: unknown) => (error instanceof AppError ? undefined : Promise.reject(error as Error))));
      if (question) return { kind: 'ignored', reason: 'It answered a question' };
    }

    const { run, created } = await runs.start({
      workflow: hook.workflow,
      input: asData(render(hook.input, { body, query: request.query, event: request.headers['x-github-event'] ?? message?.type ?? null })),
      trigger: 'webhook',
      triggerRef: hook.id,
      outside: true,
      priority: 2,
      // Apps send an event again when they are not sure it arrived. It still runs only once.
      idempotencyKey: `hook:${hook.id}:${deliveryId(request, event)}`,
      by: `webhook ${hook.name}`,
    });
    // Discord shows an answer within three seconds or an error. This says that one is coming.
    if (hook.verify === 'discord') return { kind: 'reply', body: { type: 5 } };
    return { kind: 'run', runId: run.id, created };
  }
}

function deliveryId(request: HookRequest, event: Record<string, unknown> | null): string {
  return String(request.headers['x-github-delivery'] ?? request.headers['x-gitlab-event-uuid'] ?? event?.event_id ?? event?.update_id ?? event?.id ?? sha256(request.body));
}

/** What a person wrote, in the forms that Slack, Telegram and plain webhooks use. */
function textOf(event: Record<string, unknown> | null): string | undefined {
  const inner = (event?.event ?? event?.message ?? event) as Record<string, unknown> | null | undefined;
  // Slack puts the bot's own name in front when it is mentioned.
  return typeof inner?.text === 'string' ? inner.text.replace(/^\s*<@\w+>\s*/, '') : undefined;
}

/** A template always gives text. When that text is a JSON object or list, the workflow can read its parts. */
export function asData(text: string): unknown {
  return /^\s*[[{]/.test(text) ? parse(text) : text;
}

function parse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}
