import { createHmac } from 'node:crypto';
import { render } from '../definitions/template.ts';
import { errorMessage } from '../errors.ts';
import { newId } from '../ids.ts';
import { askInChat } from './chat.ts';
import { http } from '../net/http.ts';
import type { Platform } from '../platform.ts';
import { truncate } from '../redact.ts';
import type { Notification } from '../store/records.ts';
import type { Run } from '../store/runs.ts';

const ATTEMPTS = 8;

/** Tells other apps when a run ends or needs an answer. Keeps trying when they don't pick up. */
export class Notifier {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  async runChanged(run: Run): Promise<void> {
    const bundle = await this.platform.store.runs.bundle(run.bundleHash);
    const url = bundle.workflow.notifyUrl;
    if (!url || run.trigger === 'eval' || !(bundle.workflow.notifyOn as string[]).includes(run.status)) return;
    const open = run.status === 'waiting' ? await this.platform.store.questions.openFor(run.id) : [];
    const link = this.platform.settings.ORCH_PUBLIC_URL ? `${this.platform.settings.ORCH_PUBLIC_URL.replace(/\/$/, '')}/runs/${run.id}` : undefined;
    const headline = {
      succeeded: `"${run.workflow}" is done`,
      failed: `"${run.workflow}" failed`,
      cancelled: `"${run.workflow}" was cancelled`,
      waiting: `"${run.workflow}" needs an answer`,
      queued: '',
      running: '',
    }[run.status];
    const text = [
      headline,
      run.output?.text && truncate(run.output.text, 1_500),
      run.error?.message,
      open.length ? askInChat(open) : undefined,
      link,
    ]
      .filter(Boolean)
      .join('\n');
    await this.send(url, run.id, {
      event: `run.${run.status}`,
      run: { id: run.id, workflow: run.workflow, status: run.status, output: run.output, error: run.error, costUsd: run.costUsd, startedAt: run.startedAt, finishedAt: run.finishedAt },
      questions: open.map(({ id, code, title, options, tool, args }) => ({ id, code, title, options, tool, args })),
      ...(link ? { link } : {}),
      // The two names under which chat apps expect the message, so their incoming webhooks work as they are.
      text,
      content: truncate(text, 1_900),
    });
  }

  async send(url: string, runId: string, payload: unknown): Promise<void> {
    const note: Notification = { id: newId('note'), runId, url, payload, attempt: 0, createdAt: Date.now() };
    await this.platform.store.notifications.put(note.id, note);
    await this.platform.store.notificationTimers.set(note.id, Date.now());
  }

  async tick(): Promise<number> {
    const { store, log } = this.platform;
    const due = await store.notificationTimers.take(60_000);
    if (!due.length) return 0;
    const secrets = await store.secrets.all();
    await Promise.all(
      due.map(async (id) => {
        const note = await store.notifications.find(id);
        const drop = () => Promise.all([store.notifications.remove(id), store.notificationTimers.clear(id)]);
        if (!note) return void (await drop());
        const body = JSON.stringify(note.payload);
        try {
          const at = String(Math.floor(Date.now() / 1_000));
          const reply = await http(this.platform.guard, {
            url: render(note.url, { secrets }),
            method: 'POST',
            headers: {
              'content-type': 'application/json',
              'x-orchestrator-delivery': note.id,
              'x-orchestrator-timestamp': at,
              'x-orchestrator-signature': `sha256=${createHmac('sha256', store.secrets.sign('notifications')).update(`${at}.${body}`).digest('hex')}`,
            },
            body,
            timeoutMs: 15_000,
            maxBytes: 10_000,
            maxRedirects: 0,
          });
          if (reply.status >= 300) throw new Error(`HTTP ${reply.status}`);
          await drop();
        } catch (error) {
          const attempt = note.attempt + 1;
          if (attempt >= ATTEMPTS) {
            log('warn', 'A notification was given up', { run: note.runId, error: errorMessage(error) });
            await store.runs.addEvent(note.runId, 'notification.failed', { error: errorMessage(error) });
            await drop();
          } else {
            await store.notifications.put(id, { ...note, attempt });
            await store.notificationTimers.set(id, Date.now() + Math.min(5_000 * 2 ** attempt, 3_600_000));
          }
        }
      }),
    );
    return due.length;
  }
}
