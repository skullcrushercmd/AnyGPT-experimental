import { SandboxProfileSchema, type SandboxProfile } from '../definitions/schema.ts';
import { AppError, errorMessage } from '../errors.ts';
import { sha256 } from '../ids.ts';
import type { Store } from '../store/index.ts';
import { withLock, type SandboxRecord } from '../store/records.ts';

export interface ExecResult {
  code: number;
  stdout: string;
  stderr: string;
  timedOut: boolean;
  truncated: boolean;
}

export interface ExecOptions {
  cwd?: string;
  env?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
  maxBytes?: number;
}

export interface Sandbox {
  id: string;
  exec(command: string, options?: ExecOptions): Promise<ExecResult>;
  read(path: string, maxBytes?: number): Promise<Buffer>;
  write(path: string, content: Buffer | string, mode?: number): Promise<void>;
}

/** What a kind of sandbox has to be able to do. */
export interface SandboxDriver {
  readonly name: string;
  create(id: string, profile: SandboxProfile): Promise<void>;
  exec(id: string, command: string, options: ExecOptions): Promise<ExecResult>;
  read(id: string, path: string, maxBytes: number): Promise<Buffer>;
  write(id: string, path: string, content: Buffer, mode: number): Promise<void>;
  pause(id: string): Promise<void>;
  resume(id: string): Promise<void>;
  /** Removing one that is already gone is fine. */
  destroy(id: string): Promise<void>;
  /** Everything it runs, also what this platform has lost track of. */
  list(): Promise<string[]>;
}

export interface SandboxManager {
  /** The sandbox for this run, or for one agent in it. Made on first use. */
  open(runId: string, scope: string, profile: SandboxProfile): Promise<Sandbox>;
  /** Freezes a run's sandboxes while it waits. */
  pause(runId: string): Promise<void>;
  close(runId: string): Promise<void>;
}

const MAX_OUTPUT = 200_000;
const CREATE_MS = 10 * 60_000;

export class Sandboxes implements SandboxManager {
  private readonly store: Store;
  private readonly driver: SandboxDriver | undefined;
  private readonly most: number;
  private readonly opening = new Map<string, Promise<void>>();

  constructor(options: { store: Store; driver?: SandboxDriver; maxInstances: number }) {
    this.store = options.store;
    this.driver = options.driver;
    this.most = options.maxInstances;
  }

  get available(): boolean {
    return this.driver !== undefined;
  }

  async open(runId: string, scope: string, profile: SandboxProfile): Promise<Sandbox> {
    const { driver } = this;
    if (!driver) throw new AppError('no_sandbox', 'No sandbox is set up. Set ORCH_SANDBOX=incus to let agents run commands and work on code', 503);
    const id = `orch-${sha256(`${this.store.kv.prefix}${runId}/${scope}`).slice(0, 20)}`;
    let ready = this.opening.get(id);
    if (!ready) {
      ready = this.prepare(driver, id, runId, scope, profile).finally(() => this.opening.delete(id));
      this.opening.set(id, ready);
    }
    await ready;
    return {
      id,
      exec: (command, options = {}) => driver.exec(id, command, { maxBytes: MAX_OUTPUT, timeoutMs: profile.commandTimeoutMs, ...options }),
      read: (path, maxBytes = 5_000_000) => driver.read(id, path, maxBytes),
      write: (path, content, mode = 0o644) => driver.write(id, path, Buffer.from(content), mode),
    };
  }

  private async prepare(driver: SandboxDriver, id: string, runId: string, scope: string, profile: SandboxProfile): Promise<void> {
    const known = await this.store.sandboxes.find(id);
    if (known?.state === 'running') {
      if (Date.now() - known.lastUsedAt > 60_000) await this.store.sandboxes.put(id, { ...known, lastUsedAt: Date.now() });
      return;
    }
    // Two workers can only meet here when one of them has lost the run, but then they must not both build it.
    for (let round = 0; ; round++) {
      const done = await withLock(this.store.kv, `sandbox:${id}`, CREATE_MS, async () => {
        const current = await this.store.sandboxes.find(id);
        if (current?.state === 'running') return true;
        if (current) await driver.resume(id);
        else {
          if ((await this.store.sandboxes.list()).length >= this.most) throw new AppError('sandboxes_full', `All ${this.most} sandboxes are in use`, 503);
          await driver.destroy(id); // Left over from an attempt that broke off.
          await driver.create(id, profile);
          try {
            for (const command of profile.setup) {
              const result = await driver.exec(id, command, { cwd: '/', timeoutMs: CREATE_MS, maxBytes: 20_000 });
              if (result.code !== 0) throw new AppError('sandbox_setup', `The sandbox could not be set up. "${command}" ended with ${result.code}: ${(result.stderr || result.stdout).slice(-1_000)}`, 422);
            }
          } catch (error) {
            await driver.destroy(id).catch(() => undefined);
            throw error;
          }
        }
        const now = Date.now();
        await this.store.sandboxes.put(id, { id, runId, scope, driver: driver.name, state: 'running', createdAt: current?.createdAt ?? now, lastUsedAt: now });
        return true;
      });
      if (done) return;
      if (round > 600) throw new AppError('sandbox_busy', 'The sandbox is still being prepared by another worker', 503);
      await new Promise((resolve) => setTimeout(resolve, 1_000));
    }
  }

  private async ofRun(runId: string): Promise<SandboxRecord[]> {
    return (await this.store.sandboxes.list()).filter((record) => record.runId === runId);
  }

  async pause(runId: string): Promise<void> {
    if (!this.driver) return;
    for (const record of await this.ofRun(runId)) {
      if (record.state !== 'running') continue;
      await this.driver.pause(record.id);
      await this.store.sandboxes.put(record.id, { ...record, state: 'paused' });
    }
  }

  async close(runId: string): Promise<void> {
    if (!this.driver) return;
    for (const record of await this.ofRun(runId)) await this.remove(record.id);
  }

  async remove(id: string): Promise<void> {
    await this.driver?.destroy(id);
    await this.store.sandboxes.remove(id);
  }

  /** Clears away what no run needs any more: too old, or left behind by a crash. */
  async reap(maxAgeMs: number, isAlive: (runId: string) => Promise<boolean>): Promise<string[]> {
    if (!this.driver) return [];
    const removed: string[] = [];
    const records = await this.store.sandboxes.list();
    for (const record of records) {
      if (Date.now() - record.lastUsedAt < maxAgeMs && (await isAlive(record.runId))) continue;
      await this.remove(record.id).then(() => removed.push(record.id), () => undefined);
    }
    const known = new Set(records.map((record) => record.id));
    for (const id of await this.driver.list()) {
      if (known.has(id) || (await this.store.kv.cmd<number>('EXISTS', this.store.kv.key('lock', `sandbox:${id}`)))) continue;
      // It may have been made in the moment between the two lists.
      if (await this.store.sandboxes.find(id)) continue;
      await this.driver.destroy(id).then(() => removed.push(id), () => undefined);
    }
    return removed;
  }

  /** Tries out a sandbox from start to end. */
  async test(): Promise<{ ok: boolean; ms: number; message: string }> {
    const { driver } = this;
    if (!driver) return { ok: false, ms: 0, message: 'No sandbox is set up' };
    const id = `orch-test-${sha256(String(Math.random())).slice(0, 12)}`;
    const started = Date.now();
    try {
      await driver.create(id, SandboxProfileSchema.parse({}));
      await driver.write(id, '/workspace/hello.txt', Buffer.from('hello'), 0o644);
      const result = await driver.exec(id, 'cat hello.txt', { cwd: '/workspace', timeoutMs: 30_000 });
      return { ok: result.stdout === 'hello', ms: Date.now() - started, message: result.stdout === 'hello' ? 'A sandbox started, ran a command and is gone again' : `It answered: ${result.stdout}${result.stderr}` };
    } catch (error) {
      return { ok: false, ms: Date.now() - started, message: errorMessage(error) };
    } finally {
      await driver.destroy(id).catch(() => undefined);
    }
  }
}
