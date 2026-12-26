import { spawn } from 'node:child_process';
import { mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import type { ExecOptions, ExecResult, SandboxDriver } from './manager.ts';

/**
 * Runs commands right on this machine, in a folder of their own. There are no walls around it, so it is
 * for trying things out and for tests. The configuration refuses it in production.
 */
export class ProcessDriver implements SandboxDriver {
  readonly name = 'process';
  private readonly root: string;

  constructor(root = join(tmpdir(), 'anygpt-orchestrator-sandboxes')) {
    this.root = root;
  }

  private folder = (id: string) => join(this.root, id);
  /** /workspace stands for the sandbox's own folder. Everything else keeps its place below it. */
  private real = (id: string, path: string) => join(this.folder(id), path);

  async create(id: string): Promise<void> {
    await mkdir(this.real(id, '/workspace'), { recursive: true });
    await mkdir(this.real(id, '/tmp'), { recursive: true });
  }

  async exec(id: string, command: string, options: ExecOptions): Promise<ExecResult> {
    const max = options.maxBytes ?? 200_000;
    const folder = this.folder(id);
    // Commands may name the fixed folders in full, so point those at the real ones.
    const mapped = command.replace(/(^|[\s'"=(:])\/(workspace|tmp)(?=$|[\s'"/):;])/g, (_match, before: string, name: string) => `${before}${folder}/${name}`);
    return new Promise((resolve, reject) => {
      const child = spawn('/bin/bash', ['-c', mapped], {
        cwd: this.real(id, options.cwd ?? '/workspace'),
        env: { PATH: process.env.PATH, HOME: folder, LANG: 'C.UTF-8', ...options.env },
        detached: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      const out = { stdout: '', stderr: '' };
      let truncated = false;
      let timedOut = false;
      for (const name of ['stdout', 'stderr'] as const) {
        child[name].setEncoding('utf8').on('data', (text: string) => {
          const room = max - out[name].length;
          out[name] += text.slice(0, Math.max(0, room));
          if (text.length > room) truncated = true;
        });
      }
      const kill = () => {
        try {
          process.kill(-child.pid!, 'SIGKILL');
        } catch {
          // Already gone.
        }
      };
      const timer = setTimeout(() => {
        timedOut = true;
        kill();
      }, options.timeoutMs ?? 120_000);
      options.signal?.addEventListener('abort', kill, { once: true });
      child.on('error', reject);
      child.on('close', (code) => {
        clearTimeout(timer);
        options.signal?.removeEventListener('abort', kill);
        const back = (text: string) => text.replaceAll(`${folder}/`, '/');
        resolve({ code: timedOut ? 124 : (code ?? 137), stdout: back(out.stdout), stderr: back(out.stderr), timedOut, truncated });
      });
    });
  }

  async read(id: string, path: string, maxBytes: number): Promise<Buffer> {
    const file = this.real(id, path);
    const info = await stat(file).catch(() => undefined);
    if (!info) throw new Error(`There is no file ${path}`);
    if (!info.isFile()) throw new Error(`${path} is not a file`);
    if (info.size > maxBytes) throw new Error(`${path} is too big to read (${info.size} bytes)`);
    return readFile(file);
  }

  async write(id: string, path: string, content: Buffer, mode: number): Promise<void> {
    const file = this.real(id, path);
    await mkdir(dirname(file), { recursive: true });
    await writeFile(file, content, { mode });
  }

  async pause(): Promise<void> {}
  async resume(): Promise<void> {}
  destroy = (id: string) => rm(this.folder(id), { recursive: true, force: true });
  list = () => readdir(this.root).catch(() => []);
}
