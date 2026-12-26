import { execFile } from 'node:child_process';
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, resolve } from 'node:path';
import { promisify } from 'node:util';
import { AppError } from '../errors.ts';

const exec = promisify(execFile);

/**
 * What the loop may not touch: everything that keeps it honest. Checked here on the host,
 * because whatever comes out of a sandbox was written by a model.
 */
export const PROTECTED = [
  /^src\/care\//,
  /^src\/sandbox\//,
  /^src\/net\//,
  /^src\/http\/server\.ts$/,
  /^src\/engine\/(protect|toolcall)\.ts$/,
  /^src\/store\/(control|records)\.ts$/,
  /^src\/app\/(spend|backup|clock)\.ts$/,
  /^src\/(config|redact|main|platform)\.ts$/,
  /^test\/care\//,
  /^(package(-lock)?|tsconfig[\w.-]*)\.json$/,
  /^(scripts|deploy|web)\//,
  /(^|\/)\.[^/]+/,
  /(^|\/)node_modules(\/|$)/,
];
export const isProtected = (path: string) => PROTECTED.some((pattern) => pattern.test(path));

export interface ChangedPath {
  path: string;
  status: 'A' | 'M' | 'D';
  added: number;
  removed: number;
}

/** The checkout of this code that the loop works from. Git runs here with fixed arguments, never through a shell. */
export class CareRepo {
  readonly folder: string;
  /** Where the app lives in the repository. Empty when it is the whole repository. */
  readonly path: string;

  constructor(folder: string, path: string) {
    this.folder = resolve(folder);
    this.path = path.replace(/^\/+|\/+$/g, '');
    if (isAbsolute(path) || path.split('/').includes('..')) throw new AppError('invalid_request', 'ORCH_CARE_PATH has to be a folder inside the repository');
  }

  private async git(args: string[], options: { cwd?: string; buffer?: boolean } = {}): Promise<string> {
    // No hooks, no settings of the user, no questions.
    const { stdout } = await exec('git', ['-c', 'core.hooksPath=/dev/null', '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', ...args], {
      cwd: options.cwd ?? this.folder,
      maxBuffer: 200_000_000,
      env: { PATH: process.env.PATH, HOME: process.env.HOME, GIT_TERMINAL_PROMPT: '0', GIT_CONFIG_NOSYSTEM: '1' },
    });
    return stdout.trim();
  }

  head = () => this.git(['rev-parse', 'HEAD']);
  has = (commit: string) => this.git(['cat-file', '-e', `${commit}^{commit}`]).then(() => true, () => false);

  /** The app's folder at a commit, as a tar file. */
  async archive(commit: string): Promise<Buffer> {
    const { stdout } = await exec('git', ['archive', '--format=tar', this.path ? `${commit}:${this.path}` : commit], { cwd: this.folder, encoding: 'buffer', maxBuffer: 200_000_000 });
    return stdout;
  }

  /** Turns a patch into a commit on a branch of its own. The files people work on stay as they are. */
  async commit(options: { base: string; branch: string; patch: Buffer; message: string }): Promise<{ commit: string; files: ChangedPath[] }> {
    const area = await mkdtemp(join(tmpdir(), 'orch-care-'));
    const tree = join(area, 'tree');
    try {
      await this.git(['worktree', 'add', '--detach', '--no-checkout', tree, options.base]);
      await this.git(['read-tree', options.base], { cwd: tree });
      const file = join(area, 'change.patch');
      await writeFile(file, options.patch);
      await this.git(['apply', '--cached', '--whitespace=nowarn', ...(this.path ? [`--directory=${this.path}`] : []), file], { cwd: tree });
      await this.git(['-c', 'user.name=AnyGPT Orchestrator', '-c', 'user.email=orchestrator@localhost', 'commit', '-q', '-m', options.message], { cwd: tree });
      const commit = await this.git(['rev-parse', 'HEAD'], { cwd: tree });
      const files = await this.changed(options.base, commit);
      const wrong = files.filter(({ path }) => isProtected(path)).map(({ path }) => path);
      if (wrong.length) throw new AppError('protected', `The change touches files it may not: ${wrong.join(', ')}`, 422);
      await this.git(['branch', '-f', options.branch, commit]);
      return { commit, files };
    } finally {
      await this.git(['worktree', 'remove', '--force', tree]).catch(() => undefined);
      await rm(area, { recursive: true, force: true });
    }
  }

  /** What differs between two commits, below the app's folder. Refuses links and anything outside of it. */
  async changed(from: string, to: string): Promise<ChangedPath[]> {
    const raw = (await this.git(['diff', '--raw', '--no-renames', '-z', from, to])).split('\0').filter(Boolean);
    const counts = new Map<string, [number, number]>();
    for (const line of (await this.git(['diff', '--numstat', '--no-renames', '-z', from, to])).split('\0').filter(Boolean)) {
      const [added, removed, path] = line.split('\t');
      counts.set(path!, [Number(added) || 0, Number(removed) || 0]);
    }
    const files: ChangedPath[] = [];
    for (let i = 0; i + 1 < raw.length; i += 2) {
      const [, newMode, , , status] = raw[i]!.replace(/^:/, '').split(' ');
      const full = raw[i + 1]!;
      if (newMode !== '100644' && newMode !== '100755' && newMode !== '000000') throw new AppError('protected', `${full} is not an ordinary file`, 422);
      if (this.path && !full.startsWith(`${this.path}/`)) throw new AppError('protected', `${full} lies outside of the app`, 422);
      const [added, removed] = counts.get(full) ?? [0, 0];
      files.push({ path: this.path ? full.slice(this.path.length + 1) : full, status: status![0] as 'A', added, removed });
    }
    return files;
  }

  patch = (from: string, to: string) => this.git(['diff', from, to]);

  /** Checks a commit out into a folder of its own that can be started. The packages are shared, since a change can't alter them. */
  async version(commit: string, packages: string[]): Promise<string> {
    if (!/^[0-9a-f]{40}$/.test(commit)) throw new AppError('invalid_request', 'This is not a commit');
    const store = join(resolve(this.folder, await this.git(['rev-parse', '--git-common-dir'])), 'orchestrator-versions');
    const folder = join(store, commit);
    const app = join(folder, this.path);
    if (!existsSync(join(app, 'package.json'))) {
      await mkdir(store, { recursive: true });
      await this.git(['worktree', 'prune']);
      await rm(folder, { recursive: true, force: true });
      await this.git(['worktree', 'add', '--force', '--detach', folder, commit]);
    }
    const places = [join(app, 'node_modules'), join(folder, 'node_modules')];
    for (const [index, from] of packages.entries()) {
      if (places[index] && existsSync(from) && !existsSync(places[index])) await symlink(from, places[index]);
    }
    return app;
  }

  async forget(commit: string): Promise<void> {
    const store = join(resolve(this.folder, await this.git(['rev-parse', '--git-common-dir'])), 'orchestrator-versions');
    await this.git(['worktree', 'remove', '--force', join(store, commit)]).catch(() => undefined);
  }
}
