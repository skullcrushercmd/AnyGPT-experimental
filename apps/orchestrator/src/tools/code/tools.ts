import type { SandboxProfile } from '../../definitions/schema.ts';
import { errorMessage } from '../../errors.ts';
import type { Tool, ToolCallContext, ToolOutput } from '../../engine/tool.ts';
import { sandboxProfile } from '../../engine/checks.ts';
import type { NetGuard } from '../../net/guard.ts';
import type { Sandbox } from '../../sandbox/manager.ts';
import { applyEdit, checkPath } from './edit.ts';
import { GitHub } from './github.ts';

const ROOT = '/workspace';

async function open(call: ToolCallContext): Promise<{ sandbox: Sandbox; profile: SandboxProfile }> {
  const profile = sandboxProfile(call.ctx, call.frame, call.agent?.name);
  const scope = profile.scope === 'agent' ? (call.agent?.name ?? 'run') : 'run';
  return { profile, sandbox: await call.ctx.services.sandboxes.open(call.ctx.run.id, scope, profile) };
}

const quote = (text: string) => `'${text.replace(/'/g, `'\\''`)}'`;
const object = (properties: Record<string, unknown>, required: string[] = []) => ({ type: 'object', properties, ...(required.length ? { required } : {}), additionalProperties: false });
const tell = (work: (args: Record<string, unknown>, call: ToolCallContext) => Promise<ToolOutput>) => async (args: Record<string, unknown>, call: ToolCallContext) => {
  try {
    return await work(args, call);
  } catch (error) {
    // Wrong paths and misplaced edits are for the agent to correct.
    if (error instanceof Error && error.constructor === Error) return { text: errorMessage(error), failed: true };
    throw error;
  }
};

/** Keeps the old content, so a change can be taken back. */
async function change(call: ToolCallContext, sandbox: Sandbox, path: string, content: string): Promise<void> {
  const { kv } = call.ctx.services.store;
  const before = await sandbox.read(path, 2_000_000).then((bytes) => bytes.toString('base64')).catch(() => null);
  const key = kv.key('undo', call.ctx.run.id);
  await kv.cmd('RPUSH', key, JSON.stringify({ sandbox: sandbox.id, path, before }));
  await kv.cmd('LTRIM', key, -200, -1);
  await sandbox.write(path, content);
}

const numbered = (text: string, from: number) => text.split('\n').map((line, index) => `${from + index}\t${line}`).join('\n');

export function codeTools(options: { guard: NetGuard; githubUrl?: string }): Tool[] {
  const github = new GitHub(options.guard, options.githubUrl);
  return [
    {
      name: 'sandbox.run',
      inside: true,
      description: `Run a shell command in your own machine, which is thrown away afterwards. Files live in ${ROOT}. Each call starts there, in a new shell.`,
      parameters: object({ command: { type: 'string' }, cwd: { type: 'string', description: `Folder to run in. Default: ${ROOT}` }, timeoutSeconds: { type: 'integer', minimum: 1, maximum: 3_600 } }, ['command']),
      outside: false,
      timeoutMs: 3_700_000,
      run: tell(async (args, call) => {
        const { sandbox, profile } = await open(call);
        const result = await sandbox.exec(String(args.command), {
          cwd: args.cwd ? checkPath(String(args.cwd)) : ROOT,
          timeoutMs: args.timeoutSeconds ? Number(args.timeoutSeconds) * 1_000 : profile.commandTimeoutMs,
          signal: call.signal,
        });
        const parts = [
          result.timedOut ? 'Stopped: it took too long.' : `Exit code ${result.code}`,
          result.stdout && `Output:\n${result.stdout.trimEnd()}`,
          result.stderr && `Errors:\n${result.stderr.trimEnd()}`,
          result.truncated && '[The output was cut]',
        ];
        // With a network, a command can bring in anything from outside.
        return { text: parts.filter(Boolean).join('\n\n'), data: { code: result.code, stdout: result.stdout, stderr: result.stderr }, failed: result.code !== 0, outside: profile.network === 'internet' };
      }),
    },
    {
      name: 'code.list',
      description: 'List the files below a folder. Leaves out .git, node_modules and build output.',
      parameters: object({ path: { type: 'string', description: `Default: ${ROOT}` }, depth: { type: 'integer', minimum: 1, maximum: 10 } }),
      reads: true,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const path = checkPath(String(args.path ?? ROOT));
        const result = await sandbox.exec(
          `find ${quote(path)} -maxdepth ${Number(args.depth ?? 4)} \\( -name .git -o -name node_modules -o -name dist -o -name target -o -name .venv -o -name __pycache__ \\) -prune -o -type f -printf '%s\\t%P\\n' | sort -k2 | head -n 600`,
          { signal: call.signal },
        );
        return { text: result.stdout.trim() || 'Nothing there.', failed: result.code !== 0 };
      }),
    },
    {
      name: 'code.search',
      description: 'Search the files for a pattern (extended regular expression). Shows file, line and text.',
      parameters: object({ pattern: { type: 'string' }, path: { type: 'string' }, files: { type: 'string', description: 'Only files like this, for example *.ts' }, ignoreCase: { type: 'boolean' } }, ['pattern']),
      reads: true,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const flags = ['-rnIE', args.ignoreCase ? '-i' : '', args.files ? `--include=${quote(String(args.files))}` : '', ...['.git', 'node_modules', 'dist', 'target', '.venv'].map((name) => `--exclude-dir=${name}`)];
        const result = await sandbox.exec(`grep ${flags.filter(Boolean).join(' ')} -e ${quote(String(args.pattern))} -- ${quote(checkPath(String(args.path ?? ROOT)))} | cut -c1-400 | head -n 200`, { signal: call.signal });
        const text = result.stdout.trim().replaceAll(`${ROOT}/`, '');
        return { text: text || result.stderr.trim() || 'No match.' };
      }),
    },
    {
      name: 'code.read',
      description: 'Read a file, with line numbers.',
      parameters: object({ path: { type: 'string' }, from: { type: 'integer', minimum: 1, description: 'First line' }, lines: { type: 'integer', minimum: 1, maximum: 2_000, description: 'Default: 400' } }, ['path']),
      reads: true,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const content = (await sandbox.read(checkPath(String(args.path)), 2_000_000)).toString('utf8');
        const all = content.split('\n');
        const from = Number(args.from ?? 1);
        const part = all.slice(from - 1, from - 1 + Number(args.lines ?? 400));
        const rest = all.length - (from - 1) - part.length;
        return { text: `${numbered(part.join('\n'), from)}${rest > 0 ? `\n[${rest} more lines]` : ''}`, data: { text: part.join('\n'), lines: all.length } };
      }),
    },
    {
      name: 'code.write',
      inside: true,
      description: 'Write a whole file. Makes the folders it needs. To change part of a file, use code.edit.',
      parameters: object({ path: { type: 'string' }, content: { type: 'string' } }, ['path', 'content']),
      repeatable: true,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const path = checkPath(String(args.path), ROOT, true);
        await change(call, sandbox, path, String(args.content));
        return { text: `Wrote ${path} (${String(args.content).split('\n').length} lines).` };
      }),
    },
    {
      name: 'code.edit',
      inside: true,
      description: 'Replace one piece of a file. `find` has to fit exactly one place, so include a few lines around the change. Indentation may differ.',
      parameters: object(
        { path: { type: 'string' }, find: { type: 'string', description: 'The text as it is now' }, replace: { type: 'string', description: 'The text as it should be' }, everywhere: { type: 'boolean', description: 'Replace every place where it occurs exactly' } },
        ['path', 'find', 'replace'],
      ),
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const path = checkPath(String(args.path), ROOT, true);
        const current = (await sandbox.read(path, 2_000_000)).toString('utf8');
        const result = applyEdit(current, String(args.find), String(args.replace), args.everywhere === true);
        await change(call, sandbox, path, result.content);
        return { text: `Changed ${path}.${result.how === 'landmarks' ? ' The place was found by a few of its lines, so check that nothing else went with it.' : ''}\n${result.preview}` };
      }),
    },
    {
      name: 'code.undo',
      inside: true,
      description: 'Take back the last changes made with code.write and code.edit.',
      parameters: object({ steps: { type: 'integer', minimum: 1, maximum: 50, description: 'Default: 1' } }),
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const { kv } = call.ctx.services.store;
        const undone: string[] = [];
        for (let step = 0; step < Number(args.steps ?? 1); step++) {
          const text = await kv.cmd<string | null>('RPOP', kv.key('undo', call.ctx.run.id));
          if (!text) break;
          const entry = JSON.parse(text) as { path: string; before: string | null };
          if (entry.before === null) await sandbox.exec(`rm -f -- ${quote(entry.path)}`);
          else await sandbox.write(entry.path, Buffer.from(entry.before, 'base64'));
          undone.push(entry.path);
        }
        return { text: undone.length ? `Took back: ${undone.join(', ')}` : 'There is nothing to take back.' };
      }),
    },
    {
      name: 'code.diff',
      description: 'Show what has changed since the code was checked out.',
      parameters: object({ path: { type: 'string', description: 'Folder of the repository. Default: the work folder' } }),
      reads: true,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const result = await sandbox.exec('git add -AN . && git --no-pager diff --stat HEAD && git --no-pager diff HEAD', { cwd: checkPath(String(args.path ?? ROOT)), signal: call.signal });
        return { text: result.stdout.trim() || result.stderr.trim() || 'Nothing has changed.', failed: result.code !== 0 };
      }),
    },
    {
      name: 'code.checkout',
      inside: true,
      description: 'Get a GitHub repository into the work folder. Works for private ones when the key GITHUB_TOKEN is saved.',
      parameters: object({ repo: { type: 'string', description: 'owner/name', pattern: '^[\\w.-]+/[\\w.-]+$' }, ref: { type: 'string', description: 'Branch, tag or commit. Default: the main branch' }, folder: { type: 'string', description: `Default: ${ROOT}` } }, ['repo']),
      repeatable: true,
      reads: true,
      outside: true,
      timeoutMs: 600_000,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const folder = checkPath(String(args.folder ?? ROOT), ROOT, true);
        const token = (await call.ctx.services.store.secrets.all()).GITHUB_TOKEN;
        const repo = String(args.repo);
        const ref = args.ref ? String(args.ref) : await github.defaultBranch(repo, token, call.signal);
        const { archive, commit } = await github.download(repo, ref, token, call.signal);
        await sandbox.write('/tmp/repo.tar.gz', archive);
        // The key stays here. The sandbox only ever gets the files.
        const unpack = [
          `mkdir -p ${quote(folder)}`,
          `tar -xzf /tmp/repo.tar.gz --strip-components=1 -C ${quote(folder)}`,
          'rm -f /tmp/repo.tar.gz',
          `cd ${quote(folder)}`,
          'git init -q 2>/dev/null',
          'git add -A',
          `git -c user.name=orchestrator -c user.email=orchestrator@localhost commit -q --allow-empty -m ${quote(`${repo} at ${commit}`)}`,
          `printf '%s' ${quote(JSON.stringify({ repo, ref, commit }))} > .git/orchestrator.json`,
        ].join(' && ');
        const result = await sandbox.exec(unpack, { timeoutMs: 300_000, signal: call.signal });
        if (result.code !== 0) return { text: `The code could not be unpacked: ${result.stderr}`, failed: true, outside: false };
        return { text: `${repo} at ${ref} (${commit.slice(0, 10)}) is in ${folder}.`, data: { repo, ref, commit }, outside: false };
      }),
    },
    {
      name: 'code.publish',
      description: 'Put the changes of a checked-out repository on a new or existing branch on GitHub, and open a pull request if wanted. Never writes to the main branch.',
      parameters: object(
        {
          branch: { type: 'string', pattern: '^[\\w./-]{1,200}$' },
          message: { type: 'string', description: 'The commit message' },
          pullRequest: { type: 'object', properties: { title: { type: 'string' }, body: { type: 'string' } }, required: ['title', 'body'], additionalProperties: false },
          folder: { type: 'string' },
        },
        ['branch', 'message'],
      ),
      usesKey: true,
      timeoutMs: 600_000,
      run: tell(async (args, call) => {
        const { sandbox } = await open(call);
        const folder = checkPath(String(args.folder ?? ROOT));
        const token = (await call.ctx.services.store.secrets.all()).GITHUB_TOKEN;
        if (!token) return { text: 'Save a GitHub key as GITHUB_TOKEN first.', failed: true };
        const origin = JSON.parse((await sandbox.read(`${folder}/.git/orchestrator.json`)).toString()) as { repo: string; ref: string; commit: string };
        const listed = await sandbox.exec('git add -A && git --no-pager diff --cached --name-status --no-renames -z HEAD', { cwd: folder, signal: call.signal });
        const fields = listed.stdout.split('\0').filter(Boolean);
        const files = [];
        for (let i = 0; i + 1 < fields.length; i += 2) {
          const path = fields[i + 1]!;
          checkPath(`${folder}/${path}`, folder, true);
          const deleted = fields[i] === 'D';
          const mode = deleted ? '' : (await sandbox.exec(`git ls-files -s -- ${quote(path)}`, { cwd: folder })).stdout.slice(0, 6);
          files.push({ path, mode, content: deleted ? null : await sandbox.read(`${folder}/${path}`, 20_000_000) });
        }
        if (!files.length) return { text: 'There are no changes to publish.', failed: true };
        const result = await github.publish({
          repo: origin.repo,
          base: origin,
          branch: String(args.branch),
          message: String(args.message),
          files,
          pullRequest: args.pullRequest as { title: string; body: string } | undefined,
          token,
          signal: call.signal,
        });
        return { text: `Published ${files.length} files to ${origin.repo}, branch ${String(args.branch)}.${result.pullRequest ? ` Pull request: ${result.pullRequest}` : ''}`, data: result };
      }),
    },
  ];
}
