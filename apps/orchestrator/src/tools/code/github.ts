import { AppError } from '../../errors.ts';
import type { NetGuard } from '../../net/guard.ts';
import { http } from '../../net/http.ts';

export interface ChangedFile {
  path: string;
  /** Git's file mode, such as 100644. */
  mode: string;
  /** `null`: the file is gone. */
  content: Buffer | null;
}

/** The few parts of GitHub's API that getting and publishing code need. Runs on the worker, where the key is. */
export class GitHub {
  private readonly guard: NetGuard;
  private readonly base: string;

  constructor(guard: NetGuard, base = 'https://api.github.com') {
    this.guard = guard;
    this.base = base;
  }

  private async call(method: string, path: string, options: { token?: string; body?: unknown; signal?: AbortSignal; raw?: boolean; allow?: number[] }) {
    const reply = await http(this.guard, {
      url: `${this.base}${path}`,
      method,
      headers: {
        accept: 'application/vnd.github+json',
        'x-github-api-version': '2022-11-28',
        ...(options.token ? { authorization: `Bearer ${options.token}` } : {}),
        ...(options.body ? { 'content-type': 'application/json' } : {}),
      },
      body: options.body ? JSON.stringify(options.body) : undefined,
      timeoutMs: 120_000,
      maxBytes: 300_000_000,
      signal: options.signal,
    });
    if (reply.status >= 400 && !options.allow?.includes(reply.status)) {
      let message = `HTTP ${reply.status}`;
      try {
        message = (JSON.parse(reply.body.toString()) as { message: string }).message;
      } catch {
        // The status has to do.
      }
      throw new AppError('github_error', `GitHub said: ${message}`, 502);
    }
    return { status: reply.status, body: reply.body, json: options.raw ? undefined : (JSON.parse(reply.body.toString() || 'null') as Record<string, unknown>) };
  }

  async defaultBranch(repo: string, token?: string, signal?: AbortSignal): Promise<string> {
    return String((await this.call('GET', `/repos/${repo}`, { token, signal })).json!.default_branch);
  }

  async download(repo: string, ref: string, token?: string, signal?: AbortSignal): Promise<{ archive: Buffer; commit: string }> {
    const commit = String((await this.call('GET', `/repos/${repo}/commits/${encodeURIComponent(ref)}`, { token, signal })).json!.sha);
    const { body } = await this.call('GET', `/repos/${repo}/tarball/${commit}`, { token, signal, raw: true });
    return { archive: body, commit };
  }

  async publish(input: {
    repo: string;
    base: { ref: string; commit: string };
    branch: string;
    message: string;
    files: ChangedFile[];
    pullRequest?: { title: string; body: string };
    token: string;
    signal?: AbortSignal;
  }): Promise<{ commit: string; branch: string; pullRequest?: string }> {
    const { repo, token, signal, branch } = input;
    const main = await this.defaultBranch(repo, token, signal);
    if (branch === main || branch === input.base.ref) throw new AppError('invalid_request', `Changes go on a branch of their own, not on "${branch}"`, 400);
    const existing = await this.call('GET', `/repos/${repo}/git/ref/heads/${branch}`, { token, signal, allow: [404] });
    const parent = existing.status === 404 ? input.base.commit : String((existing.json!.object as { sha: string }).sha);
    const baseTree = String(((await this.call('GET', `/repos/${repo}/git/commits/${input.base.commit}`, { token, signal })).json!.tree as { sha: string }).sha);
    const tree = [];
    for (const file of input.files) {
      if (!file.content) tree.push({ path: file.path, mode: '100644', type: 'blob', sha: null });
      else {
        const blob = await this.call('POST', `/repos/${repo}/git/blobs`, { token, signal, body: { content: file.content.toString('base64'), encoding: 'base64' } });
        tree.push({ path: file.path, mode: file.mode || '100644', type: 'blob', sha: String(blob.json!.sha) });
      }
    }
    const newTree = await this.call('POST', `/repos/${repo}/git/trees`, { token, signal, body: { base_tree: baseTree, tree } });
    const commit = await this.call('POST', `/repos/${repo}/git/commits`, { token, signal, body: { message: input.message, tree: newTree.json!.sha, parents: [parent] } });
    const sha = String(commit.json!.sha);
    if (existing.status === 404) await this.call('POST', `/repos/${repo}/git/refs`, { token, signal, body: { ref: `refs/heads/${branch}`, sha } });
    else await this.call('PATCH', `/repos/${repo}/git/refs/heads/${branch}`, { token, signal, body: { sha } });
    if (!input.pullRequest) return { commit: sha, branch };
    const target = /^[0-9a-f]{40}$/.test(input.base.ref) ? main : input.base.ref;
    const open = await this.call('GET', `/repos/${repo}/pulls?state=open&head=${encodeURIComponent(`${repo.split('/')[0]}:${branch}`)}`, { token, signal });
    const [found] = open.json as unknown as Array<{ html_url: string }>;
    if (found) return { commit: sha, branch, pullRequest: found.html_url };
    const pull = await this.call('POST', `/repos/${repo}/pulls`, { token, signal, body: { ...input.pullRequest, head: branch, base: target } });
    return { commit: sha, branch, pullRequest: String(pull.json!.html_url) };
  }
}
