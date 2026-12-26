// Web search. Lifted from the control plane's search server, and made to share its turns with every worker.
import { AppError, errorMessage } from '../../errors.ts';
import { sha256 } from '../../ids.ts';
import type { Kv } from '../../kv/client.ts';
import { NetGuard } from '../../net/guard.ts';
import { http } from '../../net/http.ts';
import type { Policy, Pool } from '../../pool/pool.ts';
import { decodeEntities } from './page.ts';

export const SOURCE_KINDS = ['web', 'docs', 'github', 'papers', 'youtube', 'news'] as const;
export type SourceKind = (typeof SOURCE_KINDS)[number];

export interface SearchResult {
  title: string;
  url: string;
  description: string;
}

const SITES: Partial<Record<SourceKind, string[]>> = {
  docs: ['developer.mozilla.org', 'readthedocs.io', 'docs.rs', 'pkg.go.dev', 'docs.python.org', 'learn.microsoft.com', 'docs.github.com', 'modelcontextprotocol.io', 'docs.langchain.com', 'kubernetes.io'],
  github: ['github.com'],
  papers: ['arxiv.org', 'paperswithcode.com', 'dl.acm.org', 'ieeexplore.ieee.org', 'pubmed.ncbi.nlm.nih.gov'],
  youtube: ['youtube.com', 'youtu.be'],
};

const SEARXNG: Policy = { limits: { concurrent: 8 }, share: {}, breaker: { failures: 4, restMs: 30_000 } };
/** DuckDuckGo turns away anyone who asks too fast, so all workers together ask gently. */
const DUCKDUCKGO: Policy = { limits: { concurrent: 2, perSecond: 1, perMinute: 25 }, share: {}, breaker: { failures: 3, restMs: 60_000 } };
const KEEP_SECONDS = 600;

const strip = (html: string) => decodeEntities(html.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim();
const cut = (text: string, max = 320) => (text.length <= max ? text : `${text.slice(0, max - 1).trimEnd()}…`);

export interface SearchContext {
  owner: string;
  priority: 0 | 1 | 2;
  signal?: AbortSignal;
}

export class WebSearch {
  private readonly kv: Kv;
  private readonly pool: Pool;
  private readonly searxng: string | undefined;
  private readonly own: NetGuard;
  private readonly guard: NetGuard;

  constructor(options: { kv: Kv; pool: Pool; guard: NetGuard; searxngUrl?: string }) {
    this.kv = options.kv;
    this.pool = options.pool;
    this.searxng = options.searxngUrl;
    this.guard = options.guard;
    // Your own search server usually runs on a private address, so that one host is fine.
    this.own = new NetGuard(options.searxngUrl ? [new URL(options.searxngUrl).hostname] : []);
  }

  async search(query: string, options: { kind?: SourceKind; count?: number; context: SearchContext }): Promise<{ provider: string; results: SearchResult[] }> {
    const kind = options.kind ?? 'web';
    const count = Math.max(1, Math.min(options.count ?? 8, 20));
    const text = query.trim();
    if (!text) throw new AppError('invalid_request', 'Search for what?', 400);
    const key = this.kv.key('search', sha256(JSON.stringify([text, kind, count])).slice(0, 32));
    const kept = await this.kv.cmd<string | null>('GET', key);
    if (kept) return JSON.parse(kept) as { provider: string; results: SearchResult[] };

    const errors: string[] = [];
    let empty: string | undefined;
    const ways: Array<[string, Policy, () => Promise<SearchResult[]>]> = [
      ...(this.searxng ? [['web:searxng', SEARXNG, () => this.fromSearxng(text, kind, options.context)] as [string, Policy, () => Promise<SearchResult[]>]] : []),
      ['web:duckduckgo', DUCKDUCKGO, () => this.fromDuckDuckGo(text, kind, options.context)],
    ];
    for (const [resource, policy, ask] of ways) {
      const more = resource !== ways.at(-1)![0];
      try {
        const lease = await this.pool.acquire({ resource, policy, owner: options.context.owner, priority: options.context.priority, leaseMs: 30_000, signal: options.context.signal, maxWaitMs: more ? 5_000 : 60_000 });
        const started = Date.now();
        let found: SearchResult[];
        try {
          found = await ask();
        } catch (error) {
          await lease.release({ result: options.context.signal?.aborted ? 'neutral' : 'failed', latencyMs: Date.now() - started, error: errorMessage(error) });
          throw error;
        }
        await lease.release({ result: 'ok', latencyMs: Date.now() - started });
        const results = pick(found, kind, count);
        if (!results.length && more) {
          empty = resource.slice(4);
          continue;
        }
        const answer = { provider: resource.slice(4), results };
        if (results.length) await this.kv.cmd('SET', key, JSON.stringify(answer), 'EX', KEEP_SECONDS);
        return answer;
      } catch (error) {
        options.context.signal?.throwIfAborted();
        errors.push(errorMessage(error));
      }
    }
    // One of them did look and found nothing. That the next one turned us away changes nothing about that.
    if (empty) return { provider: empty, results: [] };
    if (errors.length) throw new AppError('search_failed', `The search did not work. ${errors.join('. ')}`, 502);
    return { provider: 'none', results: [] };
  }

  private async fromSearxng(query: string, kind: SourceKind, context: SearchContext): Promise<SearchResult[]> {
    const url = new URL('/search', this.searxng);
    url.searchParams.set('q', scoped(query, kind));
    url.searchParams.set('safesearch', '1');
    if (kind === 'news') url.searchParams.set('categories', 'news');
    const page = new URL(url);
    url.searchParams.set('format', 'json');
    const reply = await http(this.own, { url: url.href, signal: context.signal, timeoutMs: 15_000 });
    if (reply.status === 200) {
      const body = JSON.parse(reply.body.toString()) as { results?: Array<{ title?: string; url?: string; content?: string }> };
      return (body.results ?? []).map((row) => ({ title: strip(row.title ?? ''), url: row.url ?? '', description: cut(strip(row.content ?? '')) }));
    }
    // JSON output is off by default in SearXNG. The page itself holds the same results.
    const html = await http(this.own, { url: page.href, signal: context.signal, timeoutMs: 15_000, headers: { accept: 'text/html' } });
    if (html.status !== 200) throw new AppError('search_failed', `SearXNG answered with ${html.status}`, 502);
    return [...html.body.toString().matchAll(/<article[^>]*class="result[^"]*"[^>]*>([\s\S]*?)<\/article>/gi)].map(([, article]) => ({
      title: strip(/<h3>\s*<a[^>]*>([\s\S]*?)<\/a>/i.exec(article!)?.[1] ?? ''),
      url: decodeEntities(/<a[^>]*href="([^"]+)"/i.exec(article!)?.[1] ?? ''),
      description: cut(strip(/<p[^>]*class="content"[^>]*>([\s\S]*?)<\/p>/i.exec(article!)?.[1] ?? '')),
    }));
  }

  private async fromDuckDuckGo(query: string, kind: SourceKind, context: SearchContext): Promise<SearchResult[]> {
    const url = new URL('https://html.duckduckgo.com/html/');
    url.searchParams.set('q', scoped(query, kind));
    const reply = await http(this.guard, { url: url.href, signal: context.signal, timeoutMs: 15_000, headers: { accept: 'text/html', 'accept-language': 'en-US,en;q=0.9' } });
    // It answers 202 with a check page when it thinks we ask too often.
    if (reply.status !== 200) throw new AppError('search_failed', `DuckDuckGo answered with ${reply.status}`, 502);
    return parseDuckDuckGo(reply.body.toString());
  }
}

export function parseDuckDuckGo(html: string): SearchResult[] {
  const anchors = [...html.matchAll(/<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi)];
  return anchors.map((match, index) => {
    const part = html.slice(match.index, anchors[index + 1]?.index ?? match.index + 3_000);
    return {
      title: strip(match[2]!),
      url: target(decodeEntities(match[1]!)),
      description: cut(strip(/class="result__snippet"[^>]*>([\s\S]*?)<\/(?:a|div)>/i.exec(part)?.[1] ?? '')),
    };
  });
}

/** Search engines wrap results in a redirect of their own. */
function target(href: string): string {
  try {
    const url = new URL(href, 'https://duckduckgo.com');
    const real = url.searchParams.get('uddg');
    return real ? new URL(real).href : url.href;
  } catch {
    return '';
  }
}

function scoped(query: string, kind: SourceKind): string {
  const sites = SITES[kind];
  if (!sites || /(^|\s)site:\S/i.test(query)) return query;
  return sites.length === 1 ? `${query} site:${sites[0]}` : `${query} (${sites.map((site) => `site:${site}`).join(' OR ')})`;
}

function pick(results: SearchResult[], kind: SourceKind, count: number): SearchResult[] {
  const seen = new Set<string>();
  const kept: SearchResult[] = [];
  for (const result of results) {
    let host: string;
    try {
      host = new URL(result.url).hostname;
    } catch {
      continue;
    }
    const plain = result.url.replace(/[#?].*$/, '').replace(/\/$/, '');
    if (!result.title || seen.has(plain) || /(^|\.)duckduckgo\.com$/.test(host)) continue;
    if (kind === 'github' && !/(^|\.)github\.com$/.test(host)) continue;
    seen.add(plain);
    kept.push(result);
    if (kept.length >= count) break;
  }
  return kept;
}
