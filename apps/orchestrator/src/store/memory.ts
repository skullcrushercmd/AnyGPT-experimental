/**
 * Agent memory: notes that outlive a run.
 *
 * Ranking and the offline embedding come from the LangGraph control plane's
 * semanticMemoryStore.ts, moved from a JSON file to Dragonfly.
 */
import { createHash } from 'node:crypto';
import { newId } from '../ids.ts';
import type { Kv } from '../kv/client.ts';

export interface MemoryNote {
  id: string;
  namespace: string;
  text: string;
  tags: string[];
  /** How often the same thing was noted. */
  seen: number;
  firstAt: number;
  lastAt: number;
  runId: string | null;
  agent: string | null;
}
interface StoredNote extends MemoryNote {
  vector: string;
  embedder: string;
}

export type Embed = (texts: string[]) => Promise<number[][]>;

const LOCAL_DIMS = 256;
const LOCAL = 'local';
const RECENCY_WINDOW_MS = 30 * 24 * 60 * 60 * 1000;
const MAX_NOTES = 5_000;
const STOP_WORDS = new Set(
  'a an and are as at be by for from has in into is it its of on or that the their this to was were with'.split(' '),
);

export function tokenize(text: string): string[] {
  return text
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((token) => token.length >= 2 && !STOP_WORDS.has(token));
}

function normalize(vector: number[]): number[] {
  const size = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  return size > 0 && Number.isFinite(size) ? vector.map((value) => value / size) : vector;
}

/** Works with no model at all: hashes words, word pairs and letter triples into a fixed-size vector. */
export function localEmbedding(text: string): number[] {
  const vector = new Array<number>(LOCAL_DIMS).fill(0);
  const tokens = tokenize(text);
  const add = (feature: string, weight: number) => {
    let hash = 2166136261;
    for (let i = 0; i < feature.length; i++) hash = Math.imul(hash ^ feature.charCodeAt(i), 16777619);
    vector[Math.abs(hash) % LOCAL_DIMS]! += (hash & 1) === 0 ? weight : -weight;
  };
  tokens.forEach((token, index) => {
    add(`tok:${token}`, 1.2);
    if (token.length >= 5) for (let i = 0; i <= token.length - 3; i++) add(`tri:${token.slice(i, i + 3)}`, 0.25);
    if (index + 1 < tokens.length) add(`bi:${token}_${tokens[index + 1]}`, 0.75);
  });
  return normalize(vector);
}

const pack = (vector: number[]) => Buffer.from(Float32Array.from(vector).buffer).toString('base64');
function unpack(text: string): Float32Array {
  const bytes = Buffer.from(text, 'base64');
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}
function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i++) sum += a[i]! * b[i]!;
  return sum;
}

const squash = (text: string) => text.replace(/\s+/g, ' ').trim().toLowerCase();

export class MemoryStore {
  private readonly kv: Kv;
  private readonly remote: { model: string; embed: Embed } | undefined;

  constructor(kv: Kv, remote?: { model: string; embed: Embed }) {
    this.kv = kv;
    this.remote = remote;
  }

  private async embed(text: string): Promise<{ vector: number[]; embedder: string }> {
    if (this.remote) {
      try {
        const [vector] = await this.remote.embed([text]);
        if (vector?.length) return { vector: normalize(vector), embedder: this.remote.model };
      } catch {
        // The gateway has no embedding model right now. The local one still finds notes.
      }
    }
    return { vector: localEmbedding(text), embedder: LOCAL };
  }

  /** Saves a note. The same text again counts up instead of adding a copy. */
  async save(input: { namespace: string; text: string; tags?: string[]; runId?: string; agent?: string }): Promise<MemoryNote> {
    const key = this.kv.key('memory', input.namespace);
    const field = createHash('sha256').update(squash(input.text)).digest('base64url').slice(0, 24);
    const now = Date.now();
    const existing = await this.kv.cmd<string | null>('HGET', key, field);
    let note: StoredNote;
    if (existing) {
      const old = JSON.parse(existing) as StoredNote;
      note = { ...old, seen: old.seen + 1, lastAt: now, tags: [...new Set([...old.tags, ...(input.tags ?? [])])].slice(0, 20) };
    } else {
      const { vector, embedder } = await this.embed(input.text);
      note = {
        id: newId('mem'),
        namespace: input.namespace,
        text: input.text,
        tags: (input.tags ?? []).slice(0, 20),
        seen: 1,
        firstAt: now,
        lastAt: now,
        runId: input.runId ?? null,
        agent: input.agent ?? null,
        vector: pack(vector),
        embedder,
      };
    }
    await this.kv.cmd('HSET', key, field, JSON.stringify(note));
    await this.kv.cmd('SADD', this.kv.key('memory-namespaces'), input.namespace);
    if (!existing) await this.trim(input.namespace);
    return publicNote(note);
  }

  private async rows(namespace: string): Promise<StoredNote[]> {
    const rows = await this.kv.cmd<string[]>('HVALS', this.kv.key('memory', namespace));
    return rows.map((row) => JSON.parse(row) as StoredNote);
  }

  private async trim(namespace: string): Promise<void> {
    const key = this.kv.key('memory', namespace);
    if ((await this.kv.cmd<number>('HLEN', key)) <= MAX_NOTES) return;
    const oldest = (await this.rows(namespace)).sort((a, b) => a.seen - b.seen || a.lastAt - b.lastAt).slice(0, 50);
    for (const note of oldest) await this.kv.cmd('HDEL', key, createHash('sha256').update(squash(note.text)).digest('base64url').slice(0, 24));
  }

  async search(namespace: string, query: string, limit = 8): Promise<Array<MemoryNote & { score: number }>> {
    const notes = await this.rows(namespace);
    if (!notes.length) return [];
    const words = [...new Set(tokenize(query))];
    const phrase = squash(query);
    const embedded = await this.embed(query);
    const local = embedded.embedder === LOCAL ? embedded.vector : localEmbedding(query);
    return notes
      .map((note) => {
        const vector = note.embedder === embedded.embedder ? embedded.vector : note.embedder === LOCAL ? local : undefined;
        const meaning = vector ? Math.max(0, dot(vector, unpack(note.vector))) : Math.max(0, dot(local, localEmbedding(note.text)));
        const have = new Set(tokenize(`${note.text} ${note.tags.join(' ')}`));
        const overlap = words.length ? words.filter((word) => have.has(word)).length / words.length : 0;
        const exact = phrase && squash(note.text).includes(phrase) ? 1 : 0;
        const recent = Math.max(0, 1 - (Date.now() - note.lastAt) / RECENCY_WINDOW_MS);
        const often = Math.min(1, Math.log2(note.seen + 1) / 5);
        const relevant = meaning * 0.62 + overlap * 0.22 + exact * 0.1;
        return { note, relevant, score: relevant + recent * 0.04 + often * 0.02 };
      })
      .filter((row) => row.relevant > 0.08)
      .sort((a, b) => b.score - a.score || b.note.lastAt - a.note.lastAt)
      .slice(0, limit)
      .map((row) => ({ ...publicNote(row.note), score: Math.round(row.score * 1000) / 1000 }));
  }

  async list(namespace: string, limit = 200): Promise<MemoryNote[]> {
    return (await this.rows(namespace)).sort((a, b) => b.lastAt - a.lastAt).slice(0, limit).map(publicNote);
  }

  namespaces(): Promise<string[]> {
    return this.kv.cmd<string[]>('SMEMBERS', this.kv.key('memory-namespaces')).then((names) => names.sort());
  }

  async remove(namespace: string, id: string): Promise<boolean> {
    const note = (await this.rows(namespace)).find((row) => row.id === id);
    if (!note) return false;
    await this.kv.cmd('HDEL', this.kv.key('memory', namespace), createHash('sha256').update(squash(note.text)).digest('base64url').slice(0, 24));
    return true;
  }
}

function publicNote(note: StoredNote): MemoryNote {
  const { vector: _vector, embedder: _embedder, ...rest } = note;
  return rest;
}
