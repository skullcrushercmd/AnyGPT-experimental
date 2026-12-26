import { createHash } from 'node:crypto';
import { createClient, RESP_TYPES } from 'redis';

export type Arg = string | number;

/** A Lua script. `dynamic` scripts work out some key names themselves, which Dragonfly must be told. */
export interface Script {
  source: string;
  sha: string;
}

export function script(source: string, options: { dynamic?: boolean } = {}): Script {
  const full = options.dynamic ? `--!df flags=allow-undeclared-keys\n${source}` : source;
  return { source: full, sha: createHash('sha1').update(full).digest('hex') };
}

/** The few things the platform needs from Dragonfly (or Redis). Every key gets the prefix. */
export interface Kv {
  readonly prefix: string;
  key(...parts: string[]): string;
  cmd<T = unknown>(...args: Arg[]): Promise<T>;
  run<T = unknown>(script: Script, keys: string[], args?: Arg[]): Promise<T>;
  /** One key in the database's own format, for backups. */
  dump(key: string): Promise<Buffer | null>;
  restore(key: string, ttlMs: number, value: Buffer): Promise<void>;
  publish(channel: string, message: string): Promise<void>;
  /** Many listeners share one connection. Channels get the prefix too. */
  subscribe(channel: string, listener: (message: string) => void): Promise<() => Promise<void>>;
  close(): Promise<void>;
}

export interface KvOptions {
  url: string;
  prefix: string;
  onError: (error: Error) => void;
}

export async function connectKv(options: KvOptions): Promise<Kv> {
  const client = createClient({
    url: options.url,
    pingInterval: 30_000,
    socket: { connectTimeout: 10_000, keepAlive: true, reconnectStrategy: (retries: number) => Math.min(100 * 2 ** retries, 5_000) },
  });
  client.on('error', (error: Error) => options.onError(error));
  await client.connect();
  const subscriber = client.duplicate();
  subscriber.on('error', (error: Error) => options.onError(error));
  await subscriber.connect();

  const listeners = new Map<string, Set<(message: string) => void>>();
  const send = (args: Arg[]) => client.sendCommand(args.map(String)) as Promise<never>;

  return {
    prefix: options.prefix,
    key: (...parts) => `${options.prefix}${parts.join(':')}`,
    cmd: (...args) => send(args),
    async run(item, keys, args = []) {
      const rest = [keys.length, ...keys, ...args];
      try {
        return await send(['EVALSHA', item.sha, ...rest]);
      } catch (error) {
        if (!(error instanceof Error) || !/NOSCRIPT/.test(error.message)) throw error;
        return send(['EVAL', item.source, ...rest]);
      }
    },
    async dump(key) {
      return (await client.sendCommand(['DUMP', key], { typeMapping: { [RESP_TYPES.BLOB_STRING]: Buffer } })) as unknown as Buffer | null;
    },
    async restore(key, ttlMs, value) {
      await client.sendCommand(['RESTORE', key, String(ttlMs), value]);
    },
    async publish(channel, message) {
      await send(['PUBLISH', `${options.prefix}${channel}`, message]);
    },
    async subscribe(channel, listener) {
      const name = `${options.prefix}${channel}`;
      let group = listeners.get(name);
      if (!group) {
        group = new Set();
        listeners.set(name, group);
        const current = group;
        await subscriber.subscribe(name, (message: string) => {
          for (const each of current) each(message);
        });
      }
      group.add(listener);
      return async () => {
        group.delete(listener);
        if (group.size === 0 && listeners.get(name) === group) {
          listeners.delete(name);
          await subscriber.unsubscribe(name).catch(() => undefined);
        }
      };
    },
    async close() {
      listeners.clear();
      await Promise.allSettled([subscriber.close(), client.close()]);
    },
  };
}

/** Turns a flat [field, value, ...] reply into an object. */
export function pairs(reply: unknown): Record<string, string> {
  if (reply && typeof reply === 'object' && !Array.isArray(reply)) return { ...(reply as Record<string, string>) };
  const result: Record<string, string> = {};
  const list = (reply ?? []) as string[];
  for (let i = 0; i < list.length; i += 2) result[list[i]!] = list[i + 1]!;
  return result;
}

export const parse = <T>(text: string | null | undefined): T | undefined => (text ? (JSON.parse(text) as T) : undefined);
