import type { RunnableConfig } from '@langchain/core/runnables';
import {
  BaseCheckpointSaver,
  WRITES_IDX_MAP,
  type ChannelVersions,
  type Checkpoint,
  type CheckpointListOptions,
  type CheckpointMetadata,
  type CheckpointPendingWrite,
  type CheckpointTuple,
  type PendingWrite,
} from '@langchain/langgraph-checkpoint';
import { pairs, type Kv } from '../kv/client.ts';

interface Saved {
  parent: string | null;
  checkpoint: string;
  metadata: string;
}

/**
 * Keeps LangGraph's saved steps in Dragonfly.
 *
 * One hash per thread holds the checkpoints, one holds the values and one the writes of steps that
 * finished before the whole round did. A value is stored once per version, so a long run
 * doesn't save everything again at each step.
 */
export class DragonflySaver extends BaseCheckpointSaver {
  private readonly kv: Kv;

  constructor(kv: Kv) {
    super();
    this.kv = kv;
  }

  private keys = (thread: string, ns: string) => {
    const at = `${thread}${ns ? `/${ns}` : ''}`;
    return { steps: this.kv.key('ck', at), index: this.kv.key('ckx', at), values: this.kv.key('ckv', at), writes: this.kv.key('ckw', at) };
  };

  /** Every key of a thread, so it can expire together with its run. */
  threadKeys(thread: string): string[] {
    return Object.values(this.keys(thread, ''));
  }

  private async dump(value: unknown): Promise<string> {
    const [type, bytes] = await this.serde.dumpsTyped(value);
    return type === 'json' ? `j${Buffer.from(bytes).toString('utf8')}` : `b${type}:${Buffer.from(bytes).toString('base64')}`;
  }

  private async load(text: string): Promise<unknown> {
    if (text[0] === 'j') return this.serde.loadsTyped('json', text.slice(1));
    const split = text.indexOf(':');
    return this.serde.loadsTyped(text.slice(1, split), Buffer.from(text.slice(split + 1), 'base64'));
  }

  async getTuple(config: RunnableConfig): Promise<CheckpointTuple | undefined> {
    const { thread, ns } = place(config);
    const keys = this.keys(thread, ns);
    const id = (config.configurable?.checkpoint_id as string | undefined) ?? (await this.kv.cmd<string[]>('ZREVRANGE', keys.index, 0, 0))[0];
    return id ? this.tuple(thread, ns, id) : undefined;
  }

  private async tuple(thread: string, ns: string, id: string): Promise<CheckpointTuple | undefined> {
    const keys = this.keys(thread, ns);
    const text = await this.kv.cmd<string | null>('HGET', keys.steps, id);
    if (!text) return undefined;
    const saved = JSON.parse(text) as Saved;
    const checkpoint = (await this.load(saved.checkpoint)) as Checkpoint;
    const versions = Object.entries(checkpoint.channel_versions);
    const values = versions.length ? await this.kv.cmd<Array<string | null>>('HMGET', keys.values, ...versions.map(([channel, version]) => `${channel}@${version}`)) : [];
    const channels: Record<string, unknown> = {};
    await Promise.all(values.map(async (value, index) => (value ? void (channels[versions[index]![0]] = await this.load(value)) : undefined)));
    const writes = Object.entries(pairs(await this.kv.cmd('HGETALL', this.writeKey(keys.writes, id))));
    const pendingWrites = await Promise.all(
      writes
        .map(([field, value]) => {
          const [task, index, ...channel] = field.split('|');
          return { task: task!, index: Number(index), channel: channel.join('|'), value };
        })
        .sort((a, b) => (a.task === b.task ? a.index - b.index : a.task < b.task ? -1 : 1))
        .map(async (write): Promise<CheckpointPendingWrite> => [write.task, write.channel, await this.load(write.value)]),
    );
    return {
      config: { configurable: { thread_id: thread, checkpoint_ns: ns, checkpoint_id: id } },
      checkpoint: { ...checkpoint, channel_values: channels },
      metadata: (await this.load(saved.metadata)) as CheckpointMetadata,
      ...(saved.parent ? { parentConfig: { configurable: { thread_id: thread, checkpoint_ns: ns, checkpoint_id: saved.parent } } } : {}),
      pendingWrites,
    };
  }

  private writeKey = (writes: string, id: string) => `${writes}:${id}`;

  async *list(config: RunnableConfig, options: CheckpointListOptions = {}): AsyncGenerator<CheckpointTuple> {
    const { thread, ns } = place(config);
    const ids = await this.kv.cmd<string[]>('ZREVRANGE', this.keys(thread, ns).index, 0, -1);
    const before = options.before?.configurable?.checkpoint_id as string | undefined;
    let left = options.limit ?? Number.POSITIVE_INFINITY;
    for (const id of before ? ids.slice(ids.indexOf(before) + 1) : ids) {
      if (left <= 0) return;
      const tuple = await this.tuple(thread, ns, id);
      if (!tuple) continue;
      if (options.filter && !Object.entries(options.filter).every(([key, value]) => (tuple.metadata as Record<string, unknown> | undefined)?.[key] === value)) continue;
      left--;
      yield tuple;
    }
  }

  async put(config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata, newVersions: ChannelVersions): Promise<RunnableConfig> {
    const { thread, ns } = place(config);
    const keys = this.keys(thread, ns);
    const { channel_values: channels, ...rest } = checkpoint;
    const fields: string[] = [];
    for (const [channel, version] of Object.entries(newVersions)) {
      if (channel in channels) fields.push(`${channel}@${version}`, await this.dump(channels[channel]));
    }
    // Values first: a checkpoint must never point at something that isn't there yet.
    if (fields.length) await this.kv.cmd('HSET', keys.values, ...fields);
    const saved: Saved = {
      parent: (config.configurable?.checkpoint_id as string | undefined) ?? null,
      checkpoint: await this.dump({ ...rest, channel_values: {} }),
      metadata: await this.dump(metadata),
    };
    await this.kv.cmd('HSET', keys.steps, checkpoint.id, JSON.stringify(saved));
    await this.kv.cmd('ZADD', keys.index, await this.kv.cmd<number>('INCR', `${keys.index}:n`), checkpoint.id);
    return { configurable: { thread_id: thread, checkpoint_ns: ns, checkpoint_id: checkpoint.id } };
  }

  async putWrites(config: RunnableConfig, writes: PendingWrite[], taskId: string): Promise<void> {
    const { thread, ns } = place(config);
    const id = config.configurable?.checkpoint_id as string;
    const key = this.writeKey(this.keys(thread, ns).writes, id);
    const special = WRITES_IDX_MAP as Record<string, number>;
    await Promise.all(
      writes.map(async ([channel, value], index) => {
        const slot = special[channel] ?? index;
        const field = `${taskId}|${slot}|${channel}`;
        // A step's ordinary results are final. Only errors, pauses and answers may be replaced.
        await this.kv.cmd(slot >= 0 ? 'HSETNX' : 'HSET', key, field, await this.dump(value));
      }),
    );
    await this.kv.cmd('EXPIRE', key, 90 * 86_400);
  }

  async deleteThread(thread: string): Promise<void> {
    const keys = this.keys(thread, '');
    const ids = await this.kv.cmd<string[]>('ZRANGE', keys.index, 0, -1);
    await this.kv.cmd('DEL', ...Object.values(keys), `${keys.index}:n`, ...ids.map((id) => this.writeKey(keys.writes, id)));
  }

  /** Every key, also the ones per step. */
  async allKeys(thread: string): Promise<string[]> {
    const keys = this.keys(thread, '');
    const ids = await this.kv.cmd<string[]>('ZRANGE', keys.index, 0, -1);
    return [...Object.values(keys), `${keys.index}:n`, ...ids.map((id) => this.writeKey(keys.writes, id))];
  }

  /** Starts a new thread from a saved step of another one. */
  async copy(from: { thread: string; checkpointId: string }, toThread: string): Promise<void> {
    const tuple = await this.tuple(from.thread, '', from.checkpointId);
    if (!tuple) throw new Error(`There is no saved step ${from.checkpointId}`);
    const config = { configurable: { thread_id: toThread, checkpoint_ns: '' } };
    await this.put(config, tuple.checkpoint, tuple.metadata!, tuple.checkpoint.channel_versions);
  }
}

function place(config: RunnableConfig): { thread: string; ns: string } {
  const thread = config.configurable?.thread_id as string | undefined;
  if (!thread) throw new Error('A thread id is needed');
  return { thread, ns: (config.configurable?.checkpoint_ns as string | undefined) ?? '' };
}
