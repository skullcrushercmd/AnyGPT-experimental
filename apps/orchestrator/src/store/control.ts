import { pairs, parse, type Kv } from '../kv/client.ts';

/** Settings that can be changed while everything runs. */
export interface Settings {
  /** Dollars a day for everything together. `null`: no cap. */
  dailyUsd?: number | null;
}

export interface Halt {
  by: string;
  at: number;
  reason: string;
}

const NANO = 1e9;

/** The switches and counters that hold for the whole platform. */
export class Control {
  private readonly kv: Kv;
  constructor(kv: Kv) {
    this.kv = kv;
  }

  async settings(): Promise<Settings> {
    return parse<Settings>(await this.kv.cmd<string | null>('GET', this.kv.key('settings'))) ?? {};
  }

  async change(change: Settings): Promise<Settings> {
    const next = { ...(await this.settings()), ...change };
    await this.kv.cmd('SET', this.kv.key('settings'), JSON.stringify(next));
    await this.kv.publish('control', 'settings');
    return next;
  }

  async halted(): Promise<Halt | undefined> {
    return parse<Halt>(await this.kv.cmd<string | null>('GET', this.kv.key('halt')));
  }

  /** Stops everything: runs, monitors, schedules and the engine's own repairs. */
  async stopAll(by: string, reason: string): Promise<Halt> {
    const halt = { by, at: Date.now(), reason };
    await this.kv.cmd('SET', this.kv.key('halt'), JSON.stringify(halt));
    await this.kv.publish('control', 'halt');
    return halt;
  }

  async goOn(): Promise<void> {
    await this.kv.cmd('DEL', this.kv.key('halt'));
    await this.kv.publish('control', 'go');
    await this.kv.publish('queue', '');
  }

  onChange = (listener: (what: string) => void) => this.kv.subscribe('control', listener);

  /** Adds to today's spending, split by what it went to. */
  async addSpending(costUsd: number, on: Record<string, string>): Promise<void> {
    const nano = Math.round(costUsd * NANO);
    if (!nano) return;
    const key = this.kv.key('spend', today());
    await Promise.all([
      this.kv.cmd('HINCRBY', key, 'total', nano),
      ...Object.entries(on).map(([kind, name]) => this.kv.cmd('HINCRBY', key, `${kind}:${name}`, nano)),
      this.kv.cmd('EXPIRE', key, 400 * 86_400),
    ]);
  }

  async spentToday(): Promise<number> {
    return Number((await this.kv.cmd<string | null>('HGET', this.kv.key('spend', today()), 'total')) ?? 0) / NANO;
  }

  async spending(days: number): Promise<Array<{ day: string; total: number; by: Record<string, number> }>> {
    const list = Array.from({ length: days }, (_, index) => new Date(Date.now() - (days - 1 - index) * 86_400_000).toISOString().slice(0, 10));
    return Promise.all(
      list.map(async (day) => {
        const { total = '0', ...by } = pairs(await this.kv.cmd('HGETALL', this.kv.key('spend', day)));
        return { day, total: Number(total) / NANO, by: Object.fromEntries(Object.entries(by).map(([name, nano]) => [name, Number(nano) / NANO])) };
      }),
    );
  }
}

const today = () => new Date().toISOString().slice(0, 10);

export const nextMidnight = (now = Date.now()) => (Math.floor(now / 86_400_000) + 1) * 86_400_000;
