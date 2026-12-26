import type { Kv } from '../kv/client.ts';
import { parse, pairs } from '../kv/client.ts';
import { Table } from '../store/records.ts';
import type { ChangedPath } from './repo.ts';

/** Something about the engine that should be better. */
export interface Fault {
  id: string;
  /** `repair`: it is broken. `improve`: it could be better. `wish`: a person asked for it. */
  kind: 'repair' | 'improve' | 'wish';
  title: string;
  evidence: string;
  /** The evidence holds text from outside, such as an error message with a piece of a web page. */
  outside: boolean;
  count: number;
  firstAt: number;
  lastAt: number;
  state: 'new' | 'working' | 'changed' | 'failed' | 'ignored';
  tries: number;
  runId?: string;
  changeId?: string;
  note?: string;
}

/** A change the loop made to the engine. */
export interface Change {
  id: string;
  faultId: string;
  title: string;
  summary: string;
  base: string;
  commit: string;
  branch: string;
  files: ChangedPath[];
  proof: string[];
  /** `suggested` waits for a person, `trial` works on a share of the runs, `active` is in use. */
  state: 'suggested' | 'trial' | 'active' | 'taken-back' | 'dropped';
  note?: string;
  createdAt: number;
  changedAt: number;
}

export interface TrialCounts {
  trialGood: number;
  trialBad: number;
  mainGood: number;
  mainBad: number;
}

export class CareStore {
  private readonly kv: Kv;
  readonly faults: Table<Fault>;
  readonly changes: Table<Change>;

  constructor(kv: Kv) {
    this.kv = kv;
    this.faults = new Table(kv, 'care-faults');
    this.changes = new Table(kv, 'care-changes');
  }

  /** The commit in use. Nothing: the code as it was installed. */
  async current(): Promise<{ commit: string; changeId: string; since: number } | undefined> {
    return parse(await this.kv.cmd<string | null>('GET', this.kv.key('care-current')));
  }
  async setCurrent(value: { commit: string; changeId: string; since: number } | undefined): Promise<void> {
    await (value ? this.kv.cmd('SET', this.kv.key('care-current'), JSON.stringify(value)) : this.kv.cmd('DEL', this.kv.key('care-current')));
    await this.kv.publish('care', 'current');
  }

  async trial(): Promise<{ changeId: string; commit: string; since: number } | undefined> {
    return parse(await this.kv.cmd<string | null>('GET', this.kv.key('care-trial')));
  }
  async setTrial(value: { changeId: string; commit: string; since: number } | undefined): Promise<void> {
    if (value) {
      await this.kv.cmd('DEL', this.kv.key('care-counts', value.changeId));
      await this.kv.cmd('SET', this.kv.key('care-trial'), JSON.stringify(value));
    } else await this.kv.cmd('DEL', this.kv.key('care-trial'));
    await this.kv.publish('care', 'trial');
  }

  async count(changeId: string, field: keyof TrialCounts | 'trialClaims' | 'allClaims'): Promise<number> {
    const key = this.kv.key('care-counts', changeId);
    const now = await this.kv.cmd<number>('HINCRBY', key, field, 1);
    await this.kv.cmd('EXPIRE', key, 30 * 86_400);
    return now;
  }
  async counts(changeId: string): Promise<TrialCounts & { trialClaims: number; allClaims: number }> {
    const found = pairs(await this.kv.cmd('HGETALL', this.kv.key('care-counts', changeId)));
    const number = (name: string) => Number(found[name] ?? 0);
    return { trialGood: number('trialGood'), trialBad: number('trialBad'), mainGood: number('mainGood'), mainBad: number('mainBad'), trialClaims: number('trialClaims'), allClaims: number('allClaims') };
  }

  /** A sign of life from the program that switches versions. */
  beat = () => this.kv.cmd('SET', this.kv.key('care-switcher'), Date.now(), 'EX', 60);
  switcherRuns = async () => (await this.kv.cmd<number>('EXISTS', this.kv.key('care-switcher'))) > 0;
}
