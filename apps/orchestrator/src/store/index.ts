import type { Kv } from '../kv/client.ts';
import { DefinitionStore } from './definitions.ts';
import { MemoryStore, type Embed } from './memory.ts';
import {
  AuditLog,
  KeyStore,
  Memo,
  QuestionStore,
  SecretStore,
  Table,
  Timers,
  ToolJournal,
  type EvalRun,
  type EvalSet,
  type Hook,
  type ModelChoice,
  type MonitorState,
  type Notification,
  type SandboxRecord,
  type Schedule,
} from './records.ts';
import { RunStore } from './runs.ts';
import { Control } from './control.ts';

export interface StoreOptions {
  secret: string;
  builtinTools: () => string[];
  embeddings?: { model: string; embed: Embed };
}

/** Everything the platform keeps, all of it in Dragonfly. */
export class Store {
  readonly kv: Kv;
  readonly definitions: DefinitionStore;
  readonly runs: RunStore;
  readonly tools: ToolJournal;
  readonly memo: Memo;
  readonly questions: QuestionStore;
  readonly secrets: SecretStore;
  readonly keys: KeyStore;
  readonly audit: AuditLog;
  readonly memory: MemoryStore;
  readonly control: Control;
  readonly schedules: Table<Schedule>;
  readonly hooks: Table<Hook>;
  readonly sandboxes: Table<SandboxRecord>;
  readonly notifications: Table<Notification>;
  readonly monitorStates: Table<MonitorState>;
  readonly evalSets: Table<EvalSet>;
  readonly evalRuns: Table<EvalRun>;
  readonly modelChoices: Table<ModelChoice>;
  readonly scheduleTimers: Timers;
  readonly monitorTimers: Timers;
  readonly notificationTimers: Timers;

  constructor(kv: Kv, options: StoreOptions) {
    this.kv = kv;
    this.definitions = new DefinitionStore(kv, options.builtinTools);
    this.runs = new RunStore(kv);
    this.tools = new ToolJournal(kv);
    this.memo = new Memo(kv);
    this.questions = new QuestionStore(kv);
    this.secrets = new SecretStore(kv, options.secret);
    this.keys = new KeyStore(kv);
    this.audit = new AuditLog(kv);
    this.memory = new MemoryStore(kv, options.embeddings);
    this.control = new Control(kv);
    this.schedules = new Table(kv, 'schedules');
    this.hooks = new Table(kv, 'hooks');
    this.sandboxes = new Table(kv, 'sandboxes');
    this.notifications = new Table(kv, 'notifications');
    this.monitorStates = new Table(kv, 'monitor-states');
    this.evalSets = new Table(kv, 'eval-sets');
    this.evalRuns = new Table(kv, 'eval-runs');
    this.modelChoices = new Table(kv, 'model-choices');
    this.scheduleTimers = new Timers(kv, 'schedules');
    this.monitorTimers = new Timers(kv, 'monitors');
    this.notificationTimers = new Timers(kv, 'notifications');
  }
}
