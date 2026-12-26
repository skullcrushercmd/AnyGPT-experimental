import { Cron } from 'croner';
import { errorMessage, invalid } from '../errors.ts';
import { newId } from '../ids.ts';
import type { Platform } from '../platform.ts';
import type { Schedule } from '../store/records.ts';
import { isFinished } from '../store/runs.ts';

export function nextTimes(cron: string, timezone: string, count = 1, from = new Date()): Date[] {
  try {
    return new Cron(cron, { timezone, paused: true }).nextRuns(count, from);
  } catch (error) {
    throw invalid(`"${cron}" is not a schedule that works: ${errorMessage(error)}`);
  }
}

/** Workflows that start at set times. */
export class Schedules {
  private readonly platform: Platform;
  constructor(platform: Platform) {
    this.platform = platform;
  }

  async save(input: Omit<Schedule, 'id' | 'createdAt' | 'lastRunId' | 'lastError'> & { id?: string }): Promise<Schedule> {
    const { store } = this.platform;
    await store.definitions.get('workflow', input.workflow);
    const [next] = nextTimes(input.cron, input.timezone);
    if (!next) throw invalid('That time never comes');
    const old = input.id ? await store.schedules.find(input.id) : undefined;
    const schedule: Schedule = { ...old, ...input, id: old?.id ?? newId('sch'), createdAt: old?.createdAt ?? Date.now(), createdBy: old?.createdBy ?? input.createdBy };
    await store.schedules.put(schedule.id, schedule);
    if (schedule.enabled) await store.scheduleTimers.set(schedule.id, next.getTime());
    else await store.scheduleTimers.clear(schedule.id);
    return schedule;
  }

  async remove(id: string): Promise<boolean> {
    await this.platform.store.scheduleTimers.clear(id);
    return this.platform.store.schedules.remove(id);
  }

  async tick(): Promise<number> {
    const { store, runs, log } = this.platform;
    const before = await store.scheduleTimers.all();
    const due = await store.scheduleTimers.take(60_000);
    for (const id of due) {
      const schedule = await store.schedules.find(id);
      if (!schedule?.enabled) {
        await store.scheduleTimers.clear(id);
        continue;
      }
      const at = before.get(id) ?? Date.now();
      try {
        const last = schedule.lastRunId ? await store.runs.find(schedule.lastRunId) : undefined;
        if (schedule.skipIfRunning && last && !isFinished(last.status)) {
          await store.schedules.put(id, { ...schedule, lastError: 'Skipped, because the last run was still going' });
        } else {
          // The time is part of the key, so a restart in just this moment can't start it twice.
          const { run } = await runs.start({ workflow: schedule.workflow, input: schedule.input, trigger: 'schedule', triggerRef: id, idempotencyKey: `schedule:${id}:${at}`, by: `schedule ${schedule.name}` });
          await store.schedules.put(id, { ...schedule, lastRunId: run.id, lastError: undefined });
        }
      } catch (error) {
        log('warn', 'A schedule could not start its workflow', { schedule: schedule.name, error: errorMessage(error) });
        await store.schedules.put(id, { ...schedule, lastError: errorMessage(error) });
      }
      const [next] = nextTimes(schedule.cron, schedule.timezone);
      if (next) await store.scheduleTimers.set(id, next.getTime());
      else await store.scheduleTimers.clear(id);
    }
    return due.length;
  }
}
