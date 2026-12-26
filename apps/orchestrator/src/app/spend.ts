import { PauseRun } from '../engine/context.ts';
import { nextMidnight, type Control } from '../store/control.ts';

/** The one daily cap over all models and APIs together. */
export class SpendGuard {
  private readonly control: Control;
  private readonly fallback: number | undefined;
  private cached: { at: number; cap: number | undefined; spent: number } | undefined;

  constructor(control: Control, fallback: number | undefined) {
    this.control = control;
    this.fallback = fallback;
  }

  async cap(): Promise<number | undefined> {
    const { dailyUsd } = await this.control.settings();
    return dailyUsd === null ? undefined : (dailyUsd ?? this.fallback);
  }

  /** Called before every model call. Reads the numbers at most once a second. */
  async check(): Promise<void> {
    if (!this.cached || Date.now() - this.cached.at > 1_000) {
      const [cap, spent] = await Promise.all([this.cap(), this.control.spentToday()]);
      this.cached = { at: Date.now(), cap, spent };
    }
    const { cap, spent } = this.cached;
    if (cap !== undefined && spent >= cap) throw new PauseRun(`The daily cap of $${cap} is reached. This goes on tomorrow, or as soon as the cap is raised`, nextMidnight());
  }

  async add(costUsd: number, on: Record<string, string>): Promise<void> {
    if (this.cached) this.cached.spent += costUsd;
    await this.control.addSpending(costUsd, on);
  }

  forget(): void {
    this.cached = undefined;
  }
}
