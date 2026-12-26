import { readdirSync, readFileSync } from 'node:fs';
import pg from 'pg';

// bigint counters and nanosecond times. The values used here stay below 2^53 except span times, which are read as text.
pg.types.setTypeParser(20, (value: string) => {
  const number = Number(value);
  return Number.isSafeInteger(number) ? number : value;
});

export interface Queryable {
  query<Row = Record<string, unknown>>(text: string, values?: unknown[]): Promise<{ rows: Row[]; rowCount: number | null }>;
}

export interface Database extends Queryable {
  tx<T>(work: (client: Queryable) => Promise<T>): Promise<T>;
  /** Calls back for every NOTIFY on the channels, and reconnects by itself. */
  listen(channels: string[], onMessage: (channel: string, payload: string) => void): Promise<() => Promise<void>>;
  close(): Promise<void>;
}

export function openDatabase(url: string, size: number, onError: (error: Error) => void): Database {
  const pool = new pg.Pool({ connectionString: url, max: size, idleTimeoutMillis: 30_000, connectionTimeoutMillis: 10_000 });
  pool.on('error', onError);

  return {
    query: (text, values) => pool.query(text, values as never[]) as never,
    async tx(work) {
      const client = await pool.connect();
      try {
        await client.query('begin');
        const result = await work(client as never);
        await client.query('commit');
        return result;
      } catch (error) {
        await client.query('rollback').catch(() => undefined);
        throw error;
      } finally {
        client.release();
      }
    },
    async listen(channels, onMessage) {
      let client: pg.Client | undefined;
      let closed = false;
      let retry: NodeJS.Timeout | undefined;
      const connect = async () => {
        const next = new pg.Client({ connectionString: url, keepAlive: true });
        next.on('notification', (message) => onMessage(message.channel, message.payload ?? ''));
        next.on('error', (error) => {
          onError(error);
          again(next);
        });
        next.on('end', () => again(next));
        await next.connect();
        for (const channel of channels) await next.query(`listen ${channel}`);
        client = next;
      };
      const again = (failed: pg.Client) => {
        if (closed || retry || (client && client !== failed)) return;
        client = undefined;
        retry = setTimeout(() => {
          retry = undefined;
          connect().catch((error: Error) => {
            onError(error);
            again(failed);
          });
        }, 1_000);
      };
      await connect();
      return async () => {
        closed = true;
        clearTimeout(retry);
        await client?.end().catch(() => undefined);
      };
    },
    close: () => pool.end(),
  };
}

const MIGRATIONS = new URL('./migrations/', import.meta.url);

/** Applies new migrations in order. Safe to call from several processes at once. */
export async function migrate(db: Database): Promise<string[]> {
  const files = readdirSync(MIGRATIONS).filter((file) => file.endsWith('.sql')).sort();
  return db.tx(async (client) => {
    await client.query('select pg_advisory_xact_lock(727274001)');
    await client.query('create table if not exists orchestrator_migrations (name text primary key, applied_at timestamptz not null default now())');
    const { rows } = await client.query<{ name: string }>('select name from orchestrator_migrations');
    const done = new Set(rows.map((row) => row.name));
    const applied: string[] = [];
    for (const file of files) {
      if (done.has(file)) continue;
      await client.query(readFileSync(new URL(file, MIGRATIONS), 'utf8'));
      await client.query('insert into orchestrator_migrations (name) values ($1)', [file]);
      applied.push(file);
    }
    return applied;
  });
}
