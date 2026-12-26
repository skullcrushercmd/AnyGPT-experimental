import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, readdir, rename, rm, stat } from 'node:fs/promises';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { once } from 'node:events';
import { createGunzip, createGzip } from 'node:zlib';
import { AppError } from '../errors.ts';
import type { Kv } from '../kv/client.ts';

const FORMAT = 'anygpt-orchestrator-backup/1';
/** Turns, locks and short-lived answers mean nothing after a restart. */
const PASSING = /^(lock:|flight:|answer:|search:|leases$|active:|pool:.*:(busy|wait|seen|last|log|tokens)$)/;

export interface Backup {
  file: string;
  bytes: number;
  at: number;
}

/**
 * Writes everything the platform keeps into one file: one line per key, in the database's own format.
 * Saved keys are in it only as they are stored, which is encrypted.
 */
export async function writeBackup(kv: Kv, folder: string, keep: number): Promise<Backup & { keys: number }> {
  await mkdir(folder, { recursive: true, mode: 0o700 });
  const name = `orchestrator-${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl.gz`;
  const draft = join(folder, `.${name}.part`);
  const zip = createGzip();
  const file = createWriteStream(draft, { mode: 0o600 });
  zip.pipe(file);
  const write = async (line: unknown) => {
    if (!zip.write(`${JSON.stringify(line)}\n`)) await once(zip, 'drain');
  };
  let keys = 0;
  await write({ format: FORMAT, at: new Date().toISOString() });
  let cursor = '0';
  const seen = new Set<string>();
  do {
    const [next, found] = await kv.cmd<[string, string[]]>('SCAN', cursor, 'MATCH', `${kv.prefix}*`, 'COUNT', 200);
    cursor = String(next);
    for (const key of found) {
      const short = key.slice(kv.prefix.length);
      if (seen.has(key) || PASSING.test(short)) continue;
      seen.add(key);
      const [dump, ttl] = await Promise.all([kv.dump(key), kv.cmd<number>('PTTL', key)]);
      if (!dump) continue;
      await write({ key: short, ttl: Math.max(0, ttl), dump: dump.toString('base64') });
      keys++;
    }
  } while (cursor !== '0');
  await write({ end: keys });
  zip.end();
  await once(file, 'close');
  const path = join(folder, name);
  await rename(draft, path);
  for (const old of (await listBackups(folder)).slice(keep)) await rm(join(folder, old.file), { force: true });
  return { file: name, bytes: (await stat(path)).size, at: Date.now(), keys };
}

export async function listBackups(folder: string): Promise<Backup[]> {
  const names = (await readdir(folder).catch(() => [])).filter((name) => /^orchestrator-[\dTZ-]+\.jsonl\.gz$/.test(name));
  const files = await Promise.all(names.map(async (file) => ({ file, info: await stat(join(folder, file)) })));
  return files.map(({ file, info }) => ({ file, bytes: info.size, at: info.mtimeMs })).sort((a, b) => (a.file < b.file ? 1 : -1));
}

/** Puts a backup back. Refuses when the platform already holds something, unless told to replace it. */
export async function restoreBackup(kv: Kv, path: string, options: { replace?: boolean } = {}): Promise<number> {
  // Read it through once first. A file that broke off must not leave half a database.
  let end: number | undefined;
  let count = 0;
  for await (const line of lines(path)) {
    if ('format' in line && line.format !== FORMAT) throw new AppError('bad_backup', 'This is not a backup of this platform');
    if ('key' in line) count++;
    if ('end' in line) end = line.end as number;
  }
  if (end !== count) throw new AppError('bad_backup', 'The backup is not complete, so nothing was changed');

  const existing: string[] = [];
  let cursor = '0';
  do {
    const [next, found] = await kv.cmd<[string, string[]]>('SCAN', cursor, 'MATCH', `${kv.prefix}*`, 'COUNT', 500);
    cursor = String(next);
    existing.push(...found);
  } while (cursor !== '0');
  if (existing.length && !options.replace) throw new AppError('not_empty', `The database already holds ${existing.length} entries of this platform. Use --replace to put the backup in their place`);
  for (let i = 0; i < existing.length; i += 500) await kv.cmd('DEL', ...existing.slice(i, i + 500));
  for await (const line of lines(path)) {
    if ('key' in line) await kv.restore(`${kv.prefix}${String(line.key)}`, Number(line.ttl), Buffer.from(String(line.dump), 'base64'));
  }
  return count;
}

async function* lines(path: string): AsyncGenerator<Record<string, unknown>> {
  const input = createReadStream(path).pipe(createGunzip());
  for await (const line of createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY })) if (line) yield JSON.parse(line) as Record<string, unknown>;
}
