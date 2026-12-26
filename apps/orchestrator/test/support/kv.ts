import { randomBytes } from 'node:crypto';
import { connectKv, type Kv } from '../../src/kv/client.ts';
import { scan } from '../../src/store/runs.ts';

export const TEST_DRAGONFLY_URL = process.env.TEST_DRAGONFLY_URL ?? 'redis://127.0.0.1:6399';

/** A connection with its own key prefix, wiped when the test ends. */
export async function testKv(): Promise<Kv & { wipe(): Promise<void> }> {
  const kv = await connectKv({ url: TEST_DRAGONFLY_URL, prefix: `test-${randomBytes(6).toString('hex')}:`, onError: (error) => console.error(error) });
  return Object.assign(kv, {
    async wipe() {
      const keys = await scan(kv, `${kv.prefix}*`);
      for (let i = 0; i < keys.length; i += 200) await kv.cmd('DEL', ...keys.slice(i, i + 200));
      await kv.close();
    },
  });
}
