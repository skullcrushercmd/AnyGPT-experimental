import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { SandboxProfileSchema } from '../../src/definitions/schema.ts';
import { IncusDriver } from '../../src/sandbox/incus.ts';
import { fakeIncus } from '../support/incus.ts';

/** With INCUS_TEST_SOCKET these run against a real Incus server. */
const live = process.env.INCUS_TEST_SOCKET;
let fake: Awaited<ReturnType<typeof fakeIncus>> | undefined;
let driver: IncusDriver;
const image = process.env.INCUS_TEST_IMAGE ?? 'images:debian/13';
const make = (owner = 'test:') => new IncusDriver({ socket: live ?? fake!.socket, project: process.env.INCUS_TEST_PROJECT ?? 'anygpt-agents', pool: process.env.INCUS_TEST_POOL ?? 'default', network: 'orchbr0', image, owner });
const profile = (extra: object = {}) => SandboxProfileSchema.parse(extra);
const id = `orch-${Date.now().toString(36)}`;

before(async () => {
  if (!live) fake = await fakeIncus();
  driver = make();
});
after(async () => {
  for (const name of await driver.list()) await driver.destroy(name);
  await fake?.close();
});

describe('sandboxes on Incus', () => {
  it('starts one, works in it, freezes it and removes it', async () => {
    await driver.create(id, profile({ memoryMb: 512, diskGb: 2, maxProcesses: 200 }));
    await driver.write(id, '/workspace/a/b.txt', Buffer.from('hello\0there'), 0o600);
    assert.equal((await driver.read(id, '/workspace/a/b.txt', 100)).toString(), 'hello\0there');
    await assert.rejects(driver.read(id, '/workspace/none', 100), /no file/);
    await assert.rejects(driver.read(id, '/workspace/a', 100), /not a file/);
    await assert.rejects(driver.read(id, '/workspace/a/b.txt', 3), /too big/);

    const result = await driver.exec(id, 'echo "$WHO says: $(pwd | sed s,.*/,,)"; echo oops >&2; exit 3', { cwd: '/workspace', env: { WHO: 'me' } });
    assert.deepEqual({ ...result, stdout: result.stdout.trim(), stderr: result.stderr.trim() }, { code: 3, stdout: 'me says: workspace', stderr: 'oops', timedOut: false, truncated: false });
    const long = await driver.exec(id, 'yes | head -c 5000', { maxBytes: 100 });
    assert.equal(long.stdout.length, 100);
    assert.equal(long.truncated, true);
    assert.equal(long.code, 0, 'a long output does not break the command');

    assert.ok((await driver.list()).includes(id));
    assert.ok(!(await make('someone-else:').list()).includes(id), 'another platform on the same server is left alone');
    await driver.pause(id);
    await driver.resume(id);
    assert.equal((await driver.exec(id, 'cat a/b.txt | wc -c', {})).stdout.trim(), '11');
    await driver.pause(id);
    await driver.destroy(id);
    await driver.destroy(id);
    assert.ok(!(await driver.list()).includes(id));
  });

  it('stops commands that take too long or are not wanted any more', async () => {
    await driver.create(`${id}-t`, profile());
    const late = await driver.exec(`${id}-t`, 'sleep 30', { timeoutMs: 1_000 });
    assert.equal(late.timedOut, true);
    const abort = new AbortController();
    const started = Date.now();
    setTimeout(() => abort.abort(), 500);
    const stopped = await driver.exec(`${id}-t`, 'sleep 30; echo done', { signal: abort.signal });
    assert.notEqual(stopped.code, 0);
    assert.ok(Date.now() - started < 10_000);
    await driver.destroy(`${id}-t`);
  });

  it('keeps sandboxes with internet away from the private network', async () => {
    await driver.create(`${id}-n`, profile({ network: 'internet' }));
    if (fake) assert.equal(fake.projects.get('anygpt-agents')!.config['features.networks'], 'false');
    if (live) {
      const reach = (target: string) => driver.exec(`${id}-n`, `timeout 5 bash -c 'exec 3<>/dev/tcp/${target}'`, {}).then(({ code }) => code === 0);
      assert.equal(await reach('1.1.1.1/443'), true, 'the internet is there');
      const gateway = (await driver.exec(`${id}-n`, "awk '$2 == \"00000000\" { print $3 }' /proc/net/route | head -n 1 | sed 's/../0x& /g' | awk '{ print $4, $3, $2, $1 }' | xargs printf '%d.%d.%d.%d'", {})).stdout.trim();
      assert.match(gateway, /^\d+\.\d+\.\d+\.\d+$/);
      assert.equal(await reach(`${gateway}/${process.env.INCUS_TEST_HOST_PORT ?? 6399}`), false, 'the host is not');
    } else {
      assert.equal(fake!.networks.get('orchbr0')!.config['security.acls'], 'orchestrator-public-only');
      assert.match(JSON.stringify(fake!.acls.get('orchestrator-public-only')), /"reject","destination":"[^"]*192\.168\.0\.0\/16/);
      assert.equal(fake!.instances.get(`${id}-n`)!.devices.eth0!['security.port_isolation'], 'true');
      fake!.networks.set('orchbr0', { config: {} });
      await assert.rejects(make().create(`${id}-x`, profile({ network: 'internet' })), /keep sandboxes away/);
    }
    await driver.destroy(`${id}-n`);
  });
});
