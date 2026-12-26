import { randomBytes } from 'node:crypto';
import { posix } from 'node:path';
import type { SandboxProfile } from '../definitions/schema.ts';
import { AppError } from '../errors.ts';
import { sha256 } from '../ids.ts';
import type { ExecOptions, ExecResult, SandboxDriver } from './manager.ts';
import { IncusClient, IncusError, type IncusConnection } from './incus-client.ts';

const ACL = 'orchestrator-public-only';
/** Everything that is not the public internet. */
const PRIVATE = ['0.0.0.0/8', '10.0.0.0/8', '100.64.0.0/10', '127.0.0.0/8', '169.254.0.0/16', '172.16.0.0/12', '192.0.0.0/24', '192.168.0.0/16', '198.18.0.0/15', '224.0.0.0/4', '240.0.0.0/4', '::1/128', 'fc00::/7', 'fe80::/10', 'ff00::/8'];

/** Keeps the output in files of the sandbox, whose disk is limited, and hands out only the beginning. */
const RUNNER = `d=/var/tmp/.orch-$1
mkdir -p "$d" && cd "$2" || exit 126
s=$(command -v bash || command -v sh)
setsid timeout -k 5 "$3" "$s" -c "$4" >"$d/out" 2>"$d/err" </dev/null &
echo $! >"$d/pid"
wait $!
c=$?
head -c "$5" "$d/out"
head -c "$5" "$d/err" >&2
rm -rf "$d"
exit $c`;
/** The command may only be on its way when it is no longer wanted, so this waits for it for a moment. */
const KILLER = `i=0
while [ $i -lt 50 ]; do
  p=$(cat /var/tmp/.orch-$1/pid 2>/dev/null)
  if [ -n "$p" ]; then kill -9 "-$p"; exit; fi
  sleep 0.2; i=$((i+1))
done`;
/** Waits until the sandbox has an address, and says what it looks like inside when it gets none. */
const NETWORK = `for i in $(seq 60); do grep -q "^[^ ]*\\s00000000\\s" /proc/net/route && exit 0; sleep 0.5; done
ip -br addr >&2; systemctl --failed --no-legend --plain >&2; exit 1`;

export interface IncusOptions extends IncusConnection {
  pool: string;
  network: string;
  image: string;
  /** Marks sandboxes as belonging to this platform, so that several can share one server. */
  owner: string;
}

/** Throwaway containers and virtual machines on an Incus server. */
export class IncusDriver implements SandboxDriver {
  readonly name = 'incus';
  private readonly client: IncusClient;
  private readonly options: IncusOptions;
  private readonly owner: string;
  private project: Promise<void> | undefined;
  private network: Promise<void> | undefined;

  constructor(options: IncusOptions) {
    this.options = options;
    this.client = new IncusClient(options);
    this.owner = sha256(options.owner).slice(0, 16);
  }

  /** Sandboxes live in a project of their own on the server, apart from whatever else runs there. */
  private prepareProject(): Promise<void> {
    this.project ??= this.makeProject().catch((error: unknown) => {
      this.project = undefined;
      throw error;
    });
    return this.project;
  }

  private async makeProject(): Promise<void> {
    const { project } = this.options;
    if (!(await this.missing(`/1.0/projects/${project}`))) return;
    try {
      await this.client.call('POST', '/1.0/projects', {
        name: project,
        description: 'Sandboxes of the AnyGPT orchestrator',
        config: { 'features.images': 'false', 'features.profiles': 'false', 'features.networks': 'false', 'features.storage.volumes': 'true' },
      });
    } catch (error) {
      if (!(await this.missing(`/1.0/projects/${project}`))) return; // Another worker was faster.
      throw new AppError('sandbox_project', `Incus has no project "${project}" and doesn't let the platform make one: ${error instanceof Error ? error.message : String(error)}`, 503);
    }
  }

  private async missing(path: string): Promise<boolean> {
    try {
      await this.client.get(path);
      return false;
    } catch (error) {
      if (error instanceof IncusError && error.status === 404) return true;
      throw error;
    }
  }

  /** Makes the network that sandboxes with internet share: out to public addresses only, and not to each other. */
  private prepareNetwork(): Promise<void> {
    this.network ??= this.makeNetwork().catch((error: unknown) => {
      this.network = undefined;
      throw error;
    });
    return this.network;
  }

  private async makeNetwork(): Promise<void> {
    const { network } = this.options;
    if (await this.missing(`/1.0/network-acls/${ACL}`)) {
      await this.client.call('POST', '/1.0/network-acls', {
        name: ACL,
        description: 'Lets sandboxes reach the public internet and nothing else',
        egress: [{ action: 'reject', destination: PRIVATE.join(','), state: 'enabled' }, { action: 'allow', state: 'enabled' }],
        ingress: [],
      });
    }
    if (await this.missing(`/1.0/networks/${network}`)) {
      await this.client.call('POST', '/1.0/networks', {
        name: network,
        type: 'bridge',
        description: 'Sandboxes of the AnyGPT orchestrator',
        config: { 'ipv4.address': 'auto', 'ipv4.nat': 'true', 'ipv6.address': 'none', 'security.acls': ACL },
      });
    } else {
      const { config } = await this.client.get<{ config: Record<string, string> }>(`/1.0/networks/${network}`);
      if (!config['security.acls']?.split(',').map((name) => name.trim()).includes(ACL)) {
        throw new AppError('sandbox_network', `The Incus network "${network}" doesn't keep sandboxes away from your own network. Add the ACL "${ACL}" to it, or set INCUS_NETWORK to a name that is still free`, 503);
      }
    }
  }

  private source(image: string): object {
    const [remote, alias] = image.includes(':') ? [image.slice(0, image.indexOf(':')), image.slice(image.indexOf(':') + 1)] : [undefined, image];
    if (!remote || remote === 'local') return { type: 'image', alias };
    if (remote === 'images') return { type: 'image', alias, server: 'https://images.linuxcontainers.org', protocol: 'simplestreams', mode: 'pull' };
    throw new AppError('invalid_request', `The image "${image}" has to be one of the server's own, or start with "images:"`);
  }

  async create(id: string, profile: SandboxProfile): Promise<void> {
    await this.prepareProject();
    if (profile.network === 'internet') await this.prepareNetwork();
    const vm = profile.type === 'virtual-machine';
    await this.client.call(
      'POST',
      '/1.0/instances',
      {
        name: id,
        type: profile.type,
        start: true,
        profiles: [],
        source: this.source(profile.image ?? this.options.image),
        config: {
          'user.orchestrator': this.owner,
          'limits.cpu': String(profile.cpus),
          'limits.memory': `${profile.memoryMb}MiB`,
          ...(vm ? {} : { 'limits.memory.swap': 'false', 'limits.processes': String(profile.maxProcesses), 'security.privileged': 'false', 'security.nesting': 'false', 'security.idmap.isolated': 'true' }),
          'boot.autostart': 'false',
        },
        devices: {
          root: { type: 'disk', path: '/', pool: this.options.pool, size: `${profile.diskGb}GiB` },
          ...(profile.network === 'internet' ? { eth0: { type: 'nic', name: 'eth0', network: this.options.network, 'security.port_isolation': 'true' } } : {}),
        },
      },
      { timeoutMs: 600_000 },
    );
    // A container takes commands at once, a virtual machine only after it has booted.
    const until = Date.now() + (vm ? 180_000 : 30_000);
    const ready = profile.network === 'internet' ? `mkdir -p /workspace\n${NETWORK}` : 'mkdir -p /workspace';
    for (;;) {
      try {
        const result = await this.exec(id, ready, { cwd: '/', timeoutMs: 40_000 });
        if (result.code === 0) return;
        throw new IncusError(`The sandbox has no network: ${result.stderr}`, 502);
      } catch (error) {
        if (Date.now() > until) throw error;
        await new Promise((resolve) => setTimeout(resolve, 500));
      }
    }
  }

  private async execute(id: string, command: string[], options: { cwd?: string; env?: Record<string, string>; timeoutMs: number; signal?: AbortSignal; maxBytes: number }): Promise<{ code: number; stdout: Buffer; stderr: Buffer }> {
    const result = await this.client.call<{ return: number; output?: Record<string, string> }>(
      'POST',
      `/1.0/instances/${id}/exec`,
      { command, cwd: options.cwd ?? '/', environment: { HOME: '/root', PATH: '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin', LANG: 'C.UTF-8', ...options.env }, 'record-output': true, 'wait-for-websocket': false, interactive: false },
      { timeoutMs: options.timeoutMs, signal: options.signal },
    );
    const read = async (path: string | undefined) => {
      if (!path) return Buffer.alloc(0);
      const reply = await this.client.raw('GET', path, { maxBytes: options.maxBytes + 1_000 });
      void this.client.raw('DELETE', path).catch(() => undefined);
      return reply.status === 200 ? reply.body : Buffer.alloc(0);
    };
    const [stdout, stderr] = await Promise.all([read(result.output?.['1']), read(result.output?.['2'])]);
    return { code: result.return, stdout, stderr };
  }

  async exec(id: string, command: string, options: ExecOptions): Promise<ExecResult> {
    const max = options.maxBytes ?? 200_000;
    const seconds = Math.max(1, Math.ceil((options.timeoutMs ?? 120_000) / 1_000));
    const mark = randomBytes(6).toString('hex');
    options.signal?.throwIfAborted();
    const work = this.execute(id, ['/bin/sh', '-c', RUNNER, 'orch', mark, options.cwd ?? '/workspace', String(seconds), command, String(max + 1)], { env: options.env, timeoutMs: (seconds + 60) * 1_000, maxBytes: max });
    // Incus can't stop such a command itself, so another one does it from inside.
    let grace: NodeJS.Timeout | undefined;
    let giveUp: (error: unknown) => void = () => undefined;
    const stuck = new Promise<never>((_resolve, reject) => (giveUp = reject));
    const kill = () => {
      void this.execute(id, ['/bin/sh', '-c', KILLER, 'orch', mark], { timeoutMs: 20_000, maxBytes: 1_000 }).catch(() => undefined);
      // Nobody waits for a command that can't be stopped. It goes when the sandbox does.
      grace = setTimeout(() => giveUp(options.signal!.reason), 15_000);
    };
    options.signal?.addEventListener('abort', kill, { once: true });
    try {
      const { code, stdout, stderr } = await Promise.race([work, stuck]);
      return {
        code,
        stdout: stdout.subarray(0, max).toString('utf8'),
        stderr: stderr.subarray(0, max).toString('utf8'),
        timedOut: code === 124,
        truncated: stdout.length > max || stderr.length > max,
      };
    } finally {
      clearTimeout(grace);
      work.catch(() => undefined);
      options.signal?.removeEventListener('abort', kill);
    }
  }

  async read(id: string, path: string, maxBytes: number): Promise<Buffer> {
    const reply = await this.client.raw('GET', `/1.0/instances/${id}/files?path=${encodeURIComponent(path)}`, { maxBytes: maxBytes + 1_000_000 }).catch((error: unknown) => {
      throw error instanceof IncusError && /bigger than/.test(error.message) ? new Error(`${path} is too big to read`) : error;
    });
    if (reply.status === 404) throw new Error(`There is no file ${path}`);
    if (reply.status !== 200) throw new IncusError(`${path} could not be read (HTTP ${reply.status})`, reply.status);
    if (reply.headers['x-incus-type'] !== 'file') throw new Error(`${path} is not a file`);
    if (reply.body.length > maxBytes) throw new Error(`${path} is too big to read`);
    return reply.body;
  }

  async write(id: string, path: string, content: Buffer, mode: number): Promise<void> {
    const put = () =>
      this.client.raw('POST', `/1.0/instances/${id}/files?path=${encodeURIComponent(path)}`, {
        body: content,
        headers: { 'content-type': 'application/octet-stream', 'x-incus-type': 'file', 'x-incus-write': 'overwrite', 'x-incus-mode': `0${mode.toString(8)}`, 'x-incus-uid': '0', 'x-incus-gid': '0' },
        timeoutMs: 300_000,
      });
    let reply = await put();
    if (reply.status >= 400) {
      // Most likely the folder isn't there yet.
      await this.execute(id, ['mkdir', '-p', posix.dirname(path)], { timeoutMs: 30_000, maxBytes: 1_000 });
      reply = await put();
    }
    if (reply.status >= 400) throw new IncusError(`${path} could not be written: ${reply.body.toString('utf8').slice(0, 300)}`, reply.status);
  }

  private state = (id: string, action: string, force = false) => this.client.call('PUT', `/1.0/instances/${id}/state`, { action, timeout: 30, force });

  async pause(id: string): Promise<void> {
    await this.state(id, 'freeze');
  }
  async resume(id: string): Promise<void> {
    await this.state(id, 'unfreeze');
  }

  async destroy(id: string): Promise<void> {
    const gone = (error: unknown) => {
      if (!(error instanceof IncusError && error.status === 404)) throw error;
    };
    let status: string;
    try {
      ({ status } = await this.client.get<{ status: string }>(`/1.0/instances/${id}`));
    } catch (error) {
      return gone(error);
    }
    // A frozen instance can't be stopped.
    if (status === 'Frozen') await this.resume(id).catch(() => undefined);
    if (status !== 'Stopped') await this.state(id, 'stop', true).catch(() => undefined);
    await this.client.call('DELETE', `/1.0/instances/${id}`).catch(gone);
  }

  async list(): Promise<string[]> {
    const all = await this.client.get<Array<{ name: string; config: Record<string, string> }>>('/1.0/instances?recursion=1').catch((error: unknown) => {
      // The project comes with the first sandbox.
      if (error instanceof IncusError && error.status === 404) return [];
      throw error;
    });
    return all.filter(({ config }) => config['user.orchestrator'] === this.owner).map(({ name }) => name);
  }
}
