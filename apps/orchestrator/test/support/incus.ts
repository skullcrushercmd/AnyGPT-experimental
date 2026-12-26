import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

interface Instance {
  name: string;
  status: string;
  type: string;
  config: Record<string, string>;
  devices: Record<string, Record<string, string>>;
  source: Record<string, string>;
}

/** Speaks as much of the Incus API as the driver uses. Commands run on this machine, in a folder per instance. */
export async function fakeIncus() {
  const root = await mkdtemp(join(tmpdir(), 'fake-incus-'));
  const socket = join(root, 'socket');
  const instances = new Map<string, Instance>();
  const operations = new Map<string, Promise<{ status_code: number; err?: string; metadata?: unknown }>>();
  const outputs = new Map<string, Buffer>();
  const projects = new Map<string, { config: Record<string, string> }>();
  const networks = new Map<string, { config: Record<string, string> }>();
  const acls = new Map<string, { egress: unknown[] }>();
  const log: string[] = [];
  let count = 0;

  const real = (name: string, path: string) => join(root, 'fs', name, path);
  const execute = async (name: string, body: { command: string[]; environment: Record<string, string> }) => {
    const folder = real(name, '');
    const map = (text: string) => text.replace(/(^|[\s'"=(>])(\/(?:workspace|var\/tmp|tmp)(?=$|[\s'"/;.):]))/g, (_all, before: string, path: string) => `${before}${folder}${path}`);
    const [command, ...args] = body.command.map(map);
    const child = spawn(command!, args, { cwd: folder, env: { ...body.environment, PATH: process.env.PATH, HOME: folder } });
    const chunks: [Buffer[], Buffer[]] = [[], []];
    child.stdout.on('data', (chunk: Buffer) => chunks[0].push(chunk));
    child.stderr.on('data', (chunk: Buffer) => chunks[1].push(chunk));
    const code = await new Promise<number>((resolve) => child.on('close', (value) => resolve(value ?? 137)));
    const paths = chunks.map((parts, index) => {
      const path = `/1.0/instances/${name}/logs/exec-output/exec_${++count}.${index ? 'stderr' : 'stdout'}`;
      outputs.set(path, Buffer.concat(parts));
      return path;
    });
    return { status_code: 200, metadata: { return: code, output: { 1: paths[0], 2: paths[1] } } };
  };

  const server = createServer(async (request, response) => {
    const chunks: Buffer[] = [];
    for await (const chunk of request) chunks.push(chunk as Buffer);
    const body = Buffer.concat(chunks);
    const url = new URL(request.url!, 'http://incus');
    const { method } = request;
    const { pathname: path } = url;
    log.push(`${method} ${path}`);
    const send = (status: number, value: object) => {
      response.writeHead(status, { 'content-type': 'application/json' });
      response.end(JSON.stringify(value));
    };
    const sync = (metadata: unknown = {}) => send(200, { type: 'sync', status_code: 200, metadata });
    const fail = (status: number, error: string) => send(status, { type: 'error', error, error_code: status });
    const later = (work: Promise<{ status_code: number; err?: string; metadata?: unknown }>) => {
      const id = `op-${++count}`;
      operations.set(id, work.catch((error: Error) => ({ status_code: 400, err: error.message })));
      send(202, { type: 'async', status_code: 100, operation: `/1.0/operations/${id}`, metadata: {} });
    };
    const done = Promise.resolve({ status_code: 200, metadata: null });
    const json = () => JSON.parse(body.toString()) as never;
    if (url.searchParams.get('project') !== 'anygpt-agents') return fail(403, 'wrong project');

    const operation = /^\/1\.0\/operations\/([^/]+)\/wait$/.exec(path)?.[1];
    if (operation) return sync(await operations.get(operation));
    if (outputs.has(path)) {
      if (method === 'DELETE') {
        outputs.delete(path);
        return sync();
      }
      response.end(outputs.get(path));
      return;
    }
    for (const [kind, table] of [['projects', projects], ['networks', networks], ['network-acls', acls]] as const) {
      if (path === `/1.0/${kind}` && method === 'POST') {
        const input = json() as { name: string };
        table.set(input.name, input as never);
        return sync();
      }
      const name = new RegExp(`^/1\\.0/${kind}/(.+)$`).exec(path)?.[1];
      if (name) return table.has(name) ? sync(table.get(name)) : fail(404, 'not found');
    }
    if (path === '/1.0/instances' && method === 'GET') return sync([...instances.values()]);
    if (path === '/1.0/instances' && method === 'POST') {
      const input = json() as Instance;
      if (instances.has(input.name)) return fail(409, 'already exists');
      if (input.source.alias === 'broken') return later(Promise.reject(new Error('no such image')));
      await mkdir(real(input.name, 'var/tmp'), { recursive: true });
      instances.set(input.name, { ...input, status: 'Running' });
      return later(done);
    }
    const [, name, rest] = /^\/1\.0\/instances\/([^/]+)(?:\/(.+))?$/.exec(path) ?? [];
    const instance = name && instances.get(name);
    if (!instance) return fail(404, 'Instance not found');
    if (!rest && method === 'GET') return sync(instance);
    if (!rest && method === 'DELETE') {
      if (instance.status !== 'Stopped') return fail(400, 'Instance is running');
      instances.delete(name);
      await rm(real(name, ''), { recursive: true, force: true });
      return later(done);
    }
    if (rest === 'state') {
      const { action } = json() as { action: string };
      if (action === 'stop' && instance.status === 'Frozen') return fail(400, 'Instance is frozen');
      instance.status = { freeze: 'Frozen', unfreeze: 'Running', stop: 'Stopped' }[action] ?? instance.status;
      return later(done);
    }
    if (rest === 'exec') return instance.status === 'Running' ? later(execute(name, json())) : fail(400, 'Instance is not running');
    if (rest === 'files') {
      const file = real(name, url.searchParams.get('path')!);
      if (method === 'GET') {
        const info = await stat(file).catch(() => undefined);
        if (!info) return fail(404, 'not found');
        response.setHeader('x-incus-type', info.isDirectory() ? 'directory' : 'file');
        response.end(info.isDirectory() ? '{}' : await readFile(file));
        return;
      }
      try {
        await writeFile(file, body, { mode: Number.parseInt(String(request.headers['x-incus-mode']), 8) });
      } catch {
        return fail(404, 'no such directory');
      }
      return sync();
    }
    return fail(404, 'unknown');
  });
  await new Promise<void>((resolve) => server.listen(socket, resolve));
  return {
    socket,
    instances,
    networks,
    projects,
    acls,
    log,
    close: async () => {
      server.closeAllConnections();
      await new Promise<void>((resolve) => server.close(() => resolve()));
      await rm(root, { recursive: true, force: true });
    },
  };
}
