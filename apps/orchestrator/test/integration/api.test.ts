import assert from 'node:assert/strict';
import { after, before, beforeEach, describe, it } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { ApiSchema, type ApiInput } from '../../src/definitions/schema.ts';
import { isPrivate, NetGuard } from '../../src/net/guard.ts';
import { http } from '../../src/net/http.ts';
import { ApiCaller, goesOn } from '../../src/pool/api.ts';
import { fromOpenApi } from '../../src/pool/openapi.ts';
import { Pool } from '../../src/pool/pool.ts';
import { testKv } from '../support/kv.ts';
import { json, webServer, type Seen } from '../support/web.ts';
import type { ServerResponse } from 'node:http';

let kv: Awaited<ReturnType<typeof testKv>>;
let web: Awaited<ReturnType<typeof webServer>>;
let caller: ApiCaller;
let pool: Pool;
let handle: (request: Seen, response: ServerResponse) => unknown = (_request, response) => json(response, { ok: true });
const guard = new NetGuard(['127.0.0.1']);
const context = { owner: 'run_1', priority: 1 as const };

before(async () => {
  kv = await testKv();
  web = await webServer((request, response) => handle(request, response));
  pool = new Pool(kv);
  caller = new ApiCaller({ kv, pool, guard, secrets: async () => ({ WEATHER_KEY: 'top-secret-1' }) });
});
beforeEach(() => {
  web.seen.length = 0;
});
after(async () => {
  await web.close();
  await kv.wipe();
});

const api = (name: string, extra: Partial<ApiInput> = {}) =>
  ApiSchema.parse({
    name,
    baseUrl: `${web.url}/v1/`,
    headers: { Authorization: 'Bearer {{secrets.WEATHER_KEY}}' },
    operations: {
      get: { description: 'Read', path: '/cities/{city}' },
      add: { description: 'Add', method: 'POST', path: '/cities/{city}/notes', in: { trace: 'header', draft: 'query' } },
      drop: { description: 'Drop', method: 'DELETE', path: '/cities/{city}' },
    },
    ...extra,
  });

describe('calling a plugged-in API', () => {
  it('puts every argument in its place and keeps the key out of the caller\'s hands', async () => {
    handle = (_request, response) => json(response, { id: 7 });
    const reply = await caller.call(api('places'), 'add', { city: 'São Paulo/x', trace: 't1', draft: true, text: 'hi', tags: ['a'] }, context);
    assert.deepEqual(reply.data, { id: 7 });
    const [seen] = web.seen;
    assert.equal(seen!.path, '/v1/cities/S%C3%A3o%20Paulo%2Fx/notes');
    assert.deepEqual(seen!.query, { draft: 'true' });
    assert.equal(seen!.headers.trace, 't1');
    assert.equal(seen!.headers.authorization, 'Bearer top-secret-1');
    assert.deepEqual(JSON.parse(seen!.body), { text: 'hi', tags: ['a'] });
    await caller.call(api('places', { operations: { x: { description: 'x', path: '/x', in: { Authorization: 'header' } } } }), 'x', { Authorization: 'mine' }, context);
    assert.equal(web.seen[1]!.headers.authorization, 'Bearer top-secret-1');
    await assert.rejects(caller.call(api('places'), 'get', { city: '..' }, context), /can't be/);
    await assert.rejects(caller.call(api('places'), 'get', {}, context), /"city" is missing/);
    await assert.rejects(caller.call(api('places', { headers: { A: '{{secrets.NOPE}}' } }), 'get', { city: 'a' }, context), /NOPE is not saved/);
  });

  it('makes one call when many ask the same, and a fresh one afterwards', async () => {
    let value = 1;
    handle = async (_request, response) => {
      await sleep(60);
      json(response, { value });
    };
    const answers = await Promise.all(Array.from({ length: 8 }, () => caller.call(api('once'), 'get', { city: 'a' }, context)));
    assert.equal(web.seen.length, 1);
    assert.equal(answers.filter((answer) => answer.from === 'shared').length, 7);
    value = 2;
    assert.deepEqual((await caller.call(api('once'), 'get', { city: 'a' }, context)).data, { value: 2 });
  });

  it('notices when a list goes on', () => {
    assert.match(goesOn({ orders: [], page: 1, pages: 3 })!, /page 1 of 3/);
    assert.match(goesOn({ data: [], meta: { current_page: 2, last_page: 4 } })!, /page 2 of 4/);
    for (const more of [{ has_more: true }, { pageInfo: { hasNextPage: true } }, { nextPageToken: 'x' }, { pagination: { next_cursor: 'x' } }]) assert.match(goesOn(more)!, /goes on/);
    for (const all of [{ page: 3, pages: 3 }, { has_more: false }, { next_cursor: '' }, { next_cursor: null }, { page: 'one', pages: 3 }, [1], 'text', null, undefined]) assert.equal(goesOn(all), undefined);
  });

  it('keeps an answer for as long as the API allows', async () => {
    handle = (_request, response) => json(response, { at: web.seen.length });
    const cached = api('cached', { cacheSeconds: 60 });
    await caller.call(cached, 'get', { city: 'a' }, context);
    const again = await caller.call(cached, 'get', { city: 'a' }, context);
    assert.equal(again.from, 'cache');
    assert.equal(web.seen.length, 1);
    await caller.call(cached, 'get', { city: 'b' }, context);
    assert.equal(web.seen.length, 2);
  });

  it('waits when the API says so, repeats a safe call that failed, and never repeats one that is not', async () => {
    handle = (_request, response) => (web.seen.length === 1 ? json(response, {}, 429, { 'retry-after': '1' }) : json(response, { ok: 1 }));
    const started = Date.now();
    assert.equal((await caller.call(api('slow'), 'add', { city: 'a' }, context)).status, 200);
    assert.ok(Date.now() - started >= 950);
    web.seen.length = 0;
    handle = (_request, response) => (web.seen.length < 3 ? json(response, {}, 502) : json(response, { ok: 1 }));
    assert.equal((await caller.call(api('shaky'), 'get', { city: 'a' }, context)).status, 200);
    assert.equal(web.seen.length, 3);
    web.seen.length = 0;
    handle = (_request, response) => json(response, { error: 'x' }, 500);
    assert.equal((await caller.call(api('shaky2'), 'add', { city: 'a' }, context)).status, 500);
    assert.equal(web.seen.length, 1);
  });

  it('ends a rest early when the health address answers', async () => {
    handle = (request, response) => json(response, {}, request.path.endsWith('/up') ? 200 : 500);
    const sick = api('sick', { breaker: { failures: 1, restMs: 60_000 }, health: { path: '/up' } });
    await caller.call(sick, 'add', { city: 'a' }, context);
    assert.ok((await pool.resting('api:sick')) > 50_000);
    assert.equal(await caller.checkHealth(sick), true);
    assert.equal(await pool.resting('api:sick'), 0);
  });
});

describe('the guarded web client', () => {
  it('refuses private addresses in every spelling, also after a redirect', async () => {
    for (const address of ['127.0.0.1', '10.1.2.3', '169.254.169.254', '::1', '::ffff:10.0.0.1', '::ffff:7f00:1', 'fd00::1', 'fe80::1', '0.0.0.0', '100.64.0.1']) assert.equal(isPrivate(address), true, address);
    for (const address of ['1.1.1.1', '2606:4700:4700::1111', '172.15.0.1', '192.169.0.1']) assert.equal(isPrivate(address), false, address);
    const strict = new NetGuard();
    for (const url of ['http://127.0.0.1/', 'http://[::1]/', 'http://localhost/', 'http://2130706433/', 'http://0x7f.1/', 'file:///etc/passwd', 'http://db.internal/']) {
      await assert.rejects(http(strict, { url }), (error: Error & { code?: string }) => error.code === 'blocked_address', url);
    }
    handle = (_request, response) => response.writeHead(302, { location: 'http://169.254.169.254/latest' }).end();
    await assert.rejects(http(guard, { url: web.url }), /private address/);
  });

  it('stops reading at the limit, gives up on time and drops keys when it is sent elsewhere', async () => {
    handle = (_request, response) => response.end('x'.repeat(50_000));
    const reply = await http(guard, { url: web.url, maxBytes: 1_000 });
    assert.equal(reply.body.length, 1_000);
    assert.equal(reply.truncated, true);
    handle = () => undefined;
    await assert.rejects(http(guard, { url: web.url, timeoutMs: 100 }), /did not answer within/);
    const other = await webServer((_request, response) => response.end('there'));
    handle = (_request, response) => response.writeHead(307, { location: `${other.url}/x` }).end();
    await http(guard, { url: web.url, headers: { Authorization: 'Bearer k', 'X-Api-Key': 'k' } });
    assert.equal(other.seen[0]!.headers.authorization, undefined);
    assert.equal(other.seen[0]!.headers['x-api-key'], undefined);
    await other.close();
  });
});

describe('reading an OpenAPI file', () => {
  const document = {
    openapi: '3.1.0',
    info: { title: 'Pets', description: 'A pet shop' },
    servers: [{ url: 'https://{region}.pets.test/v2/', variables: { region: { default: 'eu' } } }],
    components: {
      securitySchemes: { key: { type: 'http', scheme: 'bearer' } },
      schemas: { Pet: { type: 'object', required: ['name'], properties: { id: { type: 'integer', readOnly: true }, name: { type: 'string' }, parent: { $ref: '#/components/schemas/Pet' } } } },
      parameters: { limit: { name: 'limit', in: 'query', schema: { type: 'integer' }, description: 'How many' } },
    },
    paths: {
      '/pets': {
        get: { operationId: 'list pets', summary: 'List', tags: ['read'], parameters: [{ $ref: '#/components/parameters/limit' }] },
        post: { operationId: 'addPet', summary: 'Add', requestBody: { required: true, content: { 'application/json': { schema: { $ref: '#/components/schemas/Pet' } } } } },
      },
      '/pets/{id}': { parameters: [{ name: 'id', in: 'path', required: true, schema: { type: 'integer' } }], delete: { summary: 'Remove a pet' } },
    },
  };

  it('makes one call out of every operation', () => {
    const { api: pets, notes } = fromOpenApi(document, { name: 'pets' });
    assert.equal(pets.baseUrl, 'https://eu.pets.test/v2');
    assert.deepEqual(Object.keys(pets.operations), ['list-pets', 'addPet', 'delete-pets-id']);
    assert.deepEqual(pets.headers, { Authorization: 'Bearer {{secrets.PETS_KEY}}' });
    assert.match(notes[0]!, /PETS_KEY/);
    assert.deepEqual(pets.operations['list-pets']!.parameters, { type: 'object', properties: { limit: { type: 'integer', description: 'How many' } } });
    const add = pets.operations.addPet!;
    assert.deepEqual(add.parameters.required, ['name']);
    assert.deepEqual(Object.keys(add.parameters.properties as object), ['name', 'parent']);
    assert.deepEqual(add.in, { name: 'body', parent: 'body' });
    assert.deepEqual(pets.operations['delete-pets-id']!.parameters.required, ['id']);
  });

  it('can pick a few, reads Swagger 2, and says what is wrong', () => {
    assert.deepEqual(Object.keys(fromOpenApi(document, { name: 'pets', only: ['read'] }).api.operations), ['list-pets']);
    const old = fromOpenApi(
      {
        swagger: '2.0',
        host: 'old.test',
        basePath: '/api',
        securityDefinitions: { k: { type: 'apiKey', in: 'query', name: 'key' } },
        paths: { '/send': { post: { parameters: [{ name: 'to', in: 'formData', type: 'string', required: true }] } } },
      },
      { name: 'old' },
    ).api;
    assert.equal(old.baseUrl, 'https://old.test/api');
    assert.deepEqual(old.query, { key: '{{secrets.OLD_KEY}}' });
    assert.equal(old.operations['post-send']!.bodyType, 'form');
    assert.throws(() => fromOpenApi({ hello: 1 }, { name: 'x' }), /not an OpenAPI file/);
    assert.throws(() => fromOpenApi(document, { name: 'pets', only: ['zebra'] }), /No operation matches/);
  });
});
