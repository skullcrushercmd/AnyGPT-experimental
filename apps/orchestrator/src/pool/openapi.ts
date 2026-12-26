import { ApiSchema, type Api, type ApiInput, type Operation } from '../definitions/schema.ts';
import { invalid } from '../errors.ts';

type Json = Record<string, unknown>;
const METHODS = ['get', 'head', 'post', 'put', 'patch', 'delete'] as const;
const MAX_OPERATIONS = 500;

export interface ImportOptions {
  name: string;
  /** Overrides the address in the file. */
  baseUrl?: string;
  /** Only operations whose id, tag or path contains one of these. */
  only?: string[];
  /** Where the file came from, for addresses that are relative to it. */
  sourceUrl?: string;
}

/** Turns an OpenAPI 3 or Swagger 2 document into an API the engine can share out. */
export function fromOpenApi(document: unknown, options: ImportOptions): { api: Api; notes: string[] } {
  const doc = object(document);
  if (!doc || !object(doc.paths)) throw invalid('This is not an OpenAPI file: it has no paths');
  const notes: string[] = [];
  const swagger2 = typeof doc.swagger === 'string';
  const info = object(doc.info) ?? {};
  const operations: NonNullable<ApiInput['operations']> = {};
  const only = (options.only ?? []).map((text) => text.toLowerCase());
  let skipped = 0;

  for (const [path, rawItem] of Object.entries(object(doc.paths)!)) {
    const item = object(resolve(doc, rawItem));
    if (!item) continue;
    for (const method of METHODS) {
      const operation = object(item[method]);
      if (!operation) continue;
      const id = uniqueId(String(operation.operationId ?? `${method}-${path}`), operations);
      const tags = Array.isArray(operation.tags) ? operation.tags.map(String) : [];
      const searchable = [id, path, ...tags].join(' ').toLowerCase();
      if (only.length && !only.some((text) => searchable.includes(text))) continue;
      if (Object.keys(operations).length >= MAX_OPERATIONS) {
        skipped++;
        continue;
      }
      operations[id] = toOperation(doc, path, method, item, operation, swagger2);
    }
  }
  if (!Object.keys(operations).length) throw invalid(only.length ? 'No operation matches the filter' : 'The file describes no operations');
  if (skipped) notes.push(`${skipped} operations were left out. Use a filter to pick the ones you need`);

  const baseUrl = options.baseUrl ?? serverUrl(doc, swagger2, options.sourceUrl);
  if (!baseUrl) throw invalid('The file has no server address. Give one with baseUrl');
  const auth = authentication(doc, swagger2, options.name);
  if (auth.note) notes.push(auth.note);
  const parsed = ApiSchema.safeParse({
    name: options.name,
    description: String(info.description ?? info.title ?? '').slice(0, 2_000),
    baseUrl: baseUrl.replace(/\/+$/, ''),
    headers: auth.headers,
    query: auth.query,
    operations,
  });
  if (!parsed.success) throw invalid(`The file could not be turned into an API: ${parsed.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`).join('; ')}`);
  return { api: parsed.data, notes };
}

function toOperation(doc: Json, path: string, method: string, item: Json, operation: Json, swagger2: boolean): NonNullable<ApiInput['operations']>[string] {
  const properties: Json = {};
  const required = new Set<string>();
  const places: Record<string, 'path' | 'query' | 'header' | 'body'> = {};
  let bodyType: Operation['bodyType'] = 'json';

  const parameters = [...list(item.parameters), ...list(operation.parameters)].map((entry) => object(resolve(doc, entry))).filter((entry) => entry !== undefined);
  for (const parameter of parameters) {
    const name = String(parameter.name ?? '');
    const place = parameter.in;
    if (!name || place === 'cookie') continue;
    if (swagger2 && place === 'body') {
      addBody(doc, parameter.schema, parameter.required === true, properties, required, places);
      continue;
    }
    if (place === 'header' && /^(authorization|accept|content-type)$/i.test(name)) continue;
    const schema = swagger2 && !parameter.schema ? pick(parameter, ['type', 'format', 'enum', 'items', 'default', 'minimum', 'maximum', 'pattern']) : object(inline(doc, parameter.schema)) ?? {};
    properties[name] = { ...schema, ...(parameter.description ? { description: String(parameter.description).slice(0, 1_000) } : {}) };
    if (parameter.required === true || place === 'path') required.add(name);
    places[name] = place === 'formData' ? 'body' : (place as 'path');
    if (place === 'formData') bodyType = 'form';
  }

  const body = object(resolve(doc, operation.requestBody));
  const content = object(body?.content);
  if (content) {
    const json = Object.keys(content).find((type) => /json/i.test(type));
    const form = Object.keys(content).find((type) => /x-www-form-urlencoded/i.test(type));
    if (!json && form) bodyType = 'form';
    addBody(doc, object(content[json ?? form ?? Object.keys(content)[0] ?? ''])?.schema, body?.required === true, properties, required, places);
  }

  const text = [operation.summary, operation.description].filter(Boolean).map(String);
  return {
    description: ([...new Set(text)].join('. ') || `${method.toUpperCase()} ${path}`).slice(0, 4_000),
    method: method.toUpperCase() as 'GET',
    path,
    parameters: { type: 'object', properties, ...(required.size ? { required: [...required] } : {}) },
    in: places,
    bodyType,
  };
}

/** An object's fields become arguments of their own. Anything else is passed as one argument called `body`. */
function addBody(doc: Json, schema: unknown, needed: boolean, properties: Json, required: Set<string>, places: Record<string, 'path' | 'query' | 'header' | 'body'>): void {
  const full = object(inline(doc, schema)) ?? {};
  const merged = Array.isArray(full.allOf) ? mergeAll(full) : full;
  const fields = object(merged.properties);
  if (fields && !Object.keys(fields).some((name) => name in properties)) {
    for (const [name, field] of Object.entries(fields)) {
      if (object(field)?.readOnly === true) continue;
      properties[name] = field;
      places[name] = 'body';
    }
    if (needed) for (const name of list(merged.required)) if (typeof name === 'string' && name in properties) required.add(name);
    return;
  }
  properties.body = Object.keys(merged).length ? merged : { description: 'The request body' };
  places.body = 'body';
  if (needed) required.add('body');
}

function mergeAll(schema: Json): Json {
  const parts = list(schema.allOf).map((part) => object(part) ?? {});
  return {
    ...schema,
    allOf: undefined,
    type: 'object',
    properties: Object.assign({}, ...parts.map((part) => object(part.properties) ?? {}), object(schema.properties) ?? {}),
    required: [...new Set([...parts.flatMap((part) => list(part.required)), ...list(schema.required)])],
  };
}

function serverUrl(doc: Json, swagger2: boolean, source?: string): string | undefined {
  if (swagger2) {
    if (!doc.host) return source ? new URL(String(doc.basePath ?? '/'), source).href : undefined;
    const schemes = list(doc.schemes).map(String);
    return `${schemes.includes('https') || !schemes.length ? 'https' : schemes[0]}://${String(doc.host)}${String(doc.basePath ?? '')}`;
  }
  const server = object(list(doc.servers)[0]);
  if (!server?.url) return source ? new URL('/', source).href : undefined;
  const variables = object(server.variables) ?? {};
  const url = String(server.url).replace(/\{([^}]+)\}/g, (_match, name: string) => String(object(variables[name])?.default ?? ''));
  return /^https?:/i.test(url) ? url : source ? new URL(url, source).href : undefined;
}

/** Sets up the header or query value that carries the key. The key itself is saved separately, as a secret. */
function authentication(doc: Json, swagger2: boolean, name: string): { headers: Record<string, string>; query: Record<string, string>; note?: string } {
  const schemes = object(swagger2 ? doc.securityDefinitions : object(doc.components)?.securitySchemes) ?? {};
  const secret = `${name.toUpperCase().replace(/[^A-Z0-9]+/g, '_')}_KEY`;
  const note = `Save the key as the secret ${secret}`;
  for (const raw of Object.values(schemes)) {
    const scheme = object(resolve(doc, raw));
    if (!scheme) continue;
    if (scheme.type === 'apiKey' && scheme.in === 'header') return { headers: { [String(scheme.name)]: `{{secrets.${secret}}}` }, query: {}, note };
    if (scheme.type === 'apiKey' && scheme.in === 'query') return { headers: {}, query: { [String(scheme.name)]: `{{secrets.${secret}}}` }, note };
    const type = String(scheme.scheme ?? scheme.type).toLowerCase();
    if (type === 'bearer' || type === 'oauth2') return { headers: { Authorization: `Bearer {{secrets.${secret}}}` }, query: {}, note };
    if (type === 'basic') return { headers: { Authorization: `Basic {{secrets.${secret}}}` }, query: {}, note: `${note}, as user:password in base64` };
  }
  return { headers: {}, query: {} };
}

function uniqueId(raw: string, used: object): string {
  let id = raw.replace(/[^A-Za-z0-9_-]+/g, '-').replace(/^[^A-Za-z]+/, '').replace(/-+$/, '').slice(0, 58) || 'operation';
  const base = id;
  for (let n = 2; id in used; n++) id = `${base}-${n}`;
  return id;
}

function resolve(doc: Json, value: unknown): unknown {
  let current = value;
  for (let depth = 0; depth < 20; depth++) {
    const ref = object(current)?.$ref;
    if (typeof ref !== 'string') return current;
    if (!ref.startsWith('#/')) return undefined;
    current = ref
      .slice(2)
      .split('/')
      .map((part) => decodeURIComponent(part).replace(/~1/g, '/').replace(/~0/g, '~'))
      .reduce<unknown>((at, part) => object(at)?.[part], doc);
  }
  return undefined;
}

/** Copies a schema with its references filled in. A schema that contains itself stops at the repeat. */
function inline(doc: Json, value: unknown, trail: string[] = []): unknown {
  if (Array.isArray(value)) return value.map((item) => inline(doc, item, trail));
  const node = object(value);
  if (!node) return value;
  if (typeof node.$ref === 'string') {
    if (trail.includes(node.$ref) || trail.length > 8) return {};
    return inline(doc, resolve(doc, node), [...trail, node.$ref]);
  }
  const copy: Json = {};
  for (const [key, item] of Object.entries(node)) {
    if (['example', 'examples', 'xml', 'externalDocs', 'discriminator', 'deprecated'].includes(key) || key.startsWith('x-')) continue;
    copy[key] = inline(doc, item, trail);
  }
  if (copy.nullable === true && typeof copy.type === 'string') copy.type = [copy.type, 'null'];
  delete copy.nullable;
  return copy;
}

const object = (value: unknown): Json | undefined => (value && typeof value === 'object' && !Array.isArray(value) ? (value as Json) : undefined);
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const pick = (source: Json, keys: string[]) => Object.fromEntries(keys.filter((key) => source[key] !== undefined).map((key) => [key, source[key]]));
