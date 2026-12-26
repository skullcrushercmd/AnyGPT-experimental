import { Hono, type Context } from 'hono';
import type { ContentfulStatusCode } from 'hono/utils/http-status';
import { z } from 'zod';
import { AppError, errorCode, errorMessage, invalid } from '../errors.ts';
import type { Role } from '../store/records.ts';

export interface Caller {
  id: string;
  name: string;
  role: Role;
}
export type Env = { Variables: { caller: Caller } };

const RANK: Record<Role, number> = { viewer: 0, operator: 1, admin: 2 };

interface Route<B> {
  method: 'get' | 'post' | 'put' | 'delete';
  path: string;
  /** The least a caller must be allowed to do. */
  role: Role;
  summary: string;
  body?: z.ZodType<B>;
  query?: Record<string, string>;
  handle: (input: { c: Context<Env>; body: B; caller: Caller; param: (name: string) => string; query: (name: string) => string | undefined }) => Promise<unknown>;
}

/** Collects the routes, checks who may use them and what is sent, and describes them as OpenAPI. */
export class Api {
  readonly app = new Hono<Env>();
  private readonly paths: Record<string, Record<string, unknown>> = {};

  route<B = undefined>(route: Route<B>): void {
    this.describe(route);
    this.app.on(route.method.toUpperCase(), route.path, async (c) => {
      const caller = c.get('caller');
      if (RANK[caller.role] < RANK[route.role]) throw new AppError('forbidden', `This needs the role "${route.role}"`, 403);
      let body = undefined as B;
      if (route.body) {
        let raw: unknown;
        try {
          raw = await c.req.json();
        } catch {
          throw invalid('The body is not valid JSON');
        }
        const parsed = route.body.safeParse(raw);
        if (!parsed.success) throw invalid(parsed.error.issues.slice(0, 10).map((issue) => `${issue.path.join('.') || 'body'}: ${issue.message}`).join('; '), parsed.error.issues);
        body = parsed.data;
      }
      const result = await route.handle({
        c,
        body,
        caller,
        param: (name) => {
          const value = c.req.param(name);
          if (!value) throw invalid(`"${name}" is missing`);
          return value;
        },
        query: (name) => c.req.query(name) || undefined,
      });
      return result instanceof Response ? result : c.json((result ?? { ok: true }) as object);
    });
  }

  private describe(route: Route<never> | Route<unknown> | { method: string; path: string; role: Role; summary: string; body?: z.ZodType; query?: Record<string, string> }): void {
    const path = route.path.replace(/:(\w+)/g, '{$1}');
    const parameters = [
      ...[...route.path.matchAll(/:(\w+)/g)].map((match) => ({ name: match[1]!, in: 'path', required: true, schema: { type: 'string' } })),
      ...Object.entries(route.query ?? {}).map(([name, description]) => ({ name, in: 'query', required: false, description, schema: { type: 'string' } })),
    ];
    (this.paths[path] ??= {})[route.method] = {
      operationId: `${route.method}${path.replace(/[^A-Za-z0-9]+(.)?/g, (_match, next: string | undefined) => (next ?? '').toUpperCase())}`,
      summary: route.summary,
      description: `Needs the role "${route.role}".`,
      ...(parameters.length ? { parameters } : {}),
      ...(route.body ? { requestBody: { required: true, content: { 'application/json': { schema: jsonSchema(route.body) } } } } : {}),
      responses: { 200: { description: 'Done', content: { 'application/json': { schema: {} } } }, default: { description: 'An error', content: { 'application/json': { schema: { $ref: '#/components/schemas/Error' } } } } },
    };
  }

  openapi(serverUrl?: string): object {
    return {
      openapi: '3.1.0',
      info: { title: 'AnyGPT Orchestrator', version: '1' },
      ...(serverUrl ? { servers: [{ url: serverUrl }] } : {}),
      security: [{ key: [] }],
      paths: this.paths,
      components: {
        securitySchemes: { key: { type: 'http', scheme: 'bearer' } },
        schemas: { Error: { type: 'object', properties: { error: { type: 'object', properties: { code: { type: 'string' }, message: { type: 'string' } }, required: ['code', 'message'] } } } },
      },
    };
  }
}

function jsonSchema(schema: z.ZodType): unknown {
  try {
    return z.toJSONSchema(schema, { io: 'input', unrepresentable: 'any' });
  } catch {
    return {};
  }
}

export function errorResponse(c: Context, error: unknown, log: (error: unknown) => void): Response {
  if (error instanceof AppError) return c.json({ error: { code: error.code, message: error.message, ...(error.details ? { details: error.details } : {}) } }, error.status as ContentfulStatusCode);
  log(error);
  return c.json({ error: { code: errorCode(error), message: 'Something went wrong inside the platform. The log has the details.' } }, 500);
}

export { errorMessage };
