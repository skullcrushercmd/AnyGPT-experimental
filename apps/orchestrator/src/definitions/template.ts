import { lookup, splitPath, test } from './expression.ts';

/**
 * Text templates: {{input}}, {{nodes.research.text}}, {{item | json}}
 * and {{#if nodes.review}}...{{else}}...{{/if}} (blocks can be nested).
 */
const TAG = /\{\{\s*([^{}]+?)\s*\}\}/g;

type Part =
  | { kind: 'text'; text: string }
  | { kind: 'value'; path: string[]; json: boolean }
  | { kind: 'if'; condition: string; yes: Part[]; no: Part[] };

export class TemplateError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TemplateError';
  }
}

export function parseTemplate(source: string): Part[] {
  const root: Part[] = [];
  const stack: Array<{ block: Extract<Part, { kind: 'if' }>; parent: Part[] }> = [];
  let current = root;
  let last = 0;
  for (const match of source.matchAll(TAG)) {
    if (match.index > last) current.push({ kind: 'text', text: source.slice(last, match.index) });
    last = match.index + match[0].length;
    const tag = match[1]!;
    if (tag.startsWith('#if ')) {
      const block: Extract<Part, { kind: 'if' }> = { kind: 'if', condition: tag.slice(4).trim(), yes: [], no: [] };
      current.push(block);
      stack.push({ block, parent: current });
      current = block.yes;
    } else if (tag === 'else') {
      const open = stack.at(-1);
      if (!open || current === open.block.no) throw new TemplateError('{{else}} has no matching {{#if}}');
      current = open.block.no;
    } else if (tag === '/if') {
      const open = stack.pop();
      if (!open) throw new TemplateError('{{/if}} has no matching {{#if}}');
      current = open.parent;
    } else {
      const [path, filter, ...rest] = tag.split('|').map((part) => part.trim());
      if (rest.length || (filter && filter !== 'json')) throw new TemplateError(`Unknown filter in {{${tag}}}`);
      if (!/^[A-Za-z_$][\w$]*(\.[\w$-]+|\[\d+\])*$/.test(path!)) throw new TemplateError(`{{${tag}}} is not a valid name`);
      current.push({ kind: 'value', path: splitPath(path!), json: filter === 'json' });
    }
  }
  if (stack.length) throw new TemplateError('{{#if}} is never closed with {{/if}}');
  if (last < source.length) current.push({ kind: 'text', text: source.slice(last) });
  return root;
}

export function toText(value: unknown): string {
  if (value === undefined || value === null) return '';
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2);
}

/** Changes a value before it goes into the text, for example to mark where it comes from. */
export type Dress = (text: string, path: string[]) => string;

function renderParts(parts: Part[], scope: unknown, dress: Dress = (text) => text): string {
  let result = '';
  for (const part of parts) {
    if (part.kind === 'text') result += part.text;
    else if (part.kind === 'value') {
      const value = lookup(scope, part.path);
      result += dress(part.json ? JSON.stringify(value ?? null) : toText(value), part.path);
    } else result += renderParts(test(part.condition, scope) ? part.yes : part.no, scope, dress);
  }
  return result;
}

export const render = (source: string, scope: unknown, dress?: Dress): string => renderParts(parseTemplate(source), scope, dress);

/** Renders every text inside a value. A text that is only one {{path}} keeps the value's own type. */
export function renderValue(value: unknown, scope: unknown): unknown {
  if (typeof value === 'string') {
    const parts = parseTemplate(value);
    if (parts.length === 1 && parts[0]!.kind === 'value' && !parts[0]!.json) return lookup(scope, parts[0]!.path) ?? null;
    return renderParts(parts, scope);
  }
  if (Array.isArray(value)) return value.map((item) => renderValue(item, scope));
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, renderValue(item, scope)]));
  }
  return value;
}

export function templatePaths(source: string): string[][] {
  const paths: string[][] = [];
  const walk = (parts: Part[]) => {
    for (const part of parts) {
      if (part.kind === 'value') paths.push(part.path);
      if (part.kind === 'if') {
        walk(part.yes);
        walk(part.no);
      }
    }
  };
  walk(parseTemplate(source));
  return paths;
}
