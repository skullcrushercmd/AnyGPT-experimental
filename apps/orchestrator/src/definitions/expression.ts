/**
 * A small, safe expression language for edges and approval rules.
 *
 *   nodes.review.data.approved == true || visits.review >= 3
 *   args.command matches "^git (status|diff)" && !(args.command contains "&&")
 *
 * Only reads values from the scope it is given. No calls, no assignment.
 */
export type Expression =
  | { kind: 'literal'; value: unknown }
  | { kind: 'path'; path: string[] }
  | { kind: 'not'; value: Expression }
  | { kind: 'binary'; op: string; left: Expression; right: Expression };

type Token = { type: 'number' | 'string' | 'name' | 'op'; value: string; at: number };

const OPERATORS = ['&&', '||', '==', '!=', '>=', '<=', '>', '<', '!', '(', ')'];
const WORD_OPERATORS = new Set(['contains', 'matches', 'in']);
const COMPARE = new Set(['==', '!=', '>=', '<=', '>', '<', 'contains', 'matches', 'in']);

export class ExpressionError extends Error {
  constructor(message: string, source: string, at: number) {
    super(`${message} at character ${at + 1} of "${source}"`);
    this.name = 'ExpressionError';
  }
}

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  let at = 0;
  while (at < source.length) {
    const char = source[at]!;
    if (/\s/.test(char)) {
      at++;
      continue;
    }
    if (char === '"' || char === "'") {
      let value = '';
      let end = at + 1;
      while (end < source.length && source[end] !== char) {
        if (source[end] === '\\' && (source[end + 1] === char || source[end + 1] === '\\')) end++;
        value += source[end++];
      }
      if (end >= source.length) throw new ExpressionError('Unclosed text', source, at);
      tokens.push({ type: 'string', value, at });
      at = end + 1;
      continue;
    }
    const number = /^-?\d+(\.\d+)?/.exec(source.slice(at));
    if (number) {
      tokens.push({ type: 'number', value: number[0], at });
      at += number[0].length;
      continue;
    }
    const name = /^[A-Za-z_$][\w$]*(\.[\w$-]+|\[\d+\])*/.exec(source.slice(at));
    if (name) {
      tokens.push({ type: WORD_OPERATORS.has(name[0]) ? 'op' : 'name', value: name[0], at });
      at += name[0].length;
      continue;
    }
    const operator = OPERATORS.find((op) => source.startsWith(op, at));
    if (!operator) throw new ExpressionError(`Unexpected "${char}"`, source, at);
    tokens.push({ type: 'op', value: operator, at });
    at += operator.length;
  }
  return tokens;
}

export const splitPath = (path: string): string[] => path.replace(/\[(\d+)\]/g, '.$1').split('.');

export function parseExpression(source: string): Expression {
  const tokens = tokenize(source);
  let position = 0;
  const peek = () => tokens[position];
  const isOp = (value: string) => peek()?.type === 'op' && peek()?.value === value;
  const fail = (message: string): never => {
    throw new ExpressionError(message, source, peek()?.at ?? source.length);
  };

  function or(): Expression {
    let left = and();
    while (isOp('||')) {
      position++;
      left = { kind: 'binary', op: '||', left, right: and() };
    }
    return left;
  }
  function and(): Expression {
    let left = comparison();
    while (isOp('&&')) {
      position++;
      left = { kind: 'binary', op: '&&', left, right: comparison() };
    }
    return left;
  }
  function comparison(): Expression {
    const left = unary();
    const token = peek();
    if (token?.type === 'op' && COMPARE.has(token.value)) {
      position++;
      const right = unary();
      if (token.value === 'matches' && right.kind === 'literal') compilePattern(String(right.value), source, token.at);
      return { kind: 'binary', op: token.value, left, right };
    }
    return left;
  }
  function unary(): Expression {
    if (isOp('!')) {
      position++;
      return { kind: 'not', value: unary() };
    }
    if (isOp('(')) {
      position++;
      const inner = or();
      if (!isOp(')')) fail('Expected ")"');
      position++;
      return inner;
    }
    const token = peek();
    if (!token) return fail('Expected a value');
    position++;
    if (token.type === 'number') return { kind: 'literal', value: Number(token.value) };
    if (token.type === 'string') return { kind: 'literal', value: token.value };
    if (token.type === 'name') {
      if (token.value === 'true' || token.value === 'false') return { kind: 'literal', value: token.value === 'true' };
      if (token.value === 'null') return { kind: 'literal', value: null };
      return { kind: 'path', path: splitPath(token.value) };
    }
    position--;
    return fail(`Unexpected "${token.value}"`);
  }

  const expression = or();
  if (position < tokens.length) fail(`Unexpected "${peek()!.value}"`);
  return expression;
}

function compilePattern(pattern: string, source: string, at: number): RegExp {
  if (pattern.length > 500) throw new ExpressionError('The pattern is too long', source, at);
  // Nested repeats such as (a+)+ can hang the process on hostile input.
  if (/\([^()]*[+*}][^()]*\)[+*{]/.test(pattern)) {
    throw new ExpressionError('Repeats inside repeats are not allowed in a pattern', source, at);
  }
  try {
    return new RegExp(pattern);
  } catch {
    throw new ExpressionError('The pattern is not valid', source, at);
  }
}

export function lookup(scope: unknown, path: string[]): unknown {
  let value: unknown = scope;
  for (const key of path) {
    if (value === null || value === undefined) return undefined;
    if (typeof value === 'string' && key === 'length') return value.length;
    if (typeof value !== 'object' || !Object.prototype.hasOwnProperty.call(value, key)) return undefined;
    value = (value as Record<string, unknown>)[key];
  }
  return value;
}

function compare(op: string, left: unknown, right: unknown): boolean {
  switch (op) {
    case '==':
      return (left ?? null) === (right ?? null);
    case '!=':
      return (left ?? null) !== (right ?? null);
    case 'contains':
      if (Array.isArray(left)) return left.includes(right);
      return typeof left === 'string' && left.includes(String(right));
    case 'in':
      if (Array.isArray(right)) return right.includes(left);
      return typeof right === 'string' && right.includes(String(left));
    case 'matches':
      return compilePattern(String(right), String(right), 0).test(String(left ?? '').slice(0, 20_000));
  }
  if (typeof left !== typeof right || (typeof left !== 'number' && typeof left !== 'string')) return false;
  const [a, b] = [left as number, right as number];
  if (op === '>') return a > b;
  if (op === '<') return a < b;
  if (op === '>=') return a >= b;
  return a <= b;
}

export function evaluate(expression: Expression, scope: unknown): unknown {
  switch (expression.kind) {
    case 'literal':
      return expression.value;
    case 'path':
      return lookup(scope, expression.path);
    case 'not':
      return !evaluate(expression.value, scope);
    case 'binary': {
      if (expression.op === '&&') return Boolean(evaluate(expression.left, scope)) && Boolean(evaluate(expression.right, scope));
      if (expression.op === '||') return Boolean(evaluate(expression.left, scope)) || Boolean(evaluate(expression.right, scope));
      return compare(expression.op, evaluate(expression.left, scope), evaluate(expression.right, scope));
    }
  }
}

export const test = (source: string, scope: unknown): boolean => Boolean(evaluate(parseExpression(source), scope));

/** Every path an expression reads, so a definition can be checked before it runs. */
export function pathsOf(expression: Expression): string[][] {
  if (expression.kind === 'path') return [expression.path];
  if (expression.kind === 'not') return pathsOf(expression.value);
  if (expression.kind === 'binary') return [...pathsOf(expression.left), ...pathsOf(expression.right)];
  return [];
}
