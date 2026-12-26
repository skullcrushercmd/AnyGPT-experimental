const SECRET_KEY = /(^|[_-])(pass(word|wd)?|secret|token|api[_-]?key|authorization|cookie|credential|private[_-]?key)s?$/i;

const SECRET_VALUE = [
  /\bBearer\s+[A-Za-z0-9._~+/=-]{12,}/gi,
  /\bsk-[A-Za-z0-9_-]{16,}/g,
  /\borch_[A-Za-z0-9_-]{20,}/g,
  /\bAIza[A-Za-z0-9_-]{30,}/g,
  /\b(ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_]{20,}/g,
  /\bAKIA[A-Z0-9]{16}\b/g,
  /\bxox[abprs]-[A-Za-z0-9-]{10,}/g,
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /(:\/\/[^/\s:@]+:)[^@\s/]+(?=@)/g,
];

const MASK = '[redacted]';

export function redactText(text: string, known: Iterable<string> = []): string {
  let result = text;
  for (const secret of known) {
    if (secret.length >= 6) result = result.split(secret).join(MASK);
  }
  for (const pattern of SECRET_VALUE) {
    result = result.replace(pattern, (_match, prefix) =>
      typeof prefix === 'string' && prefix.startsWith('://') ? `${prefix}${MASK}` : MASK,
    );
  }
  return result;
}

/** Copies a value with secrets masked, by key name and by shape. */
export function redact<T>(value: T, known: Iterable<string> = [], depth = 0): T {
  if (depth > 12) return '[too deep]' as T;
  if (typeof value === 'string') return redactText(value, known) as T;
  if (Array.isArray(value)) return value.map((item) => redact(item, known, depth + 1)) as T;
  if (value && typeof value === 'object') {
    if (value instanceof Date) return value;
    const copy: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      copy[key] = SECRET_KEY.test(key) && item != null && typeof item !== 'number' ? MASK : redact(item, known, depth + 1);
    }
    return copy as T;
  }
  return value;
}

export function truncate(text: string, max: number): string {
  return text.length <= max ? text : `${text.slice(0, max)}\n[cut: ${text.length - max} more characters]`;
}
