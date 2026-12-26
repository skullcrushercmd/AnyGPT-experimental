import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';

const ALPHABET = '0123456789abcdefghjkmnpqrstvwxyz';

const digits = (value: number, length: number): string => {
  let text = '';
  for (let i = 0; i < length; i++) {
    text = ALPHABET[value % 32] + text;
    value = Math.floor(value / 32);
  }
  return text;
};

let last = 0;
let count = 0;

/** Time-ordered, URL-safe id such as `run_01jg8...`. Ids made in the same millisecond keep their order too. */
export function newId(prefix: string): string {
  const now = Math.max(Date.now(), last);
  count = now === last ? count + 1 : 0;
  last = now;
  let tail = '';
  for (const byte of randomBytes(13)) tail += ALPHABET[byte % 32];
  return `${prefix}_${digits(now, 10)}${digits(count, 3)}${tail}`;
}

export const sha256 = (value: string | Buffer) => createHash('sha256').update(value).digest('hex');

export function safeEqual(a: string, b: string): boolean {
  const left = Buffer.from(sha256(a));
  const right = Buffer.from(sha256(b));
  return timingSafeEqual(left, right);
}

export const newApiKey = () => `orch_${randomBytes(24).toString('base64url')}`;
