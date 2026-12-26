import { readFileSync } from 'node:fs';

interface Price {
  input: number;
  output: number;
}

/** Dollars per million tokens, from AnyGPT's own pricing.json. */
export class Pricing {
  private readonly models = new Map<string, Price>();

  constructor(file?: string) {
    if (!file) return;
    const parsed = JSON.parse(readFileSync(file, 'utf8')) as { models?: Record<string, Partial<Price>> };
    for (const [id, price] of Object.entries(parsed.models ?? {})) {
      if (typeof price.input === 'number' && typeof price.output === 'number') this.models.set(id.toLowerCase(), { input: price.input, output: price.output });
    }
  }

  get size(): number {
    return this.models.size;
  }

  find(model: string): Price | undefined {
    const id = model.toLowerCase();
    const short = id.split('/').at(-1)!;
    // A dated name such as gpt-4o-2024-08-06 costs what the plain name costs, unless it is listed itself.
    const plain = short.replace(/-(\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|latest|preview)$/, '');
    return this.models.get(id) ?? this.models.get(short) ?? this.models.get(plain);
  }

  cost(model: string, inputTokens: number, outputTokens: number): number | undefined {
    const price = this.find(model);
    return price && (inputTokens * price.input + outputTokens * price.output) / 1e6;
  }
}
