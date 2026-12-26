/**
 * AnyGPT puts what a model thinks in front of its answer, as `<think>…</think>`. That is no part of the
 * answer: other steps would read it, forms would not parse, and people would see it.
 *
 * Takes the answer piece by piece and gives back only what belongs to it. Only thinking at the start
 * counts, so an answer that is about such tags stays whole.
 */
export class Thinking {
  text = '';
  private at: 'start' | 'inside' | 'answer' = 'start';
  private held = '';
  private had = false;

  take(piece: string): string {
    if (this.at === 'answer') return piece;
    this.held += piece;
    for (;;) {
      if (this.at === 'inside') {
        const close = /<\/think(?:ing)?\s*>/i.exec(this.held);
        if (!close) return '';
        this.text += this.held.slice(0, close.index);
        this.held = this.held.slice(close.index + close[0].length);
        this.at = 'start';
        this.had = true;
      }
      const lead = this.held.trimStart();
      const open = /^<think(?:ing)?\s*>/i.exec(lead);
      if (open) {
        this.held = lead.slice(open[0].length);
        this.at = 'inside';
        continue;
      }
      // Too little to tell yet.
      if (!lead || '<thinking>'.startsWith(lead.toLowerCase()) || '<think>'.startsWith(lead.toLowerCase())) return '';
      return this.answer();
    }
  }

  /** What was held back, once nothing more comes. */
  end(): string {
    if (this.at === 'start') return this.answer();
    if (this.at === 'inside') this.text += this.held;
    this.held = '';
    return '';
  }

  private answer(): string {
    const rest = this.had ? this.held.trimStart() : this.held;
    this.held = '';
    this.at = 'answer';
    return rest;
  }
}
