// Reads the text of a web page. Grew out of the control plane's research scout.

const SKIP = new Set(['script', 'style', 'noscript', 'svg', 'template', 'iframe', 'canvas', 'object', 'head', 'select', 'dialog']);
const CHROME = new Set(['nav', 'footer', 'aside', 'form']);
const BLOCK = new Set(['p', 'div', 'section', 'article', 'main', 'header', 'ul', 'ol', 'table', 'tr', 'blockquote', 'figure', 'figcaption', 'dl', 'dt', 'dd', 'hr', 'details', 'summary', 'address']);
const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—', hellip: '…', rsquo: '’', lsquo: '‘', rdquo: '”', ldquo: '“', bull: '•', copy: '©', reg: '®', trade: '™', times: '×', middot: '·', laquo: '«', raquo: '»', euro: '€', pound: '£', deg: '°' };

export function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z][a-z0-9]*);/gi, (match, name: string) => {
    if (name[0] !== '#') return ENTITIES[name.toLowerCase()] ?? match;
    const code = name[1]?.toLowerCase() === 'x' ? Number.parseInt(name.slice(2), 16) : Number(name.slice(1));
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff) ? String.fromCodePoint(code) : match;
  });
}

export interface Page {
  title: string;
  description: string;
  text: string;
  links: Array<{ text: string; url: string }>;
}

export function readPage(html: string, base: string): Page {
  const title = clean(/<title[^>]*>([\s\S]*?)<\/title>/i.exec(html)?.[1] ?? '');
  const description = clean(meta(html, 'description') ?? meta(html, 'og:description') ?? '');
  const main = section(html, 'main') ?? section(html, 'article');
  let { text, links } = walk(main ?? html, base, true);
  // Some sites put next to nothing in <main>. Then the whole page is the better source.
  if (main && text.length < 400) ({ text, links } = walk(html, base, true));
  if (text.length < 200) ({ text, links } = walk(html, base, false));
  return { title, description, text, links };
}

const clean = (text: string) => decodeEntities(text.replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim();

function meta(html: string, name: string): string | undefined {
  for (const [tag] of html.matchAll(/<meta\b[^>]*>/gi)) {
    const attributes = attrs(tag);
    if ((attributes.name ?? attributes.property)?.toLowerCase() === name) return attributes.content;
  }
  return undefined;
}

const attrs = (tag: string) =>
  Object.fromEntries([...tag.matchAll(/([a-z][\w:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/gi)].map((match) => [match[1]!.toLowerCase(), match[2] ?? match[3] ?? match[4] ?? '']));

function section(html: string, tag: string): string | undefined {
  const start = html.search(new RegExp(`<${tag}[\\s>]`, 'i'));
  const end = html.toLowerCase().lastIndexOf(`</${tag}`);
  return start >= 0 && end > start ? html.slice(start, end) : undefined;
}

function walk(html: string, base: string, dropChrome: boolean): Pick<Page, 'text' | 'links'> {
  const lower = html.toLowerCase();
  const links: Page['links'] = [];
  const seen = new Set<string>();
  let out = '';
  let at = 0;
  let pre = 0;
  let link: { url: string; from: number } | undefined;

  const push = (text: string) => {
    if (pre) out += text;
    else {
      const flat = text.replace(/\s+/g, ' ');
      out += /\s$/.test(out) ? flat.trimStart() : flat;
    }
  };
  const breakLine = (count = 1) => {
    const have = /\n*$/.exec(out)![0].length;
    if (out) out = out.replace(/[ \t]+$/, '') + '\n'.repeat(Math.max(0, count - have));
  };

  while (at < html.length) {
    const open = html.indexOf('<', at);
    if (open < 0) {
      push(decodeEntities(html.slice(at)));
      break;
    }
    if (open > at) push(decodeEntities(html.slice(at, open)));
    if (html.startsWith('<!--', open)) {
      const end = html.indexOf('-->', open + 4);
      at = end < 0 ? html.length : end + 3;
      continue;
    }
    const match = /^<(\/?)([a-z][a-z0-9-]*)((?:"[^"]*"|'[^']*'|[^'">])*)>/i.exec(html.slice(open, open + 5_000));
    if (!match) {
      push('<');
      at = open + 1;
      continue;
    }
    at = open + match[0].length;
    const closing = match[1] === '/';
    const tag = match[2]!.toLowerCase();
    if (!closing && !VOID.has(tag) && (SKIP.has(tag) || (dropChrome && CHROME.has(tag)))) {
      at = skip(lower, tag, at);
      push(' ');
      continue;
    }
    if (tag === 'br') breakLine();
    else if (/^h[1-6]$/.test(tag)) {
      breakLine(2);
      if (!closing) out += `${'#'.repeat(Number(tag[1]))} `;
    } else if (tag === 'li') {
      breakLine();
      if (!closing) out += '- ';
    } else if (tag === 'pre') {
      pre = Math.max(0, pre + (closing ? -1 : 1));
      breakLine(closing ? 1 : 2);
      out += '```\n';
    } else if (tag === 'td' || tag === 'th') {
      if (closing) push(' | ');
    } else if (tag === 'p' || tag === 'blockquote' || tag === 'table') breakLine(2);
    else if (BLOCK.has(tag)) breakLine();
    else if (tag === 'a') {
      if (!closing) {
        const href = decodeEntities(attrs(match[3]!).href ?? '');
        try {
          const url = new URL(href, base);
          link = /^https?:$/.test(url.protocol) ? { url: url.href, from: out.length } : undefined;
        } catch {
          link = undefined;
        }
      } else if (link) {
        const text = out.slice(link.from).replace(/\s+/g, ' ').trim();
        const plain = link.url.replace(/#.*$/, '');
        if (text && !seen.has(plain) && plain !== base.replace(/#.*$/, '')) {
          seen.add(plain);
          links.push({ text: text.slice(0, 200), url: link.url });
        }
        link = undefined;
      }
    }
  }
  return { text: out.replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim(), links };
}

/** Finds the end of an element, also when it holds others of its own kind. */
function skip(lower: string, tag: string, from: number): number {
  let depth = 1;
  const pattern = new RegExp(`<(/?)${tag}(?=[\\s>/])`, 'g');
  pattern.lastIndex = from;
  for (let match = pattern.exec(lower); match; match = pattern.exec(lower)) {
    depth += match[1] ? -1 : 1;
    if (tag === 'script' || tag === 'style') depth = match[1] ? 0 : depth;
    if (depth <= 0) {
      const end = lower.indexOf('>', match.index);
      return end < 0 ? lower.length : end + 1;
    }
  }
  return ['script', 'style', 'svg', 'template'].includes(tag) ? lower.length : from;
}

/** A sign-in wall instead of the page that was asked for. */
export function isSignIn(url: string, page: Page): boolean {
  const { hostname, pathname } = new URL(url);
  if (/^accounts\.google\.com$|^login\.|^auth\.|^signin\./.test(hostname)) return true;
  if (/\/(login|signin|sign-in|oauth|sso)(\/|$)/i.test(pathname)) return true;
  return page.text.length < 1_500 && /\b(sign in|log in|create an account|choose an account)\b/i.test(`${page.title} ${page.text}`) && /\b(password|continue with|forgot)\b/i.test(page.text);
}

/** A page that only checks for a human or a newer browser, and holds nothing of what was asked for. */
export function isCheck(page: Page): boolean {
  return page.text.length < 1_500 && /\bchecking your browser|\bjust a moment\b|verify(?:ing)? (?:that )?you are (?:a )?human|are you a robot|enable javascript(?: and cookies)? to (?:continue|view|run)|unusual traffic from/i.test(`${page.title} ${page.text}`);
}
