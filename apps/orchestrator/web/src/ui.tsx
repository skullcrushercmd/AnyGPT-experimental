import { type Child } from 'hono/jsx/dom';
import type { Status } from './api.ts';
import { useEffect, useRef } from './hooks.ts';

export const money = (usd: number) => (usd === 0 ? '$0' : usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`);
export const lasting = (ms: number) => (ms < 1_000 ? `${Math.round(ms)} ms` : ms < 60_000 ? `${(ms / 1_000).toFixed(ms < 10_000 ? 1 : 0)} s` : ms < 3_600_000 ? `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1_000)} s` : `${Math.floor(ms / 3_600_000)} h ${Math.round((ms % 3_600_000) / 60_000)} min`);
export function when(at: number | string | null | undefined): string {
  if (!at) return 'never';
  const date = new Date(at);
  const past = Date.now() - date.getTime();
  const ago = Math.abs(past);
  const say = (text: string) => (past >= 0 ? `${text} ago` : `in ${text}`);
  if (ago < 45_000) return past >= 0 ? 'just now' : 'in a moment';
  if (ago < 3_600_000) return say(`${Math.round(ago / 60_000)} min`);
  if (ago < 86_400_000) return say(`${Math.round(ago / 3_600_000)} h`);
  return date.toLocaleDateString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}
export const count = (value: number, one: string, many = `${one}s`) => `${value} ${value === 1 ? one : many}`;

const WORDS: Record<Status, [text: string, tone: string]> = { queued: ['In line', ''], running: ['Working', 'run'], waiting: ['Needs you', 'wait'], succeeded: ['Done', 'good'], failed: ['Failed', 'bad'], cancelled: ['Cancelled', ''] };
export const State = ({ status }: { status: Status }) => <span class={`state ${WORDS[status][1]}`}>{WORDS[status][0]}</span>;
export const Tag = ({ tone = '', children }: { tone?: string; children?: Child }) => <span class={`state ${tone}`}>{children}</span>;

export function Button(props: { onClick?: () => void; kind?: 'main' | 'stop'; small?: boolean; disabled?: boolean; type?: 'submit' | 'button'; title?: string; children?: Child }) {
  return (
    <button type={props.type ?? 'button'} class={`btn ${props.kind ?? ''} ${props.small ? 'small' : ''}`} disabled={props.disabled} title={props.title} onClick={props.onClick}>
      {props.children}
    </button>
  );
}

export const go = (path: string, replace = false) => {
  history[replace ? 'replaceState' : 'pushState'](null, '', path);
  dispatchEvent(new PopStateEvent('popstate'));
  if (!replace) scrollTo(0, 0);
};

/** A link that stays within the page. */
export function Link({ to, class: name, current, children }: { to: string; class?: string; current?: boolean; children?: Child }) {
  return (
    <a
      href={to}
      class={name}
      aria-current={current ? 'page' : undefined}
      onClick={(event: MouseEvent) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button) return;
        event.preventDefault();
        go(to);
      }}
    >
      {children}
    </a>
  );
}

export function Sheet({ title, onClose, children }: { title: string; onClose: () => void; children?: Child }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return (
    <dialog ref={ref} onCancel={onClose} aria-label={title}>
      <div class="stack">
        <div class="row between">
          <h2>{title}</h2>
          <Button small onClick={onClose}>Close</Button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export const Empty = ({ children }: { children?: Child }) => <div class="empty">{children}</div>;
export const Loading = ({ error }: { error?: string }) => <div class="empty">{error ?? 'Loading'}</div>;

export function Section({ title, side, children }: { title: string; side?: Child; children?: Child }) {
  return (
    <section class="stack">
      <div class="row between">
        <h2>{title}</h2>
        {side}
      </div>
      {children}
    </section>
  );
}

export function Meter({ value, max, label }: { value: number; max: number; label: string }) {
  const share = Math.min(1, max ? value / max : 0);
  return (
    <div class="bar" role="meter" aria-valuenow={value} aria-valuemin={0} aria-valuemax={max} aria-label={label}>
      <i class={share >= 1 ? 'full' : share > 0.8 ? 'high' : ''} style={`width:${Math.max(share * 100, value > 0 ? 1.5 : 0)}%`} />
    </div>
  );
}

export const pretty = (value: unknown) => (typeof value === 'string' ? value : (JSON.stringify(value, null, 2) ?? ''));

/** Shows an answer with the little formatting models use. Builds elements, never HTML from text. */
export function Text({ children }: { children: string }) {
  const blocks: Child[] = [];
  const lines = children.replace(/\r/g, '').split('\n');
  for (let i = 0; i < lines.length; ) {
    const line = lines[i]!;
    if (/^\s*```/.test(line)) {
      const code: string[] = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i]!)) code.push(lines[i++]!);
      i++;
      blocks.push(<pre>{code.join('\n')}</pre>);
    } else if (/^#{1,4}\s/.test(line)) {
      blocks.push(<h3>{inline(line.replace(/^#+\s*/, ''))}</h3>);
      i++;
    } else if (/^\s*([-*•]|\d+[.)])\s+/.test(line)) {
      const ordered = /^\s*\d/.test(line);
      const items: Child[] = [];
      while (i < lines.length && /^\s*([-*•]|\d+[.)])\s+/.test(lines[i]!)) items.push(<li>{inline(lines[i++]!.replace(/^\s*([-*•]|\d+[.)])\s+/, ''))}</li>);
      blocks.push(ordered ? <ol>{items}</ol> : <ul>{items}</ul>);
    } else if (!line.trim()) i++;
    else {
      const words: string[] = [];
      while (i < lines.length && lines[i]!.trim() && !/^\s*(```|#{1,4}\s|[-*•]\s|\d+[.)]\s)/.test(lines[i]!)) words.push(lines[i++]!);
      blocks.push(<p>{inline(words.join('\n'))}</p>);
    }
  }
  return <div class="text">{blocks}</div>;
}

function inline(text: string): Child[] {
  const parts: Child[] = [];
  let last = 0;
  for (const match of text.matchAll(/`([^`]+)`|\*\*([^*]+)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"])/g)) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    last = match.index + match[0].length;
    if (match[1]) parts.push(<code>{match[1]}</code>);
    else if (match[2]) parts.push(<strong>{match[2]}</strong>);
    else {
      const address = match[4] ?? match[5]!;
      parts.push(<a href={address} target="_blank" rel="noopener noreferrer">{match[3] ?? address}</a>);
    }
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}
