// Finds the place an edit is meant for. Lifted from the control plane's autonomous edits.

export type Match = { kind: 'found'; start: number; end: number; how: 'exact' | 'spacing' | 'landmarks'; indent: string } | { kind: 'several'; count: number } | { kind: 'none' };

const unix = (text: string) => text.replace(/\r\n/g, '\n');
const indentOf = (line: string) => /^[ \t]*/.exec(line)![0];

function trimBlank(lines: string[]): string[] {
  let from = 0;
  let to = lines.length;
  while (from < to && !lines[from]!.trim()) from++;
  while (to > from && !lines[to - 1]!.trim()) to--;
  return lines.slice(from, to);
}

function dedent(lines: string[]): string[] {
  const filled = lines.filter((line) => line.trim());
  const common = filled.length ? Math.min(...filled.map((line) => indentOf(line).length)) : 0;
  return lines.map((line) => (line.trim() ? line.slice(common) : ''));
}

const comparable = (lines: string[]) => dedent(trimBlank(lines)).map((line) => line.trimEnd()).join('\n');

function lineStarts(text: string): number[] {
  const starts = [0];
  for (let i = text.indexOf('\n'); i >= 0; i = text.indexOf('\n', i + 1)) starts.push(i + 1);
  return starts;
}

/** The text as it is, then with other indentation, then by a few telling lines within it. */
export function locate(current: string, find: string): Match {
  let count = 0;
  for (let at = current.indexOf(find); at >= 0; at = current.indexOf(find, at + find.length)) count++;
  if (count === 1) {
    const start = current.indexOf(find);
    return { kind: 'found', start, end: start + find.length, how: 'exact', indent: '' };
  }
  if (count > 1) return { kind: 'several', count };
  const byShape = bySpacing(current, find);
  return byShape.kind === 'none' ? byLandmarks(current, find) : byShape;
}

function bySpacing(current: string, find: string): Match {
  const lines = current.split('\n');
  const wanted = trimBlank(unix(find).split('\n'));
  const target = comparable(wanted);
  if (!target) return { kind: 'none' };
  const starts = lineStarts(current);
  const found: Match[] = [];
  for (let line = 0; line <= lines.length - wanted.length; line++) {
    const window = lines.slice(line, line + wanted.length).map((text) => text.replace(/\r$/, ''));
    if (comparable(window) !== target || !window[0]!.trim()) continue;
    const end = line + wanted.length;
    found.push({ kind: 'found', start: starts[line]!, end: end < starts.length ? starts[end]! - 1 : current.length, how: 'spacing', indent: indentOf(window[0]!) });
  }
  return found.length > 1 ? { kind: 'several', count: found.length } : (found[0] ?? { kind: 'none' });
}

function byLandmarks(current: string, find: string): Match {
  const lines = current.split('\n');
  const wanted = trimBlank(unix(find).split('\n'));
  const seen = new Set<string>();
  const marks = wanted
    .map((text, line) => ({ text: text.trim(), line }))
    .filter(({ text }) => text.length >= 12 && !seen.has(text) && seen.add(text))
    .slice(0, 6);
  // The first and last lines have to be known, or the edges of the match would be guesses.
  if (marks.length < 3 || marks[0]!.line !== 0 || !wanted.at(-1)!.trim()) return { kind: 'none' };
  const lastText = wanted.at(-1)!.trim();
  const reach = Math.ceil(wanted.length * 1.5) + 4;
  const starts = lineStarts(current);
  const found: Match[] = [];
  for (let line = 0; line < lines.length; line++) {
    if (lines[line]!.trim() !== marks[0]!.text) continue;
    let cursor = line;
    const all = marks.slice(1).every((mark) => {
      for (let next = cursor + 1; next < Math.min(lines.length, line + reach); next++) {
        if (lines[next]!.trim() === mark.text) {
          cursor = next;
          return true;
        }
      }
      return false;
    });
    if (!all) continue;
    let end = -1;
    for (let next = cursor; next < Math.min(lines.length, line + reach); next++) {
      if (lines[next]!.trim() === lastText) {
        end = next;
        break;
      }
    }
    if (end < 0) continue;
    found.push({ kind: 'found', start: starts[line]!, end: end + 1 < starts.length ? starts[end + 1]! - 1 : current.length, how: 'landmarks', indent: indentOf(lines[line]!) });
  }
  return found.length > 1 ? { kind: 'several', count: found.length } : (found[0] ?? { kind: 'none' });
}

export interface EditResult {
  content: string;
  how: 'exact' | 'spacing' | 'landmarks' | 'everywhere';
  /** The changed part with a few lines around it. */
  preview: string;
}

/** Puts `replace` where `find` is. Throws with a hint when the place isn't clear. */
export function applyEdit(current: string, find: string, replace: string, everywhere = false): EditResult {
  if (!find) throw new Error('Say which text to replace. To make a new file, write it');
  if (find === replace) throw new Error('The old and the new text are the same');
  if (everywhere) {
    if (!current.includes(find)) throw new Error(missing(current, find));
    return { content: current.split(find).join(replace), how: 'everywhere', preview: '' };
  }
  const match = locate(current, find);
  if (match.kind === 'several') throw new Error(`That text is in the file ${match.count} times. Include more of the lines around it, so it fits only one place`);
  if (match.kind === 'none') throw new Error(missing(current, find));
  let text = replace;
  if (match.how !== 'exact') {
    text = dedent(trimBlank(unix(replace).split('\n')))
      .map((line) => (line ? match.indent + line : line))
      .join('\n');
  }
  if (current.includes('\r\n') && match.how !== 'exact') text = unix(text).replace(/\n/g, '\r\n');
  const content = current.slice(0, match.start) + text + current.slice(match.end);
  return { content, how: match.how, preview: around(content, match.start, match.start + text.length) };
}

function around(content: string, start: number, end: number): string {
  const lines = content.split('\n');
  const first = content.slice(0, start).split('\n').length;
  const last = content.slice(0, end).split('\n').length;
  return lines
    .slice(Math.max(0, first - 4), last + 3)
    .map((line, index) => `${Math.max(1, first - 3) + index}\t${line}`)
    .join('\n');
}

/** Points at the closest place, so the next try can hit. */
function missing(current: string, find: string): string {
  const wanted = unix(find).split('\n').map((line) => line.trim()).filter(Boolean);
  const lines = current.split('\n');
  for (const mark of [...wanted].sort((a, b) => b.length - a.length).slice(0, 5)) {
    const at = lines.findIndex((line) => line.includes(mark));
    if (at >= 0) {
      const part = lines.slice(Math.max(0, at - 3), at + 5).map((line, index) => `${Math.max(0, at - 3) + index + 1}\t${line}`);
      return `That text is not in the file as you wrote it. The closest place is around line ${at + 1}:\n${part.join('\n')}`;
    }
  }
  return 'That text is not in the file. Read the file again before you change it';
}

const OFF_LIMITS = [/(^|\/)\.git(\/|$)/, /(^|\/)node_modules(\/|$)/, /(^|\/)\.env(\.(?!example|sample|template)[^/]*)?$/, /(^|\/)(id_rsa|id_ed25519|.*\.pem|.*\.p12|.*\.key)$/];

/** Works out a path below the work folder, and refuses what no agent should change. */
export function checkPath(path: string, root = '/workspace', forWriting = false): string {
  const parts: string[] = [];
  const full = path.startsWith('/') ? path : `${root}/${path}`;
  for (const part of full.split('/')) {
    if (part === '..') parts.pop();
    else if (part && part !== '.') parts.push(part);
  }
  const clean = `/${parts.join('/')}`;
  if (forWriting) {
    if (clean !== root && !clean.startsWith(`${root}/`)) throw new Error(`Change files below ${root} only`);
    if (OFF_LIMITS.some((pattern) => pattern.test(clean))) throw new Error(`${path} is off limits for agents`);
  }
  return clean;
}
