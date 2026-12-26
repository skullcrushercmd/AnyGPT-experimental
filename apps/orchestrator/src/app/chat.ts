import type { Platform } from '../platform.ts';
import type { Question } from '../store/records.ts';

const YES = new Set(['yes', 'y', 'ok', 'allow', 'approve']);
const NO = new Set(['no', 'n', 'deny', 'refuse', 'stop']);

/** Reads answers such as `yes 7k2m9q`, `no 7k2m9q too expensive` or `left 7k2m9q`. */
export function readAnswer(text: string): { word: string; code: string; note?: string } | undefined {
  const match = /^\s*([a-z][a-z0-9_]{0,39})\s+([0-9a-f]{6})\b[\s,.:]*([\s\S]*)$/i.exec(text);
  return match ? { word: match[1]!.toLowerCase(), code: match[2]!.toLowerCase(), ...(match[3]?.trim() ? { note: match[3].trim() } : {}) } : undefined;
}

/** Lets people answer a run's question from any chat that is connected. */
export async function answerFromChat(platform: Platform, text: string, by: string): Promise<Question | undefined> {
  const answer = readAnswer(text);
  if (!answer) return undefined;
  const question = await platform.store.questions.byCode(answer.code);
  if (!question) return undefined;
  const ids = question.options.map((option) => option.id);
  const choice = ids.includes(answer.word) ? answer.word : YES.has(answer.word) && ids.includes('allow') ? 'allow' : NO.has(answer.word) && ids.includes('deny') ? 'deny' : answer.word;
  return platform.runs.answer(question.id, { choice, note: answer.note, by });
}

export const askInChat = (questions: Question[]): string =>
  questions
    .map((question) => {
      const ways = question.options.map((option) => `"${option.id === 'allow' ? 'yes' : option.id === 'deny' ? 'no' : option.id} ${question.code}"${option.description ? ` (${option.description})` : ''}`);
      return `${question.title}${question.details ? `\n${question.details}` : ''}\nAnswer with ${ways.join(' or ')}.`;
    })
    .join('\n\n');
