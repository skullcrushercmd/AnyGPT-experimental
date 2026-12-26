import type { Skill } from '../definitions/schema.ts';
import { tokenize } from '../store/memory.ts';

const MAX_AUTO = 3;

/** Picks the skills whose words turn up in the task. */
export function pickSkills(skills: Skill[], wanted: 'auto' | string[], task: string): Skill[] {
  if (wanted !== 'auto') return wanted.map((name) => skills.find((skill) => skill.name === name)).filter((skill) => skill !== undefined);
  const text = task.toLowerCase();
  const words = new Set(tokenize(task));
  const scored = skills
    .filter((skill) => !skill.always)
    .map((skill) => {
      const phrases = skill.match.filter((phrase) => new RegExp(`(^|[^\\p{L}\\p{N}])${phrase.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}($|[^\\p{L}\\p{N}])`, 'u').test(text)).length;
      const described = tokenize(skill.description);
      const overlap = described.length ? described.filter((word) => words.has(word)).length / described.length : 0;
      return { skill, score: phrases * 10 + (overlap >= 0.35 ? overlap * 5 : 0) };
    })
    .filter(({ score }) => score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, MAX_AUTO);
  return [...skills.filter((skill) => skill.always), ...scored.map(({ skill }) => skill)];
}

export const skillText = (skills: Skill[]) =>
  skills
    .map((skill) =>
      [
        `How to do this well (${skill.name}):`,
        ...skill.guidance.map((line) => `- ${line}`),
        ...(skill.checks.length ? ['Before you call it done:', ...skill.checks.map((line) => `- ${line}`)] : []),
      ].join('\n'),
    )
    .join('\n\n');
