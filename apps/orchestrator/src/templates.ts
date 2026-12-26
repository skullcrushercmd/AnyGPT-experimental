import type { Draft } from './store/definitions.ts';
import type { Hook } from './store/records.ts';

export interface TemplateField {
  /** Capital letters for keys, which are saved encrypted. Small letters for text that goes into the definitions as [[name]]. */
  name: string;
  label: string;
  help: string;
  secret: boolean;
  optional?: boolean;
  example?: string;
}

export interface Template {
  id: string;
  name: string;
  description: string;
  group: 'connect' | 'code' | 'watch' | 'write';
  fields: TemplateField[];
  items: Draft[];
  schedules?: Array<{ name: string; workflow: string; cron: string; input: unknown }>;
  hook?: { verify: Hook['verify']; workflow: string; secret: string; input: string; only?: { path: string; field: string }; answers?: boolean; next: string };
}

const text = (description: string) => ({ type: 'string', description });
const params = (properties: Record<string, unknown>, required: string[] = []) => ({ type: 'object', properties, required, additionalProperties: false });
const agent = (spec: object): Draft => ({ kind: 'agent', spec });
const workflow = (spec: object): Draft => ({ kind: 'workflow', spec });

const repo = { owner: text('Owner of the repository'), repo: text('Name of the repository') };

const GITHUB: Draft = {
  kind: 'api',
  spec: {
    name: 'github',
    description: 'Issues, pull requests, comments and checks on GitHub',
    baseUrl: 'https://api.github.com',
    headers: { authorization: 'Bearer {{secrets.GITHUB_TOKEN}}', accept: 'application/vnd.github+json', 'x-github-api-version': '2022-11-28' },
    limits: { perMinute: 80, concurrent: 10 },
    operations: {
      'list-issues': { description: 'Issues and pull requests of a repository', path: '/repos/{owner}/{repo}/issues', parameters: params({ ...repo, state: { type: 'string', enum: ['open', 'closed', 'all'] }, labels: text('With commas between them'), since: text('Only those changed after this time (ISO 8601)'), per_page: { type: 'integer', maximum: 100 } }, ['owner', 'repo']) },
      'get-issue': { description: 'One issue or pull request', path: '/repos/{owner}/{repo}/issues/{number}', parameters: params({ ...repo, number: { type: 'integer' } }, ['owner', 'repo', 'number']) },
      'list-comments': { description: 'The comments below an issue or pull request', path: '/repos/{owner}/{repo}/issues/{number}/comments', parameters: params({ ...repo, number: { type: 'integer' }, per_page: { type: 'integer', maximum: 100 } }, ['owner', 'repo', 'number']) },
      comment: { description: 'Write a comment below an issue or pull request', method: 'POST', path: '/repos/{owner}/{repo}/issues/{number}/comments', parameters: params({ ...repo, number: { type: 'integer' }, body: text('Markdown') }, ['owner', 'repo', 'number', 'body']) },
      'create-issue': { description: 'Open an issue', method: 'POST', path: '/repos/{owner}/{repo}/issues', parameters: params({ ...repo, title: text('Title'), body: text('Markdown'), labels: { type: 'array', items: { type: 'string' } } }, ['owner', 'repo', 'title']) },
      'add-labels': { description: 'Put labels on an issue or pull request', method: 'POST', path: '/repos/{owner}/{repo}/issues/{number}/labels', parameters: params({ ...repo, number: { type: 'integer' }, labels: { type: 'array', items: { type: 'string' } } }, ['owner', 'repo', 'number', 'labels']) },
      'get-pull': { description: 'One pull request', path: '/repos/{owner}/{repo}/pulls/{number}', parameters: params({ ...repo, number: { type: 'integer' } }, ['owner', 'repo', 'number']) },
      'pull-files': { description: 'The files a pull request changes, with their differences', path: '/repos/{owner}/{repo}/pulls/{number}/files', parameters: params({ ...repo, number: { type: 'integer' }, per_page: { type: 'integer', maximum: 100 } }, ['owner', 'repo', 'number']) },
      'list-check-runs': { description: 'The checks of a commit, branch or tag', path: '/repos/{owner}/{repo}/commits/{ref}/check-runs', parameters: params({ ...repo, ref: text('Commit, branch or tag') }, ['owner', 'repo', 'ref']) },
      'list-workflow-runs': { description: 'Recent runs of GitHub Actions', path: '/repos/{owner}/{repo}/actions/runs', parameters: params({ ...repo, branch: text('Only this branch'), status: text('For example failure'), per_page: { type: 'integer', maximum: 100 } }, ['owner', 'repo']) },
      'search-issues': { description: 'Search issues and pull requests with GitHub\'s own search language', path: '/search/issues', parameters: params({ q: text('For example: repo:owner/name is:open crash'), per_page: { type: 'integer', maximum: 100 } }, ['q']) },
    },
  },
};
const GITHUB_KEY: TemplateField = { name: 'GITHUB_TOKEN', label: 'GitHub token', help: 'A fine-grained token for the repositories it may work on, with write access to contents, issues and pull requests', secret: true };

const ASSISTANT = (name: string, place: string): Draft =>
  agent({
    name,
    description: `Answers messages in ${place}`,
    instructions: `You answer messages in ${place}. Be friendly, short and exact, and write the way people write in a chat. Look things up on the web when you aren't sure or when it may have changed. If you can't do something, say so and say what you can do.`,
    tools: ['web.search', 'web.fetch', 'memory.save', 'memory.search'],
    memory: name,
  });

const BUILD_BOX = { cpus: 2, memoryMb: 4_096, diskGb: 15, network: 'internet', commandTimeoutMs: 900_000, setup: ['command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git ca-certificates curl build-essential)'] };
const CODE_AGENTS: Draft[] = [
  agent({
    name: 'code-planner',
    description: 'Reads the code and plans the change',
    instructions: 'You plan changes to code. Read the parts that matter before you plan: how it works now, what depends on it, how it is tested. Then write a plan that a colleague can follow without asking: which files, what to change in each and why, which tests to add, and what must keep working. Prefer the smallest change that solves the real cause.',
    tools: ['code.list', 'code.search', 'code.read', 'code.diff', 'web.search', 'web.fetch', 'memory.search'],
    memory: 'code',
    maxSteps: 40,
  }),
  agent({
    name: 'code-builder',
    description: 'Changes the code',
    instructions: 'You change code by following a plan. Match the style that is there. Write or change tests along with the code, and run them. Never weaken or remove a test to make it pass. When the plan turns out to be wrong or something important is open, hand back and say what you found.',
    tools: ['code.list', 'code.search', 'code.read', 'code.write', 'code.edit', 'code.undo', 'code.diff', 'sandbox.run', 'web.search', 'web.fetch'],
    maxSteps: 80,
  }),
  agent({
    name: 'code-checker',
    description: 'Checks a change with fresh eyes',
    instructions: 'You review changes to code that someone else made. Read the difference and the code around it, and run what you doubt. Look for wrong behaviour, missing cases, broken promises to other code, holes in security and tests that prove nothing. Don\'t hold a change up over taste.',
    tools: ['code.diff', 'code.read', 'code.search', 'code.list', 'sandbox.run'],
    maxSteps: 40,
  }),
];

export const TEMPLATES: Template[] = [
  {
    id: 'github',
    name: 'GitHub',
    description: 'Lets every agent read and write issues, comments, labels and pull requests.',
    group: 'connect',
    fields: [GITHUB_KEY],
    items: [GITHUB],
  },
  {
    id: 'slack',
    name: 'Slack assistant',
    description: 'Answers when someone mentions it or writes to it in Slack. Any workflow can post to Slack too.',
    group: 'connect',
    fields: [
      { name: 'SLACK_BOT_TOKEN', label: 'Bot token', help: 'From your Slack app, under OAuth & Permissions. It starts with xoxb-. Give it the scopes chat:write, app_mentions:read, im:history and channels:history', secret: true },
      { name: 'SLACK_SIGNING_SECRET', label: 'Signing secret', help: 'From your Slack app, under Basic Information', secret: true },
    ],
    items: [
      {
        kind: 'api',
        spec: {
          name: 'slack',
          description: 'Messages in Slack',
          baseUrl: 'https://slack.com/api',
          headers: { authorization: 'Bearer {{secrets.SLACK_BOT_TOKEN}}' },
          limits: { perMinute: 50, perSecond: 1 },
          operations: {
            'post-message': { description: 'Write a message', method: 'POST', path: '/chat.postMessage', parameters: params({ channel: text('Id of the channel'), text: text('The message'), thread_ts: text('Answers below this message') }, ['channel', 'text']) },
            'read-thread': { description: 'The messages of a thread', path: '/conversations.replies', parameters: params({ channel: text('Id of the channel'), ts: text('First message of the thread'), limit: { type: 'integer' } }, ['channel', 'ts']) },
            'list-channels': { description: 'The channels', path: '/conversations.list', parameters: params({ limit: { type: 'integer' }, types: text('For example public_channel,private_channel') }) },
          },
        },
      },
      ASSISTANT('slack-helper', 'Slack'),
      workflow({
        name: 'slack-assistant',
        description: 'Answers a message in Slack',
        exposeAsModel: false,
        pattern: {
          type: 'graph',
          nodes: {
            answer: { type: 'agent', agent: 'slack-helper', prompt: '{{input.text}}' },
            send: { type: 'tool', tool: 'api:slack/post-message', args: { channel: '{{input.channel}}', text: '{{nodes.answer.text}}', thread_ts: '{{input.ts}}' } },
          },
          edges: [
            { from: 'start', to: 'answer' },
            { from: 'answer', to: 'send' },
            { from: 'send', to: 'end' },
          ],
          output: '{{nodes.answer.text}}',
        },
      }),
    ],
    hook: { verify: 'slack', workflow: 'slack-assistant', secret: 'SLACK_SIGNING_SECRET', input: '{{body.event | json}}', answers: true, next: 'In your Slack app, open Event Subscriptions, turn it on, paste this address, and subscribe to app_mention and message.im.' },
  },
  {
    id: 'telegram',
    name: 'Telegram assistant',
    description: 'Your own assistant in Telegram. It answers only you, and asks you there when it needs a decision.',
    group: 'connect',
    fields: [
      { name: 'TELEGRAM_BOT_TOKEN', label: 'Bot token', help: 'BotFather gives you one when you make a bot', secret: true },
      { name: 'chat', label: 'Your chat id', help: 'A number. Only this chat gets answers', secret: false, example: '123456789' },
      { name: 'TELEGRAM_HOOK_SECRET', label: 'A long random word', help: 'Letters and digits. Telegram sends it along, so nobody else can pretend to be Telegram', secret: true },
    ],
    items: [
      {
        kind: 'api',
        spec: {
          name: 'telegram',
          description: 'Messages in Telegram',
          baseUrl: 'https://api.telegram.org',
          limits: { perSecond: 20, perMinute: 60 },
          operations: { 'send-message': { description: 'Write a message', method: 'POST', path: '/bot{{secrets.TELEGRAM_BOT_TOKEN}}/sendMessage', parameters: params({ chat_id: text('Id of the chat'), text: { type: 'string', maxLength: 4_096 } }, ['chat_id', 'text']) } },
        },
      },
      ASSISTANT('telegram-helper', 'Telegram'),
      workflow({
        name: 'telegram-assistant',
        description: 'Answers a message in Telegram',
        exposeAsModel: false,
        pattern: {
          type: 'graph',
          nodes: {
            answer: { type: 'agent', agent: 'telegram-helper', prompt: '{{input.text}}' },
            send: { type: 'tool', tool: 'api:telegram/send-message', args: { chat_id: '{{input.chat.id}}', text: '{{nodes.answer.text}}' } },
          },
          edges: [
            { from: 'start', to: 'answer' },
            { from: 'answer', to: 'send' },
            { from: 'send', to: 'end' },
          ],
          output: '{{nodes.answer.text}}',
        },
      }),
    ],
    hook: {
      verify: 'token',
      workflow: 'telegram-assistant',
      secret: 'TELEGRAM_HOOK_SECRET',
      input: '{{body.message | json}}',
      only: { path: 'message.chat.id', field: 'chat' },
      answers: true,
      next: 'Open https://api.telegram.org/bot(your token)/setWebhook?url=(this address)&secret_token=(your random word) once in a browser.',
    },
  },
  {
    id: 'discord',
    name: 'Discord command',
    description: 'Adds a command to Discord that asks an agent.',
    group: 'connect',
    fields: [{ name: 'DISCORD_PUBLIC_KEY', label: 'Public key', help: 'From the Discord developer page of your app, under General Information', secret: true }],
    items: [
      {
        kind: 'api',
        spec: {
          name: 'discord',
          description: 'Answers to commands in Discord',
          baseUrl: 'https://discord.com/api/v10',
          limits: { perSecond: 5 },
          operations: { answer: { description: 'Answer a command', method: 'PATCH', repeatable: true, path: '/webhooks/{application_id}/{token}/messages/@original', parameters: params({ application_id: text('From the command'), token: text('From the command'), content: { type: 'string' } }, ['application_id', 'token', 'content']) } },
        },
      },
      ASSISTANT('discord-helper', 'Discord'),
      workflow({
        name: 'discord-command',
        description: 'Answers a command in Discord',
        exposeAsModel: false,
        pattern: {
          type: 'graph',
          nodes: {
            answer: { type: 'agent', agent: 'discord-helper', prompt: '{{input.data.options | json}}\n\nAnswer in fewer than 1800 characters.' },
            send: { type: 'tool', tool: 'api:discord/answer', args: { application_id: '{{input.application_id}}', token: '{{input.token}}', content: '{{nodes.answer.text}}' } },
          },
          edges: [
            { from: 'start', to: 'answer' },
            { from: 'answer', to: 'send' },
            { from: 'send', to: 'end' },
          ],
          output: '{{nodes.answer.text}}',
        },
      }),
    ],
    hook: { verify: 'discord', workflow: 'discord-command', secret: 'DISCORD_PUBLIC_KEY', input: '{{body | json}}', next: 'On the Discord developer page of your app, paste this address as Interactions Endpoint URL, then register a command with one text option.' },
  },
  {
    id: 'change-code',
    name: 'Change code and open a pull request',
    description: 'Give it a repository and a task. A strong model plans, a cheaper one builds, your tests have to pass, a third one reviews, and you get a pull request. Needs a sandbox.',
    group: 'code',
    fields: [GITHUB_KEY, { name: 'checks', label: 'Command that has to pass', help: 'It runs in the repository after every change', secret: false, example: 'npm ci && npm test' }],
    items: [
      ...CODE_AGENTS,
      workflow({
        name: 'change-code',
        description: 'Changes code in a GitHub repository and opens a pull request. Input: { "repo": "owner/name", "task": "...", "branch": "new-branch-name" }',
        sandbox: BUILD_BOX,
        limits: { maxModelCalls: 600, timeoutMs: 6 * 3_600_000 },
        pattern: {
          type: 'graph',
          nodes: {
            get: { type: 'tool', tool: 'code.checkout', args: { repo: '{{input.repo}}' } },
            build: { type: 'relay', planner: 'code-planner', builder: 'code-builder', checker: 'code-checker', checks: ['[[checks]]'], prompt: 'Repository: {{input.repo}}\n\n{{input.task}}' },
            publish: { type: 'tool', tool: 'code.publish', args: { branch: '{{input.branch}}', message: '{{input.task}}', pullRequest: { title: '{{input.task}}', body: '{{nodes.build.text}}' } } },
          },
          edges: [
            { from: 'start', to: 'get' },
            { from: 'get', to: 'build' },
            { from: 'build', to: 'publish' },
            { from: 'publish', to: 'end' },
          ],
          output: '{{nodes.publish.text}}\n\n{{nodes.build.text}}',
        },
      }),
    ],
  },
  {
    id: 'fix-issues',
    name: 'Fix GitHub issues by itself',
    description: 'When an issue gets the label "agent", it works out the fix, tests it, and opens a pull request that points to the issue. Needs a sandbox.',
    group: 'code',
    fields: [
      GITHUB_KEY,
      { name: 'GITHUB_HOOK_SECRET', label: 'A long random word', help: 'You type the same word into GitHub when you add the webhook', secret: true },
      { name: 'checks', label: 'Command that has to pass', help: 'It runs in the repository after every change', secret: false, example: 'npm ci && npm test' },
    ],
    items: [
      GITHUB,
      ...CODE_AGENTS,
      workflow({
        name: 'fix-issue',
        description: 'Fixes a GitHub issue that has the label "agent"',
        exposeAsModel: false,
        sandbox: BUILD_BOX,
        limits: { maxModelCalls: 600, timeoutMs: 6 * 3_600_000 },
        pattern: {
          type: 'graph',
          nodes: {
            get: { type: 'tool', tool: 'code.checkout', args: { repo: '{{input.repository.full_name}}' } },
            build: { type: 'relay', planner: 'code-planner', builder: 'code-builder', checker: 'code-checker', checks: ['[[checks]]'], prompt: 'Fix this issue in {{input.repository.full_name}}.\n\n{{input.issue.title}}\n\n{{input.issue.body}}' },
            publish: { type: 'tool', tool: 'code.publish', args: { branch: 'agent/issue-{{input.issue.number}}', message: 'Fix #{{input.issue.number}}: {{input.issue.title}}', pullRequest: { title: 'Fix #{{input.issue.number}}: {{input.issue.title}}', body: '{{nodes.build.text}}\n\nCloses #{{input.issue.number}}' } } },
          },
          edges: [
            { from: 'start', to: 'get', when: 'input.action == "labeled" && input.label.name == "agent"' },
            { from: 'start', to: 'end', when: 'else' },
            { from: 'get', to: 'build' },
            { from: 'build', to: 'publish' },
            { from: 'publish', to: 'end' },
          ],
        },
      }),
    ],
    hook: { verify: 'github', workflow: 'fix-issue', secret: 'GITHUB_HOOK_SECRET', input: '{{body | json}}', next: 'In the repository on GitHub, open Settings, Webhooks, Add webhook. Paste this address, choose application/json, type your random word as the secret, and pick only the event Issues.' },
  },
  {
    id: 'watch-site',
    name: 'Watch a site and respond',
    description: 'Looks every minute. When the site breaks, an agent finds out what is wrong and tells you, and tells you again when it is back.',
    group: 'watch',
    fields: [
      { name: 'address', label: 'Address to watch', help: 'The page that should always work', secret: false, example: 'https://example.com' },
      { name: 'tell', label: 'Where to tell you', help: 'An incoming webhook of Slack or Discord, or any address that takes a POST', secret: false, example: 'https://hooks.slack.com/services/...' },
    ],
    items: [
      agent({
        name: 'site-doctor',
        description: 'Finds out why a site is down',
        instructions: 'A site stopped working, or works again. Find out what you can: open it, look at the status page of whoever runs it, and search for news of an outage. Then write three sentences at most: what is wrong, since when, and the most likely cause. When it works again, say so and how long it was down.',
        tools: ['web.fetch', 'web.search', 'memory.save', 'memory.search'],
        memory: 'site',
      }),
      workflow({ name: 'site-trouble', description: 'Looks into an outage and tells you', exposeAsModel: false, notifyUrl: '[[tell]]', pattern: { type: 'single', agent: 'site-doctor' } }),
      { kind: 'monitor', spec: { name: 'site', description: 'Is the site up?', source: { type: 'http', url: '[[address]]' }, every: 60, on: 'failure', failures: 3, onRecovery: true, respond: { workflow: 'site-trouble' } } },
    ],
  },
  {
    id: 'research',
    name: 'Research report',
    description: 'Several researchers look into your question from different sides, a writer puts it together, and a critic checks every claim against its source.',
    group: 'write',
    fields: [],
    items: [
      agent({
        name: 'research-lead',
        description: 'Splits a question into parts',
        instructions: 'Split the question into two to five parts that can be looked into on their own and together answer it. Each part is a full question that makes sense without the others.',
        output: { type: 'json', schema: { type: 'object', properties: { parts: { type: 'array', items: { type: 'string' }, minItems: 1, maxItems: 5 } }, required: ['parts'], additionalProperties: false } },
      }),
      agent({
        name: 'research-scout',
        description: 'Looks into one question',
        instructions: 'Look into the question on the web. Go to the original source: papers, documentation, official pages, the project itself. Open the pages, don\'t rely on search results. Give back what you found with the address of the source behind every claim, say how sure each one is, and what you could not find.',
        tools: ['web.search', 'web.fetch'],
        maxSteps: 30,
      }),
      agent({
        name: 'research-writer',
        description: 'Writes the report',
        instructions: 'Write a clear report that answers the question. The answer comes first, then what it rests on. Put the address of the source behind each claim. Say where sources disagree and what is not known. No padding.',
      }),
      agent({
        name: 'research-critic',
        description: 'Checks the report',
        instructions: 'Check the report. Open the sources behind the claims that matter most and see whether they really say so. Approve it only when the question is answered and nothing in it is made up.',
        tools: ['web.fetch', 'web.search'],
      }),
      workflow({
        name: 'research',
        description: 'Researches a question on the web and writes a report with sources',
        pattern: {
          type: 'graph',
          nodes: {
            split: { type: 'agent', agent: 'research-lead' },
            look: { type: 'map', items: 'nodes.split.data.parts', agent: 'research-scout', prompt: '{{item}}\n\nIt is part of this question: {{input}}' },
            write: { type: 'agent', agent: 'research-writer', join: 'any', prompt: 'The question: {{input}}\n\nWhat was found:\n{{nodes.look.text}}{{#if nodes.check}}\n\nYour last version:\n{{nodes.write.text}}\n\nWhat the critic wants changed:\n{{nodes.check.data.feedback}}{{/if}}' },
            check: { type: 'agent', agent: 'research-critic', prompt: 'The question: {{input}}\n\nThe report:\n{{nodes.write.text}}', output: { type: 'json', schema: { type: 'object', properties: { approved: { type: 'boolean' }, feedback: { type: 'string' } }, required: ['approved', 'feedback'], additionalProperties: false } } },
          },
          edges: [
            { from: 'start', to: 'split' },
            { from: 'split', to: 'look' },
            { from: 'look', to: 'write' },
            { from: 'write', to: 'check' },
            { from: 'check', to: 'write', when: 'nodes.check.data.approved == false && visits.write < 3' },
            { from: 'check', to: 'end', when: 'else' },
          ],
          output: '{{nodes.write.text}}',
        },
      }),
    ],
  },
  {
    id: 'daily-news',
    name: 'Daily digest',
    description: 'Every morning it looks up what is new on your topics and sends you the few things that matter.',
    group: 'write',
    fields: [
      { name: 'topics', label: 'Topics', help: 'What it should follow, in plain words', secret: false, example: 'LangGraph releases, DragonflyDB, open models' },
      { name: 'tell', label: 'Where to send it', help: 'An incoming webhook of Slack or Discord, or any address that takes a POST', secret: false, example: 'https://hooks.slack.com/services/...' },
    ],
    items: [
      agent({
        name: 'news-scout',
        description: 'Finds what is new',
        instructions: 'Find out what is new since yesterday on the topics you are given. Check your notes first, so that you never report the same thing twice, and note what you report. Keep the three to seven things that matter most. For each: one or two sentences on what happened and why it matters, and the address of the source. If nothing important happened, say just that.',
        tools: ['web.search', 'web.fetch', 'memory.save', 'memory.search'],
        memory: 'news',
        maxSteps: 40,
      }),
      workflow({ name: 'daily-news', description: 'A short digest of what is new', notifyUrl: '[[tell]]', pattern: { type: 'single', agent: 'news-scout' } }),
    ],
    schedules: [{ name: 'daily-news', workflow: 'daily-news', cron: '0 7 * * *', input: '[[topics]]' }],
  },
];

/** Puts the texts someone filled in into the definitions. */
export function fillTemplate(template: Template, texts: Record<string, string>): Pick<Template, 'items' | 'schedules'> {
  const fill = (value: unknown): unknown => {
    if (typeof value === 'string') return value.replace(/\[\[(\w+)\]\]/g, (match, name: string) => texts[name] ?? match);
    if (Array.isArray(value)) return value.map(fill);
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, fill(item)]));
    return value;
  };
  return { items: fill(template.items) as Draft[], schedules: fill(template.schedules ?? []) as Template['schedules'] };
}
