# AnyGPT Orchestrator: the plan

A platform that runs AI agents and connects them to models, APIs, apps and each other. You tell it what you want done or what to watch. It decides, acts and reports, and it rarely stops to ask. Every model call goes through AnyGPT.

*Fourth version, December 26, 2026. New in this one: automatic protection from outside text, a safety net, model choice by test results, and easier ways to build. The third version added shared APIs, self-repair and the lessons from Gemini 4 Neon.*

## What you can do with it

- **Develop code:** give it a task and a repo. Agents plan, edit, test in a sandbox, fix what fails, and undo what doesn't work.
- **Maintain other platforms:** it checks your sites, services and APIs, finds out why something broke, and carries out the fix you allow.
- **Connect apps:** GitHub, Discord, Slack, Telegram, or anything with an API, a webhook or an MCP server. It watches them and responds.
- **Research:** agents search the web, read the pages and answer with their sources.
- **Mix all of it:** one workflow can use several models, call APIs, run other workflows and hand results on.
- **Share your APIs:** plug one in once, and every agent, workflow and app uses it within the same limits.
- **Let it look after itself:** it finds faults in its own code, fixes them, proves the fix, and takes it up.

## What changed along the way

| Before | Now |
|---|---|
| Postgres held everything | DragonflyDB holds everything |
| The control plane left alone | Its best parts are lifted into the new app |
| Risky steps wait for you | A deciding model settles them. You are asked only where you say so |
| Webhooks and schedules | Monitors too: they watch an app, notice a change and respond |
| HTTP tools, each on its own | APIs as shared resources, with limits, cost and health |
| A repair template for your repos | The same loop also repairs and improves the engine |
| Agents told not to obey what they read | Code keeps keys and deleting out of reach once a run has read outside text |
| Limits per run | Also one daily cap for everything, a stop-all button and backups |
| You pick each agent's model | The cheapest model that passes your tests, if you like |

## How Gemini 4 Neon orchestrates agents, and what I take from it

The orchestration sits in Google Antigravity, the app around the model. It works in two ways.

**Orchestrator: two models, one conversation.** A strong model (Neon by default) reads the code without editing and writes a plan that says when to come back to it. A cheaper model then edits, runs tests and checks the result against the plan. Control goes back to the planner when checks fail twice, when something behaves unexpectedly, or when a design choice is still open.

**Swarm: many agents, one goal.** A coordinator splits the work and does none of it. Each worker starts with a clean context and a brief: what it owns, what it must not touch, and what done means. They talk on one shared board, sleep at no cost until someone mentions them, and a separate checker reads the changes and runs the tests.

| Taken from it | What it becomes here |
|---|---|
| A planner and a cheaper builder in one conversation | A new pattern, **planner and builder**, with the same three reasons to go back |
| Workers with briefs and a shared board | A new pattern, **team**, with a coordinator that only assigns and judges |
| A separate checker | Every code pattern has one, and it can use a different model from the builder |
| Sleeping workers cost nothing | Waiting agents hold no model, no worker and no sandbox time |
| Shared quota with a cap for each person | The shared API pool below, with a cap for each run |

**How sure this is**

- **Google says it itself:** both descriptions above come from its own docs and blog.
- **The numbers are for another pair:** Google reports about 24% less quota and 19% more speed for Gemini 4 Carbon with Hydrogen. I found no such figures for Neon as the planner.
- **Google hasn't published** how the planner's thinking reaches the builder. One independent write-up says hidden notes carry it over, and that switching right after planning keeps the cost low. That is its reading, not Google's. Here, the written plan carries it, so it works with any two models in AnyGPT.

**Sources:** [Introducing Gemini 4 Neon](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/), [Orchestrator docs](https://antigravity.google/docs/models#orchestrator), [Swarm docs](https://antigravity.google/docs/swarm/), [Subagent docs](https://antigravity.google/docs/subagents/), [Swarm and Orchestrator as a team](https://cloud.google.com/blog/topics/developers-practitioners/run-swarm-and-orchestrator-in-antigravity-as-a-team), all Google. Independent: [The Batch](https://www.deeplearning.ai/the-batch/carbon-hydrogen-neon-oh-my), [yage.ai](https://yage.ai/share/gemini-4-neon-orchestrator-en-20261119.html).

## APIs as shared resources

Plug an API in once. The engine then knows what it can do, what it allows, what it costs and whether it is healthy, and shares it out.

**Plugging one in**

- **From its OpenAPI file:** every operation becomes something an agent can call. You can also list the calls by hand.
- **What you can set:** key, calls per second, minute or day, calls at once, price per call, and a budget per day or month.
- **What it learns:** when an API answers "slow down" or says how much is left, the engine adjusts by itself.
- **AnyGPT is one of them,** so models and other APIs share the same system.

**Sharing it out**

1. **One gate for every call.** All workers ask the same counter in Dragonfly before they call, so ten agents together never go over a limit that one would respect.
2. **Fair turns.** When calls have to wait, runs take turns. A run with a thousand calls can't block one with two.
3. **Priorities.** A chat or an alert goes ahead of background work. Background work still gets a share.
4. **Caps.** One run or workflow can use only so much of an API.
5. **No repeats.** Two agents asking the same question at the same moment make one call, and answers can be kept for a while.

**Choosing well**

- **By ability:** an agent can ask for "geocoding" or "web search". The engine picks the plugged-in API with room left, good health and the lowest cost.
- **When one fails:** it moves to the next that can do the same job, rests the broken one, and tries it again later.
- **Before a big fan-out:** the engine looks at what is free and sizes the work to fit.
- **For your other apps too:** they can call a plugged-in API through the platform with one key, under the same limits.

## The engine repairs and improves itself

This is the control plane's edit, check, judge, keep-or-undo loop, pointed at the platform's own code.

**What starts it**

- **Repair:** an error in the engine, a run that fails through the engine's fault, a stuck queue, or a failing test. The same fault counts once.
- **Improve:** the slowest step, the most expensive habit, or the weakest test-set score, looked at on a schedule.

**What it does**

1. Collects the evidence: the error, the trace and the code around it.
2. Works on a copy of the code in a sandbox, never on the running one.
3. Writes a test that fails because of the fault.
4. A planner and a builder fix it, searching the web when they need to.
5. Runs every test and the test sets, and a different model reads the change.
6. Keeps it only if the new test passes, nothing else broke and no score fell. An improvement must also show a measured gain.
7. Starts one worker on the new version, gives it a small share of the runs, and compares.
8. Moves the rest over if it does as well or better. Otherwise it goes back to the old version by itself.

**What keeps it safe**

- **It can't loosen its own checks.** The tests that guard it, the limits, the secret store, the sandbox walls and the switch-over program are outside what it may edit.
- **It has a daily budget** and works on one change at a time.
- **Every change is a commit** with its evidence, and one press undoes it.
- **You choose how far it goes:** off, suggest only, or take up by itself. I suggest the last, since you want few questions.
- **It needs a sandbox.** Without Incus it writes up what it found and stops there, because code written by a model must not run on your server unchecked.

## DragonflyDB

**It is the only database.** AnyGPT already runs on Dragonfly, so there is nothing new to install.

- **What it holds:** the queue, locks, live events, saved steps, run history, definitions, memory, search cache, monitors and traces.
- **Safe across restarts:** Dragonfly 2.2 can log every write to disk (the `--aof` setting), and the platform's set-up turns it on. Your current AnyGPT settings only save a snapshot every 15 minutes, which could lose 15 minutes of work.
- **What it costs:** a power cut can lose about the last second of writes. Postgres would lose none. For agent runs I think that is a fair trade for one database and more speed.
- **Memory use:** everything lives in RAM, so finished runs are kept for 14 days by default and then cleared. You can change that.
- **Shared or separate:** it can use AnyGPT's Dragonfly under its own name prefix, or one of its own. I suggest its own, so a busy agent can't slow the gateway.

## What is reused from the control plane

I went through all of `apps/langgraph-control-plane`. The new app is still separate, because the old graph is wired to repairing AnyGPT alone, but these parts come across.

**Lifted, with small changes**

| Part | Where it goes |
|---|---|
| Web search through SearXNG and DuckDuckGo, with filters for docs, GitHub, papers and YouTube | The built-in search tool |
| Code editing that finds the right place even when spacing differs, and explains a miss | The code editing tool |
| Path rules that keep agents out of keys, logs and build output | The same tool |
| Memory ranking (meaning, words, age, how often seen), and its offline fallback | Agent memory, on Dragonfly in place of a file |
| Reading a page's text, and spotting sign-in pages | The research tool |

**Adapted**

| Part | What changes |
|---|---|
| Research scout | Works for any topic. The scores tuned to AnyGPT's own subjects are gone |
| Repair loop: edit, check, judge, keep or undo | A template any repo or service can use, and the engine's own repair loop |
| Skills: guidance picked by matching the task | You can write your own |
| MCP connections | Remote servers as well as local ones |
| Approval gate | Decides by itself first, asks a person only by rule |
| Secret masking | Also covers events and traces |

**Left behind**

| Part | Why |
|---|---|
| The 14,900-line workflow file | Its steps are written for AnyGPT's own folders and services |
| LangSmith client | A paid outside service. OpenTelemetry covers tracing, and test sets cover checks |
| OpenHands bridge | Needs a second language and runtime. Agents now edit and test code themselves |
| State saved in a JSON file | Replaced by Dragonfly |

The control plane itself is not touched and keeps working.

## How it decides without you

Runs go start to finish by default.

1. **Ordinary steps just happen:** reading, searching, writing files in the sandbox, calling your APIs.
2. **Risky steps go to a deciding model:** deleting, or a tool marked destructive. It sees the goal and the step, can search the web first, then allows it, refuses it or changes it, and writes down why.
3. **You are asked only by rule:** if you want a say on something, add a rule for it. A question can have a time limit, after which the model decides, so nothing hangs.
4. **Some things are never up to a model:** spending limits, API limits, blocked tools, private network addresses and the sandbox walls.

Every decision is on the run's page with its reason.

## Protection from outside text

Web pages, webhooks and app messages can hold orders written to fool a model. So the engine doesn't rely on the model to notice. It works by itself and never asks you.

**How it works**

1. **The engine marks outside text.** Anything from the web, a webhook, a monitor or an app carries the mark, and so does everything an agent writes after reading it.
2. **Deleting is off for a marked agent.** Code refuses the step. The deciding model isn't asked, because it could be fooled the same way.
3. **Keys stay out of reach.** No model ever sees a key. A marked agent can only use a key to read, or for the exact actions you listed for it by name.
4. **No key leaves by accident.** A call that has one of your keys in its text is always stopped.

**How watching and responding still works**

- **Name the action:** give the agent "post to Slack" or "restart the web service" by name, and it works after reading outside text. Only broad grants, such as "all of GitHub", shrink to reading.
- **Allow a risky one on purpose:** a workflow can list a destructive step that it may still take, such as "delete the spam message".
- **Or pass on a form:** a first agent reads the message and fills in fixed choices and numbers, such as "severe" and "web server". A form can't carry an order, so the next agent acts with all its tools.

## Safety net

- **One daily cap:** all models and APIs together stop at an amount you set. Runs pause where they are and go on the next day, or when you raise it.
- **Stop all:** one button pauses every run, monitor and schedule, and the self-repair loop. Another lets them go on from the same point.
- **Backups:** a copy of everything the platform keeps, made each day to a folder you choose, with the last 14 kept. One command puts it back. Saved keys stay encrypted in it.

## Watch and respond

A **monitor** looks at something on a timer and starts a workflow when it matters.

- **What it can watch:** a web address (up, slow, or changed), a feed, any API, any MCP tool, or a web search.
- **When it acts:** something new appears, a value changes, a condition is met, or a check fails several times in a row.
- **No noise:** the same thing never triggers twice, and a rest period keeps a flapping service from starting a flood.
- **Webhooks:** GitHub, Slack, Discord and anything that can sign a request can push events straight in.
- **How it responds:** the event goes to a workflow, which can look into it, search for the cause, call your APIs, and post the result to your app.

## Features

### Agents and workflows

- **Agents:** instructions, model, backup models, tools, skills, memory, sandbox, output format, limits.
- **Ready-made patterns:** single agent, planner and builder, team with a shared board, supervisor, pipeline, parallel with a merge, router, and writer with a reviewer.
- **Custom graphs:** agent, tool, decision, fan-out, nested-workflow and set-value steps, joined with conditions.
- **Versions:** every save is a new version. A run keeps the one it started with.

### Running

- **Durable:** a run carries on after a crash or a deploy.
- **No double actions:** each tool call is recorded, so resuming never repeats one.
- **Many workers:** they share one queue, with limits on how much runs at once.
- **Control:** cancel, retry, or branch a new run from an earlier step.
- **Limits:** steps, tokens, dollars and time, checked before every model call.
- **Starts from:** the web page, the API, a chat app, a schedule, a webhook or a monitor.

### Tools

- **Web:** search, read a page, and full research with sources.
- **Code:** clone, read, search, edit, run and undo, inside the sandbox.
- **Sandbox:** commands and files.
- **Memory:** save and search notes.
- **APIs:** anything you plug in. Keys stay encrypted, and the model never sees them.
- **MCP:** any MCP server.
- **Ready-made connections:** GitHub, Discord, Slack and Telegram.

### AnyGPT as the gateway

- All chat, tool calling, streaming and embeddings go to AnyGPT's `/v1`, on the Rust or the TypeScript server.
- Backup models are tried in order when one fails.
- Cost comes from AnyGPT's own `pricing.json`.
- **Workflows appear as models,** so LibreChat can talk to one by picking it from the list.

### The right model for each step

- **Set an agent's model to `auto`** and list the models you'd accept.
- **It tests them:** the platform runs your test set with the cheapest first, and takes the first one that passes.
- **It stays right:** it tests again when the agent, the test set or the prices change.
- **When a cheap model fails a real run,** the next one up takes over that step.
- **No test set yet?** It uses your default model.

### Easier building

- **Plain words:** say what you want, such as "watch my site and tell me on Discord when it's down". A builder agent writes the agents, workflow and monitor, checks them, and saves them.
- **From your code editor:** the platform is an MCP server, so Claude Code, Cursor and VS Code can list, build, run and follow workflows.

### Seeing what happened

- **OpenTelemetry:** one trace per run, with every workflow, agent, model call, tool call and decision, plus metrics and logs.
- **Private by default:** prompts and answers stay out of traces unless you turn that on.
- **Two ways to look:** a trace page in the web app, and an optional Grafana set-up.

### Web page

Works on a phone. Runs with live progress, decisions, agents, workflows drawn as a graph, APIs with their use and health, monitors, schedules, the engine's own changes, test sets and costs.

### Security

- API keys with three roles, stored only as hashes. Tool secrets encrypted. A log of who changed what.
- Outside text is marked, and code limits what an agent can do after reading it. See Protection from outside text.

## Is Incus needed?

**Yes, for agents that run commands or work on code. No, for everything else.** The platform starts without it.

A model decides what those commands are, so they must not run on your server. Incus gives each run its own throwaway machine with limits on CPU, memory, disk and network, as a fast container or a full VM. Runs that decide for themselves make this matter more.

It needs Incus 7.0 LTS on Linux 6.12 or newer, reached over its REST API.

## Libraries, and why each is there

The versions shown are releases I confirmed on December 26, 2026. Where it says current, the lockfile pins the one at install.

| Library | Version | Why |
|---|---|---|
| `@langchain/langgraph` | 1.8.2 | Runs the graphs: steps, branches, pauses, fan-out |
| `@langchain/core` | current | LangGraph needs it |
| `redis` | current | Talks to Dragonfly. The control plane uses it too |
| `@modelcontextprotocol/client` | 2.3 | Connects to MCP servers |
| `@opentelemetry/api` | 1.10 | Tracing and metrics calls in the code |
| `@opentelemetry/sdk-node` | 0.300 | Sends traces and metrics out |
| `hono`, `@hono/node-server` | 4.12 | The API and live streams |
| `zod` | 4.6 | Checks every input and writes the API docs |
| `croner` | current | Schedules |
| `yaml` | current | Definitions as files |
| `hono/jsx/dom` | 4.12 | The web page. It comes with Hono, so the page needs no other library and no bundler |
| `playwright` | current | Tests the web page in a real browser |

**Services:** DragonflyDB 2.2 and AnyGPT are required. Incus is for code and commands. SearXNG is optional and makes search better: without it, search uses DuckDuckGo. Grafana, Tempo and Prometheus are optional.

**Dropped since the first plan:** Postgres and its LangGraph saver, because Dragonfly does both jobs. React, Vite and the graph library, because Hono brings what a page of this size needs. The OpenAI client from LangChain, because a small one of our own gives exact control over streaming, backup models and cost.

## Improvements and suggestions

**In this build, beyond what you asked for**

1. Workflows as models, so existing chat apps work with agents on day one.
2. The record of tool calls that stops double actions.
3. Hard spending limits per run.
4. A trace page that needs no Grafana.
5. Test sets, to check a workflow still works after you change it or its model. The self-repair loop relies on them.

**Suggested next, not in this build**

1. **Tracing inside the Rust gateway:** one trace from the agent through AnyGPT to the provider.
2. **Move the control plane's repair job here** as one workflow, then retire the old service.
3. **Warm sandboxes:** a few machines kept ready, so code agents start at once.
4. **Image, audio and video tools:** AnyGPT already serves those models.
5. **Teams and single sign-on,** if more people will use it.
6. **Let the repair loop fix AnyGPT too,** once it has a good record on its own code.

## Build order

Everything below is built.

1. Dragonfly storage, definitions, queue.
2. The shared API pool, since every later part calls through it.
3. Agents and workflows on LangGraph, with AnyGPT.
4. Decisions, limits, resume, and protection from outside text.
5. Search, research, code, MCP and Incus.
6. Planner and builder, and the team pattern.
7. The daily cap, stop all, and backups.
8. Monitors, webhooks, schedules and ready-made connections.
9. OpenTelemetry and the trace page.
10. Workflows as models, test sets, and model choice.
11. The self-repair loop.
12. Building from plain words, and the MCP server.
13. Web page.
14. Tests end to end: agents through a real AnyGPT gateway, crash and resume, decisions, a web page that tries to give orders, API sharing under load, monitors, sandboxes, a restored backup, a planted fault that the engine must fix, and a bad fix that it must undo.
15. Docker Compose, service files, guide.

**Done means:** a fresh checkout starts with one command, every pattern runs through the AnyGPT gateway on real Dragonfly, a killed worker's run finishes on another, shared limits hold with many workers, the engine fixes a planted fault, and the tests for all of it pass.

## What only you can settle

1. **An Incus host:** one address for a machine with Incus 7.0.
2. **A key for real models:** tests use a stand-in provider behind AnyGPT.
3. **How far self-repair may go:** it takes up proven fixes by itself once it has a sandbox and a checkout of its code. `ORCH_CARE=suggest` or `off` changes that.
