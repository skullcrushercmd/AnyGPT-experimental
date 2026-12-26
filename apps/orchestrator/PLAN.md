# AnyGPT Orchestrator: the plan

A platform that runs AI agents and connects them to models, APIs, apps and each other. You tell it what you want done or what to watch. It decides, acts and reports, and it rarely stops to ask. Every model call goes through AnyGPT.

*Second version, December 26, 2026. It follows your message: DragonflyDB, more of the control plane reused, anything orchestrated with anything, little human input, and web search built in.*

## What you can do with it

- **Develop code:** give it a task and a repo. Agents plan, edit, test in a sandbox, fix what fails, and undo what doesn't work.
- **Maintain other platforms:** it checks your sites, services and APIs, finds out why something broke, and carries out the fix you allow.
- **Connect apps:** GitHub, Discord, Slack, Telegram, or anything with an API, a webhook or an MCP server. It watches them and responds.
- **Research:** agents search the web, read the pages and answer with their sources.
- **Mix all of it:** one workflow can use several models, call APIs, run other workflows and hand results on.

## What changed from the first plan

| Before | Now |
|---|---|
| Postgres held everything | DragonflyDB holds everything, and Postgres is gone |
| New code, with the control plane left alone | Its best parts are lifted into the new app |
| Risky steps wait for you | A deciding model settles them. You are asked only where you say so |
| Page fetching only | Web search and full research, built in |
| Webhooks and schedules | Monitors too: they watch an app, notice a change and respond |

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
| Repair loop: edit, check, judge, keep or undo | A template any repo or service can use |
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
4. **Some things are never up to a model:** spending limits, blocked tools, private network addresses and the sandbox walls.

Every decision is on the run's page with its reason.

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
- **Ready-made patterns:** single agent, supervisor with a team, pipeline, parallel with a merge, router, and writer with a reviewer.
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
- **HTTP tools:** describe any API once. Keys stay encrypted, and the model never sees them.
- **MCP:** any MCP server.
- **Ready-made connections:** GitHub, Discord, Slack and Telegram.

### AnyGPT as the gateway

- All chat, tool calling, streaming and embeddings go to AnyGPT's `/v1`, on the Rust or the TypeScript server.
- Backup models are tried in order when one fails.
- Cost comes from AnyGPT's own `pricing.json`.
- **Workflows appear as models,** so LibreChat can talk to one by picking it from the list.

### Seeing what happened

- **OpenTelemetry:** one trace per run, with every workflow, agent, model call, tool call and decision, plus metrics and logs.
- **Private by default:** prompts and answers stay out of traces unless you turn that on.
- **Two ways to look:** a trace page in the web app, and an optional Grafana set-up.

### Web page

Works on a phone. Runs with live progress, decisions, agents, workflows drawn as a graph, monitors, schedules, test sets and costs.

### Security

- API keys with three roles, stored only as hashes. Tool secrets encrypted. A log of who changed what.
- Text from web pages, webhooks and apps is marked as outside content, and agents are told never to take orders from it.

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
| `@opentelemetry/sdk-node` and OTLP exporters | 3.0 line | Sends traces, metrics and logs out |
| `hono`, `@hono/node-server` | 4.13 | The API and live streams |
| `zod` | 4.6 | Checks every input and writes the API docs |
| `ws` | current | Live output from Incus commands |
| `croner` | current | Schedules |
| `pino`, `yaml` | current | Logs, and definitions as files |
| `react`, `@xyflow/react`, `vite` | current | The web page and the graph drawing |
| `playwright` | current | Tests the web page in a real browser |

**Services:** DragonflyDB 2.2 and AnyGPT are required. Incus is for code and commands. SearXNG is optional and makes search better: without it, search uses DuckDuckGo. Grafana, Tempo and Prometheus are optional.

**Dropped since the first plan:** Postgres and its LangGraph saver, because Dragonfly does both jobs. The OpenAI client from LangChain, because a small one of our own gives exact control over streaming, backup models and cost.

## Improvements and suggestions

**In this build, beyond what you asked for**

1. Workflows as models, so existing chat apps work with agents on day one.
2. The record of tool calls that stops double actions.
3. Hard spending limits per run.
4. A trace page that needs no Grafana.
5. Test sets, to check a workflow still works after you change it or its model.

**Suggested next, not in this build**

1. **Tracing inside the Rust gateway:** one trace from the agent through AnyGPT to the provider.
2. **Move the control plane's repair job here** as one workflow, then retire the old service.
3. **Warm sandboxes:** a few machines kept ready, so code agents start at once.
4. **Image, audio and video tools:** AnyGPT already serves those models.
5. **Teams and single sign-on,** if more people will use it.

## Build order

1. Dragonfly storage, definitions, queue.
2. Agents and workflows on LangGraph, with AnyGPT.
3. Decisions, limits, resume.
4. Search, research, code, MCP, HTTP and Incus.
5. Monitors, webhooks, schedules and ready-made connections.
6. OpenTelemetry and the trace page.
7. Workflows as models, and test sets.
8. Web page.
9. Tests end to end: agents through a real AnyGPT gateway, crash and resume, decisions, monitors, sandboxes, load.
10. Docker Compose, service files, guide.

**Done means:** a fresh checkout starts with one command, every pattern runs through the AnyGPT gateway on real Dragonfly, a killed worker's run finishes on another, and the tests for all of it pass.

## What only you can settle

1. **An Incus host:** one address for a machine with Incus 7.0.
2. **A key for real models:** tests use a stand-in provider behind AnyGPT.
