# AnyGPT Orchestrator: the plan

A platform that runs teams of AI agents. Every model call goes through AnyGPT, every agent is a LangGraph graph, every step is traced with OpenTelemetry, and agents that run code do it inside throwaway Incus machines.

## What it does

- You describe **agents** (instructions, model, tools, limits) and **workflows** (how agents work together).
- You start a **run** from the web page, the API, a schedule, a webhook, or any chat app that speaks the OpenAI API.
- The platform runs it, survives restarts, stops at your limits, and asks you before risky steps.
- You watch it live, step by step, with cost and a full trace.

## What I found in AnyGPT, and what I'm reusing

AnyGPT already has a LangGraph service, `apps/langgraph-control-plane` (about 26,000 lines). It is one fixed graph of 26 steps, built to repair, test and deploy the AnyGPT repo itself, and 15,000 of its lines sit in a single file. It can't define new agents or workflows, has no API or web page, saves its state in JSON files, and reports only to LangSmith.

**Decision:** build a new app, `apps/orchestrator`, in TypeScript, and leave the control plane as it is. TypeScript because you chose to keep the LangGraph side in it, and LangGraph has no Rust version.

| Idea from the control plane | What happens to it |
|---|---|
| Approval step before risky actions | Rebuilt as a rule on any tool, answered from the web page or API |
| MCP servers for extra tools | Rebuilt, configurable per agent |
| Notes it remembers between runs | Rebuilt on Postgres in place of a JSON file |
| Hiding keys in logs | Rebuilt, applied to logs, events and traces |
| Evaluation gate | Rebuilt as test sets you can run on any workflow |
| Repairing the AnyGPT repo | Stays there. It could move here later as one workflow |

## Is Incus needed?

**Yes, for agents that run commands, write files or test code. No, for everything else.** An agent that only talks, searches or calls APIs never touches it, and the platform starts without it.

Incus is there because a model decides what those commands are, so they must not run on your server. It gives each run its own machine with CPU, memory, disk and process limits, its own network rules, snapshots to roll back to, and one API for both containers (start in seconds) and full VMs (for code you trust least). Docker shares more with the host, and access to its socket is the same as root.

- **Version:** Incus 7.0 LTS, supported until June 2031. It needs Linux 6.12 or newer and cgroup v2.
- **Connection:** the REST API, over the local socket or HTTPS with a client certificate.
- **Safety:** a separate, restricted Incus project, so the platform can only see and create its own machines.

## Features

### Agents and workflows

- **Agents:** instructions, model, backup models, temperature, tools, memory, sandbox profile, output format, limits.
- **Ready-made patterns:** single agent, supervisor with a team, pipeline, parallel with a merge, router, and writer with a reviewer.
- **Custom graphs:** steps and connections you draw up yourself, with agent, tool, condition, approval, fan-out and nested-workflow steps.
- **Versions:** every save is a new version. A run keeps the version it started with.
- **Templates:** working examples to copy.

### Running

- **Durable:** state is saved after every step, so a run carries on after a crash or a deploy.
- **No double actions:** each tool call is recorded, so resuming never runs the same one twice.
- **Queue and workers:** many workers can share one Postgres queue, with limits on how many runs go at once.
- **Control:** pause for approval, resume, cancel, retry, and branch a new run from any earlier step.
- **Limits:** steps, tokens, dollars and time per run, checked before every model call.
- **Triggers:** API, web page, schedules, and signed webhooks. Finished runs can call a webhook of yours.

### Tools

- **Sandbox:** run a command, read, write and list files.
- **Web:** fetch a page, with private and internal addresses blocked.
- **Memory:** save and search notes.
- **HTTP tools:** describe any API once and agents can call it. Keys stay encrypted and the model never sees them.
- **MCP:** any MCP server, local or remote.
- **Approval rules:** always, never or by pattern, per tool.

### AnyGPT as the gateway

- All chat, tool calling, streaming and embeddings go to AnyGPT's `/v1`, on the Rust or the TypeScript server.
- Backup models are tried in order when one fails.
- Cost uses AnyGPT's own `pricing.json`.
- **Workflows appear as models:** the platform has its own `/v1/chat/completions`, so LibreChat (your current chat page) can talk to a workflow by picking it from the model list.

### Seeing what happened

- **Traces:** one trace per run, with a span for each workflow, agent, model call, tool call and sandbox action, named by OpenTelemetry's GenAI rules.
- **Metrics:** tokens, cost, durations, failures, queue length, sandboxes in use.
- **Logs:** carry the trace id, so a log line leads to its trace.
- **Private by default:** prompts and answers stay out of traces unless you turn that on.
- **Two ways to look:** a trace page built into the web app, and an optional Grafana set-up in one command.

### Web page

Works on a phone. Runs with live progress, approvals, agents, workflows with a drawing of the graph, schedules, test sets, sandboxes and costs.

### Security

- Keys for the API with three roles: viewer, operator, admin. Only hashes are stored.
- Tool secrets encrypted at rest.
- A log of who changed or approved what.
- Private-address blocking on every outside call an agent can trigger.

## Libraries, and why each is there

The versions shown are releases I confirmed on December 26, 2026. Where none is shown, the lockfile pins the one current at install.

| Library | Version | Why |
|---|---|---|
| `@langchain/langgraph` | 1.8.2 | Runs the graphs: steps, branches, pauses for approval, retries, timeouts per step |
| `@langchain/langgraph-checkpoint-postgres` | | Saves a run's state after each step |
| `@langchain/core`, `@langchain/openai` | | Messages, and the client that talks to AnyGPT |
| `@modelcontextprotocol/client` | 2.3 | Connects to MCP tool servers |
| `@opentelemetry/api` | 1.10 | The tracing and metrics calls in the code |
| `@opentelemetry/sdk-node` and OTLP exporters | 3.0 line | Sends traces, metrics and logs out. Needs Node 22.15 or newer |
| `hono`, `@hono/node-server`, `@hono/zod-openapi` | 4.13 | The API, live streams, and API docs made from the code |
| `zod` | 4.6 | Checks every input |
| `pg` | | Postgres |
| `ws` | | Live output from Incus commands |
| `croner` | | Schedules |
| `pino`, `yaml` | | Logs, and importing definitions from files |
| `react`, `@xyflow/react`, `vite` | | The web page and the graph drawing |
| `vitest`, `playwright` | | Tests, including the web page in a real browser |

**Services:** Postgres (required), AnyGPT (required), Incus 7.0 LTS (for code-running agents), OpenTelemetry Collector with Grafana, Tempo and Prometheus (optional).

**Left out on purpose**

- **Redis:** Postgres handles the queue, so there is one less thing to run.
- **LangSmith and LangGraph's paid server:** OpenTelemetry and the parts above cover them, with your data staying on your machines.
- **Temporal:** LangGraph's saved steps already give restarts and retries.

## Improvements and suggestions

**In this build, beyond what you asked for**

1. Workflows as models, so existing chat apps work with agents on day one.
2. The record of tool calls that stops double actions.
3. Hard spending limits per run.
4. A trace page that needs no Grafana.
5. Test sets, to check a workflow still works after you change it or its model.

**Suggested next, not in this build**

1. **Tracing inside the Rust gateway:** one trace from the agent through AnyGPT to the provider. Small change, and I'd do it first.
2. **Move the control plane here:** its repo-repair job becomes one workflow with a web page and safe sandboxes.
3. **Warm sandboxes:** a few Incus machines kept ready, so code-running agents start at once.
4. **Image, audio and video tools:** AnyGPT already serves those models.
5. **Approvals in Discord or Slack:** today they go to the web page and a webhook.
6. **Teams and single sign-on:** if more people will use it.

## How it fits together

| Part | Job |
|---|---|
| API | Takes requests, streams live progress, serves the web page and `/v1` |
| Worker | Takes runs from the queue and executes the graphs. Can run in the same process or on many machines |
| Postgres | Definitions, queue, saved steps, events, memory, traces, audit log |
| AnyGPT | Every model call |
| Incus | One throwaway machine per run that needs it |
| Collector | Optional: passes telemetry on to Grafana or any other tool |

## Build order

1. Database, definitions, API with roles.
2. Agent and workflow graphs on LangGraph, with AnyGPT.
3. Queue, workers, resume, approvals, limits.
4. Tools, MCP and Incus.
5. OpenTelemetry and the trace page.
6. Workflows as models, schedules, webhooks, test sets.
7. Web page.
8. Tests end to end: agents running through a real AnyGPT gateway, crash and resume, approvals, limits, sandboxes, load.
9. Docker Compose, service files, guide.

**Done means:** a fresh checkout starts with one command, every pattern above runs through the AnyGPT gateway, a killed worker's run finishes on another worker, and the tests for all of it pass.

## What only you can settle

1. **An Incus host.** The platform needs one address for a machine with Incus 7.0.
2. **A key for real models.** Tests use a stand-in provider behind AnyGPT. A key with a real provider shows how real models behave.
