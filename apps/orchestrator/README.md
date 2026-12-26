# AnyGPT Orchestrator

Agents and workflows on top of AnyGPT. They use any model AnyGPT offers, call your APIs, change code in throwaway machines, watch your apps, and answer when something happens. The engine is LangGraph, everything is kept in DragonflyDB, and every step is traced with OpenTelemetry.

## Start it

You need Node 22.18 or newer, DragonflyDB 2.2 or newer, and a key for your AnyGPT.

```bash
bun install                              # at the top of the repository
cd apps/orchestrator
cp .env.example .env                     # fill in the first three lines
node scripts/build.mjs                   # the web page
node src/main.ts check                   # says what is missing
node src/main.ts start                   # http://127.0.0.1:3400
```

DragonflyDB since version 2.1 is free in production for up to 100 vCPUs in the whole company, and reports its usage to its makers. Above that it needs a licence from them.

The first start shows your key once. Sign in with it on the web page.

Start DragonflyDB with `--aof --dir=<folder>`, so that a crash costs a second of work at most. It may be the one AnyGPT uses, since everything here is saved under names that begin with `orch:`.

With Docker, which brings DragonflyDB and a search engine along:

```bash
cd apps/orchestrator
cp .env.example deploy/.env
docker compose -f deploy/compose.yaml up -d
docker compose -f deploy/compose.yaml logs orchestrator   # your key
```

Add `--profile watch` and set `OTEL_EXPORTER_OTLP_ENDPOINT=http://collector:4318` for Grafana on port 3001. `deploy/orchestrator.service` runs it under systemd.

### Models that take their time

AnyGPT gives up on an answer after 30 seconds. Models that think first, and models on your own machine, often need longer, above all when they have tools. Start **AnyGPT** with `UPSTREAM_TIMEOUT_MS=300000` for them.

For a small model on your own machine, also set these here:

| Setting | Why |
|---|---|
| `ORCH_CONTEXT_TOKENS=30000` | No call gets bigger than the model can hold. Longer work is summed up on the way |
| `ORCH_MODEL_CONCURRENCY=1` | One call at a time, instead of many that wait for each other |
| `ORCH_MODEL_TIMEOUT_MS=1500000` | How long one answer may take. Without this: ten minutes |

## Build something

- **In plain words:** write what should happen on the first page. It builds the agents and the workflow, tries them out, and asks before anything new may reach another site.
- **From a ready-made one:** *Connect* has GitHub, Slack, Telegram, Discord, code changes, fixing issues, watching a site, research and a daily digest.
- **As JSON or YAML:** `node src/main.ts apply file.yaml`, or in the editor on the web page.
- **From a code editor:** the platform is an MCP server at `/mcp`. For Claude Code: `claude mcp add --transport http orchestrator http://127.0.0.1:3400/mcp --header "Authorization: Bearer <key>"`.

```yaml
items:
  - kind: agent
    spec:
      name: scout
      instructions: Look things up and name your sources.
      model: auto                        # the cheapest model that passes your test sets
      tools: [web.search, web.fetch]
  - kind: workflow
    spec:
      name: brief
      exposeAsModel: true                # other apps can use it as the model "workflow/brief"
      pattern:
        type: pipeline
        steps:
          - { agent: scout, prompt: "What is new about {{input}}?" }
          - { agent: scout, prompt: "Shorten this to five lines:\n{{nodes.scout.text}}" }
```

Patterns: `single`, `pipeline`, `parallel`, `router`, `review`, `supervisor`, `relay` (planner, builder, reviewer), `team`, and `graph` for everything else, with branches, loops, decisions, tools and inner workflows. `GET /api/guide` explains all of it.

## Use it from other apps

| What | Where |
|---|---|
| Start a run | `POST /api/runs {"workflow": "brief", "input": "copper", "waitMs": 60000}` |
| Follow it live | `GET /api/runs/{id}/events` (server-sent events) |
| As a model, for anything that speaks to OpenAI | `POST /v1/chat/completions` with the model `workflow/<name>` |
| When something happens elsewhere | Webhooks, with the signature of GitHub, Slack or Discord checked |
| All of it | `GET /api/openapi.json` |

Every request needs `Authorization: Bearer <key>`. Keys are `viewer`, `operator` or `admin`.

## Share APIs

Plug an API in once (*Connect*, *APIs*: the address of its OpenAPI document is enough) and every agent can use it. All runs on all machines share its limits: calls at once, per minute, per day, and dollars per day. Equal questions become one call, answers can be kept, and an API that fails gets a rest.

## What keeps it safe

These are on by themselves and enforced in code, not asked of a model:

- **Keys** are saved encrypted. Agents use them without ever seeing them, and they are taken out of logs, traces and answers.
- **Text from outside** (web pages, messages, issues) is marked, and the mark travels with everything made from it. Such text can't make an agent delete something, use a broadly granted tool, or send your keys away.
- **Private addresses** can't be reached unless you list them in `ORCH_NET_ALLOW`.
- **Commands** run only in a sandbox. In production there is none, or Incus.
- **One daily cap** covers all spending. At the cap, runs pause and go on the next day.
- **Stop everything** is one press. Runs keep their place.
- **Backups** are written daily. `node src/main.ts restore <file>` brings one back.

You are asked only where a rule says `ask`. Everything else that is risky goes to a deciding model, or is refused.

## Sandboxes with Incus

Set `ORCH_SANDBOX=incus`. The platform makes a project (`anygpt-agents`) and a network that reaches the public internet and nothing else.

If containers get no network on a host with Ubuntu's own `incus` package, Ubuntu may be keeping their processes from signalling each other (`apparmor="DENIED" operation="signal"` in `dmesg`). `sysctl -w kernel.apparmor_restrict_unprivileged_unconfined=0` lifts that.

Whoever can use the Incus socket controls that whole server, so on a shared machine use `INCUS_URL` with a certificate that is restricted to the project:

```bash
incus config trust add-certificate client.crt --restricted --projects anygpt-agents
```

## The engine repairs itself

Give it a git checkout of this code (`ORCH_CARE_REPO`) and a sandbox, and start with `supervise` instead of `start`. From then on, errors in the engine and slow or costly spots become work for a planner, a builder and a reviewer. They change a copy of the code in a sandbox. A change counts only when the tests pass, a new test fails on the old code and passes on the new, and nothing protected was touched, such as the protection, the limits and this loop itself. Then:

1. It works on a tenth of the runs for a while, as a process of its own.
2. If it does at least as well, it is taken up. If it crashes or fails more, it is taken back.
3. If trouble starts later, the version before comes back by itself.

All of that happens by itself. With `ORCH_CARE=suggest` it waits for your press before step 1, and `off` turns it off. Repairs have their own daily budget.

## Run more of it

Start more workers with `ORCH_ROLE=worker` on any machine that reaches the same DragonflyDB. If one dies, another goes on with its runs from the last finished step, and a finished call isn't made twice.

## Work on it

```bash
node --test 'test/unit/*.test.ts'
TEST_DRAGONFLY_URL=redis://127.0.0.1:6399 node --test 'test/integration/*.test.ts'
node --test test/e2e/programs.test.ts    # real processes. With ANYGPT_API_BIN, through the Rust gateway
```

Two workflows on GitHub put a real model to work through the Rust gateway: it bills a customer, researches a question, finds the cause of an outage as a team, builds a workflow from plain words, and repairs a shop that stopped answering. Each prints all it did and said, next to what was right.

- **For free:** `orchestrator-real-model.yml` runs Qwen 3.5 on GitHub's own machine and needs no key.
- **With a stronger model:** `orchestrator-hosted-model.yml` starts by hand only. It takes the key from the repository secret `ORCH_PROVIDER_KEY` and stops at the cap you pick.

| Folder | What is in it |
|---|---|
| `src/engine` | Runs workflows on LangGraph: agents, tools, decisions, protection |
| `src/pool` | Shares models and APIs between all runs |
| `src/app` | Runs, monitors, webhooks, schedules, test sets, spending, backups, building in words |
| `src/care` | The loop that repairs the engine, and the program that switches versions |
| `src/sandbox`, `src/net` | Incus, and the guard on outgoing requests |
| `src/store`, `src/queue` | DragonflyDB, and the workers |
| `src/http`, `web` | The API, MCP, the model endpoint, and the web page |

[PLAN.md](PLAN.md) has the thinking behind it.
