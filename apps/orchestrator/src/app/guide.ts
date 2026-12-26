/** How definitions look. Read by the builder, by editors over MCP, and by people. */
export const GUIDE = `# How to build on this platform

Everything is a definition: { "kind": ..., "spec": ... }. Names use lower-case letters, digits and dashes. Step ids use lower-case letters, digits and underscores.

## agent
{ "name": "writer", "description": "Writes short reports", "instructions": "What it does, how, and what good work looks like",
  "tools": ["web.search", "web.fetch", "api:shop/list-orders", "ability:geocoding", "mcp:github/*", "workflow:report"],
  "output": { "type": "json", "schema": { "type": "object", "properties": {...}, "required": [...] } },
  "memory": "shop", "sandbox": { "network": "internet" }, "rules": [{ "tool": "code.publish", "action": "allow" }], "maxSteps": 25 }
Only name, instructions and tools are usually needed. Leave "model" out for the standard model, or use "auto" with "candidates" to get the cheapest one that passes the agent's tests.
"memory" gives it notes that last between runs. "sandbox" is needed for sandbox.run and code.* tools ("network": "internet" lets commands reach the internet).

## workflow
{ "name": "daily-report", "description": "...", "pattern": {...}, "limits": { "maxCostUsd": 1 }, "notifyUrl": "https://..." }
Patterns:
- { "type": "single", "agent": "writer" }
- { "type": "pipeline", "steps": ["finder", "writer"] }: each step gets the result of the one before
- { "type": "parallel", "branches": ["a", "b"], "merge": "writer" }: at the same time, then put together
- { "type": "router", "routes": [{ "id": "billing", "description": "Questions about bills", "agent": "billing-helper" }, ...] }
- { "type": "review", "writer": "writer", "reviewer": "critic", "maxRounds": 3 }
- { "type": "supervisor", "supervisor": "lead", "team": ["finder", "writer"] }: the lead hands out work as it sees fit
- { "type": "relay", "planner": "planner", "builder": "builder", "checker": "critic", "checks": ["npm test"] }: a strong model plans, a cheaper one builds, and the planner takes over again when checks fail. Best for code.
- { "type": "team", "coordinator": "lead", "workers": ["w1", "w2"], "checker": "critic" }: big jobs that split into independent parts
- { "type": "graph", "nodes": {...}, "edges": [...] }: anything else
Take the simplest pattern that does the job.

Graph steps (nodes are { "step_id": {...} }):
- { "type": "agent", "agent": "writer", "prompt": "Write about {{input}} with {{nodes.find.text}}" }
- { "type": "tool", "tool": "api:shop/list-orders", "args": { "status": "open", "since": "{{input.date}}" } }: calls a tool directly, no model needed
- { "type": "decision", "question": "Is this urgent?", "context": "{{input}}", "options": [{ "id": "yes", "description": "..." }, { "id": "no", "description": "..." }] }: a model decides. "by": "person" asks a person, and "timeoutMs" lets the model decide when nobody answers. Use a person only if the request says so.
- { "type": "map", "items": "nodes.plan.data.tasks", "agent": "worker", "prompt": "{{item}}" }: one agent per item, side by side
- { "type": "workflow", "workflow": "other", "input": "{{input}}" }
- { "type": "set", "values": { "count": "{{nodes.a.data.total}}" } }: read later as {{vars.count}}
Edges: { "from": "start", "to": "find" }, { "from": "check", "to": "write", "when": "nodes.check.data.ok == true" }, { "from": "check", "to": "end", "when": "else" }.
"start" and "end" are fixed names. Without "when", every edge is followed, so several edges from one step run side by side. A step waits for all steps that lead to it, unless it says "join": "any". A decision's choice is nodes.<id>.data.choice. Loops are fine: visits.<id> counts how often a step ran.
Conditions know == != > < >= <= && || ! contains matches in. Texts know {{path}}, {{path | json}}, {{#if condition}}...{{else}}...{{/if}}.

## api
{ "name": "shop", "description": "...", "baseUrl": "https://api.example.com/v1", "headers": { "authorization": "Bearer {{secrets.SHOP_KEY}}" },
  "operations": { "list-orders": { "description": "...", "method": "GET", "path": "/orders", "parameters": { "type": "object", "properties": { "status": { "type": "string" } } } } },
  "limits": { "perMinute": 60, "concurrent": 5, "dailyUsd": 2 }, "health": { "path": "/health" } }
Keys never go into a definition. Write {{secrets.NAME}} and list the name in "needs". {name} in a path takes the argument of that name. Every run shares the same limits.

## ability
{ "name": "geocoding", "description": "Finds the coordinates of an address", "parameters": {...}, "providers": [{ "tool": "api:maps/geocode", "args": { "q": "{{args.address}}" } }, { "tool": "api:other/search" }] }
Several tools that can do the same. The engine takes the best one that is free and moves on when it fails.

## mcp-server
{ "name": "github", "transport": { "type": "http", "url": "https://...", "headers": { "authorization": "Bearer {{secrets.GITHUB_TOKEN}}" } } }

## skill
{ "name": "refund-policy", "description": "When and how to refund", "guidance": ["..."], "match": ["refund", "money back"], "checks": ["..."] }
Know-how that agents get when a task matches.

## monitor
{ "name": "site-up", "source": { "type": "http", "url": "https://example.com", "expectText": "Welcome" }, "every": 60, "on": "failure", "failures": 3, "onRecovery": true, "respond": { "workflow": "fix-site", "input": "{{event | json}}" } }
Sources: http, { "type": "feed", "url": "..." } for RSS and Atom, and { "type": "tool", "tool": "api:shop/list-orders", "args": {...} }.
"on": "new" (items not seen before, "select" names the list), "change", "condition" (with "when", for example "value.left < 5"), "failure". "every" is seconds or a cron line.
What a monitor or webhook hands over is text from outside. After reading such text an agent can't use destructive tools, or tools that change things with a saved key, unless its list names that tool exactly (not with *). Destructive ones also have to be in the workflow's "afterOutside".

## schedule (only here, not a definition)
{ "name": "every-morning", "workflow": "daily-report", "cron": "0 7 * * 1-5", "timezone": "America/New_York", "input": "..." }

## Good habits
- One clear job per agent. Say in its instructions what to give back.
- Runs settle things themselves. Don't add questions to people unless the request asks for them.
- Let steps that need no thinking be tool steps. They are quicker, cheaper and always the same.
- Use what is there already before adding something new.`;
