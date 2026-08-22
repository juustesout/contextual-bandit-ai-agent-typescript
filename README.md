# TSBandit

This project is a compact TypeScript example for a contextual bandit-based routing layer on top of an AI agent workflow.

The goal is not to be a large framework. It is intentionally small, readable, and close to the earlier JS/Python agent examples while introducing a real learning loop: each route decision is scored, recorded, and reused to improve future choices.

## What this repo does

The example models the workflow as a graph of decisions and outcomes:

- `research`
- `research-lite`
- `writer`
- `review`
- `publish`
- fallback / retry transitions

At each decision point, the bandit chooses the next edge based on historical performance rather than locking the workflow into one static profile such as `budget`, `balanced`, `quality`, or `speed`.

The learning signal is lightweight but practical:

- quality gain
- cost
- latency
- retry risk
- success probability
- rejection rate

That gives a very teachable version of contextual bandit routing in TypeScript without introducing a heavy ML stack.

## Environment

This project expects PostgreSQL to be available locally and reads its values from a local `.env` file.

```env
DESKTOP_DB_HOST=host.docker.internal
DESKTOP_DB_PORT=5433
DESKTOP_DB_NAME=postgres
DESKTOP_DB_USER=postgres
DESKTOP_DB_PASSWORD=...
```

## Setup

```bash
npm install
```

## Run

```bash
npm run demo -- "AI sales agents for SMBs"
```

This runs the workflow with the default bandit configuration and logs the routing decisions.

## Contextual bandit routing

The old profile-based approach makes one decision up front. The contextual bandit replaces that with a route selection policy that adapts per node transition using historical edge rewards.

### Routing model

The workflow is modeled as a directed graph:

```text
start -> research | research-lite
research -> writer | fallback/retry
research-lite -> writer
writer -> review | publish
review -> publish | fallback/retry
fallback/retry -> writer
```

The bandit selects among the outgoing edges of the current node and learns from the outcome of each move.

### Utility function

Each edge is scored with a reward function along the lines of:

```text
utility(edge) = quality_gain - alpha * cost - beta * latency - gamma * retry_risk + delta * success_probability
```

The active objective determines the weights:

- `budget`
- `balanced`
- `quality`
- `speed`

### Bandit strategies

This implementation includes three strategies:

- `epsilon-greedy`: mostly exploit the best-known edge, but occasionally explore
- `ucb1`: balances exploration against uncertainty in the observed rewards
- `linucb`: a linear contextual bandit that learns a per-edge weight vector over the decision context (objective, live budget/latency pressure, interim node stats) and scores edges with `xᵀθ + α·√(xᵀA⁻¹x)`

Unknown or cold-start edges are given enough exploration to avoid being ignored altogether.

### LinUCB

`epsilon-greedy` and `ucb1` are non-contextual: they only look at the per-edge mean reward. `linucb` is the contextual strategy — it actually uses the `BanditContext` that the policy threads through every decision point. Each arm keeps a ridge-regularised design matrix

```text
A_a = I + Σ x·xᵀ        b_a = Σ reward·x        θ_a = A_a⁻¹·b_a
```

and is scored with the optimistic estimate

```text
score_a(x) = xᵀθ_a + α·√(xᵀA_a⁻¹x)
```

The context feature vector `x` contains the active objective (one-hot), budget pressure, elapsed-time fraction and the average quality/cost/latency of the nodes visited so far, all normalised to `[0, 1]`. The `α` term (default `1`, env `BANDIT_LINUCB_ALPHA`) controls exploration: higher values probe uncertain arms more.

LinUCB state is per-run and in-memory: it starts from the ridge prior and learns online from each observed edge, so the first run of a node behaves like a cold start even when historical aggregates exist.

### Reward and learning

The system aggregates per-edge metrics from run results and stores them in PostgreSQL so the next decision is informed by prior behavior. The learning signal includes:

- aggregate quality gain
- total spend
- average latency
- success count
- retry count
- rejection count
- number of times the edge was selected

This creates a lightweight route-memory that improves over time.

## Run metrics and cost tracking

Each workflow run also records:

- total call count
- total duration
- token totals
- estimated service cost
- node-level summaries
- quality score
- profile / objective name

The metrics are intentionally lightweight and meant for educational and prototype usage.

## Running with the bandit

Example usage:

```ts
import { runWorkflow } from "./src/workflow.ts";

const result = await runWorkflow("AI sales agents for SMBs", {
  mode: "bandit",
  objective: "balanced",
  strategy: "linucb",
  linucbAlpha: 1,
  minSamples: 5,
});

console.log(result.routing);
```

From the CLI:

```bash
npm run demo -- "AI sales agents for SMBs" --bandit --objective balanced --strategy linucb --linucb-alpha 1
```

## Configuration

Possible configuration values include:

| Option | Default | Meaning |
| --- | --- | --- |
| `objective` | `balanced` | Objective used to weight rewards |
| `strategy` | `epsilon-greedy` | Exploration policy (`epsilon-greedy`, `ucb1`, `linucb`) |
| `epsilon` | `0.1` | Probability of exploration |
| `minSamples` | `5` | Cold-start threshold per edge |
| `linucbAlpha` | `1` | LinUCB exploration strength (`BANDIT_LINUCB_ALPHA` in env) |

## Project intent

This repo is a learning-oriented TypeScript example for:

- contextual bandit routing
- route selection based on observed reward
- performance logging in PostgreSQL
- small decision loops that can be taught and expanded later

It stays deliberately minimal so the core concept remains easy to understand and compare with the other agent examples in the workspace.

## Related structure

- `src/bandit/` — bandit logic and edge utilities
- `src/workflow.ts` — workflow orchestration
- `src/database.ts` — persistence layer
- `src/metrics.ts` — metrics aggregation
- `tests/` — targeted bandit/utility checks

research -> writer -> publish
research-lite -> writer -> review -> publish
```

and pick the route that maximizes expected output under the active policy objective:

- `budget`
- `balanced`
- `quality`
- `speed`

This is the correct bridge between the current heuristic runner and a more adaptive routing system.

### Design direction

1. Keep the current metrics collector.
2. Aggregate edge scores in PostgreSQL.
3. Add a routing graph model as a lightweight TypeScript structure.
4. Score each possible next node using historical data plus live constraints.
5. Let the agent choose the next path, not only the profile at the start of the run.

This keeps the code simple, readable, and still compatible with the earlier JS and Python examples while moving the system from static profile selection to adaptive graph-based routing.

This repository is part of a series of six repositories on **TypeScript Agents**, accompanying the article:

**[TypeScript Agents: From Zero to Hero in Six Repos](https://www.juust.org/index.php/typescript-agents-from-zero-to-hero-in-six-repos/2026/08/)**

## The Six Repositories

1. **Single Agent**  
   [typescript-ai-agent-example](https://github.com/juustesout/typescript-ai-agent-example)

2. **Agent Handoff**  
   [typescript-agent-with-handoff-seo-blogger](https://github.com/juustesout/typescript-agent-with-handoff-seo-blogger)

3. **Agent Orchestrator**  
   [typescript-agent-orchestrate-workflow](https://github.com/juustesout/typescript-agent-orchestrate-workflow)

4. **LangGraph Orchestrator**  
   [typescript-agent-example-langgraph](https://github.com/juustesout/typescript-agent-example-langgraph)

5. **LangGraph with Heuristic Routing**  
   [typescript-learning-ai-agent](https://github.com/juustesout/typescript-learning-ai-agent)

6. **LangGraph with Contextual Bandit**  
   [contextual-bandit-ai-agent-typescript](https://github.com/juustesout/contextual-bandit-ai-agent-typescript)
