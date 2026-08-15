# TSDatabase

This project is the plain TypeScript port of the workflow example with a PostgreSQL persistence layer.

The goal is to keep the logic close to the earlier TypeScript workflow while adding a small database layer for saving the final run data.

## Environment

The project reads the values from the local .env file. It expects a PostgreSQL instance exposed on Docker host:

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

The workflow will:

1. gather SERP research
2. write the draft article
3. review it
4. publish it
5. save the run to PostgreSQL

## Run metrics and cost tracking

Each workflow run now also tracks a small performance summary. The app records:

- total call count
- total wall time per run
- LLM input/output tokens
- service usage and estimated cost
- node-level summary per stage (research, writer, review, publish)
- quality score and profile name

This is intentionally lightweight and uses rough token estimates for the LLM calls, plus service pricing assumptions such as:

- DataForSEO: about $0.001 per page for the example configuration
- Jina: roughly $50 per 1B tokens, which is effectively negligible for a normal run

The default profile is `balanced`, but the workflow supports profile tuning through the `runWorkflow(topic, profileName)` argument. The available profiles are:

- `budget`
- `balanced`
- `quality`
- `speed`

The metrics are returned as part of the final result and also stored in the `metrics` JSONB column in PostgreSQL.

## Contextual bandit routing

The profile-based runner picks one static profile at the start of a run. The
contextual bandit replaces that with a directed-graph routing policy that
chooses the next node at every decision point, using historical performance
stored in PostgreSQL. All bandit code lives in `src/bandit/`.

### How it works

The workflow is modelled as a graph:

```text
start -> research | research-lite
research -> writer | fallback/retry
research-lite -> writer
writer -> review | publish
review -> publish | fallback/retry
fallback/retry -> writer
```

`fallback/retry` is a deterministic recovery step (deeper re-run of research, or
a rewrite after a review rejection) rather than a bandit decision point, but
every traversal of it is recorded as an edge so retry risk and recovery cost
are still learned.

Every edge is scored with the utility function:

```text
utility(edge) = quality_gain - alpha * cost - beta * latency - gamma * retry_risk + delta * success_probability
```

The weights come from the active objective (`budget`, `balanced`, `quality`,
`speed`) and are configurable (see below). At each decision point the bandit
picks one of the outgoing edges ("arms") of the current node using the learned
mean reward of each edge plus an exploration strategy:

- `epsilon-greedy` (default): with probability `epsilon` pick a random arm,
  otherwise pick the arm with the highest mean reward.
- `ucb1`: pick the arm that maximizes `mean_reward + sqrt(2 * ln(total_pulls) / pulls)`,
  which balances exploration and exploitation automatically.

Both strategies force exploration while an edge has fewer than `minSamples`
observations (cold start), so unknown or rarely used routes are actively probed
instead of being ignored.

### Reward and learning

After each stage the run derives an edge observation from the existing metrics
collector (quality gain, cost, latency, success/retry/rejection flags) and
folds its utility into the `edge_stats` table. Both successful and failed runs
persist these observations, so the policy learns from rejections and retries as
well as from clean runs.

### Edge stats table

Example rows from `edge_stats`:

| source_node | target_node | objective | times_selected | cumulative_reward | avg_reward | sum_quality_gain | sum_cost_usd | sum_latency_ms | success_count | retry_count | rejection_count |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| research | writer | balanced | 12 | 34.20 | 2.85 | 240 | 0.60 | 24000 | 11 | 1 | 0 |
| research-lite | writer | balanced | 5 | 6.50 | 1.30 | 75 | 0.15 | 7000 | 4 | 1 | 0 |
| writer | review | balanced | 9 | 18.90 | 2.10 | 135 | 0.36 | 13500 | 9 | 0 | 2 |

### Running with the bandit

Enable it with `mode: "bandit"`:

```ts
import { runWorkflow } from "./src/workflow.ts";

const result = await runWorkflow("AI sales agents for SMBs", {
  mode: "bandit",
  objective: "balanced", // budget | balanced | quality | speed
  strategy: "ucb1",      // epsilon-greedy (default) | ucb1
  epsilon: 0.1,          // exploration ratio
  minSamples: 5,         // cold-start threshold per edge
});

console.log(result.routing); // chosen route, decisions, run reward
```

Or from the CLI:

```bash
npm run demo -- "AI sales agents for SMBs" --bandit --objective balanced --strategy ucb1
```

The decision log prints one line per edge with the strategy, whether it was an
exploration or exploitation choice, and the reason. The full route, per-decision
details and the run reward are returned in `result.routing` and stored in the
`routing` JSONB column.

### Configurable parameters

| Option | Environment variable | Default | Meaning |
| --- | --- | --- | --- |
| `objective` | `BANDIT_OBJECTIVE` | `balanced` | Weight set used for utility scoring |
| `strategy` | `BANDIT_STRATEGY` | `epsilon-greedy` | Bandit algorithm |
| `epsilon` | `BANDIT_EPSILON` | `0.1` | Exploration ratio |
| `minSamples` | `BANDIT_MIN_SAMPLES` | `5` | Cold-start threshold per edge |
| `weights.alpha` | `BANDIT_ALPHA` | per objective | Cost weight |
| `weights.beta` | `BANDIT_BETA` | per objective | Latency weight |
| `weights.gamma` | `BANDIT_GAMMA` | per objective | Retry risk weight |
| `weights.delta` | `BANDIT_DELTA` | per objective | Success probability weight |

Live constraints: when `MAX_COST_USD` is set and the remaining budget drops
below $0.20, the cost weight (`alpha`) is tightened automatically for the rest
of the run.

## Next evolution: from profile rules to graph-based routing policy

The graph-based routing described here is now implemented by the contextual
bandit (see "Contextual bandit routing" above). The rule-based profile layer
remains the default and is fully backward compatible; this section keeps the
original design notes.

### Graph model

Each node in the graph represents a decision point or execution step:

- `research`
- `research-lite`
- `writer`
- `review`
- `publish`
- `fallback/retry`

Each edge carries a score derived from historical performance:

- quality gain
- latency cost
- spend cost
- retry risk
- success probability

A simple weighted utility function is enough at this stage:

```text
utility(edge) = quality_gain - alpha * cost - beta * latency - gamma * retry_risk + delta * success_probability
```

The router then chooses the path with the highest expected utility instead of selecting one static profile like `budget` or `quality`.

### Historical edge scoring

Instead of evaluating only the current run, the system should aggregate historical edge performance across runs:

- average quality uplift per edge
- average cost per edge
- average duration per edge
- success rate per edge
- rejection rate after review

The decision layer can then rank candidate routes like:

```text
research -> writer -> review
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
