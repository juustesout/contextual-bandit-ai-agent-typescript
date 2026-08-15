import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { Pool } from "pg";
import { computeEdgeReward } from "./bandit/utility.ts";
import type { EdgeObservation } from "./bandit/types.ts";
import type { UtilityWeights } from "./bandit/types.ts";
import type { AggregatedEdgeStat, BanditObjective } from "./bandit/types.ts";

export type WorkflowRunRecord = {
  topic: string;
  research: unknown;
  draft: unknown;
  review: unknown;
  publishPayload: unknown;
  publishResult: unknown;
  metrics?: unknown;
  policy?: unknown;
  routing?: unknown;
};

export type EdgeStatRow = {
  source_node: string;
  target_node: string;
  objective: string;
  times_selected: number;
  cumulative_reward: number;
  avg_reward: number;
  sum_quality_gain: number;
  sum_cost_usd: number;
  sum_latency_ms: number;
  success_count: number;
  retry_count: number;
  rejection_count: number;
  last_updated: Date | string;
};

function loadEnv(): void {
  const envPath = resolve(process.cwd(), process.env.ENV_PATH || ".env");
  if (!existsSync(envPath)) return;

  for (const line of readFileSync(envPath, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq === -1) continue;
    const key = trimmed.slice(0, eq).trim();
    const value = trimmed.slice(eq + 1).trim();
    if (!key || process.env[key] !== undefined) continue;
    process.env[key] = value;
  }
}

loadEnv();

export const dbPool = new Pool({
  host: process.env.DESKTOP_DB_HOST || "localhost",
  port: Number(process.env.DESKTOP_DB_PORT || 5432),
  database: process.env.DESKTOP_DB_NAME || "postgres",
  user: process.env.DESKTOP_DB_USER || "postgres",
  password: process.env.DESKTOP_DB_PASSWORD || "",
});

export async function ensureDatabaseSchema(): Promise<void> {
  await dbPool.query(`
    CREATE TABLE IF NOT EXISTS workflow_runs (
      id SERIAL PRIMARY KEY,
      topic TEXT NOT NULL,
      research JSONB,
      draft JSONB,
      review JSONB,
      publish_payload JSONB,
      publish_result JSONB,
      metrics JSONB,
      policy JSONB,
      routing JSONB,
      decision_mode TEXT,
      research_depth INTEGER,
      scrape_limit INTEGER,
      review_passes INTEGER,
      decision_reason TEXT,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
  `);

  await dbPool.query(`
    ALTER TABLE workflow_runs
    ADD COLUMN IF NOT EXISTS metrics JSONB,
    ADD COLUMN IF NOT EXISTS policy JSONB,
    ADD COLUMN IF NOT EXISTS routing JSONB,
    ADD COLUMN IF NOT EXISTS decision_mode TEXT,
    ADD COLUMN IF NOT EXISTS research_depth INTEGER,
    ADD COLUMN IF NOT EXISTS scrape_limit INTEGER,
    ADD COLUMN IF NOT EXISTS review_passes INTEGER,
    ADD COLUMN IF NOT EXISTS decision_reason TEXT;
  `);

  await ensureEdgeStatsSchema();
}

export async function ensureEdgeStatsSchema(): Promise<void> {
  await dbPool.query(`
    CREATE TABLE IF NOT EXISTS edge_stats (
      source_node TEXT NOT NULL,
      target_node TEXT NOT NULL,
      objective TEXT NOT NULL,
      times_selected INTEGER NOT NULL DEFAULT 0,
      cumulative_reward DOUBLE PRECISION NOT NULL DEFAULT 0,
      avg_reward DOUBLE PRECISION NOT NULL DEFAULT 0,
      sum_quality_gain DOUBLE PRECISION NOT NULL DEFAULT 0,
      sum_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
      sum_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
      success_count INTEGER NOT NULL DEFAULT 0,
      retry_count INTEGER NOT NULL DEFAULT 0,
      rejection_count INTEGER NOT NULL DEFAULT 0,
      last_updated TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      PRIMARY KEY (source_node, target_node, objective)
    );
  `);
}

export async function saveWorkflowRun(data: WorkflowRunRecord): Promise<{ id: number }> {
  await ensureDatabaseSchema();

  const policyRecord = data.policy && typeof data.policy === "object" ? (data.policy as Record<string, unknown>) : null;
  const policyJson = policyRecord ? JSON.stringify(policyRecord) : null;
  const routingJson = data.routing && typeof data.routing === "object" ? JSON.stringify(data.routing) : null;

  const result = await dbPool.query(
    `
      INSERT INTO workflow_runs (
        topic,
        research,
        draft,
        review,
        publish_payload,
        publish_result,
        metrics,
        policy,
        routing,
        decision_mode,
        research_depth,
        scrape_limit,
        review_passes,
        decision_reason
      )
      VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
      RETURNING id;
    `,
    [
      data.topic,
      JSON.stringify(data.research),
      JSON.stringify(data.draft),
      JSON.stringify(data.review),
      JSON.stringify(data.publishPayload),
      JSON.stringify(data.publishResult),
      JSON.stringify(data.metrics ?? null),
      policyJson,
      routingJson,
      typeof policyRecord?.mode === "string" ? policyRecord.mode : null,
      typeof policyRecord?.researchDepth === "number" ? policyRecord.researchDepth : null,
      typeof policyRecord?.scrapeLimit === "number" ? policyRecord.scrapeLimit : null,
      typeof policyRecord?.reviewPasses === "number" ? policyRecord.reviewPasses : null,
      typeof policyRecord?.reason === "string" ? policyRecord.reason : null,
    ],
  );

  return { id: Number(result.rows[0]?.id ?? 0) };
}

/**
 * Pure aggregation of raw `edge_stats` rows into the per-edge statistics the
 * bandit consumes. Kept free of the DB driver so it can be unit tested with
 * mocked results. When `objective` is given, only matching rows are kept and
 * the returned map is keyed by `source->target`.
 */
export function aggregateEdgeStatsFromRows(rows: EdgeStatRow[], objective?: BanditObjective): Record<string, AggregatedEdgeStat> {
  const result: Record<string, AggregatedEdgeStat> = {};

  for (const row of rows) {
    if (objective !== undefined && row.objective !== objective) continue;

    const timesSelected = Math.max(0, row.times_selected);
    if (timesSelected === 0) continue;

    const key = `${row.source_node}->${row.target_node}`;
    result[key] = {
      source: row.source_node as AggregatedEdgeStat["source"],
      target: row.target_node as AggregatedEdgeStat["target"],
      avgQualityGain: row.sum_quality_gain / timesSelected,
      avgCostUsd: row.sum_cost_usd / timesSelected,
      avgLatencyMs: row.sum_latency_ms / timesSelected,
      successRate: row.success_count / timesSelected,
      retryRisk: row.retry_count / timesSelected,
      samples: timesSelected,
      cumulativeReward: row.cumulative_reward,
      avgReward: row.avg_reward,
      lastUpdated: row.last_updated instanceof Date ? row.last_updated.toISOString() : String(row.last_updated),
    };
  }

  return result;
}

/**
 * Loads the aggregated per-edge statistics for one objective from
 * PostgreSQL so a new run can cold-start from historical performance.
 */
export async function loadEdgeStats(objective: BanditObjective): Promise<Record<string, AggregatedEdgeStat>> {
  await ensureEdgeStatsSchema();

  const result = await dbPool.query(
    `SELECT
       source_node,
       target_node,
       objective,
       times_selected,
       cumulative_reward,
       avg_reward,
       sum_quality_gain,
       sum_cost_usd,
       sum_latency_ms,
       success_count,
       retry_count,
       rejection_count,
       last_updated
     FROM edge_stats
     WHERE objective = $1`,
    [objective],
  );

  return aggregateEdgeStatsFromRows(result.rows as EdgeStatRow[], objective);
}

export type EdgeObservationWrite = {
  observation: EdgeObservation;
  objective: BanditObjective;
  weights: UtilityWeights;
};

/**
 * Upserts one traversed edge into `edge_stats`: the reward is derived from
 * the same utility function the bandit optimises, and the row aggregates
 * quality/cost/latency/success/retry/rejection counts so the next run can
 * learn from it.
 */
export async function recordEdgeObservation({ observation, objective, weights }: EdgeObservationWrite): Promise<void> {
  await ensureEdgeStatsSchema();

  const reward = computeEdgeReward(observation, weights);
  const now = new Date().toISOString();

  await dbPool.query(
    `
      INSERT INTO edge_stats (
        source_node,
        target_node,
        objective,
        times_selected,
        cumulative_reward,
        avg_reward,
        sum_quality_gain,
        sum_cost_usd,
        sum_latency_ms,
        success_count,
        retry_count,
        rejection_count,
        last_updated
      )
      VALUES ($1, $2, $3, 1, $4, $4, $5, $6, $7, $8, $9, $10, $11)
      ON CONFLICT (source_node, target_node, objective) DO UPDATE SET
        times_selected = edge_stats.times_selected + 1,
        cumulative_reward = edge_stats.cumulative_reward + EXCLUDED.cumulative_reward,
        avg_reward = (edge_stats.cumulative_reward + EXCLUDED.cumulative_reward) / (edge_stats.times_selected + 1),
        sum_quality_gain = edge_stats.sum_quality_gain + EXCLUDED.sum_quality_gain,
        sum_cost_usd = edge_stats.sum_cost_usd + EXCLUDED.sum_cost_usd,
        sum_latency_ms = edge_stats.sum_latency_ms + EXCLUDED.sum_latency_ms,
        success_count = edge_stats.success_count + EXCLUDED.success_count,
        retry_count = edge_stats.retry_count + EXCLUDED.retry_count,
        rejection_count = edge_stats.rejection_count + EXCLUDED.rejection_count,
        last_updated = NOW();
    `,
    [
      observation.source,
      observation.target,
      objective,
      reward,
      observation.qualityGain,
      observation.costUsd,
      observation.latencyMs,
      observation.success ? 1 : 0,
      observation.retried ? 1 : 0,
      observation.rejected ? 1 : 0,
      now,
    ],
  );
}

/**
 * Persists the full set of traversed edges for one run (successful or not)
 * so the bandit learns from failures as well as successes.
 */
export async function recordEdgeObservations({
  observations,
  objective,
  weights,
}: {
  observations: EdgeObservation[];
  objective: BanditObjective;
  weights: UtilityWeights;
}): Promise<void> {
  for (const observation of observations) {
    await recordEdgeObservation({ observation, objective, weights });
  }
}
