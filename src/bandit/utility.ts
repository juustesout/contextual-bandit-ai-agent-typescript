import type { RouteEdgeScore } from "../metrics.ts";
import type { BanditObjective, EdgeObservation, UtilityWeights } from "./types.ts";

/**
 * Default utility weights per objective. The weights map 1:1 onto the
 * README formula and steer the tradeoff between quality, spend, latency,
 * retry risk and success probability. Success probability carries the
 * biggest weight (finishing the run is the primary objective); retry risk
 * is always penalised so retry edges stay unattractive unless they pay off.
 */
export const DEFAULT_UTILITY_WEIGHTS: Record<BanditObjective, UtilityWeights> = {
  budget: { alpha: 5, beta: 1, gamma: 2, delta: 6 },
  balanced: { alpha: 2, beta: 1.5, gamma: 2, delta: 8 },
  quality: { alpha: 1, beta: 1, gamma: 2, delta: 10 },
  speed: { alpha: 1, beta: 4, gamma: 1.5, delta: 6 },
};

/**
 * Scores a single edge from aggregated historical performance:
 *
 *   utility(edge) = quality_gain - alpha * cost - beta * latency
 *                 - gamma * retry_risk + delta * success_probability
 *
 * Latency is expressed in seconds (avgLatencyMs / 1000) so the weight is
 * comparable to the other, unit-scaled terms.
 */
export function utilityScore({ edge, weights }: { edge: RouteEdgeScore; weights: UtilityWeights }): number {
  const cost = Number.isFinite(edge.avgCostUsd) ? edge.avgCostUsd : 0;
  const latencySeconds = Number.isFinite(edge.avgLatencyMs) ? edge.avgLatencyMs / 1000 : 0;
  const retryRisk = Number.isFinite(edge.retryRisk) ? edge.retryRisk : 0;
  const successProbability = Number.isFinite(edge.successRate) ? edge.successRate : 0;

  return (
    edge.avgQualityGain -
    weights.alpha * cost -
    weights.beta * latencySeconds -
    weights.gamma * retryRisk +
    weights.delta * successProbability
  );
}

/**
 * Realised utility for a single traversed edge. This is the reward the
 * bandit learns from after a stage/run. Retry risk collapses to 1 when the
 * edge triggered a retry and success probability to 1/0 on run success.
 */
export function computeEdgeReward(observation: EdgeObservation, weights: UtilityWeights): number {
  const latencySeconds = observation.latencyMs / 1000;
  const retryRisk = observation.retried ? 1 : 0;
  const successProbability = observation.success ? 1 : 0;

  return (
    observation.qualityGain -
    weights.alpha * observation.costUsd -
    weights.beta * latencySeconds -
    weights.gamma * retryRisk +
    weights.delta * successProbability
  );
}

export type UtilityWeightOverrides = Partial<UtilityWeights>;

/**
 * Builds the effective weights for a run: defaults for the objective,
 * optionally overridden by explicit overrides or BANDIT_* environment
 * variables. Live constraints (a nearly exhausted budget) tighten the
 * cost weight so the decision layer reacts to the current run.
 */
export function resolveUtilityWeights({
  objective,
  overrides = {},
  remainingBudgetUsd,
}: {
  objective: BanditObjective;
  overrides?: UtilityWeightOverrides;
  remainingBudgetUsd?: number;
}): UtilityWeights {
  const defaults = DEFAULT_UTILITY_WEIGHTS[objective];
  const weights: UtilityWeights = {
    alpha: overrides.alpha ?? readNumber("BANDIT_ALPHA", defaults.alpha),
    beta: overrides.beta ?? readNumber("BANDIT_BETA", defaults.beta),
    gamma: overrides.gamma ?? readNumber("BANDIT_GAMMA", defaults.gamma),
    delta: overrides.delta ?? readNumber("BANDIT_DELTA", defaults.delta),
  };

  if (remainingBudgetUsd !== undefined && Number.isFinite(remainingBudgetUsd) && remainingBudgetUsd < 0.2) {
    weights.alpha *= 1.5;
  }

  return weights;
}

function readNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === "") return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}
