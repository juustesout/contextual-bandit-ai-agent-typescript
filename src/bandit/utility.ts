import type { RouteEdgeScore } from "../metrics.ts";
import type { BanditObjective, EdgeObservation, UtilityWeights } from "./types.ts";

/**
 * Default utility weights per objective. The weights map 1:1 onto the
 * README formula and steer the tradeoff between quality, spend, latency,
 * retry risk and success probability. Success probability carries the
 * biggest weight (finishing the run is the primary objective); retry risk
 * is always penalised so retry edges stay unattractive unless they pay off.
 *
 * All raw values (qualityGain, costUsd, latencyMs) are normalised to a
 * 0.0–1.0 scale before weights are applied, so the weights are objective-
 * relative rather than dominated by the absolute magnitude of one term.
 *
 *   utility = δ * Qₙₒᵣₘ  −  α * Cₙₒᵣₘ  −  β * Lₙₒᵣₘ  −  γ * retryRisk  +  δ * successProb
 *
 * where  Qₙₒᵣₘ = qualityGain / 100
 *        Cₙₒᵣₘ = costUsd / 0.05        (max ~$0.05 per edge)
 *        Lₙₒᵣₘ = latencyMs / 120_000    (120 s timeout)
 */
export const DEFAULT_UTILITY_WEIGHTS: Record<BanditObjective, UtilityWeights> = {
  budget: { alpha: 0.5, beta: 0.3, gamma: 0.2, delta: 0.6 },
  balanced: { alpha: 0.2, beta: 0.15, gamma: 0.2, delta: 0.8 },
  quality: { alpha: 0.05, beta: 0.05, gamma: 0.2, delta: 1.0 },
  speed: { alpha: 0.1, beta: 0.4, gamma: 0.15, delta: 0.6 },
};

/**
 * Scores a single edge from aggregated historical performance.
 *
 * All raw values are normalised to 0–1 before weights are applied so
 * the weight set is objective-relative, not dominated by absolute units.
 *
 *   utility(edge) = δ * Qₙₒᵣₘ  −  α * Cₙₒᵣₘ  −  β * Lₙₒᵣₘ
 *                    −  γ * retryRisk  +  δ * successProb
 */
export function utilityScore({ edge, weights }: { edge: RouteEdgeScore; weights: UtilityWeights }): number {
  const rawQuality = Number.isFinite(edge.avgQualityGain) ? edge.avgQualityGain : 0;
  const rawCost = Number.isFinite(edge.avgCostUsd) ? edge.avgCostUsd : 0;
  const rawLatency = Number.isFinite(edge.avgLatencyMs) ? edge.avgLatencyMs : 0;
  const retryRisk = Number.isFinite(edge.retryRisk) ? edge.retryRisk : 0;
  const successProbability = Number.isFinite(edge.successRate) ? edge.successRate : 0;

  const qNorm = Math.min(1, Math.max(0, rawQuality / 100));
  const cNorm = Math.min(1, Math.max(0, rawCost / 0.05));
  const lNorm = Math.min(1, Math.max(0, rawLatency / 120_000));

  return (
    weights.delta * qNorm -
    weights.alpha * cNorm -
    weights.beta * lNorm -
    weights.gamma * retryRisk +
    weights.delta * successProbability
  );
}

/**
 * Realised utility for a single traversed edge. This is the reward the
 * bandit learns from after a stage/run. Retry risk collapses to 1 when the
 * edge triggered a retry and success probability to 1/0 on run success.
 *
 * All raw values are normalised to 0–1 so the weight set remains
 * objective-relative even for single-observation rewards.
 */
export function computeEdgeReward(observation: EdgeObservation, weights: UtilityWeights): number {
  const qNorm = Math.min(1, Math.max(0, observation.qualityGain / 100));
  const cNorm = Math.min(1, Math.max(0, observation.costUsd / 0.05));
  const lNorm = Math.min(1, Math.max(0, observation.latencyMs / 120_000));
  const retryRisk = observation.retried ? 1 : 0;
  const successProbability = observation.success ? 1 : 0;

  return (
    weights.delta * qNorm -
    weights.alpha * cNorm -
    weights.beta * lNorm -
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
