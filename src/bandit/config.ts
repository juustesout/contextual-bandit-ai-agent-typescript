import type { BanditConfig, BanditObjective, BanditStrategyName, UtilityWeights } from "./types.ts";
import { DEFAULT_LINUCB_ALPHA } from "./linucb.ts";
import { DEFAULT_UTILITY_WEIGHTS } from "./utility.ts";

const VALID_OBJECTIVES: BanditObjective[] = ["budget", "balanced", "quality", "speed"];
const VALID_STRATEGIES: BanditStrategyName[] = ["epsilon-greedy", "ucb1", "linucb"];

/**
 * Resolves the bandit configuration for a run. Every field has a default,
 * can be overridden per call, and can be tuned through environment
 * variables so the weight of each objective can be adjusted without code
 * changes:
 *
 *   BANDIT_OBJECTIVE, BANDIT_STRATEGY, BANDIT_EPSILON, BANDIT_MIN_SAMPLES,
 *   BANDIT_LINUCB_ALPHA,
 *   BANDIT_ALPHA, BANDIT_BETA, BANDIT_GAMMA, BANDIT_DELTA
 */
export function resolveBanditConfig({
  objective,
  strategy,
  epsilon,
  minSamples,
  weights,
  linucbAlpha,
}: {
  objective?: BanditObjective;
  strategy?: BanditStrategyName;
  epsilon?: number;
  minSamples?: number;
  weights?: Partial<UtilityWeights>;
  linucbAlpha?: number;
} = {}): BanditConfig {
  const resolvedObjective = pick(objective, process.env.BANDIT_OBJECTIVE, "balanced", VALID_OBJECTIVES);
  const resolvedStrategy = pick(strategy, process.env.BANDIT_STRATEGY, "epsilon-greedy", VALID_STRATEGIES);
  const defaults = DEFAULT_UTILITY_WEIGHTS[resolvedObjective];

  return {
    objective: resolvedObjective,
    strategy: resolvedStrategy,
    epsilon: clamp(epsilon ?? readNumber("BANDIT_EPSILON", 0.1), 0, 1),
    minSamples: Math.max(0, Math.round(minSamples ?? readNumber("BANDIT_MIN_SAMPLES", 5))),
    linucbAlpha: Math.max(0, linucbAlpha ?? readNumber("BANDIT_LINUCB_ALPHA", DEFAULT_LINUCB_ALPHA)),
    weights: {
      alpha: weights?.alpha ?? readNumber("BANDIT_ALPHA", defaults.alpha),
      beta: weights?.beta ?? readNumber("BANDIT_BETA", defaults.beta),
      gamma: weights?.gamma ?? readNumber("BANDIT_GAMMA", defaults.gamma),
      delta: weights?.delta ?? readNumber("BANDIT_DELTA", defaults.delta),
    },
  };
}

function pick<T extends string>(explicit: T | undefined, envValue: string | undefined, fallback: T, valid: T[]): T {
  if (explicit !== undefined && valid.includes(explicit)) return explicit;
  if (envValue !== undefined && (valid as string[]).includes(envValue)) return envValue as T;
  return fallback;
}

function readNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === "") return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}
