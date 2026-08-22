import { DEFAULT_LINUCB_ALPHA, LinUcbStrategy } from "./linucb.ts";
import type { ArmEstimate, BanditConfig, BanditContext, BanditStrategyName, EdgeObservation, WorkflowNode } from "./types.ts";

export type StrategySelection = {
  target: WorkflowNode;
  explored: boolean;
  reason: string;
};

export type StrategySelectionParams = {
  arms: ArmEstimate[];
  context: BanditContext;
  config: BanditConfig;
  random?: () => number;
};

/**
 * Strategy pattern: the bandit delegates the explore/exploit choice to a
 * strategy implementation. epsilon-greedy, UCB1 and LinUCB ship today; any
 * future bandit algorithm only needs to implement this interface and be
 * registered in createStrategy. Stateful strategies (LinUCB) implement the
 * optional learn() hook, which the BanditPolicy calls with every realised
 * observation so the strategy can fold rewards into its own model.
 */
export interface BanditStrategy {
  readonly name: BanditStrategyName;
  select(params: StrategySelectionParams): StrategySelection;
  /** Optional hook: fold a realised observation/reward back into strategy state. */
  learn?(observation: EdgeObservation, reward: number): void;
}

function uniformRandomArm(arms: ArmEstimate[], random: () => number): ArmEstimate {
  const index = Math.min(arms.length - 1, Math.floor(random() * arms.length));
  return arms[index];
}

/**
 * Cold start rule shared by both strategies: when every outgoing arm is
 * still below the minimum sample threshold there is nothing to exploit, so
 * the bandit explores a random arm instead. This guarantees unknown routes
 * are actively probed instead of being silently ignored.
 */
function isFullyCold(arms: ArmEstimate[], minSamples: number): boolean {
  return arms.length > 0 && arms.every((arm) => arm.samples < minSamples);
}

function bestArm(arms: ArmEstimate[]): ArmEstimate {
  return [...arms].sort((left, right) => {
    const byReward = right.meanReward - left.meanReward;
    if (byReward !== 0) return byReward;
    return left.samples - right.samples;
  })[0];
}

export class EpsilonGreedyStrategy implements BanditStrategy {
  readonly name: BanditStrategyName = "epsilon-greedy";

  select({ arms, config, random = Math.random }: StrategySelectionParams): StrategySelection {
    if (arms.length === 0) {
      throw new Error("No outgoing arms available for the current node.");
    }

    const cold = isFullyCold(arms, config.minSamples);
    if (cold || random() < config.epsilon) {
      const arm = uniformRandomArm(arms, random);
      return {
        target: arm.target,
        explored: true,
        reason: cold
          ? `Cold start: all ${arms.length} arm(s) below ${config.minSamples} samples, exploring uniformly.`
          : `Exploration: random arm among ${arms.length} candidate(s).`,
      };
    }

    const arm = bestArm(arms);
    return {
      target: arm.target,
      explored: false,
      reason: `Exploitation: arm '${arm.target}' has the highest mean reward (${arm.meanReward.toFixed(4)}, ${arm.samples} samples).`,
    };
  }
}

export class Ucb1Strategy implements BanditStrategy {
  readonly name: BanditStrategyName = "ucb1";

  select({ arms, config, random = Math.random }: StrategySelectionParams): StrategySelection {
    if (arms.length === 0) {
      throw new Error("No outgoing arms available for the current node.");
    }

    if (isFullyCold(arms, config.minSamples)) {
      const arm = uniformRandomArm(arms, random);
      return {
        target: arm.target,
        explored: true,
        reason: `Cold start: all ${arms.length} arm(s) below ${config.minSamples} samples, exploring uniformly.`,
      };
    }

    const totalPulls = arms.reduce((sum, arm) => sum + arm.samples, 0);
    const logTotal = Math.log(Math.max(2, totalPulls));

    let best: ArmEstimate = arms[0];
    let bestScore = Number.NEGATIVE_INFINITY;
    let bestBonus = 0;

    for (const arm of arms) {
      const bonus = arm.samples === 0 ? Number.POSITIVE_INFINITY : Math.sqrt((2 * logTotal) / arm.samples);
      const score = arm.meanReward + bonus;
      const betterScore = score > bestScore;
      const equalScoreFewerSamples = score === bestScore && arm.samples < best.samples;
      if (betterScore || equalScoreFewerSamples) {
        best = arm;
        bestScore = score;
        bestBonus = bonus;
      }
    }

    return {
      target: best.target,
      explored: best.samples < config.minSamples || bestBonus === Number.POSITIVE_INFINITY,
      reason:
        bestBonus === Number.POSITIVE_INFINITY
          ? `Exploration: arm '${best.target}' has never been sampled, UCB1 bonus is unbounded.`
          : `Exploitation with UCB1 bonus: mean reward ${best.meanReward.toFixed(4)} + sqrt(2*ln(${totalPulls})/${best.samples}) on '${best.target}'.`,
    };
  }
}

const STRATEGIES: Record<BanditStrategyName, (options?: { linucbAlpha?: number }) => BanditStrategy> = {
  "epsilon-greedy": () => new EpsilonGreedyStrategy(),
  ucb1: () => new Ucb1Strategy(),
  linucb: (options) => new LinUcbStrategy(options?.linucbAlpha ?? DEFAULT_LINUCB_ALPHA),
};

export function createStrategy(name: BanditStrategyName, options?: { linucbAlpha?: number }): BanditStrategy {
  const factory = STRATEGIES[name];
  if (!factory) {
    throw new Error(`Unknown bandit strategy '${name}'. Available: ${Object.keys(STRATEGIES).join(", ")}.`);
  }
  return factory(options);
}
