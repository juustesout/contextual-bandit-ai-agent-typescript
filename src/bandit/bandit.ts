import { createStrategy } from "./strategies.ts";
import type { BanditContext, BanditDecision } from "./types.ts";
import type { AggregatedEdgeStat, ArmEstimate, BanditConfig, BanditSourceNode, EdgeObservation, WorkflowNode } from "./types.ts";
import { WORKFLOW_GRAPH } from "./types.ts";
import { computeEdgeReward, resolveUtilityWeights, utilityScore } from "./utility.ts";

export type BanditPolicyDeps = {
  config: BanditConfig;
  historical?: Record<string, AggregatedEdgeStat>;
  random?: () => number;
};

export function edgeKey(source: BanditSourceNode, target: WorkflowNode): string {
  return `${source}->${target}`;
}

/**
 * Contextual bandit routing policy. It owns the workflow graph, maintains
 * per-edge statistics learned from past runs (cold-started from historical
 * `edge_stats` aggregates), and consults a pluggable strategy (epsilon-
 * greedy or UCB1) at every decision point. The context (topic, objective,
 * interim node stats, live budget/latency constraints) is threaded through
 * to the strategy and the utility estimate so the same graph can adapt to
 * different objectives.
 */
export class BanditPolicy {
  private readonly config: BanditConfig;
  private readonly strategy: ReturnType<typeof createStrategy>;
  private readonly random: () => number;
  private readonly stats: Map<string, AggregatedEdgeStat>;

  constructor({ config, historical = {}, random = Math.random }: BanditPolicyDeps) {
    this.config = config;
    this.strategy = createStrategy(config.strategy, { linucbAlpha: config.linucbAlpha });
    this.random = random;
    this.stats = new Map(Object.entries(historical));
  }

  get objective(): BanditConfig["objective"] {
    return this.config.objective;
  }

  get strategyName(): string {
    return this.strategy.name;
  }

  get epsilon(): number {
    return this.config.epsilon;
  }

  get minSamples(): number {
    return this.config.minSamples;
  }

  getEdgeStats(source: BanditSourceNode, target: WorkflowNode): AggregatedEdgeStat | undefined {
    return this.stats.get(edgeKey(source, target));
  }

  getAllEdgeStats(): Record<string, AggregatedEdgeStat> {
    return Object.fromEntries(this.stats.entries());
  }

  /**
   * Chooses the next node from the current decision point. Arms are the
   * outgoing edges in the workflow graph; the strategy picks one using the
   * learned mean reward, applying the cold-start and exploration rules.
   */
  selectNextNode(context: BanditContext): BanditDecision {
    const arms: ArmEstimate[] = (WORKFLOW_GRAPH[context.currentNode] ?? []).map((target) => {
      const stat = this.stats.get(edgeKey(context.currentNode, target));
      return {
        target,
        samples: stat?.samples ?? 0,
        meanReward: stat?.avgReward ?? 0,
        cumulativeReward: stat?.cumulativeReward ?? 0,
      };
    });

    if (arms.length === 0) {
      throw new Error(`No outgoing edges from '${context.currentNode}' in the workflow graph.`);
    }

    const selection = this.strategy.select({ arms, context, config: this.config, random: this.random });
    const chosenStat = this.stats.get(edgeKey(context.currentNode, selection.target));

    const armEstimates: Record<string, ArmEstimate> = {};
    for (const arm of arms) {
      armEstimates[edgeKey(context.currentNode, arm.target)] = arm;
    }

    return {
      from: context.currentNode,
      to: selection.target,
      strategy: this.strategy.name,
      explored: selection.explored,
      reason: selection.reason,
      expectedUtility: this.estimateExpectedUtility(context.currentNode, selection.target, chosenStat, context),
      armEstimates,
    };
  }

  /**
   * Expected utility of an edge under the active objective, computed with
   * the README utility function over the aggregated historical stats. Live
   * constraints (remaining budget) tighten the cost weight.
   */
  estimateExpectedUtility(
    source: BanditSourceNode,
    target: WorkflowNode,
    stat: AggregatedEdgeStat | undefined,
    context: Pick<BanditContext, "objective" | "remainingBudgetUsd">,
  ): number {
    if (!stat || stat.samples === 0) return 0;
    const weights = resolveUtilityWeights({
      objective: context.objective,
      remainingBudgetUsd: context.remainingBudgetUsd,
    });
    return utilityScore({ edge: stat, weights });
  }

  /**
   * Learns from one traversed edge by folding its realised reward into the
   * in-memory statistics for this edge. Returns the reward that was applied
   * so callers can accumulate it for the run summary.
   */
  applyObservation(observation: EdgeObservation): number {
    const reward = computeEdgeReward(observation, this.config.weights);
    const key = edgeKey(observation.source, observation.target);
    const existing = this.stats.get(key);
    const samples = (existing?.samples ?? 0) + 1;
    const cumulativeReward = (existing?.cumulativeReward ?? 0) + reward;

    const updated: AggregatedEdgeStat = {
      source: observation.source,
      target: observation.target,
      avgQualityGain: ((existing?.avgQualityGain ?? 0) * (samples - 1) + observation.qualityGain) / samples,
      avgCostUsd: ((existing?.avgCostUsd ?? 0) * (samples - 1) + observation.costUsd) / samples,
      avgLatencyMs: ((existing?.avgLatencyMs ?? 0) * (samples - 1) + observation.latencyMs) / samples,
      successRate: ((existing?.successRate ?? 0) * (samples - 1) + (observation.success ? 1 : 0)) / samples,
      retryRisk: ((existing?.retryRisk ?? 0) * (samples - 1) + (observation.retried ? 1 : 0)) / samples,
      samples,
      cumulativeReward,
      avgReward: cumulativeReward / samples,
      lastUpdated: new Date().toISOString(),
    };

    this.stats.set(key, updated);

    // Stateful strategies (LinUCB) fold the realised reward into their own
    // per-arm regression model so they learn from the outcome of each move.
    this.strategy.learn?.(observation, reward);
    return reward;
  }
}
