import type { AdaptiveNodeStats, AgentProfileName } from "../metrics.ts";

export const START_NODE = "start";

export type WorkflowNode = "research" | "research-lite" | "writer" | "review" | "publish" | "fallback/retry";
export type BanditSourceNode = WorkflowNode | typeof START_NODE;
export type BanditObjective = AgentProfileName;
export type BanditStrategyName = "epsilon-greedy" | "ucb1" | "linucb";

/**
 * A single traversed edge within one run, derived from the existing
 * RunMetricsCollector so the bandit reuses measured data instead of
 * building a parallel metrics system.
 */
export type EdgeObservation = {
  source: BanditSourceNode;
  target: WorkflowNode;
  qualityGain: number;
  costUsd: number;
  latencyMs: number;
  success: boolean;
  retried: boolean;
  rejected: boolean;
};

export type BanditContext = {
  topic: string;
  objective: BanditObjective;
  currentNode: BanditSourceNode;
  nodeStats: Record<string, AdaptiveNodeStats>;
  remainingBudgetUsd?: number;
  elapsedMs?: number;
};

export type ArmEstimate = {
  target: WorkflowNode;
  samples: number;
  meanReward: number;
  cumulativeReward: number;
};

export type BanditDecision = {
  from: BanditSourceNode;
  to: WorkflowNode;
  strategy: BanditStrategyName;
  explored: boolean;
  reason: string;
  expectedUtility: number;
  armEstimates: Record<string, ArmEstimate>;
};

export type UtilityWeights = {
  alpha: number;
  beta: number;
  gamma: number;
  delta: number;
};

/**
 * Aggregated historical performance for one directed edge, derived from
 * the `edge_stats` table. Superset of metrics.RouteEdgeScore with the
 * raw cumulative/average reward the bandit learns from.
 */
export type AggregatedEdgeStat = {
  source: BanditSourceNode;
  target: WorkflowNode;
  avgQualityGain: number;
  avgCostUsd: number;
  avgLatencyMs: number;
  successRate: number;
  retryRisk: number;
  samples: number;
  cumulativeReward: number;
  avgReward: number;
  lastUpdated: string;
};

export type BanditConfig = {
  objective: BanditObjective;
  strategy: BanditStrategyName;
  epsilon: number;
  minSamples: number;
  weights: UtilityWeights;
  /**
   * Exploration strength of the LinUCB strategy: the UCB bonus is
   * alpha * sqrt(xᵀA⁻¹x). Higher values probe uncertain arms more.
   */
  linucbAlpha: number;
};

/**
 * The candidate routes from every node in the workflow graph. The entry
 * decision is modelled with a virtual `start` node so the first edge is
 * scored exactly like every other edge.
 */
export const WORKFLOW_GRAPH: Record<BanditSourceNode, WorkflowNode[]> = {
  start: ["research", "research-lite"],
  research: ["writer", "fallback/retry"],
  "research-lite": ["writer"],
  writer: ["review"],
  review: ["publish", "fallback/retry"],
  publish: [],
  "fallback/retry": ["writer"],
};
