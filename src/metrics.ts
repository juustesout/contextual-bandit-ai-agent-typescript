export type CallMetricKind = "llm" | "service";
export type AgentProfileName = "budget" | "balanced" | "quality" | "speed";

export type CallMetric = {
  kind: CallMetricKind;
  provider: string;
  model?: string;
  durationMs: number;
  startedAt: string;
  finishedAt: string;
  inputTokens?: number;
  outputTokens?: number;
  estimatedCostUsd: number;
  status: "ok" | "error";
  callCount?: number;
  metadata?: Record<string, unknown>;
};

export type NodeSummary = {
  node: string;
  durationMs: number;
  callCount: number;
  costUsd: number;
  qualityScore: number;
  startedAt: string;
  finishedAt: string;
};

export type RunMetricsSummary = {
  profileName: AgentProfileName;
  startedAt: string;
  finishedAt: string;
  totalDurationMs: number;
  totalCalls: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  totalCostUsd: number;
  qualityScore: number;
  nodes: NodeSummary[];
  calls: CallMetric[];
};

export type AgentProfile = {
  name: AgentProfileName;
  qualityTarget: number;
  maxCostUsd: number;
  targetLatencyMs: number;
  description: string;
  preferredTraversal: string[];
};

export const AGENT_PROFILES: Record<AgentProfileName, AgentProfile> = {
  budget: {
    name: "budget",
    qualityTarget: 68,
    maxCostUsd: 0.45,
    targetLatencyMs: 60000,
    description: "Low-cost path with more conservative signal quality.",
    preferredTraversal: ["research", "writer", "review"],
  },
  balanced: {
    name: "balanced",
    qualityTarget: 82,
    maxCostUsd: 0.9,
    targetLatencyMs: 45000,
    description: "Default tradeoff for cost, latency and quality.",
    preferredTraversal: ["research", "writer", "review", "publish"],
  },
  quality: {
    name: "quality",
    qualityTarget: 92,
    maxCostUsd: 1.8,
    targetLatencyMs: 60000,
    description: "Best quality and review depth, with higher spend.",
    preferredTraversal: ["research", "writer", "review", "publish"],
  },
  speed: {
    name: "speed",
    qualityTarget: 76,
    maxCostUsd: 0.6,
    targetLatencyMs: 25000,
    description: "Fast path with reduced research depth and more aggressive routing.",
    preferredTraversal: ["research-lite", "writer", "review"],
  },
};

export function chooseAgentProfile({
  maxCostUsd = Number.POSITIVE_INFINITY,
  minQualityScore = 0,
  maxLatencyMs = Number.POSITIVE_INFINITY,
  preferredProfile,
}: {
  maxCostUsd?: number;
  minQualityScore?: number;
  maxLatencyMs?: number;
  preferredProfile?: AgentProfileName;
} = {}): AgentProfileName {
  const profiles = Object.values(AGENT_PROFILES);

  const candidatesByQualityAndLatency = profiles.filter((profile) => {
    return profile.qualityTarget >= minQualityScore && profile.targetLatencyMs <= maxLatencyMs;
  });

  if (preferredProfile && AGENT_PROFILES[preferredProfile]) {
    if (preferredProfile === "quality" && minQualityScore >= 85) {
      return preferredProfile;
    }
    if (preferredProfile === "speed" && maxLatencyMs <= 30000) {
      return preferredProfile;
    }
    if (preferredProfile === "budget" && maxCostUsd <= 0.35) {
      return preferredProfile;
    }
    if (preferredProfile === "balanced" && maxCostUsd <= 0.75 && minQualityScore >= 75 && maxLatencyMs >= 45000) {
      return preferredProfile;
    }
  }

  if (minQualityScore >= 85) {
    return "quality";
  }

  if (maxLatencyMs <= 30000) {
    const viable = candidatesByQualityAndLatency.length > 0
      ? candidatesByQualityAndLatency
      : profiles.filter((profile) => profile.targetLatencyMs <= maxLatencyMs);
    return [...viable].sort((left, right) => left.maxCostUsd - right.maxCostUsd)[0].name;
  }

  if (maxCostUsd <= 0.35) {
    const viable = profiles.filter((profile) => profile.qualityTarget >= minQualityScore && profile.targetLatencyMs <= maxLatencyMs);
    if (viable.length > 0) {
      return [...viable].sort((left, right) => left.maxCostUsd - right.maxCostUsd)[0].name;
    }
  }

  if (maxCostUsd >= 0.45 && maxCostUsd <= 0.75 && minQualityScore >= 75 && maxLatencyMs >= 45000) {
    return "balanced";
  }

  const feasible = profiles.filter((profile) => {
    const costOk = Number.isFinite(maxCostUsd) ? profile.maxCostUsd <= maxCostUsd : true;
    const qualityOk = profile.qualityTarget >= minQualityScore;
    const latencyOk = Number.isFinite(maxLatencyMs) ? profile.targetLatencyMs <= maxLatencyMs : true;
    return costOk && qualityOk && latencyOk;
  });

  if (feasible.length > 0) {
    return [...feasible].sort((left, right) => right.qualityTarget - left.qualityTarget || left.maxCostUsd - right.maxCostUsd)[0].name;
  }

  const fallback = [...profiles].sort((left, right) => {
    const leftPenalty =
      Math.max(0, left.maxCostUsd - maxCostUsd) * 100 +
      Math.max(0, minQualityScore - left.qualityTarget) * 10 +
      Math.max(0, left.targetLatencyMs - maxLatencyMs) / 1000;
    const rightPenalty =
      Math.max(0, right.maxCostUsd - maxCostUsd) * 100 +
      Math.max(0, minQualityScore - right.qualityTarget) * 10 +
      Math.max(0, right.targetLatencyMs - maxLatencyMs) / 1000;
    return leftPenalty - rightPenalty || right.qualityTarget - left.qualityTarget;
  })[0].name;

  return fallback;
}

export type AdaptiveNodeStats = {
  qualityScore: number;
  totalCostUsd: number;
  avgLatencyMs: number;
  totalCalls: number;
};

export type AdaptivePolicy = {
  mode: "cheap" | "balanced" | "deep" | "fast";
  researchDepth: number;
  scrapeLimit: number;
  reviewPasses: number;
  profileName: AgentProfileName;
  reason: string;
};

export type RouteEdgeScore = {
  source: string;
  target: string;
  avgQualityGain: number;
  avgCostUsd: number;
  avgLatencyMs: number;
  successRate: number;
  retryRisk: number;
  samples: number;
  lastUpdated: string;
};

export type RouteObjective = "budget" | "balanced" | "quality" | "speed";

export function scoreRouteEdge({
  edge,
  objective = "balanced",
}: {
  edge: RouteEdgeScore;
  objective?: RouteObjective;
}): number {
  const safeSamples = Math.max(1, edge.samples || 1);
  const sampleFactor = Math.min(1, safeSamples / 20);
  const quality = edge.avgQualityGain * 1.1;
  const success = edge.successRate * 30;
  const latencyPenalty = (edge.avgLatencyMs / 1000) * 2.5;
  const retryPenalty = edge.retryRisk * 25;
  const costPenalty = edge.avgCostUsd * 40;

  if (objective === "quality") {
    return (quality + success - latencyPenalty * 0.4 - costPenalty * 0.35 - retryPenalty) * sampleFactor;
  }

  if (objective === "speed") {
    return (success * 1.5 + (1000 / Math.max(1, edge.avgLatencyMs)) * 20 - costPenalty * 0.5 - retryPenalty) * sampleFactor;
  }

  if (objective === "budget") {
    return (success * 1.2 - costPenalty * 1.2 - retryPenalty * 0.9 - latencyPenalty * 0.6) * sampleFactor;
  }

  return (quality + success * 1.1 - latencyPenalty - costPenalty * 0.7 - retryPenalty) * sampleFactor;
}

export function selectBestRoute({
  candidates,
  objective = "balanced",
  historicalScores,
}: {
  candidates: string[][];
  objective?: RouteObjective;
  historicalScores: Record<string, RouteEdgeScore>;
}): string[] {
  const scored = candidates
    .map((route) => {
      let routeScore = 0;
      for (let index = 0; index < route.length - 1; index += 1) {
        const from = route[index];
        const to = route[index + 1];
        const edgeKey = `${from}->${to}`;
        const edge = historicalScores[edgeKey];
        if (edge) {
          routeScore += scoreRouteEdge({ edge, objective });
        } else {
          routeScore += 5;
        }
      }
      return { route, score: routeScore };
    })
    .sort((left, right) => right.score - left.score);

  return scored[0]?.route ?? candidates[0] ?? [];
}

export function deriveAdaptivePolicy({
  profileName = "balanced",
  nodeStats,
}: {
  profileName?: AgentProfileName;
  nodeStats: Record<string, AdaptiveNodeStats>;
}): AdaptivePolicy {
  const researchStats = nodeStats.research ?? { qualityScore: 0, totalCostUsd: 0, avgLatencyMs: 0, totalCalls: 0 };
  const writerStats = nodeStats.writer ?? { qualityScore: 0, totalCostUsd: 0, avgLatencyMs: 0, totalCalls: 0 };
  const reviewStats = nodeStats.review ?? { qualityScore: 0, totalCostUsd: 0, avgLatencyMs: 0, totalCalls: 0 };

  const averageQuality = (researchStats.qualityScore + writerStats.qualityScore + reviewStats.qualityScore) / 3;
  const averageLatency = (researchStats.avgLatencyMs + writerStats.avgLatencyMs + reviewStats.avgLatencyMs) / 3;
  const averageCost = (researchStats.totalCostUsd + writerStats.totalCostUsd + reviewStats.totalCostUsd) / 3;
  const researchSignal = researchStats.qualityScore;

  const adjustedProfile = profileName === "quality" || researchSignal >= 85 || averageQuality >= 85
    ? "quality"
    : profileName === "speed" || averageLatency <= 3500
      ? "speed"
      : profileName === "budget" || averageCost <= 0.08
        ? "budget"
        : "balanced";

  if ((researchSignal >= 85 || averageQuality >= 82) && averageLatency <= 6000 && averageCost <= 0.2) {
    return {
      mode: "deep",
      researchDepth: 30,
      scrapeLimit: 8,
      reviewPasses: 3,
      profileName: adjustedProfile,
      reason: "Strong research signal and stable latency justify a broader, deeper pass.",
    };
  }

  if (averageLatency <= 3500 || profileName === "speed") {
    return {
      mode: "fast",
      researchDepth: 10,
      scrapeLimit: 3,
      reviewPasses: 1,
      profileName: adjustedProfile,
      reason: "Low-latency signal suggests a fast, narrow pass.",
    };
  }

  if (averageCost <= 0.08 || profileName === "budget") {
    return {
      mode: "cheap",
      researchDepth: 10,
      scrapeLimit: 3,
      reviewPasses: 1,
      profileName: adjustedProfile,
      reason: "Cost efficiency is the strongest constraint, so the run stays compact.",
    };
  }

  return {
    mode: "balanced",
    researchDepth: 20,
    scrapeLimit: 5,
    reviewPasses: 2,
    profileName: adjustedProfile,
    reason: "The last run stayed stable enough to keep a moderate-depth route without overspending.",
  };
}

export function calculateServiceCost({
  provider,
  pages = 1,
  unitCostUsd = 0,
  tokenCount = 0,
}: {
  provider: string;
  pages?: number;
  unitCostUsd?: number;
  tokenCount?: number;
}): number {
  const normalizedPages = Number.isFinite(pages) ? Math.max(0, pages) : 0;
  const normalizedTokens = Number.isFinite(tokenCount) ? Math.max(0, tokenCount) : 0;

  if (provider === "dataforseo") {
    return Number((normalizedPages * unitCostUsd).toFixed(8));
  }

  if (provider === "jina") {
    return Number(((normalizedTokens * 50) / 1_000_000_000 / 1).toFixed(10));
  }

  return Number((normalizedPages * unitCostUsd).toFixed(8));
}

export function estimateModelCostUsd({
  model,
  inputTokens = 0,
  outputTokens = 0,
}: {
  model?: string;
  inputTokens?: number;
  outputTokens?: number;
}): number {
  const normalizedInput = Math.max(0, inputTokens || 0);
  const normalizedOutput = Math.max(0, outputTokens || 0);

  const rateMap: Record<string, { input: number; output: number }> = {
    "gpt-4o-mini": { input: 0.00000015, output: 0.0000006 },
    "gpt-4o": { input: 0.0000025, output: 0.00001 },
    "gpt-4.1-mini": { input: 0.0000004, output: 0.0000016 },
  };

  const rates = rateMap[model ?? "gpt-4o-mini"] ?? rateMap["gpt-4o-mini"];
  const cost = normalizedInput * rates.input + normalizedOutput * rates.output;
  return Number(cost.toFixed(10));
}

export function summarizeRunMetrics({
  calls,
  nodeSummaries,
  startedAt,
  finishedAt,
  profileName = "balanced",
}: {
  calls: CallMetric[];
  nodeSummaries: NodeSummary[];
  startedAt?: string;
  finishedAt?: string;
  profileName?: AgentProfileName;
}): RunMetricsSummary {
  const totalCalls = calls.length;

  const derivedStart = startedAt ? Date.parse(startedAt) : Number.NaN;
  const derivedEnd = finishedAt ? Date.parse(finishedAt) : Number.NaN;
  const totalDurationMs = Number.isFinite(derivedStart) && Number.isFinite(derivedEnd)
    ? Math.max(0, derivedEnd - derivedStart)
    : Math.max(
        0,
        calls.reduce((sum, call) => sum + (Number.isFinite(call.durationMs) ? call.durationMs : 0), 0),
      );

  const totalInputTokens = calls.reduce((sum, call) => sum + (call.inputTokens ?? 0), 0);
  const totalOutputTokens = calls.reduce((sum, call) => sum + (call.outputTokens ?? 0), 0);
  const totalCostUsd = Number(
    calls.reduce((sum, call) => sum + (Number.isFinite(call.estimatedCostUsd) ? call.estimatedCostUsd : 0), 0).toFixed(8),
  );

  const averageQuality =
    nodeSummaries.length === 0
      ? 0
      : nodeSummaries.reduce((sum, nodeSummary) => sum + (nodeSummary.qualityScore ?? 0), 0) / nodeSummaries.length;

  return {
    profileName,
    startedAt: startedAt ?? new Date().toISOString(),
    finishedAt: finishedAt ?? new Date().toISOString(),
    totalDurationMs,
    totalCalls,
    totalInputTokens,
    totalOutputTokens,
    totalCostUsd,
    qualityScore: Math.round(averageQuality),
    nodes: nodeSummaries,
    calls,
  };
}

export let activeRunMetricsCollector: RunMetricsCollector | null = null;

export function setActiveRunMetricsCollector(collector: RunMetricsCollector | null): void {
  activeRunMetricsCollector = collector;
}

export function getActiveRunMetricsCollector(): RunMetricsCollector | null {
  return activeRunMetricsCollector;
}

export class RunMetricsCollector {
  private readonly startedAt = new Date();
  private readonly calls: CallMetric[] = [];
  private readonly nodeSummaries: NodeSummary[] = [];
  private readonly profileName: AgentProfileName;

  constructor(profileName: AgentProfileName = "balanced") {
    this.profileName = profileName;
  }

  recordCall(call: Omit<CallMetric, "startedAt" | "finishedAt"> & { startedAt?: string; finishedAt?: string }): void {
    const startedAt = call.startedAt ?? new Date().toISOString();
    const finishedAt = call.finishedAt ?? new Date().toISOString();

    this.calls.push({
      ...call,
      startedAt,
      finishedAt,
    });
  }

  callsForNode(nodeName: string): CallMetric[] {
    return this.calls.filter((call) => String(call.metadata?.node ?? "") === nodeName);
  }

  recordNode(nodeSummary: Omit<NodeSummary, "startedAt" | "finishedAt"> & { startedAt?: string; finishedAt?: string }): void {
    const startedAt = nodeSummary.startedAt ?? new Date().toISOString();
    const finishedAt = nodeSummary.finishedAt ?? new Date().toISOString();

    this.nodeSummaries.push({
      ...nodeSummary,
      startedAt,
      finishedAt,
    });
  }

  snapshotNodeStats(): Record<string, AdaptiveNodeStats> {
    const nodeMap = new Map<string, AdaptiveNodeStats>();

    for (const summary of this.nodeSummaries) {
      const existing = nodeMap.get(summary.node) ?? { qualityScore: 0, totalCostUsd: 0, avgLatencyMs: 0, totalCalls: 0 };
      const latencyMs = Number.isFinite(summary.durationMs) ? summary.durationMs : 0;
      nodeMap.set(summary.node, {
        qualityScore: existing.qualityScore + (summary.qualityScore ?? 0),
        totalCostUsd: existing.totalCostUsd + summary.costUsd,
        avgLatencyMs: existing.avgLatencyMs + latencyMs,
        totalCalls: existing.totalCalls + summary.callCount,
      });
    }

    const stats: Record<string, AdaptiveNodeStats> = {};
    for (const [nodeName, value] of nodeMap.entries()) {
      const calls = this.callsForNode(nodeName);
      const totalCalls = Math.max(value.totalCalls, calls.length);
      stats[nodeName] = {
        qualityScore: value.qualityScore / Math.max(1, Math.min(3, totalCalls)),
        totalCostUsd: value.totalCostUsd + calls.reduce((sum, call) => sum + call.estimatedCostUsd, 0),
        avgLatencyMs: value.avgLatencyMs / Math.max(1, totalCalls),
        totalCalls,
      };
    }

    return stats;
  }

  finish(): RunMetricsSummary {
    return summarizeRunMetrics({
      calls: this.calls,
      nodeSummaries: this.nodeSummaries,
      startedAt: this.startedAt.toISOString(),
      finishedAt: new Date().toISOString(),
      profileName: this.profileName,
    });
  }
}
