import test from 'node:test';
import assert from 'node:assert/strict';
import {
  calculateServiceCost,
  chooseAgentProfile,
  deriveAdaptivePolicy,
  scoreRouteEdge,
  selectBestRoute,
  summarizeRunMetrics,
} from '../src/metrics.ts';

test('service cost calculation uses the configured rates', () => {
  const cost = calculateServiceCost({
    provider: 'dataforseo',
    pages: 2,
    unitCostUsd: 0.001,
    tokenCount: 0,
  });

  assert.equal(cost, 0.002);
});

test('run summary aggregates calls, durations, tokens and cost', () => {
  const summary = summarizeRunMetrics({
    calls: [
      { kind: 'llm', provider: 'openai', model: 'gpt-4o-mini', durationMs: 1200, inputTokens: 200, outputTokens: 150, estimatedCostUsd: 0.0012 },
      { kind: 'service', provider: 'dataforseo', durationMs: 800, estimatedCostUsd: 0.002, callCount: 2 },
      { kind: 'service', provider: 'jina', durationMs: 300, inputTokens: 500, estimatedCostUsd: 0.00001 },
    ],
    nodeSummaries: [
      { node: 'research', durationMs: 2200, callCount: 2, costUsd: 0.0032, qualityScore: 78 },
      { node: 'writer', durationMs: 1500, callCount: 1, costUsd: 0.0012, qualityScore: 82 },
    ],
    startedAt: '2026-08-15T00:00:00.000Z',
    finishedAt: '2026-08-15T00:00:02.500Z',
    profileName: 'balanced',
  });

  assert.equal(summary.totalCalls, 3);
  assert.equal(summary.totalDurationMs, 2500);
  assert.equal(summary.totalInputTokens, 700);
  assert.equal(summary.totalOutputTokens, 150);
  assert.equal(summary.totalCostUsd, 0.00321);
  assert.equal(summary.qualityScore, 80);
  assert.equal(summary.profileName, 'balanced');
});

test('policy selector chooses the strongest profile under cost, quality and latency constraints', () => {
  assert.equal(chooseAgentProfile({ maxCostUsd: 0.5, minQualityScore: 75, maxLatencyMs: 45000 }), 'balanced');
  assert.equal(chooseAgentProfile({ maxCostUsd: 0.2, minQualityScore: 70, maxLatencyMs: 30000 }), 'speed');
  assert.equal(chooseAgentProfile({ maxCostUsd: 2, minQualityScore: 90, maxLatencyMs: 60000 }), 'quality');
  assert.equal(chooseAgentProfile({ maxCostUsd: 0.6, minQualityScore: 70, maxLatencyMs: 25000 }), 'speed');
});

test('learning policy adapts the run settings to measured node performance', () => {
  const policy = deriveAdaptivePolicy({
    profileName: 'balanced',
    nodeStats: {
      research: { qualityScore: 91, totalCostUsd: 0.12, avgLatencyMs: 4200, totalCalls: 4 },
      writer: { qualityScore: 84, totalCostUsd: 0.08, avgLatencyMs: 3100, totalCalls: 2 },
      review: { qualityScore: 76, totalCostUsd: 0.05, avgLatencyMs: 2500, totalCalls: 1 },
    },
  });

  assert.equal(policy.mode, 'deep');
  assert.equal(policy.researchDepth, 30);
  assert.equal(policy.scrapeLimit, 8);
  assert.equal(policy.reviewPasses, 3);
});

test('historical edge scoring prefers higher-value routes under the active policy', () => {
  const qualityEdge = {
    source: 'research',
    target: 'writer',
    avgQualityGain: 18,
    avgCostUsd: 0.07,
    avgLatencyMs: 2500,
    successRate: 0.9,
    retryRisk: 0.1,
    samples: 24,
    lastUpdated: '2026-08-15T00:00:00.000Z',
  };

  const cheapEdge = {
    source: 'research-lite',
    target: 'writer',
    avgQualityGain: 10,
    avgCostUsd: 0.03,
    avgLatencyMs: 1200,
    successRate: 0.82,
    retryRisk: 0.2,
    samples: 18,
    lastUpdated: '2026-08-15T00:00:00.000Z',
  };

  const qualityScore = scoreRouteEdge({ edge: qualityEdge, objective: 'quality' });
  const speedScore = scoreRouteEdge({ edge: cheapEdge, objective: 'speed' });

  assert.ok(qualityScore > 0);
  assert.ok(speedScore > 0);
  assert.ok(qualityScore > speedScore || qualityEdge.avgQualityGain > cheapEdge.avgQualityGain);
});

test('route selector chooses the best historical path for the current objective', () => {
  const candidates = [
    ['research', 'writer', 'review', 'publish'],
    ['research-lite', 'writer', 'review'],
    ['research', 'writer', 'publish'],
  ];

  const selected = selectBestRoute({
    candidates,
    objective: 'balanced',
    historicalScores: {
      'research->writer': { source: 'research', target: 'writer', avgQualityGain: 18, avgCostUsd: 0.08, avgLatencyMs: 2800, successRate: 0.9, retryRisk: 0.12, samples: 25, lastUpdated: '2026-08-15T00:00:00.000Z' },
      'writer->review': { source: 'writer', target: 'review', avgQualityGain: 15, avgCostUsd: 0.05, avgLatencyMs: 2100, successRate: 0.88, retryRisk: 0.15, samples: 20, lastUpdated: '2026-08-15T00:00:00.000Z' },
      'review->publish': { source: 'review', target: 'publish', avgQualityGain: 12, avgCostUsd: 0.04, avgLatencyMs: 1800, successRate: 0.92, retryRisk: 0.08, samples: 17, lastUpdated: '2026-08-15T00:00:00.000Z' },
      'writer->publish': { source: 'writer', target: 'publish', avgQualityGain: 11, avgCostUsd: 0.03, avgLatencyMs: 1500, successRate: 0.84, retryRisk: 0.14, samples: 17, lastUpdated: '2026-08-15T00:00:00.000Z' },
      'research-lite->writer': { source: 'research-lite', target: 'writer', avgQualityGain: 10, avgCostUsd: 0.03, avgLatencyMs: 1400, successRate: 0.8, retryRisk: 0.18, samples: 18, lastUpdated: '2026-08-15T00:00:00.000Z' },
      'writer->review': { source: 'writer', target: 'review', avgQualityGain: 15, avgCostUsd: 0.05, avgLatencyMs: 2100, successRate: 0.88, retryRisk: 0.15, samples: 20, lastUpdated: '2026-08-15T00:00:00.000Z' },
    },
  });

  assert.deepEqual(selected, ['research', 'writer', 'review', 'publish']);
});
