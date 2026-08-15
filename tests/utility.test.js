import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_UTILITY_WEIGHTS,
  computeEdgeReward,
  resolveUtilityWeights,
  utilityScore,
} from '../src/bandit/utility.ts';

test('utility function scores an edge with known inputs and weights', () => {
  const edge = {
    source: 'research',
    target: 'writer',
    avgQualityGain: 20,
    avgCostUsd: 0.05,
    avgLatencyMs: 2000,
    successRate: 0.9,
    retryRisk: 0.1,
    samples: 10,
    lastUpdated: '2026-08-15T00:00:00.000Z',
  };
  const weights = { alpha: 0.7, beta: 1, gamma: 1, delta: 1 };

  // utility = 20 - 0.7 * 0.05 - 1 * (2000/1000) - 1 * 0.1 + 1 * 0.9 = 18.765
  const score = utilityScore({ edge, weights });
  assert.ok(Math.abs(score - 18.765) < 1e-9);
});

test('utility function isolates the weight of each objective', () => {
  const edge = {
    source: 'writer',
    target: 'review',
    avgQualityGain: 10,
    avgCostUsd: 0.1,
    avgLatencyMs: 5000,
    successRate: 0.8,
    retryRisk: 0.3,
    samples: 8,
    lastUpdated: '2026-08-15T00:00:00.000Z',
  };

  const budget = utilityScore({ edge, weights: DEFAULT_UTILITY_WEIGHTS.budget });
  const quality = utilityScore({ edge, weights: DEFAULT_UTILITY_WEIGHTS.quality });

  // quality objective tolerates cost and latency far more than budget does.
  assert.ok(quality > budget);
  assert.ok(DEFAULT_UTILITY_WEIGHTS.budget.alpha > DEFAULT_UTILITY_WEIGHTS.quality.alpha);
});

test('realised edge reward matches the utility formula for a single observation', () => {
  const weights = { alpha: 0.7, beta: 1, gamma: 1, delta: 1 };
  const observation = {
    source: 'writer',
    target: 'review',
    qualityGain: 5,
    costUsd: 0.04,
    latencyMs: 1500,
    success: true,
    retried: false,
    rejected: false,
  };

  // reward = 5 - 0.7 * 0.04 - 1 * 1.5 - 1 * 0 + 1 * 1 = 4.472
  const reward = computeEdgeReward(observation, weights);
  assert.ok(Math.abs(reward - 4.472) < 1e-9);
});

test('failed retried edges produce a low reward', () => {
  const weights = { alpha: 0.7, beta: 1, gamma: 1, delta: 1 };
  const observation = {
    source: 'review',
    target: 'fallback/retry',
    qualityGain: 0,
    costUsd: 0,
    latencyMs: 0,
    success: false,
    retried: true,
    rejected: true,
  };

  // reward = 0 - 0 - 0 - 1 * 1 + 1 * 0 = -1
  const reward = computeEdgeReward(observation, weights);
  assert.ok(Math.abs(reward + 1) < 1e-9);
});

test('a nearly exhausted budget tightens the cost weight', () => {
  const normal = resolveUtilityWeights({ objective: 'balanced' });
  const tight = resolveUtilityWeights({ objective: 'balanced', remainingBudgetUsd: 0.05 });
  assert.ok(tight.alpha > normal.alpha);
});
