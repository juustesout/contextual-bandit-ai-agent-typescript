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

  // Normalised: Qₙₒᵣₘ=20/100=0.2, Cₙₒᵣₘ=0.05/0.05=1, Lₙₒᵣₘ=2000/120000=0.0167
  // utility = 1*0.2 - 0.7*1 - 1*0.0167 - 1*0.1 + 1*0.9 = 0.2833
  const score = utilityScore({ edge, weights });
  assert.ok(Math.abs(score - 0.2833333333333333) < 1e-9);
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

  // Normalised: Qₙₒᵣₘ=5/100=0.05, Cₙₒᵣₘ=0.04/0.05=0.8, Lₙₒᵣₘ=1500/120000=0.0125
  // reward = 1*0.05 - 0.7*0.8 - 1*0.0125 - 1*0 + 1*1 = 0.4775
  const reward = computeEdgeReward(observation, weights);
  assert.ok(Math.abs(reward - 0.4775) < 1e-9);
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
