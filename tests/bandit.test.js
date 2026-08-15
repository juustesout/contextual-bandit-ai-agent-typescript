import test from 'node:test';
import assert from 'node:assert/strict';
import { BanditPolicy } from '../src/bandit/bandit.ts';
import { resolveBanditConfig } from '../src/bandit/config.ts';

function lcg(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function writerObservation() {
  return {
    source: 'research',
    target: 'writer',
    qualityGain: 10,
    costUsd: 0,
    latencyMs: 0,
    success: true,
    retried: false,
    rejected: false,
  };
}

function fallbackObservation() {
  return {
    source: 'research',
    target: 'fallback/retry',
    qualityGain: 0,
    costUsd: 0,
    latencyMs: 0,
    success: false,
    retried: true,
    rejected: false,
  };
}

function context() {
  return { topic: 'test topic', objective: 'balanced', currentNode: 'research', nodeStats: {} };
}

test('cold start explores every candidate arm', () => {
  const config = resolveBanditConfig({ strategy: 'epsilon-greedy', epsilon: 0.1, minSamples: 5 });
  // random() always returns 0.9 (well above epsilon): without the cold-start
  // rule this would exploit; with it the fully-unknown node must explore.
  const policy = new BanditPolicy({ config, random: () => 0.9 });

  const decision = policy.selectNextNode(context());
  assert.equal(decision.explored, true);
  assert.ok(['writer', 'fallback/retry'].includes(decision.to));
  assert.equal(decision.strategy, 'epsilon-greedy');
  assert.equal(decision.expectedUtility, 0);
  assert.ok(Object.keys(decision.armEstimates).length === 2);
});

test('exploitation picks the arm with the highest mean reward once warmed up', () => {
  const config = resolveBanditConfig({ strategy: 'epsilon-greedy', epsilon: 0.1, minSamples: 5 });
  const historical = {
    'research->writer': {
      source: 'research', target: 'writer', avgQualityGain: 10, avgCostUsd: 0, avgLatencyMs: 0,
      successRate: 1, retryRisk: 0, samples: 10, cumulativeReward: 110, avgReward: 11,
      lastUpdated: '2026-08-15T00:00:00.000Z',
    },
    'research->fallback/retry': {
      source: 'research', target: 'fallback/retry', avgQualityGain: 0, avgCostUsd: 0, avgLatencyMs: 0,
      successRate: 0, retryRisk: 1, samples: 10, cumulativeReward: -10, avgReward: -1,
      lastUpdated: '2026-08-15T00:00:00.000Z',
    },
  };
  const policy = new BanditPolicy({ config, historical, random: () => 0.9 });

  const decision = policy.selectNextNode(context());
  assert.equal(decision.to, 'writer');
  assert.equal(decision.explored, false);
  assert.ok(decision.expectedUtility > 0);
});

test('epsilon-greedy converges towards the best arm over many iterations', () => {
  const config = resolveBanditConfig({ strategy: 'epsilon-greedy', epsilon: 0.1, minSamples: 5 });
  const policy = new BanditPolicy({ config, random: lcg(42) });

  const iterations = 1000;
  let writerPicks = 0;
  for (let i = 0; i < iterations; i += 1) {
    const decision = policy.selectNextNode(context());
    if (decision.to === 'writer') writerPicks += 1;
    policy.applyObservation(decision.to === 'writer' ? writerObservation() : fallbackObservation());
  }

  const share = writerPicks / iterations;
  assert.ok(share > 0.85, `expected writer to dominate, got ${share}`);
});

test('UCB1 converges towards the best arm over many iterations', () => {
  const config = resolveBanditConfig({ strategy: 'ucb1', minSamples: 5 });
  const policy = new BanditPolicy({ config, random: lcg(7) });

  const iterations = 1000;
  let writerPicks = 0;
  for (let i = 0; i < iterations; i += 1) {
    const decision = policy.selectNextNode(context());
    if (decision.to === 'writer') writerPicks += 1;
    policy.applyObservation(decision.to === 'writer' ? writerObservation() : fallbackObservation());
  }

  const share = writerPicks / iterations;
  assert.ok(share > 0.9, `expected UCB1 to dominate, got ${share}`);
});

test('unknown edges stay visible under the configured exploration ratio', () => {
  const config = resolveBanditConfig({ strategy: 'epsilon-greedy', epsilon: 0.5, minSamples: 1 });
  const historical = {
    'research->writer': {
      source: 'research', target: 'writer', avgQualityGain: 10, avgCostUsd: 0, avgLatencyMs: 0,
      successRate: 1, retryRisk: 0, samples: 20, cumulativeReward: 220, avgReward: 11,
      lastUpdated: '2026-08-15T00:00:00.000Z',
    },
    'research->fallback/retry': {
      source: 'research', target: 'fallback/retry', avgQualityGain: 0, avgCostUsd: 0, avgLatencyMs: 0,
      successRate: 0, retryRisk: 1, samples: 1, cumulativeReward: -1, avgReward: -1,
      lastUpdated: '2026-08-15T00:00:00.000Z',
    },
  };
  // random() always returns 0 (always explore) so the low-quality arm is still probed.
  const policy = new BanditPolicy({ config, historical, random: () => 0 });

  const decision = policy.selectNextNode(context());
  assert.equal(decision.explored, true);
});
