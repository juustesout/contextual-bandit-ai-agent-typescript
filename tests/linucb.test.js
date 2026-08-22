import test from 'node:test';
import assert from 'node:assert/strict';
import { BanditPolicy } from '../src/bandit/bandit.ts';
import { resolveBanditConfig } from '../src/bandit/config.ts';
import {
  buildContextVector,
  computeLinUcbScore,
  CONTEXT_DIMENSION,
  FEATURE_NAMES,
  invertMatrix,
  LinUcbStrategy,
} from '../src/bandit/linucb.ts';
import { createStrategy } from '../src/bandit/strategies.ts';

function lcg(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function baseContext(overrides = {}) {
  return { topic: 'test topic', objective: 'balanced', currentNode: 'research', nodeStats: {}, ...overrides };
}

function arms() {
  return [
    { target: 'writer', samples: 0, meanReward: 0, cumulativeReward: 0 },
    { target: 'fallback/retry', samples: 0, meanReward: 0, cumulativeReward: 0 },
  ];
}

function writerObservation(overrides = {}) {
  return {
    source: 'research',
    target: 'writer',
    qualityGain: 10,
    costUsd: 0,
    latencyMs: 0,
    success: true,
    retried: false,
    rejected: false,
    ...overrides,
  };
}

function fallbackObservation(overrides = {}) {
  return {
    source: 'research',
    target: 'fallback/retry',
    qualityGain: 0,
    costUsd: 0,
    latencyMs: 0,
    success: false,
    retried: true,
    rejected: false,
    ...overrides,
  };
}

function identity(size) {
  return Array.from({ length: size }, (_, row) => Array.from({ length: size }, (_, col) => (row === col ? 1 : 0)));
}

function zeros(size) {
  return new Array(size).fill(0);
}

function dot(left, right) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

test('buildContextVector produces a fixed-size, bounded feature vector', () => {
  const vector = buildContextVector({
    ...baseContext({ objective: 'quality', remainingBudgetUsd: 0.09, elapsedMs: 60_000 }),
  });

  assert.equal(vector.length, CONTEXT_DIMENSION);
  assert.equal(vector.length, FEATURE_NAMES.length);

  // constant bias term
  assert.equal(vector[0], 1);
  // objective one-hot
  assert.equal(vector[3], 1); // quality
  assert.equal(vector[1], 0); // budget
  assert.equal(vector[2], 0); // balanced
  assert.equal(vector[4], 0); // speed
  // budget pressure: 0.09 / 0.9 -> 0.1, pressure = 1 - 0.1 = 0.9
  assert.ok(Math.abs(vector[5] - 0.9) < 1e-9);
  // elapsed fraction: 60s of a 120s timeout
  assert.ok(Math.abs(vector[6] - 0.5) < 1e-9);

  const withStats = buildContextVector(
    baseContext({
      nodeStats: { writer: { qualityScore: 80, totalCostUsd: 0.25, avgLatencyMs: 30_000, totalCalls: 2 } },
    }),
  );
  assert.ok(Math.abs(withStats[7] - 0.8) < 1e-9); // 80 / 100
  assert.ok(Math.abs(withStats[8] - 0.5) < 1e-9); // 0.25 / 0.5
  assert.ok(Math.abs(withStats[9] - 0.25) < 1e-9); // 30_000 / 120_000
});

test('invertMatrix inverts a known matrix', () => {
  const A = [
    [2, 1],
    [1, 3],
  ];
  const inverse = invertMatrix(A);
  assert.ok(inverse);

  // A * A⁻¹ should be the identity
  const product = A.map((row) => row.map((_, col) => row.reduce((sum, value, k) => sum + value * inverse[k][col], 0)));
  for (let row = 0; row < 2; row += 1) {
    for (let col = 0; col < 2; col += 1) {
      const expected = row === col ? 1 : 0;
      assert.ok(Math.abs(product[row][col] - expected) < 1e-9);
    }
  }
});

test('fresh arms score alpha * ||x|| (pure exploration, no learned mean)', () => {
  const x = buildContextVector(baseContext());
  const { mean, bonus, score } = computeLinUcbScore(zeros(CONTEXT_DIMENSION), identity(CONTEXT_DIMENSION), x, 1);

  assert.equal(mean, 0);
  const norm = Math.sqrt(dot(x, x));
  assert.ok(Math.abs(bonus - norm) < 1e-9);
  assert.ok(Math.abs(score - norm) < 1e-9);
});

test('LinUCB cold start probes every outgoing arm', () => {
  const config = resolveBanditConfig({ strategy: 'linucb', minSamples: 5 });
  const policy = new BanditPolicy({ config, random: lcg(21) });
  const context = baseContext();

  const picks = { writer: 0, 'fallback/retry': 0 };
  const decisions = [];
  // The cold phase runs while every arm is still below minSamples; with two
  // arms the first five picks are guaranteed to be cold-start exploration
  // (no arm can have reached 5 samples before the 6th pick).
  for (let i = 0; i < 10; i += 1) {
    const decision = policy.selectNextNode(context);
    decisions.push(decision);
    picks[decision.to] += 1;
    policy.applyObservation(decision.to === 'writer' ? writerObservation() : fallbackObservation());
  }

  assert.equal(decisions[0].strategy, 'linucb');
  assert.ok(decisions.slice(0, 5).every((decision) => decision.explored === true), 'cold-start decisions should be flagged as exploration');
  assert.ok(picks.writer > 0 && picks['fallback/retry'] > 0, `both arms should be probed during cold start, got ${JSON.stringify(picks)}`);
});

test('LinUCB converges towards the best arm over many iterations', () => {
  const config = resolveBanditConfig({ strategy: 'linucb', minSamples: 5, linucbAlpha: 1 });
  const policy = new BanditPolicy({ config, random: lcg(42) });
  const context = baseContext();

  const iterations = 1000;
  let writerPicks = 0;
  for (let i = 0; i < iterations; i += 1) {
    const decision = policy.selectNextNode(context);
    if (decision.to === 'writer') writerPicks += 1;
    policy.applyObservation(decision.to === 'writer' ? writerObservation() : fallbackObservation());
  }

  const share = writerPicks / iterations;
  assert.ok(share > 0.9, `expected LinUCB to dominate, got ${share}`);
});

test('LinUCB learns through BanditPolicy applyObservation', () => {
  const strategy = new LinUcbStrategy(0.1);
  const config = resolveBanditConfig({ strategy: 'linucb', minSamples: 0 });
  const context = baseContext({ objective: 'quality' });

  const selection = strategy.select({ arms: arms(), context, config });
  assert.equal(selection.target, 'writer'); // deterministic tie-break: first arm
  strategy.learn(writerObservation({ qualityGain: 50 }), 1.0);

  const state = strategy.stateForArm('research->writer');
  assert.ok(state, 'arm state should exist after learning');
  assert.equal(state.samples, 1);
  assert.ok(state.theta.some((value) => Math.abs(value) > 1e-9), 'theta should no longer be zero after learning');
});

test('learn() skips edges that were never selected', () => {
  const strategy = new LinUcbStrategy(1);
  // No prior select() for this edge: learn must be a safe no-op.
  strategy.learn(writerObservation(), 0.5);
  assert.equal(strategy.stateForArm('research->writer'), undefined);
});

test('a learned LinUCB model discriminates between contexts', () => {
  const strategy = new LinUcbStrategy(0.1);
  const config = resolveBanditConfig({ strategy: 'linucb', minSamples: 0 });
  const qualityContext = baseContext({ objective: 'quality' });

  // Learn a strong quality preference on the writer arm under the quality objective.
  for (let i = 0; i < 10; i += 1) {
    const selection = strategy.select({ arms: [arms()[0]], context: qualityContext, config });
    assert.equal(selection.target, 'writer');
    strategy.learn(writerObservation({ qualityGain: 80 }), 1.44);
  }

  const state = strategy.stateForArm('research->writer');
  assert.ok(state);

  const xQuality = buildContextVector(qualityContext);
  const xSpeed = buildContextVector(baseContext({ objective: 'speed' }));
  const underQuality = computeLinUcbScore(state.theta, state.aInverse, xQuality, 0.1);
  const underSpeed = computeLinUcbScore(state.theta, state.aInverse, xSpeed, 0.1);

  assert.ok(underQuality.mean > underSpeed.mean, 'quality-trained model should prefer the quality context');
  assert.ok(underQuality.score > underSpeed.score);
});

test('two-arm decisions flip with the context once each arm has its own model', () => {
  const strategy = new LinUcbStrategy(0.1);
  const config = resolveBanditConfig({ strategy: 'linucb', minSamples: 0 });
  const qualityContext = baseContext({ objective: 'quality' });
  const speedContext = baseContext({ objective: 'speed' });

  // Seed the writer arm with high rewards under the quality objective.
  for (let i = 0; i < 10; i += 1) {
    strategy.select({ arms: [arms()[0]], context: qualityContext, config });
    strategy.learn(writerObservation({ qualityGain: 80 }), 1.44);
  }
  // Seed the fallback arm with high rewards under the speed objective.
  for (let i = 0; i < 10; i += 1) {
    strategy.select({ arms: [arms()[1]], context: speedContext, config });
    strategy.learn(fallbackObservation({ success: true, retried: false }), 1.2);
  }

  const underQuality = strategy.select({ arms: arms(), context: qualityContext, config });
  const underSpeed = strategy.select({ arms: arms(), context: speedContext, config });

  assert.equal(underQuality.target, 'writer', 'quality context should prefer the quality-trained arm');
  assert.equal(underSpeed.target, 'fallback/retry', 'speed context should prefer the speed-trained arm');
});

test('createStrategy registers linucb and passes the exploration alpha', () => {
  const strategy = createStrategy('linucb', { linucbAlpha: 2.5 });
  assert.equal(strategy.name, 'linucb');
  assert.ok(strategy instanceof LinUcbStrategy);

  assert.throws(() => createStrategy('thompson-sampling'), /Unknown bandit strategy/);
});

test('linucbAlpha defaults to 1 and can be tuned', () => {
  const config = resolveBanditConfig({ strategy: 'linucb' });
  assert.equal(config.linucbAlpha, 1);

  const tuned = resolveBanditConfig({ strategy: 'linucb', linucbAlpha: 2.5 });
  assert.equal(tuned.linucbAlpha, 2.5);

  // non-negative guard
  const clamped = resolveBanditConfig({ strategy: 'linucb', linucbAlpha: -3 });
  assert.equal(clamped.linucbAlpha, 0);
});

test('linucbAlpha is read from the environment', () => {
  process.env.BANDIT_LINUCB_ALPHA = '3';
  try {
    const config = resolveBanditConfig({ strategy: 'linucb' });
    assert.equal(config.linucbAlpha, 3);
  } finally {
    delete process.env.BANDIT_LINUCB_ALPHA;
  }
});
