import test from 'node:test';
import assert from 'node:assert/strict';
import { aggregateEdgeStatsFromRows } from '../src/database.ts';

function row(overrides = {}) {
  return {
    source_node: 'research',
    target_node: 'writer',
    objective: 'balanced',
    times_selected: 10,
    cumulative_reward: 50,
    avg_reward: 5,
    sum_quality_gain: 100,
    sum_cost_usd: 0.5,
    sum_latency_ms: 20000,
    success_count: 9,
    retry_count: 1,
    rejection_count: 0,
    last_updated: new Date('2026-08-15T00:00:00.000Z'),
    ...overrides,
  };
}

test('aggregates raw edge_stats rows into per-edge statistics', () => {
  const aggregated = aggregateEdgeStatsFromRows([
    row(),
    row({
      source_node: 'research',
      target_node: 'fallback/retry',
      times_selected: 2,
      cumulative_reward: -2,
      avg_reward: -1,
      sum_quality_gain: 0,
      sum_cost_usd: 0,
      sum_latency_ms: 1000,
      success_count: 1,
      retry_count: 2,
      rejection_count: 2,
    }),
  ]);

  const writer = aggregated['research->writer'];
  assert.ok(writer);
  assert.equal(writer.samples, 10);
  assert.equal(writer.avgQualityGain, 10);
  assert.equal(writer.avgCostUsd, 0.05);
  assert.equal(writer.avgLatencyMs, 2000);
  assert.equal(writer.successRate, 0.9);
  assert.equal(writer.retryRisk, 0.1);
  assert.equal(writer.avgReward, 5);
  assert.equal(writer.cumulativeReward, 50);

  const retry = aggregated['research->fallback/retry'];
  assert.ok(retry);
  assert.equal(retry.samples, 2);
  assert.equal(retry.retryRisk, 1);
  assert.equal(retry.avgReward, -1);
});

test('filters aggregation by objective', () => {
  const aggregated = aggregateEdgeStatsFromRows(
    [
      row(),
      row({
        source_node: 'start',
        target_node: 'research-lite',
        objective: 'speed',
        times_selected: 5,
        cumulative_reward: 25,
        avg_reward: 5,
        sum_quality_gain: 80,
        sum_cost_usd: 0.1,
        sum_latency_ms: 5000,
        success_count: 4,
        retry_count: 0,
        rejection_count: 0,
      }),
    ],
    'balanced',
  );

  assert.ok(aggregated['research->writer']);
  assert.ok(!aggregated['start->research-lite']);
});

test('skips rows with no recorded selections', () => {
  const aggregated = aggregateEdgeStatsFromRows([row({ times_selected: 0, sum_quality_gain: 0 })]);
  assert.deepEqual(aggregated, {});
});
