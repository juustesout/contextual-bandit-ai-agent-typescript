import type { BanditContext, EdgeObservation, WorkflowNode } from "./types.ts";
import type { BanditStrategy, StrategySelection, StrategySelectionParams } from "./strategies.ts";

/**
 * LinUCB (Li et al., 2010) — a linear contextual bandit.
 *
 * Unlike epsilon-greedy and UCB1, which only use the per-arm mean reward,
 * LinUCB learns a weight vector θ_a per arm over a shared context feature
 * vector x (objective, live budget/latency pressure, interim node stats).
 * Each arm keeps a ridge-regularised design matrix
 *
 *   A_a = I + Σ x xᵀ      b_a = Σ reward · x
 *
 * and is scored with the optimistic estimate
 *
 *   score_a(x) = xᵀθ_a + α·√(xᵀA_a⁻¹x)      where θ_a = A_a⁻¹b_a
 *
 * The first term exploits what the arm has learned about this context, the
 * second term is the width of the confidence ellipsoid and drives principled
 * exploration: arms (or contexts) with little data are tried automatically.
 */
export const DEFAULT_LINUCB_ALPHA = 1;
export const RIDGE_LAMBDA = 1;

/** Human-readable name of every entry of the context feature vector. */
export const FEATURE_NAMES = [
  "bias",
  "objective.budget",
  "objective.balanced",
  "objective.quality",
  "objective.speed",
  "budget_pressure",
  "elapsed_fraction",
  "avg_node_quality",
  "avg_node_cost",
  "avg_node_latency",
] as const;

export const CONTEXT_DIMENSION = FEATURE_NAMES.length;

function clamp01(value: number): number {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
}

/**
 * Builds the fixed-size context feature vector for a decision point. Every
 * value lives in [0, 1] (plus a constant bias term) so the ridge-regularised
 * linear model stays numerically stable and the weights are comparable.
 */
export function buildContextVector(context: BanditContext): number[] {
  const remainingBudgetUsd = Number.isFinite(context.remainingBudgetUsd) ? context.remainingBudgetUsd : undefined;
  const elapsedMs = Number.isFinite(context.elapsedMs) ? context.elapsedMs : undefined;

  const nodeStats = Object.values(context.nodeStats ?? {});
  const avgQuality =
    nodeStats.length === 0
      ? 0
      : nodeStats.reduce((sum, stats) => sum + clamp01((stats.qualityScore ?? 0) / 100), 0) / nodeStats.length;
  const avgCost =
    nodeStats.length === 0
      ? 0
      : nodeStats.reduce((sum, stats) => sum + clamp01((stats.totalCostUsd ?? 0) / 0.5), 0) / nodeStats.length;
  const avgLatency =
    nodeStats.length === 0
      ? 0
      : nodeStats.reduce((sum, stats) => sum + clamp01((stats.avgLatencyMs ?? 0) / 120_000), 0) / nodeStats.length;

  return [
    1,
    context.objective === "budget" ? 1 : 0,
    context.objective === "balanced" ? 1 : 0,
    context.objective === "quality" ? 1 : 0,
    context.objective === "speed" ? 1 : 0,
    remainingBudgetUsd === undefined ? 0 : 1 - clamp01(remainingBudgetUsd / 0.9),
    elapsedMs === undefined ? 0 : clamp01(elapsedMs / 120_000),
    avgQuality,
    avgCost,
    avgLatency,
  ];
}

function vecDot(left: number[], right: number[]): number {
  let sum = 0;
  for (let index = 0; index < left.length; index += 1) {
    sum += left[index] * right[index];
  }
  return sum;
}

function identityMatrix(size: number): number[][] {
  return Array.from({ length: size }, (_, row) => Array.from({ length: size }, (_, col) => (row === col ? 1 : 0)));
}

function outerProduct(vector: number[]): number[][] {
  const size = vector.length;
  const result: number[][] = Array.from({ length: size }, () => new Array<number>(size).fill(0));
  for (let row = 0; row < size; row += 1) {
    for (let col = 0; col < size; col += 1) {
      result[row][col] = vector[row] * vector[col];
    }
  }
  return result;
}

function matVecMul(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => vecDot(row, vector));
}

/**
 * Gauss-Jordan matrix inversion. Returns null when the matrix is singular;
 * in LinUCB the ridge prior (identity) keeps A strictly positive definite,
 * so this should not happen in practice.
 */
export function invertMatrix(matrix: number[][]): number[][] | null {
  const size = matrix.length;
  const identity = identityMatrix(size);
  const augmented = matrix.map((row, rowIndex) => [...row, ...identity[rowIndex]]);

  for (let col = 0; col < size; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < size; row += 1) {
      if (Math.abs(augmented[row][col]) > Math.abs(augmented[pivot][col])) pivot = row;
    }
    if (Math.abs(augmented[pivot][col]) < 1e-12) return null;

    [augmented[col], augmented[pivot]] = [augmented[pivot], augmented[col]];

    const pivotValue = augmented[col][col];
    for (let colIndex = 0; colIndex < 2 * size; colIndex += 1) {
      augmented[col][colIndex] /= pivotValue;
    }

    for (let row = 0; row < size; row += 1) {
      if (row === col) continue;
      const factor = augmented[row][col];
      for (let colIndex = 0; colIndex < 2 * size; colIndex += 1) {
        augmented[row][colIndex] -= factor * augmented[col][colIndex];
      }
    }
  }

  return augmented.map((row) => row.slice(size));
}

export type LinUcbScore = {
  mean: number;
  bonus: number;
  score: number;
};

/**
 * Pure LinUCB scoring: exploit term xᵀθ plus the exploration bonus
 * alpha * sqrt(xᵀA⁻¹x). Exported separately so the formula is unit-testable.
 */
export function computeLinUcbScore(theta: number[], aInverse: number[][], x: number[], alpha: number): LinUcbScore {
  const mean = vecDot(theta, x);
  const variance = vecDot(x, matVecMul(aInverse, x));
  const bonus = alpha * Math.sqrt(Math.max(0, variance));
  return { mean, bonus, score: mean + bonus };
}

type ArmState = {
  samples: number;
  A: number[][];
  b: number[];
  AInv: number[][] | null;
  theta: number[];
};

/**
 * LinUCB strategy. It keeps per-arm regression state and pairs every
 * selection with the context vector used at that moment; `learn()` folds a
 * realised reward into A_a/b_a so the model improves over the run.
 *
 * Cold start follows the same convention as the other strategies: while every
 * outgoing arm is still below `minSamples` the bandit probes uniformly, which
 * guarantees unknown routes are never starved of data.
 */
export class LinUcbStrategy implements BanditStrategy {
  readonly name = "linucb" as const;

  private readonly alpha: number;
  private readonly states = new Map<string, ArmState>();
  private readonly pendingContext = new Map<string, number[][]>();

  constructor(alpha: number = DEFAULT_LINUCB_ALPHA) {
    this.alpha = Math.max(0, alpha);
  }

  private key(source: string, target: string): string {
    return `${source}->${target}`;
  }

  private stateFor(key: string): ArmState {
    let state = this.states.get(key);
    if (!state) {
      const dimension = CONTEXT_DIMENSION;
      state = {
        samples: 0,
        // Ridge prior: A starts as RIDGE_LAMBDA * I so A is always invertible.
        A: identityMatrix(dimension),
        b: new Array<number>(dimension).fill(0),
        AInv: null,
        theta: new Array<number>(dimension).fill(0),
      };
      this.states.set(key, state);
    }
    return state;
  }

  private currentTheta(state: ArmState): number[] {
    if (state.AInv === null) {
      state.AInv = invertMatrix(state.A);
    }
    state.theta = state.AInv ? matVecMul(state.AInv, state.b) : state.theta;
    return state.theta;
  }

  select({ arms, context, config, random = Math.random }: StrategySelectionParams): StrategySelection {
    if (arms.length === 0) {
      throw new Error("No outgoing arms available for the current node.");
    }

    const fullyCold = arms.every((arm) => this.stateFor(this.key(context.currentNode, arm.target)).samples < config.minSamples);
    if (fullyCold) {
      const arm = arms[Math.min(arms.length - 1, Math.floor(random() * arms.length))];
      this.rememberContext(context, arm.target);
      return {
        target: arm.target,
        explored: true,
        reason: `Cold start: all ${arms.length} arm(s) below ${config.minSamples} LinUCB samples, probing uniformly.`,
      };
    }

    const x = buildContextVector(context);
    let best = arms[0];
    let bestScore = Number.NEGATIVE_INFINITY;

    for (const arm of arms) {
      const state = this.stateFor(this.key(context.currentNode, arm.target));
      const theta = this.currentTheta(state);
      const aInverse = state.AInv ?? identityMatrix(CONTEXT_DIMENSION);
      const { score } = computeLinUcbScore(theta, aInverse, x, this.alpha);

      const betterScore = score > bestScore + 1e-12;
      const equalScoreFewerSamples = Math.abs(score - bestScore) <= 1e-12 && arm.samples < best.samples;
      if (betterScore || equalScoreFewerSamples) {
        best = arm;
        bestScore = score;
      }
    }

    this.rememberContext(context, best.target);

    const state = this.stateFor(this.key(context.currentNode, best.target));
    const aInverse = state.AInv ?? identityMatrix(CONTEXT_DIMENSION);
    const { mean, bonus } = computeLinUcbScore(state.theta, aInverse, x, this.alpha);

    return {
      target: best.target,
      explored: state.samples < config.minSamples,
      reason: `LinUCB: score ${bestScore.toFixed(4)} = x·θ ${mean.toFixed(4)} + α(${this.alpha})·√(xᵀA⁻¹x) ${bonus.toFixed(4)} on '${best.target}' (${state.samples} samples).`,
    };
  }

  /**
   * Folds a realised reward into the arm that was chosen for that edge. The
   * context vector recorded at selection time is consumed here; edges that
   * were traversed without a bandit decision (forced retries) are skipped.
   */
  learn(observation: EdgeObservation, reward: number): void {
    const key = this.key(observation.source, observation.target);
    const queue = this.pendingContext.get(key);
    const x = queue?.shift();
    if (!x) return;

    const state = this.stateFor(key);
    state.samples += 1;

    const outer = outerProduct(x);
    for (let row = 0; row < CONTEXT_DIMENSION; row += 1) {
      for (let col = 0; col < CONTEXT_DIMENSION; col += 1) {
        state.A[row][col] += outer[row][col];
      }
      state.b[row] += reward * x[row];
    }
    state.AInv = null;
    this.currentTheta(state);
  }

  /** Debug/testing view of the per-arm regression state. */
  stateForArm(key: string): { samples: number; theta: number[]; aInverse: number[][] } | undefined {
    const state = this.states.get(key);
    if (!state) return undefined;
    const theta = this.currentTheta(state);
    const aInverse = state.AInv ?? identityMatrix(CONTEXT_DIMENSION);
    return { samples: state.samples, theta: [...theta], aInverse };
  }

  private rememberContext(context: BanditContext, target: WorkflowNode): void {
    const key = this.key(context.currentNode, target);
    const queue = this.pendingContext.get(key) ?? [];
    queue.push(buildContextVector(context));
    this.pendingContext.set(key, queue);
  }
}
