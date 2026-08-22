import { runWorkflow } from "./workflow.ts";
import type { WorkflowRunOptions } from "./workflow.ts";

function parseArgs(argv: string[]): { topic: string; options?: WorkflowRunOptions } {
  const positional: string[] = [];
  const flags: Record<string, string> = {};

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg.startsWith("--")) {
      const next = argv[index + 1];
      if (next !== undefined && !next.startsWith("--")) {
        flags[arg.slice(2)] = next;
        index += 1;
      } else {
        flags[arg.slice(2)] = "true";
      }
    } else {
      positional.push(arg);
    }
  }

  const topic = positional[0] || "AI sales agents for SMBs";

  if (flags.bandit === "true") {
    const options: WorkflowRunOptions = { mode: "bandit" };
    if (flags.objective) options.objective = flags.objective as WorkflowRunOptions["objective"];
    if (flags.strategy) options.strategy = flags.strategy as WorkflowRunOptions["strategy"];
    if (flags.epsilon) options.epsilon = Number(flags.epsilon);
    if (flags["min-samples"]) options.minSamples = Number(flags["min-samples"]);
    if (flags["linucb-alpha"]) options.linucbAlpha = Number(flags["linucb-alpha"]);
    return { topic, options };
  }

  if (flags.profile) {
    return { topic, options: { mode: "rule", objective: flags.profile as WorkflowRunOptions["objective"] } };
  }

  return { topic };
}

async function main() {
  const { topic, options } = parseArgs(process.argv.slice(2));
  const mode = options?.mode === "bandit" ? "bandit" : "profile";

  console.log(`Starting ${mode}-based workflow...`);
  const result = options ? await runWorkflow(topic, options) : await runWorkflow(topic, "balanced");

  console.log("\nProfile");
  console.log(JSON.stringify(result.profile, null, 2));

  if (result.routing) {
    console.log("\nRouting (bandit)");
    console.log(JSON.stringify({
      mode: result.routing.mode,
      objective: result.routing.objective,
      strategy: result.routing.strategy,
      route: result.routing.route,
      runReward: result.routing.runReward,
      edgeRewards: result.routing.edgeRewards,
      decisions: result.routing.decisions.map((decision) => ({
        from: decision.from,
        to: decision.to,
        explored: decision.explored,
        expectedUtility: decision.expectedUtility,
        reason: decision.reason,
      })),
    }, null, 2));
  }

  console.log("\nResearch");
  console.log(JSON.stringify(result.research, null, 2));

  console.log("\nDraft article");
  console.log(JSON.stringify({
    title: result.draft.title,
    summary: result.draft.summary,
    slug: result.draft.slug,
  }, null, 2));

  console.log("\nReview result");
  console.log(JSON.stringify(result.review, null, 2));

  console.log("\nWordPress payload");
  console.log(JSON.stringify(result.publishPayload, null, 2));

  console.log("\nPublish result");
  console.log(JSON.stringify(result.publishResult, null, 2));

  console.log("\nRun metrics");
  console.log(JSON.stringify({
    totalCalls: result.metrics.totalCalls,
    totalDurationMs: result.metrics.totalDurationMs,
    totalInputTokens: result.metrics.totalInputTokens,
    totalOutputTokens: result.metrics.totalOutputTokens,
    totalCostUsd: result.metrics.totalCostUsd,
    qualityScore: result.metrics.qualityScore,
    nodes: result.metrics.nodes,
    calls: result.metrics.calls,
  }, null, 2));
}

main().catch((error) => {
  console.error("Workflow failed:", error);
  process.exit(1);
});
