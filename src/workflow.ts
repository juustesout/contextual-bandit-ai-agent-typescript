import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { BanditPolicy } from "./bandit/bandit.ts";
import { resolveBanditConfig } from "./bandit/config.ts";
import type {
  AggregatedEdgeStat,
  BanditDecision,
  BanditObjective,
  BanditSourceNode,
  BanditStrategyName,
  EdgeObservation,
  UtilityWeights,
  WorkflowNode,
} from "./bandit/types.ts";
import { START_NODE } from "./bandit/types.ts";
import { loadEdgeStats, recordEdgeObservations, saveWorkflowRun } from "./database.ts";
import {
  AGENT_PROFILES,
  calculateServiceCost,
  chooseAgentProfile,
  deriveAdaptivePolicy,
  estimateModelCostUsd,
  getActiveRunMetricsCollector,
  RunMetricsCollector,
  setActiveRunMetricsCollector,
  type AgentProfileName,
} from "./metrics.ts";

export type ResearchSummary = {
  keyword: string;
  topResults: Array<{
    rank: number;
    title: string;
    url: string;
    snippet: string;
  }>;
  scrapedSources: Array<{
    rank: number;
    url: string;
    title: string;
    content: string;
  }>;
};

export type ReviewResult = {
  approved: boolean;
  score: number;
  quality_score?: number;
  issues: string[];
  requiredChanges: string[];
  summary: string;
};

export type DraftArticle = {
  title: string;
  summary: string;
  outline: string[];
  content: string;
  metaDescription: string;
  slug: string;
};

export type PublishPayload = {
  title: string;
  content: string;
  status: string;
  slug: string;
  excerpt: string;
  meta: {
    seo_title: string;
    meta_description: string;
  };
};

export type PublishResult = {
  success: boolean;
  postId?: number;
  slug?: string;
  status?: string;
  url?: string;
  message: string;
};

/**
 * Options for a workflow run. The original `runWorkflow(topic, profileName)`
 * signature is preserved for backward compatibility; passing an options
 * object with `mode: "bandit"` switches routing to the contextual bandit.
 */
export type WorkflowRunOptions = {
  mode?: "rule" | "bandit";
  objective?: BanditObjective;
  strategy?: BanditStrategyName;
  epsilon?: number;
  minSamples?: number;
  weights?: Partial<UtilityWeights>;
  linucbAlpha?: number;
};

export type BanditRouting = {
  mode: "bandit";
  objective: BanditObjective;
  strategy: BanditStrategyName;
  route: WorkflowNode[];
  decisions: BanditDecision[];
  runReward: number;
  edgeRewards: Record<string, number>;
};

export type WorkflowResult = {
  research: Awaited<ReturnType<typeof runSeoResearch>>;
  draft: DraftArticle;
  review: ReviewResult;
  publishPayload: PublishPayload;
  publishResult: PublishResult;
  metrics: ReturnType<RunMetricsCollector["finish"]>;
  profile: (typeof AGENT_PROFILES)["balanced"];
  policy: ReturnType<typeof deriveAdaptivePolicy>;
  routing: BanditRouting | null;
};

const MAX_RETRIES = 1;
const REVIEW_MAX_ATTEMPTS = MAX_RETRIES + 1;

const SEO_PROMPT = `You are the SEO research agent. Return valid JSON only with this structure: { "keyword": "...", "angle": "...", "audience": "...", "searchIntent": "...", "seoNotes": ["..."], "headings": ["..."] }`;
const WRITER_PROMPT = `You are the article writer agent. Return valid JSON only with this structure: { "title": "...", "summary": "...", "outline": ["..."], "content": "...", "metaDescription": "...", "slug": "..." }`;
const REVIEWER_PROMPT = `You are the reviewer agent. Evaluate the article on depth, source variety, factual substantiation, clarity, and SEO. Return valid JSON only with this structure: { "approved": true, "score": 90, "quality_score": 85, "issues": ["..."], "requiredChanges": ["..."], "summary": "..." } where quality_score (0-100) reflects how well the article is substantiated by its sources — higher for more diverse, well-integrated sources with deeper analysis.`;
const PUBLISHER_PROMPT = `You are the publication agent. Return valid JSON only with this structure: { "title": "...", "content": "...", "status": "draft", "slug": "...", "excerpt": "...", "meta": { "seo_title": "...", "meta_description": "..." } }`;

function loadEnv(): void {
  const envPath = resolve(process.cwd(), process.env.ENV_PATH || ".env");
  if (!existsSync(envPath)) return;

  for (const line of readFileSync(envPath, "utf8").split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq === -1) continue;
    const key = trimmed.slice(0, eq).trim();
    const value = trimmed.slice(eq + 1).trim();
    if (!key || process.env[key] !== undefined) continue;
    process.env[key] = value;
  }
}

loadEnv();

function assertJsonObject(value: unknown): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error("Expected a JSON object.");
  }
  return value as Record<string, unknown>;
}

function getOpenAIConfig() {
  return {
    baseUrl: (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, ""),
    apiKey: process.env.OPENAI_API_KEY,
    model: process.env.OPENAI_MODEL || "gpt-4o-mini",
  };
}

class MiniAgent {
  systemPrompt: string;
  model: string;
  temperature: number;
  baseUrl: string;
  apiKey?: string;

  constructor(systemPrompt: string, { model, temperature = 0.7 }: { model?: string; temperature?: number } = {}) {
    const config = getOpenAIConfig();
    this.systemPrompt = systemPrompt;
    this.model = model || config.model;
    this.temperature = temperature;
    this.baseUrl = config.baseUrl;
    this.apiKey = config.apiKey;
  }

  async run(userPrompt: string): Promise<string> {
    if (!this.apiKey) {
      throw new Error("Missing OPENAI_API_KEY. Add it to your .env file.");
    }

    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify({
        model: this.model,
        messages: [
          { role: "system", content: this.systemPrompt },
          { role: "user", content: userPrompt },
        ],
        temperature: this.temperature,
      }),
    });

    if (!response.ok) {
      const text = await response.text();
      throw new Error(`OpenAI API error ${response.status}: ${text}`);
    }

    const data = await response.json();
    return String(data.choices?.[0]?.message?.content ?? "");
  }
}

function buildAgent(systemPrompt: string, options: { model?: string; temperature?: number } = {}): MiniAgent {
  return new MiniAgent(systemPrompt, options);
}

function getDataForSeoAuthHeader(): string | null {
  const apiKey = process.env.DATAFORSEO_API_KEY;
    if (apiKey) return apiKey;

  const login = process.env.DATAFORSEO_LOGIN;
  const password = process.env.DATAFORSEO_PASSWORD;
  if (login && password) {
    return `Basic ${Buffer.from(`${login}:${password}`).toString("base64")}`;
  }

  return null;
}

async function fetchDataForSeoGoogleOrganicLiveAdvanced({ keyword, depth = 10, nodeName = "research" }: { keyword: string; depth?: number; nodeName?: string }): Promise<string> {
  const authHeader = getDataForSeoAuthHeader();
  const baseUrl = (process.env.DATAFORSEO_BASE_URL || "https://api.dataforseo.com").replace(/\/+$/, "");
  const collector = getActiveRunMetricsCollector();

  if (!authHeader) {
    const fallback = JSON.stringify({ error: "Missing DataForSEO credentials.", fallback: "Live SERP data is unavailable." });
    collector?.recordCall({
      kind: "service",
      provider: "dataforseo",
      durationMs: 0,
      startedAt: new Date().toISOString(),
      finishedAt: new Date().toISOString(),
      estimatedCostUsd: 0,
      status: "error",
      metadata: { node: nodeName, error: "Missing credentials" },
    });
    return fallback;
  }

  try {
      const startedAt = new Date();
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 120_000);
      const response = await fetch(`${baseUrl}/v3/serp/google/organic/live/advanced`, {
        method: "POST",
        headers: {
          Authorization: `Basic ${authHeader}`,
          "Content-Type": "application/json",
          accept: "application/json",
        },
        signal: controller.signal,
        body: JSON.stringify([
          {
            keyword,
            location_code: 2840,
            language_code: "en",
            device: "desktop",
            depth,
          },
        ]),
      });
      clearTimeout(timeout);

      const text = await response.text();
      const finishedAt = new Date();
    const serviceCost = calculateServiceCost({ provider: "dataforseo", pages: Math.max(1, depth > 0 ? Math.ceil(depth / 5) : 1), unitCostUsd: 0.001 });

    collector?.recordCall({
      kind: "service",
      provider: "dataforseo",
      durationMs: finishedAt.getTime() - startedAt.getTime(),
      startedAt: startedAt.toISOString(),
      finishedAt: finishedAt.toISOString(),
      estimatedCostUsd: serviceCost,
      status: response.ok ? "ok" : "error",
      callCount: 1,
      metadata: { node: nodeName, keyword, depth, status: response.status },
    });

    if (!response.ok) {
      return JSON.stringify({ error: `DataForSEO API error ${response.status}`, details: text });
    }

    const json = JSON.parse(text);
    const tasks = Array.isArray(json.tasks) ? json.tasks : [];
    const firstTask = tasks[0];
    const items = Array.isArray(firstTask?.result?.[0]?.items) ? firstTask.result[0].items : [];

    return JSON.stringify({
      keyword,
      topResults: items.slice(0, 10).map((item: any, index: number) => ({
        rank: index + 1,
        title: item.title ?? "",
        url: item.url ?? "",
        snippet: item.description ?? "",
      })),
    }, null, 2);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    collector?.recordCall({
      kind: "service",
      provider: "dataforseo",
      durationMs: 0,
      startedAt: new Date().toISOString(),
      finishedAt: new Date().toISOString(),
      estimatedCostUsd: 0,
      status: "error",
      metadata: { node: nodeName, error: message },
    });
    return JSON.stringify({ error: "DataForSEO query failed.", details: message });
  }
}

async function scrapeJinaReader(url: string, nodeName = "research"): Promise<{ url: string; title?: string; text: string; error?: string }> {
  const normalizedUrl = /^https?:\/\//i.test(url) ? url : `https://${url}`;
  const jinaUrl = `https://r.jina.ai/http://${normalizedUrl.replace(/^https?:\/\//i, "")}`;
  const headers: Record<string, string> = { accept: "text/plain" };
  const apiKey = process.env.JINA_API_KEY;
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const collector = getActiveRunMetricsCollector();
  const startedAt = new Date();

  try {
    const response = await fetch(jinaUrl, { headers });
    const text = await response.text();
    const finishedAt = new Date();
    const estimatedCostUsd = calculateServiceCost({ provider: "jina", tokenCount: Math.max(1, Math.ceil(text.length / 4)), unitCostUsd: 0 });

    collector?.recordCall({
      kind: "service",
      provider: "jina",
      durationMs: finishedAt.getTime() - startedAt.getTime(),
      startedAt: startedAt.toISOString(),
      finishedAt: finishedAt.toISOString(),
      inputTokens: Math.max(1, Math.ceil(normalizedUrl.length / 4)),
      estimatedCostUsd,
      status: response.ok ? "ok" : "error",
      metadata: { node: nodeName, url: normalizedUrl, status: response.status },
    });

    if (!response.ok) {
      return { url: normalizedUrl, text: "", error: `Jina reader error ${response.status}: ${text}` };
    }
    return { url: normalizedUrl, title: normalizedUrl, text: text.trim() };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    collector?.recordCall({
      kind: "service",
      provider: "jina",
      durationMs: Date.now() - startedAt.getTime(),
      startedAt: startedAt.toISOString(),
      finishedAt: new Date().toISOString(),
      estimatedCostUsd: 0,
      status: "error",
      metadata: { node: nodeName, url: normalizedUrl, error: message },
    });
    return { url: normalizedUrl, text: "", error: message };
  }
}

async function scrapeJinaReaderWithRetry(url: string, nodeName = "research"): Promise<{ url: string; title?: string; text: string; error?: string }> {
  let lastResult: { url: string; title?: string; text: string; error?: string } | undefined;

  for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
    lastResult = await scrapeJinaReader(url, nodeName);
    if (lastResult.text && !lastResult.error) return lastResult;
  }

  return lastResult ?? { url, text: "", error: "Jina scrape unavailable." };
}

async function fetchDataForSeoWithRetry({ keyword, depth = 10, nodeName = "research" }: { keyword: string; depth?: number; nodeName?: string }): Promise<string> {
  let lastResult = "";

  for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
    lastResult = await fetchDataForSeoGoogleOrganicLiveAdvanced({ keyword, depth, nodeName });
    try {
      const parsed = JSON.parse(lastResult);
      const items = Array.isArray(parsed.topResults) ? parsed.topResults : [];
      if (items.length > 0) return lastResult;
    } catch {
      // Retry allowed on malformed or empty data.
    }
  }

  if (!lastResult) {
    throw new Error(`DataForSEO returned no result for "${keyword}".`);
  }

  throw new Error(`DataForSEO failed after ${MAX_RETRIES + 1} attempts for "${keyword}".`);
}

async function gatherResearch(topic: string, settings?: { depth?: number; maxUrls?: number }): Promise<ResearchSummary> {
  const depth = settings?.depth ?? 10;
  const maxUrls = settings?.maxUrls ?? 5;
  const serpResponse = await fetchDataForSeoWithRetry({ keyword: topic, depth, nodeName: "research" });
  let parsed: Record<string, unknown> = {};

  try {
    parsed = JSON.parse(serpResponse);
  } catch {
    throw new Error(`Workflow stopped: SERP data for "${topic}" could not be parsed after retries.`);
  }

  const topResults = Array.isArray(parsed.topResults) ? (parsed.topResults as Array<Record<string, unknown>>) : [];
  const urls = topResults.map((item) => String(item.url ?? "").trim()).filter(Boolean).slice(0, maxUrls);

  if (urls.length === 0) {
    throw new Error(`Workflow stopped: no valid SERP URLs were returned for "${topic}".`);
  }

  const scrapedSources = await Promise.all(
    urls.map(async (url, index) => {
      const source = await scrapeJinaReaderWithRetry(url, "research");
      return {
        rank: index + 1,
        url,
        title: source.title ?? url,
        content: source.text ? source.text.replace(/\s+/g, " ").slice(0, 1800) : source.error || "No readable content returned.",
      };
    }),
  );

  const usableSources = scrapedSources.filter((source) => source.content && !source.content.includes("No readable content returned.") && !source.content.includes("Jina reader error"));
  if (usableSources.length === 0) {
    throw new Error(`Workflow stopped: Jina scrapes failed for all sources of "${topic}".`);
  }

  return {
    keyword: topic,
    topResults: topResults.slice(0, 10).map((item, index) => ({
      rank: index + 1,
      title: String(item.title ?? ""),
      url: String(item.url ?? ""),
      snippet: String(item.snippet ?? ""),
    })),
    scrapedSources,
  };
}

/** Strip markdown code block wrappers zodat JSON.parse() niet faalt. */
function stripMarkdownCodeBlock(raw: string): string {
  return raw.replace(/^```\w*\s*\n?/, "").replace(/\n?```\s*$/, "").trim();
}

async function callModelForJson(agent: MiniAgent, prompt: string, nodeName = "agent"): Promise<Record<string, unknown>> {
  const startedAt = new Date();
  const response = await agent.run(prompt);
  const finishedAt = new Date();
  const promptTokens = Math.max(1, Math.ceil(prompt.length / 4));
  const responseText = String(response ?? "");
  const responseTokens = Math.max(1, Math.ceil(responseText.length / 4));
  const costUsd = estimateModelCostUsd({ model: agent.model, inputTokens: promptTokens, outputTokens: responseTokens });
  const collector = getActiveRunMetricsCollector();

  collector?.recordCall({
    kind: "llm",
    provider: "openai",
    model: agent.model,
    durationMs: finishedAt.getTime() - startedAt.getTime(),
    startedAt: startedAt.toISOString(),
    finishedAt: finishedAt.toISOString(),
    inputTokens: promptTokens,
    outputTokens: responseTokens,
    estimatedCostUsd: costUsd,
    status: "ok",
    metadata: { node: nodeName },
  });

  const cleaned = stripMarkdownCodeBlock(response.trim());
  const parsed = JSON.parse(cleaned);
  return assertJsonObject(parsed);
}

async function runSeoResearch(topic: string, settings?: { depth?: number; maxUrls?: number }): Promise<{ keyword: string; angle: string; audience: string; searchIntent: string; seoNotes: string[]; headings: string[]; research: ResearchSummary }> {
  const agent = buildAgent(SEO_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.4 });
  const collector = getActiveRunMetricsCollector();
  const nodeStartedAt = new Date();
  const research = await gatherResearch(topic, settings);
  const result = await callModelForJson(agent, `Create an SEO research brief for: ${topic}. Use this live research context: ${JSON.stringify(research, null, 2)}`, "research");

  collector?.recordNode({
    node: "research",
    durationMs: Date.now() - nodeStartedAt.getTime(),
    callCount: collector.callsForNode("research").length,
    costUsd: collector.callsForNode("research").reduce((sum, call) => sum + call.estimatedCostUsd, 0),
    qualityScore: 80,
    startedAt: nodeStartedAt.toISOString(),
    finishedAt: new Date().toISOString(),
  });

  return {
    keyword: String(result.keyword ?? topic),
    angle: String(result.angle ?? "A practical overview for readers"),
    audience: String(result.audience ?? "business readers"),
    searchIntent: String(result.searchIntent ?? "Informational"),
    seoNotes: Array.isArray(result.seoNotes) ? result.seoNotes.map(String) : ["Keep the content clear and actionable."],
    headings: Array.isArray(result.headings) ? result.headings.map(String) : ["Introduction", "Main points", "Takeaways"],
    research,
  };
}

async function runWriter(research: { keyword: string; angle: string; audience: string; searchIntent: string; seoNotes: string[]; headings: string[]; research: ResearchSummary }): Promise<DraftArticle> {
  const agent = buildAgent(WRITER_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.8 });
  const collector = getActiveRunMetricsCollector();
  const nodeStartedAt = new Date();
  const result = await callModelForJson(agent, `Write the article using this brief and research context: ${JSON.stringify(research, null, 2)}`, "writer");

  collector?.recordNode({
    node: "writer",
    durationMs: Date.now() - nodeStartedAt.getTime(),
    callCount: collector.callsForNode("writer").length,
    costUsd: collector.callsForNode("writer").reduce((sum, call) => sum + call.estimatedCostUsd, 0),
    qualityScore: 82,
    startedAt: nodeStartedAt.toISOString(),
    finishedAt: new Date().toISOString(),
  });

  return {
    title: String(result.title ?? `${research.keyword} guide`),
    summary: String(result.summary ?? "A practical overview of the topic."),
    outline: Array.isArray(result.outline) ? result.outline.map(String) : ["Introduction", "Main points", "Conclusion"],
    content: String(result.content ?? "<p>Draft content goes here.</p>"),
    metaDescription: String(result.metaDescription ?? "A useful overview of the topic."),
    slug: String(result.slug ?? research.keyword.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")),
  };
}

async function runReviewer(article: DraftArticle): Promise<ReviewResult> {
  const agent = buildAgent(REVIEWER_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.4 });
  const collector = getActiveRunMetricsCollector();
  const nodeStartedAt = new Date();
  const result = await callModelForJson(agent, `Review this draft article for factual quality, clarity, SEO, and publication readiness: ${JSON.stringify(article, null, 2)}`, "review");

  collector?.recordNode({
    node: "review",
    durationMs: Date.now() - nodeStartedAt.getTime(),
    callCount: collector.callsForNode("review").length,
    costUsd: collector.callsForNode("review").reduce((sum, call) => sum + call.estimatedCostUsd, 0),
    qualityScore: Number(result.score ?? 75),
    startedAt: nodeStartedAt.toISOString(),
    finishedAt: new Date().toISOString(),
  });

  return {
    approved: Boolean(result.approved),
    score: Number(result.score ?? 75),
    issues: Array.isArray(result.issues) ? result.issues.map(String) : [],
    requiredChanges: Array.isArray(result.requiredChanges) ? result.requiredChanges.map(String) : [],
    summary: String(result.summary ?? "Review completed."),
  };
}

async function runPublisher(article: DraftArticle): Promise<PublishPayload> {
  const agent = buildAgent(PUBLISHER_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.4 });
  const collector = getActiveRunMetricsCollector();
  const nodeStartedAt = new Date();
  const result = await callModelForJson(agent, `Create the WordPress payload for this final approved article: ${JSON.stringify(article, null, 2)}`, "publish");

  collector?.recordNode({
    node: "publish",
    durationMs: Date.now() - nodeStartedAt.getTime(),
    callCount: collector.callsForNode("publish").length,
    costUsd: collector.callsForNode("publish").reduce((sum, call) => sum + call.estimatedCostUsd, 0),
    qualityScore: 88,
    startedAt: nodeStartedAt.toISOString(),
    finishedAt: new Date().toISOString(),
  });

  return {
    title: String(result.title ?? article.title),
    content: String(result.content ?? article.content),
    status: String(result.status ?? "draft"),
    slug: String(result.slug ?? article.slug),
    excerpt: String((result.excerpt as string | undefined) ?? article.summary),
    meta: {
      seo_title: String((result.meta as Record<string, unknown>)?.seo_title ?? article.title),
      meta_description: String((result.meta as Record<string, unknown>)?.meta_description ?? article.metaDescription),
    },
  };
}

async function publishToWordPress(payload: PublishPayload): Promise<PublishResult> {
  const baseUrl = (process.env.WP_BASE_URL || "").replace(/\/+$/, "");
  const username = process.env.WP_USERNAME;
  const password = process.env.WP_APPLICATION_PASSWORD;

  if (!baseUrl || !username || !password) {
    return { success: false, message: "Missing WordPress config. Set WP_BASE_URL, WP_USERNAME, and WP_APPLICATION_PASSWORD in .env." };
  }

  const credentials = Buffer.from(`${username}:${password}`).toString("base64");
  const url = `${baseUrl}/wp-json/wp/v2/posts`;
  const startedAt = new Date();

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Basic ${credentials}` },
      body: JSON.stringify({
        title: payload.title,
        content: payload.content,
        status: payload.status,
        slug: payload.slug,
        excerpt: payload.excerpt,
        meta: payload.meta,
      }),
    });

    const body = await response.text();
    const finishedAt = new Date();
    getActiveRunMetricsCollector()?.recordCall({
      kind: "service",
      provider: "wordpress",
      durationMs: finishedAt.getTime() - startedAt.getTime(),
      startedAt: startedAt.toISOString(),
      finishedAt: finishedAt.toISOString(),
      estimatedCostUsd: 0,
      status: response.ok ? "ok" : "error",
      metadata: { node: "publish", url, status: response.status },
    });

    if (!response.ok) {
      return { success: false, message: `WordPress REST API error ${response.status}: ${body}` };
    }

    const json = JSON.parse(body);
    return {
      success: true,
      postId: Number(json.id),
      slug: String(json.slug ?? payload.slug),
      status: String(json.status ?? payload.status),
      url: String(json.link ?? ""),
      message: "Post created successfully.",
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    getActiveRunMetricsCollector()?.recordCall({
      kind: "service",
      provider: "wordpress",
      durationMs: Date.now() - startedAt.getTime(),
      startedAt: startedAt.toISOString(),
      finishedAt: new Date().toISOString(),
      estimatedCostUsd: 0,
      status: "error",
      metadata: { node: "publish", error: message },
    });
    return { success: false, message: `Publish failed: ${message}` };
  }
}

/**
 * Rule-based profile path. Behaviour is identical to the pre-bandit
 * `runWorkflow(topic, profileName)`, including the review retry loop.
 */
async function runWorkflowWithProfile(topic: string, profileName?: AgentProfileName): Promise<WorkflowResult> {
  const selectedProfile = profileName ?? chooseAgentProfile({
    maxCostUsd: Number(process.env.MAX_COST_USD ?? Number.POSITIVE_INFINITY),
    minQualityScore: Number(process.env.MIN_QUALITY_SCORE ?? 0),
    maxLatencyMs: Number(process.env.MAX_LATENCY_MS ?? Number.POSITIVE_INFINITY),
    preferredProfile: "balanced",
  });

  const collector = new RunMetricsCollector(selectedProfile);
  setActiveRunMetricsCollector(collector);

  try {
    const initialPolicy = deriveAdaptivePolicy({
      profileName: selectedProfile,
      nodeStats: collector.snapshotNodeStats(),
    });

    const researchSettings = {
      depth: initialPolicy.researchDepth,
      maxUrls: initialPolicy.scrapeLimit,
    };

    const research = await runSeoResearch(topic, researchSettings);

    const researchPolicy = deriveAdaptivePolicy({
      profileName: selectedProfile,
      nodeStats: collector.snapshotNodeStats(),
    });

    let draft = await runWriter(research);

    const writerPolicy = deriveAdaptivePolicy({
      profileName: selectedProfile,
      nodeStats: collector.snapshotNodeStats(),
    });

    let review = await runReviewer(draft);

    let reviewAttempts = 1;
    while (!review.approved && reviewAttempts < Math.min(REVIEW_MAX_ATTEMPTS, writerPolicy.reviewPasses)) {
      const revisionPrompt = `The draft has been rejected by the reviewer. Use the review issues and required changes to rewrite the article. Research context: ${JSON.stringify(research, null, 2)} Existing draft: ${JSON.stringify(draft, null, 2)} Review result: ${JSON.stringify(review, null, 2)}`;

      const revisionAgent = buildAgent(WRITER_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.7 });
      const revised = await callModelForJson(revisionAgent, revisionPrompt, "writer");

      draft = {
        title: String(revised.title ?? draft.title),
        summary: String(revised.summary ?? draft.summary),
        outline: Array.isArray(revised.outline) ? revised.outline.map(String) : draft.outline,
        content: String(revised.content ?? draft.content),
        metaDescription: String(revised.metaDescription ?? draft.metaDescription),
        slug: String(revised.slug ?? draft.slug),
      };

      review = await runReviewer(draft);
      reviewAttempts += 1;
    }

    if (!review.approved) {
      throw new Error(`Workflow stopped: review was not approved after ${REVIEW_MAX_ATTEMPTS} attempts.`);
    }

    const publishPayload = await runPublisher(draft);
    const publishResult = await publishToWordPress(publishPayload);

    if (!publishResult.success) {
      throw new Error(`Workflow stopped: ${publishResult.message}`);
    }

    const metrics = collector.finish();
    const finalPolicy = deriveAdaptivePolicy({
      profileName: selectedProfile,
      nodeStats: collector.snapshotNodeStats(),
    });

    await saveWorkflowRun({
      topic,
      research,
      draft,
      review,
      publishPayload,
      publishResult,
      metrics,
      policy: finalPolicy,
    });

    return {
      research,
      draft,
      review,
      publishPayload,
      publishResult,
      metrics,
      profile: AGENT_PROFILES[selectedProfile],
      policy: finalPolicy,
      routing: null,
    };
  } finally {
    setActiveRunMetricsCollector(null);
  }
}

function readBudgetLimit(): number | undefined {
  const raw = process.env.MAX_COST_USD;
  if (raw === undefined || raw === "") return undefined;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function buildRouting({
  config,
  route,
  decisions,
  runReward,
  edgeRewards,
}: {
  config: ReturnType<typeof resolveBanditConfig>;
  route: WorkflowNode[];
  decisions: BanditDecision[];
  runReward: number;
  edgeRewards: Record<string, number>;
}): BanditRouting {
  return {
    mode: "bandit",
    objective: config.objective,
    strategy: config.strategy,
    route,
    decisions,
    runReward,
    edgeRewards,
  };
}

/**
 * Bandit-driven path. The contextual bandit decides at every decision point
 * (entry node, after research, after writing, at review rejection) which
 * edge to take next, based on historical edge performance in PostgreSQL plus
 * live constraints. Every traversed edge is turned into an observation that
 * is persisted even when the run fails, so the policy learns from rejections
 * and retries as well as successes.
 */
async function runWorkflowWithBandit(topic: string, options: WorkflowRunOptions): Promise<WorkflowResult> {
  const config = resolveBanditConfig({
    objective: options.objective,
    strategy: options.strategy,
    epsilon: options.epsilon,
    minSamples: options.minSamples,
    weights: options.weights,
    linucbAlpha: options.linucbAlpha,
  });

  let historical: Record<string, AggregatedEdgeStat> = {};
  try {
    historical = await loadEdgeStats(config.objective);
  } catch (error) {
    const message = error instanceof Error && error.message ? error.message : String(error);
    console.warn(`[bandit] No historical edge stats available (${message}); starting from cold start.`);
  }

  const policy = new BanditPolicy({ config, historical });
  const collector = new RunMetricsCollector(config.objective);
  setActiveRunMetricsCollector(collector);

  const observations: EdgeObservation[] = [];
  const decisions: BanditDecision[] = [];
  const route: WorkflowNode[] = [];
  const edgeRewards: Record<string, number> = {};
  let runReward = 0;
  let applied = false;
  const remainingBudgetUsd = readBudgetLimit();
  const startedAt = Date.now();

  const choose = (node: BanditSourceNode): WorkflowNode => {
    const decision = policy.selectNextNode({
      topic,
      objective: config.objective,
      currentNode: node,
      nodeStats: collector.snapshotNodeStats(),
      remainingBudgetUsd,
      elapsedMs: Date.now() - startedAt,
    });
    decisions.push(decision);
    console.log(
      `[bandit] ${decision.from} -> ${decision.to} | ${decision.explored ? "EXPLORE" : "EXPLOIT"} | expectedUtility=${decision.expectedUtility.toFixed(4)} | ${decision.reason}`,
    );
    return decision.to;
  };

  const observe = (source: BanditSourceNode, target: WorkflowNode, flags: { success: boolean; retried?: boolean; rejected?: boolean }): void => {
    const summaryNode = target === "research-lite" ? "research" : target;
    const nodeCalls = collector.callsForNode(summaryNode);
    // Quality gain is set to 0 during the run — it will be backpropagated
    // from the review score after the review step completes.
    const qualityGain = 0;
    const observation: EdgeObservation = {
      source,
      target,
      qualityGain,
      costUsd: nodeCalls.reduce((sum, call) => sum + (Number.isFinite(call.estimatedCostUsd) ? call.estimatedCostUsd : 0), 0),
      latencyMs: nodeCalls.reduce((sum, call) => sum + (Number.isFinite(call.durationMs) ? call.durationMs : 0), 0),
      success: flags.success,
      retried: flags.retried ?? false,
      rejected: flags.rejected ?? false,
    };
    observations.push(observation);
  };

  const reviewSkipped: ReviewResult = {
    approved: true,
    score: 0,
    issues: [],
    requiredChanges: [],
    summary: "Review skipped: the bandit chose the writer -> publish route.",
  };

  try {
    const entryNode = choose(START_NODE);
    route.push(entryNode);
    const researchSettings = entryNode === "research-lite" ? { depth: 10, maxUrls: 3 } : { depth: 20, maxUrls: 5 };
    let research = await runSeoResearch(topic, researchSettings).catch((error) => {
      observe(START_NODE, entryNode, { success: false });
      throw error;
    });
    observe(START_NODE, entryNode, { success: true });

    let researchNext = choose(entryNode);
    let researchSource: BanditSourceNode = entryNode;
    if (researchNext === "fallback/retry") {
      route.push("fallback/retry");
      observe(entryNode, "fallback/retry", { success: false, retried: true });
      research = await runSeoResearch(topic, { depth: 30, maxUrls: 8 });
      observe("fallback/retry", entryNode, { success: true, retried: true });
      researchNext = "writer";
      researchSource = entryNode;
    }

    route.push(researchNext);
    let draft = await runWriter(research);
    observe(researchSource, "writer", { success: true });

    const writerNext = choose("writer");
    route.push(writerNext);

    let review: ReviewResult = reviewSkipped;
    let publishPayload: PublishPayload;
    let publishResult: PublishResult;

    if (writerNext === "publish") {
      publishPayload = await runPublisher(draft);
      publishResult = await publishToWordPress(publishPayload);
      observe("writer", "publish", { success: publishResult.success });
      if (!publishResult.success) {
        throw new Error(`Workflow stopped: ${publishResult.message}`);
      }
    } else {
      review = await runReviewer(draft);
      observe("writer", "review", { success: true, rejected: !review.approved });

      let reviewAttempts = 1;
      let publishAnyway = false;
      while (!review.approved && reviewAttempts < REVIEW_MAX_ATTEMPTS) {
        const reviewNext = choose("review");
        if (reviewNext === "publish") {
          publishAnyway = true;
          console.warn("[bandit] Publishing draft despite review rejection: the bandit chose the review -> publish route.");
          break;
        }

        route.push("fallback/retry");
        observe("review", "fallback/retry", { success: false, retried: true, rejected: true });

        const revisionPrompt = `The draft has been rejected by the reviewer. Use the review issues and required changes to rewrite the article. Research context: ${JSON.stringify(research, null, 2)} Existing draft: ${JSON.stringify(draft, null, 2)} Review result: ${JSON.stringify(review, null, 2)}`;
        const revisionAgent = buildAgent(WRITER_PROMPT, { model: process.env.OPENAI_MODEL || "gpt-4o-mini", temperature: 0.7 });
        const revised = await callModelForJson(revisionAgent, revisionPrompt, "writer");

        draft = {
          title: String(revised.title ?? draft.title),
          summary: String(revised.summary ?? draft.summary),
          outline: Array.isArray(revised.outline) ? revised.outline.map(String) : draft.outline,
          content: String(revised.content ?? draft.content),
          metaDescription: String(revised.metaDescription ?? draft.metaDescription),
          slug: String(revised.slug ?? draft.slug),
        };

        observe("fallback/retry", "writer", { success: true, retried: true });
        review = await runReviewer(draft);
        observe("writer", "review", { success: true, rejected: !review.approved });
        reviewAttempts += 1;
      }

      if (!review.approved && !publishAnyway) {
        throw new Error(`Workflow stopped: review was not approved after ${REVIEW_MAX_ATTEMPTS} attempts.`);
      }

      publishPayload = await runPublisher(draft);
      publishResult = await publishToWordPress(publishPayload);
      observe("review", "publish", { success: publishResult.success });
      if (!publishResult.success) {
        throw new Error(`Workflow stopped: ${publishResult.message}`);
      }
    }

    // Backpropagate review quality_score to all observations in this run
    const reviewScore = review?.quality_score ?? review?.score ?? 0;
    if (reviewScore > 0) {
      for (const obs of observations) {
        if (obs.source !== "fallback/retry" && obs.target !== "fallback/retry") {
          obs.qualityGain = reviewScore;
        }
      }
    }

    // Apply every traversed edge exactly once — with the corrected quality
    // signal when available — so the in-memory policy stats, the LinUCB
    // regression state and the run rewards all reflect the actual outcome.
    runReward = 0;
    for (const obs of observations) {
      const reward = policy.applyObservation(obs);
      edgeRewards[`${obs.source}->${obs.target}`] = reward;
      runReward += reward;
    }
    applied = true;

    const metrics = collector.finish();
    const finalPolicy = deriveAdaptivePolicy({
      profileName: config.objective,
      nodeStats: collector.snapshotNodeStats(),
    });
    const routing = buildRouting({ config, route, decisions, runReward, edgeRewards });

    await saveWorkflowRun({
      topic,
      research,
      draft,
      review,
      publishPayload,
      publishResult,
      metrics,
      policy: finalPolicy,
      routing,
    });

    return {
      research,
      draft,
      review,
      publishPayload,
      publishResult,
      metrics,
      profile: AGENT_PROFILES[config.objective],
      policy: finalPolicy,
      routing,
    };
  } finally {
    if (!applied) {
      // The run failed before the apply step: still let the in-memory policy
      // (and the LinUCB model) learn from the edges that were traversed.
      for (const obs of observations) {
        policy.applyObservation(obs);
      }
    }
    try {
      await recordEdgeObservations({ observations, objective: config.objective, weights: config.weights });
    } catch (error) {
      const message = error instanceof Error && error.message ? error.message : String(error);
      console.warn(`[bandit] Failed to persist edge observations: ${message}`);
    }
    setActiveRunMetricsCollector(null);
  }
}

/**
 * Runs the workflow either through the rule-based profile selector
 * (`runWorkflow(topic, "balanced")`) or through the contextual bandit
 * routing policy (`runWorkflow(topic, { mode: "bandit", objective: "balanced" })`).
 * The profile-based signature is fully backward compatible.
 */
export async function runWorkflow(topic: string): Promise<WorkflowResult>;
export async function runWorkflow(topic: string, profileName: AgentProfileName): Promise<WorkflowResult>;
export async function runWorkflow(topic: string, options: WorkflowRunOptions): Promise<WorkflowResult>;
export async function runWorkflow(topic: string, profileNameOrOptions?: AgentProfileName | WorkflowRunOptions): Promise<WorkflowResult> {
  if (typeof profileNameOrOptions === "object" && profileNameOrOptions !== null) {
    if (profileNameOrOptions.mode === "bandit") {
      return runWorkflowWithBandit(topic, profileNameOrOptions);
    }
    return runWorkflowWithProfile(topic, profileNameOrOptions.objective);
  }
  return runWorkflowWithProfile(topic, profileNameOrOptions);
}
