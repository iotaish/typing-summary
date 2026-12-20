import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { OpenAiCompatLlmClient, type AgentFetchLike } from "../src/server/agent/llm-client.ts";
import { LocalAnalyticsOrchestrator } from "../src/server/agent/orchestrator.ts";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import type { AppConfig, LlmProviderId, RomajiTable } from "../src/shared/types.ts";
import {
  formatEvalReportMarkdown,
  loadEvalQuestions,
  scoreEvalCase,
  seedEvalFixtureDatabase,
  summarizeSuiteReport,
  type EvalQuestionSpec,
  type EvalSuiteReport,
} from "./scorer.ts";

interface CliOptions {
  provider?: LlmProviderId;
  baseUrl?: string;
  models: string[];
  limit?: number;
  mock: boolean;
  outDir?: string;
}

function parseArgs(argv: string[]): CliOptions {
  const opts: CliOptions = { models: [], mock: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === "--mock") {
      opts.mock = true;
    } else if (arg === "--provider" && argv[i + 1]) {
      const p = argv[++i]!;
      if (p === "ollama" || p === "lmstudio" || p === "custom") opts.provider = p;
    } else if (arg === "--base-url" && argv[i + 1]) {
      opts.baseUrl = argv[++i]!;
    } else if (arg === "--model" && argv[i + 1]) {
      opts.models.push(argv[++i]!);
    } else if (arg === "--models" && argv[i + 1]) {
      opts.models.push(
        ...argv[++i]!
          .split(",")
          .map((m) => m.trim())
          .filter(Boolean)
      );
    } else if (arg === "--limit" && argv[i + 1]) {
      const parsed = Number(argv[++i]!);
      if (Number.isFinite(parsed) && parsed > 0) opts.limit = Math.floor(parsed);
    } else if (arg === "--out" && argv[i + 1]) {
      opts.outDir = argv[++i]!;
    }
  }
  return opts;
}

function createMockFetchForQuestions(questions: EvalQuestionSpec[]): AgentFetchLike {
  const byQuestion = new Map(questions.map((q) => [q.question, q]));

  return async (input, init) => {
    const url = String(input);
    if (url.endsWith("/models")) {
      return new Response(JSON.stringify({ data: [{ id: "mock-eval-model" }] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }

    const body = JSON.parse(String(init?.body ?? "{}")) as {
      messages: Array<{ role: string; content: string }>;
      response_format?: { type?: string };
    };
    const systemPrompt = body.messages[0]?.content ?? "";
    const userPrompt = body.messages[1]?.content ?? "";

    if (systemPrompt.includes("分析ルーター")) {
      const spec = byQuestion.get(userPrompt.trim());
      if (spec?.expectedMode === "view" && spec.expectedViews[0]) {
        return new Response(
          JSON.stringify({
            model: "mock-eval-model",
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    action: "run_view",
                    viewName: spec.expectedViews[0],
                    rationale: "Mock router selected expected view",
                  }),
                },
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          model: "mock-eval-model",
          choices: [
            {
              message: {
                content: JSON.stringify({
                  action: "run_malloy",
                  query: spec?.referenceMalloy ?? "run: keystrokes -> key_bottlenecks",
                  rationale: "Mock router selected reference ad-hoc Malloy",
                }),
              },
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    // Synthesis: echo real first-row numeric values directly from the prompt JSON
    const jsonMarker = "実測データ JSON:\n";
    const markerIdx = userPrompt.indexOf(jsonMarker);
    let summary = "実測データを確認しました。";
    if (markerIdx >= 0) {
      try {
        const rows = JSON.parse(userPrompt.slice(markerIdx + jsonMarker.length)) as Array<
          Record<string, unknown>
        >;
        if (rows[0]) {
          summary = `実測上位: ${Object.entries(rows[0])
            .map(([k, v]) => `${k}=${v}`)
            .join(", ")}`;
        }
      } catch {
        // Keep default summary.
      }
    }

    return new Response(
      JSON.stringify({
        model: "mock-eval-model",
        choices: [{ message: { content: summary } }],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };
}

async function main(): Promise<void> {
  const repoRoot = resolve(import.meta.dir, "..");
  const opts = parseArgs(process.argv.slice(2));
  const allQuestions = loadEvalQuestions(join(repoRoot, "evals", "questions.yaml"));
  const questions = opts.limit ? allQuestions.slice(0, opts.limit) : allQuestions;

  const tempDir = mkdtempSync(join(tmpdir(), "typing-summary-eval-"));
  const dbPath = join(tempDir, "eval.db");
  seedEvalFixtureDatabase(dbPath, repoRoot);

  const appConfig = Bun.YAML.parse(
    readFileSync(join(repoRoot, "config", "app.yaml"), "utf-8")
  ) as AppConfig;
  const romaji = Bun.YAML.parse(
    readFileSync(join(repoRoot, "config", "romaji.yaml"), "utf-8")
  ) as RomajiTable;

  const db = new TypingDatabase(dbPath);
  const analytics = new MalloyAnalyticsService(
    db,
    { malloyPath: join(repoRoot, "src", "analytics", "typing.malloy") },
    romaji,
    appConfig
  );

  try {
    // Precompute ground-truth reference rows once
    const referenceMap = new Map<string, Array<Record<string, unknown>>>();
    for (const q of questions) {
      const refRes = await analytics.runGuardedAdhocQuery(q.referenceMalloy, { limit: 50 });
      if (!refRes.ok) {
        throw new Error(`Reference query failed for ${q.id}: ${refRes.note ?? ""}`);
      }
      referenceMap.set(q.id, refRes.rows);
    }

    const llmClient = new OpenAiCompatLlmClient(
      appConfig.agent,
      opts.mock ? { fetchImpl: createMockFetchForQuestions(questions), env: {} } : undefined
    );
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, llmClient, appConfig.agent);

    let targetModels: string[];
    const provider = opts.provider ?? (opts.mock ? "custom" : appConfig.agent?.defaultProvider ?? "ollama");

    if (opts.mock) {
      targetModels = ["mock-eval-model"];
    } else if (opts.models.length > 0) {
      targetModels = opts.models;
    } else {
      const health = await llmClient.checkHealth({
        ...(opts.provider ? { provider: opts.provider } : {}),
        ...(opts.baseUrl ? { baseUrl: opts.baseUrl } : {}),
      });
      if (!health.ok || !health.resolvedModel) {
        throw new Error(health.guidance ?? health.error ?? "Local LLM is unavailable");
      }
      targetModels = [health.resolvedModel];
    }

    const reports: EvalSuiteReport[] = [];
    for (const model of targetModels) {
      const results = [];
      for (const q of questions) {
        const t0 = performance.now();
        const res = await orchestrator.query({
          question: q.question,
          ...(opts.provider ? { provider: opts.provider } : {}),
          ...(opts.baseUrl ? { baseUrl: opts.baseUrl } : {}),
          model,
        });
        const latencyMs = performance.now() - t0;
        results.push(scoreEvalCase(q, res, referenceMap.get(q.id) ?? [], latencyMs));
      }
      reports.push(summarizeSuiteReport(model, provider, results));
    }

    const markdown = formatEvalReportMarkdown(reports);
    console.log(markdown);

    if (opts.outDir) {
      mkdirSync(opts.outDir, { recursive: true });
      writeFileSync(join(opts.outDir, "eval-report.json"), JSON.stringify(reports, null, 2), "utf-8");
      writeFileSync(join(opts.outDir, "eval-report.md"), markdown, "utf-8");
      console.log(`Saved report to ${opts.outDir}`);
    }
  } finally {
    await analytics.close();
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  }
}

if (import.meta.main) {
  await main();
}
