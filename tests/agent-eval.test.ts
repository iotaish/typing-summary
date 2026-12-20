import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  formatEvalReportMarkdown,
  loadEvalQuestions,
  scoreEvalCase,
  seedEvalFixtureDatabase,
  summarizeSuiteReport,
  type EvalQuestionSpec,
} from "../evals/scorer.ts";
import {
  extractDrillTargetsFromRows,
  parseSseChunkBuffer,
} from "../src/client/agent-chat.ts";
import { OpenAiCompatLlmClient, type AgentFetchLike } from "../src/server/agent/llm-client.ts";
import { LocalAnalyticsOrchestrator } from "../src/server/agent/orchestrator.ts";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import { resolveRuntimePaths } from "../src/server/paths.ts";
import { TypingServer } from "../src/server/server.ts";
import type { AppConfig, ProblemSet, RomajiTable } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");

function createDeterministicEvalFetch(questions: EvalQuestionSpec[]): AgentFetchLike {
  const byQuestion = new Map(questions.map((q) => [q.question, q]));
  return async (input, init) => {
    if (String(input).endsWith("/models")) {
      return new Response(JSON.stringify({ data: [{ id: "mock-eval" }] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    const body = JSON.parse(String(init?.body ?? "{}")) as {
      messages: Array<{ content: string }>;
    };
    const sys = body.messages[0]?.content ?? "";
    const usr = body.messages[1]?.content ?? "";
    if (sys.includes("分析ルーター")) {
      const spec = byQuestion.get(usr.trim());
      if (spec?.expectedMode === "view" && spec.expectedViews[0]) {
        return new Response(
          JSON.stringify({
            model: "mock-eval",
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    action: "run_view",
                    viewName: spec.expectedViews[0],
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
          model: "mock-eval",
          choices: [
            {
              message: {
                content: JSON.stringify({
                  action: "run_malloy",
                  query: spec?.referenceMalloy ?? "",
                }),
              },
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }

    const marker = "実測データ JSON:\n";
    const idx = usr.indexOf(marker);
    let text = "データ確認済み";
    if (idx >= 0) {
      const rows = JSON.parse(usr.slice(idx + marker.length)) as Array<Record<string, unknown>>;
      if (rows[0]) {
        text = Object.entries(rows[0])
          .map(([k, v]) => `${k}=${v}`)
          .join(", ");
      }
    }
    return new Response(
      JSON.stringify({
        model: "mock-eval",
        choices: [{ message: { content: text } }],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  };
}

describe("Agent chat helpers & convention guards", () => {
  test("extractDrillTargetsFromRows extracts unique single keys and bigrams", () => {
    const rows = [
      { prev_key: "e", expected_key: "d", median_iki_ms: 300 },
      { prev_key: "d", expected_key: "c", median_iki_ms: 280 },
      { prev_key: "e", expected_key: "d", median_iki_ms: 270 },
      { expected_key: "u", error_rate: 0.4 },
      { expected_key: "LONG", error_rate: 0.5 },
    ];
    expect(extractDrillTargetsFromRows(rows)).toEqual({
      keys: ["d", "c", "u"],
      bigrams: ["ed", "dc"],
    });
  });

  test("parseSseChunkBuffer parses complete events and retains trailing fragment", () => {
    const raw =
      'data: {"type":"status","step":"routing","message":"判定中"}\n\n' +
      'data: {"type":"delta","text":"こんにちは"}\n\n' +
      'data: {"type":"delta","text":"途中';
    const parsed = parseSseChunkBuffer(raw);
    expect(parsed.events).toHaveLength(2);
    expect(parsed.events[0]?.type).toBe("status");
    expect(parsed.events[1]?.type).toBe("delta");
    expect(parsed.remainder).toContain("途中");
  });

  test("agent-chat.ts and styles.css obey frontend coding conventions", () => {
    const source = readFileSync(join(REPO_ROOT, "src", "client", "agent-chat.ts"), "utf-8");
    expect(source).not.toContain(".classList");
    expect(source).not.toContain(".innerHTML");

    const css = readFileSync(join(REPO_ROOT, "src", "client", "styles.css"), "utf-8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/"(?:\\.|[^"\\])*"/g, '""')
      .replace(/'(?:\\.|[^'\\])*'/g, "''");
    const idLines = css
      .split(/\r?\n/)
      .filter((line) => /^\s*#[a-zA-Z_-][\w-]*[\s,{.:[]/.test(line) || /,\s*#[a-zA-Z_-]/.test(line));
    expect(idLines).toEqual([]);
  });
});

describe("NL-to-Malloy regression eval suite (20 questions on real DuckDB/Malloy)", () => {
  let tempDir = "";
  let db: TypingDatabase;
  let analytics: MalloyAnalyticsService;
  let questions: EvalQuestionSpec[] = [];

  beforeAll(() => {
    questions = loadEvalQuestions(join(REPO_ROOT, "evals", "questions.yaml"));
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-eval-test-"));
    const dbPath = join(tempDir, "eval.db");
    seedEvalFixtureDatabase(dbPath, REPO_ROOT);

    const appConfig = Bun.YAML.parse(
      readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
    ) as AppConfig;
    const romaji = Bun.YAML.parse(
      readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
    ) as RomajiTable;

    db = new TypingDatabase(dbPath);
    analytics = new MalloyAnalyticsService(
      db,
      { malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy") },
      romaji,
      appConfig
    );
  });

  afterAll(async () => {
    await analytics.close();
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("all 20 referenceMalloy queries compile and return non-empty rows, and mock suite scores 100%", async () => {
    expect(questions.length).toBe(20);

    const llmClient = new OpenAiCompatLlmClient(undefined, {
      fetchImpl: createDeterministicEvalFetch(questions),
      env: {},
    });
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, llmClient);
    const results = [];

    for (const q of questions) {
      const refRes = await analytics.runGuardedAdhocQuery(q.referenceMalloy, { limit: 50 });
      expect(refRes.ok).toBe(true);
      expect(refRes.rows.length).toBeGreaterThan(0);

      const t0 = performance.now();
      const resp = await orchestrator.query({ question: q.question });
      const latencyMs = performance.now() - t0;
      results.push(scoreEvalCase(q, resp, refRes.rows, latencyMs));
    }

    const report = summarizeSuiteReport("mock-eval", "custom", results);
    expect(report.executionRate).toBe(1.0);
    expect(report.routeAccuracy).toBe(1.0);
    expect(report.avgNumericMatchRate).toBeGreaterThanOrEqual(0.95);
    expect(report.groundingRate).toBe(1.0);

    const markdown = formatEvalReportMarkdown([report]);
    expect(markdown).toContain("# Typing Summary Local LLM Eval Report");
    expect(markdown).toContain("100.0%");
  });
});

describe("TypingServer POST /api/drill/custom", () => {
  let tempDir = "";
  let server: TypingServer;
  let baseUrl = "";

  beforeAll(async () => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-drill-http-"));
    const devPaths = resolveRuntimePaths(REPO_ROOT);
    server = new TypingServer({
      ...devPaths,
      dataDir: tempDir,
      dbPath: join(tempDir, "typing.db"),
      mlDataDir: join(tempDir, "ml"),
      autoOpenBrowser: false,
    });
    await server.start(0, false);
    const port = server.getPort();
    if (!port) throw new Error("Failed to bind drill test port");
    baseUrl = `http://127.0.0.1:${port}`;
  });

  afterAll(async () => {
    await server.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("builds custom weakness drill from agent-suggested keys and bigrams", async () => {
    const res = await fetch(`${baseUrl}/api/drill/custom`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keys: ["u", "k"], bigrams: ["ed"] }),
    });
    expect(res.status).toBe(200);
    const drill = (await res.json()) as ProblemSet;
    expect(drill.sentences.length).toBeGreaterThan(0);
    expect(drill.weaknessTargets?.some((t) => t.kind === "key" && t.target === "u")).toBe(true);
    expect(drill.weaknessTargets?.some((t) => t.kind === "bigram" && t.target === "ed")).toBe(true);
    expect(drill.focusChars).toEqual(["u", "k"]);
  });
});
