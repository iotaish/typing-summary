import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
  OpenAiCompatLlmClient,
  extractJsonObject,
  stripThinkBlocks,
  type AgentFetchLike,
} from "../src/server/agent/llm-client.ts";
import { LocalAnalyticsOrchestrator } from "../src/server/agent/orchestrator.ts";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import { resolveRuntimePaths } from "../src/server/paths.ts";
import { TypingServer } from "../src/server/server.ts";
import type { AgentStreamEvent, AppConfig, RomajiTable, SessionSubmission } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");

function buildSampleSession(): SessionSubmission {
  const keys = [
    { expected: "a", actual: "a", ok: true, prev: null, iki: 0, dwell: 80, flight: null },
    { expected: "k", actual: "k", ok: true, prev: "a", iki: 160, dwell: 75, flight: 85 },
    { expected: "u", actual: "j", ok: false, prev: "k", iki: 290, dwell: 95, flight: 195 },
    { expected: "u", actual: "u", ok: true, prev: "k", iki: 210, dwell: 82, flight: 128 },
    { expected: "k", actual: "k", ok: true, prev: "u", iki: 155, dwell: 74, flight: 81 },
    { expected: "u", actual: "j", ok: false, prev: "k", iki: 305, dwell: 98, flight: 207 },
    { expected: "u", actual: "u", ok: true, prev: "k", iki: 220, dwell: 84, flight: 136 },
    { expected: "k", actual: "k", ok: true, prev: "u", iki: 150, dwell: 73, flight: 77 },
    { expected: "i", actual: "i", ok: true, prev: "k", iki: 185, dwell: 78, flight: 107 },
    { expected: "n", actual: "n", ok: true, prev: "i", iki: 145, dwell: 72, flight: 73 },
  ];
  return {
    problemSetId: "test-agent-set",
    problemTitle: "エージェント検証セット",
    layoutId: "custom-default",
    startedAt: "2026-12-20T01:00:00.000Z",
    endedAt: "2026-12-20T01:00:02.000Z",
    durationMs: 2000,
    sentenceCount: 1,
    keyCount: keys.length,
    correctCount: keys.filter((k) => k.ok).length,
    mistakeCount: keys.filter((k) => !k.ok).length,
    accuracy: keys.filter((k) => k.ok).length / keys.length,
    kps: 5.0,
    inputMode: "romaji",
    keystrokes: keys.map((k, idx) => ({
      sentenceIndex: 0,
      seqNo: idx,
      expectedKey: k.expected,
      actualKey: k.actual,
      isCorrect: k.ok,
      prevKey: k.prev,
      ikiMs: k.iki,
      dwellMs: k.dwell,
      flightMs: k.flight,
      keyCategory: "alpha",
      quartile: idx < 5 ? 1 : 4,
      kanaContext: "あ",
    })),
    kanaAttempts: [],
  };
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const content of chunks) {
        const line = `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`;
        controller.enqueue(encoder.encode(line));
      }
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("OpenAiCompatLlmClient config & parsing helpers", () => {
  test("resolves defaults, LM Studio preset, env vars, and per-request overrides", () => {
    const client = new OpenAiCompatLlmClient(undefined, { env: {} });
    const def = client.resolveTarget();
    expect(def.provider).toBe("ollama");
    expect(def.baseUrl).toBe("http://127.0.0.1:11434/v1");

    const lm = client.resolveTarget({ provider: "lmstudio" });
    expect(lm.provider).toBe("lmstudio");
    expect(lm.baseUrl).toBe("http://127.0.0.1:1234/v1");

    const envClient = new OpenAiCompatLlmClient(undefined, {
      env: {
        TYPING_SUMMARY_LLM_PROVIDER: "lmstudio",
        TYPING_SUMMARY_LLM_BASE_URL: "http://127.0.0.1:9999",
        TYPING_SUMMARY_LLM_MODEL: "env-model",
        TYPING_SUMMARY_LLM_API_KEY: "secret",
      },
    });
    const envTarget = envClient.resolveTarget();
    expect(envTarget.provider).toBe("lmstudio");
    expect(envTarget.baseUrl).toBe("http://127.0.0.1:9999/v1");
    expect(envTarget.configuredModel).toBe("env-model");
    expect(envTarget.apiKey).toBe("secret");

    const reqOverride = envClient.resolveTarget({
      baseUrl: "http://127.0.0.1:11434/v1/",
      model: "req-model",
    });
    expect(reqOverride.baseUrl).toBe("http://127.0.0.1:11434/v1");
    expect(reqOverride.configuredModel).toBe("req-model");
  });

  test("strips <think> blocks and extracts JSON from fenced or noisy output", () => {
    expect(stripThinkBlocks("<think>reasoning</think>\n答えです")).toBe("答えです");
    const parsed = extractJsonObject<{ action: string; viewName: string }>(
      '<think>selecting view</think>\n```json\n{"action":"run_view","viewName":"key_bottlenecks"}\n```'
    );
    expect(parsed).toEqual({ action: "run_view", viewName: "key_bottlenecks" });

    const inline = extractJsonObject<{ query: string }>(
      '以下が結果です: {"query": "run: keystrokes -> { aggregate: press_count }"} 以上'
    );
    expect(inline?.query).toBe("run: keystrokes -> { aggregate: press_count }");
  });

  test("retries without response_format when local server returns 400", async () => {
    let chatCalls = 0;
    const mockFetch: AgentFetchLike = async (input, init) => {
      const url = String(input);
      if (url.endsWith("/models")) {
        return jsonResponse({ data: [{ id: "nomic-embed-text" }, { id: "local-chat-7b" }] });
      }
      chatCalls += 1;
      const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
      if (chatCalls === 1) {
        expect(body["response_format"]).toBeDefined();
        return jsonResponse({ error: "response_format unsupported" }, 400);
      }
      expect(body["response_format"]).toBeUndefined();
      expect(body["model"]).toBe("local-chat-7b");
      return jsonResponse({
        model: "local-chat-7b",
        choices: [{ message: { content: '{"action":"run_view","viewName":"key_bottlenecks"}' } }],
      });
    };

    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: mockFetch, env: {} });
    const res = await client.chatCompletion([{ role: "user", content: "hi" }], { jsonMode: true });
    expect(chatCalls).toBe(2);
    expect(res.model).toBe("local-chat-7b");
    expect(res.content).toContain("key_bottlenecks");
  });

  test("returns actionable Japanese guidance when Ollama or LM Studio is offline", async () => {
    const offlineFetch: AgentFetchLike = async () => {
      throw new Error("ECONNREFUSED 127.0.0.1:11434");
    };
    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: offlineFetch, env: {} });
    const ollamaHealth = await client.checkHealth();
    expect(ollamaHealth.ok).toBe(false);
    expect(ollamaHealth.guidance).toContain("ollama serve");

    const lmHealth = await client.checkHealth({ provider: "lmstudio" });
    expect(lmHealth.ok).toBe(false);
    expect(lmHealth.guidance).toContain("LM Studio");
  });
});

describe("LocalAnalyticsOrchestrator (real DuckDB/Malloy + mock LLM)", () => {
  let tempDir = "";
  let db: TypingDatabase;
  let analytics: MalloyAnalyticsService;

  beforeAll(() => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-agent-"));
    const dbPath = join(tempDir, "typing.db");
    db = new TypingDatabase(dbPath);
    db.seedFromFiles(REPO_ROOT);
    db.saveSession(buildSampleSession());

    const appConfig = Bun.YAML.parse(
      readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
    ) as AppConfig;
    const romaji = Bun.YAML.parse(
      readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
    ) as RomajiTable;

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

  test("Step 1 routes to predefined view key_bottlenecks and returns grounded metadata", async () => {
    let chatCall = 0;
    const mockFetch: AgentFetchLike = async (input, init) => {
      const url = String(input);
      if (url.endsWith("/models")) {
        return jsonResponse({ data: [{ id: "mock-llm" }] });
      }
      chatCall += 1;
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ content: string }>;
      };
      if (chatCall === 1) {
        return jsonResponse({
          model: "mock-llm",
          choices: [
            {
              message: {
                content: JSON.stringify({
                  action: "run_view",
                  viewName: "key_bottlenecks",
                  rationale: "キー別ボトルネックは既定Viewで正確に集計可能",
                }),
              },
            },
          ],
        });
      }
      const userPrompt = body.messages[1]?.content ?? "";
      expect(userPrompt).toContain("key_bottlenecks");
      expect(userPrompt).toContain('"expected_key": "u"');
      return jsonResponse({
        model: "mock-llm",
        choices: [
          {
            message: {
              content: "実測データではキー `u` のミスが目立っています。",
            },
          },
        ],
      });
    };

    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: mockFetch, env: {} });
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, client);
    const res = await orchestrator.query({ question: "苦手なキーを教えて" });

    expect(res.ok).toBe(true);
    expect(res.mode).toBe("view");
    expect(res.viewName).toBe("key_bottlenecks");
    expect(res.malloySnippet).toBe("run: keystrokes -> key_bottlenecks");
    expect(res.rows.length).toBeGreaterThan(0);
    expect(res.repairAttempts).toBe(0);
    expect(res.answer).toContain("u");
    expect(res.trace.map((t) => t.step)).toEqual(["routing", "view_exec", "synthesize"]);
  });

  test("Step 2 executes self-repair loop when first Malloy query has a field typo", async () => {
    let chatCall = 0;
    let sawSuggestionFeedback = false;

    const mockFetch: AgentFetchLike = async (input, init) => {
      const url = String(input);
      if (url.endsWith("/models")) {
        return jsonResponse({ data: [{ id: "mock-llm" }] });
      }
      chatCall += 1;
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        messages: Array<{ content: string }>;
      };
      if (chatCall === 1) {
        return jsonResponse({
          model: "mock-llm",
          choices: [{ message: { content: '{"action":"run_malloy","rationale":"カスタム集計"}' } }],
        });
      }
      if (chatCall === 2) {
        return jsonResponse({
          model: "mock-llm",
          choices: [
            {
              message: {
                content: JSON.stringify({
                  query:
                    "run: keystrokes -> { group_by: expected_key; aggregate: press_count, median_iki; limit: 5 }",
                }),
              },
            },
          ],
        });
      }
      if (chatCall === 3) {
        const prompt = body.messages[1]?.content ?? "";
        sawSuggestionFeedback = prompt.includes("median_iki_ms");
        return jsonResponse({
          model: "mock-llm",
          choices: [
            {
              message: {
                content: JSON.stringify({
                  query:
                    "run: keystrokes -> { group_by: expected_key; aggregate: press_count, median_iki_ms; limit: 5 }",
                }),
              },
            },
          ],
        });
      }
      return jsonResponse({
        model: "mock-llm",
        choices: [{ message: { content: "修復済みクエリの結果に基づく分析です。" } }],
      });
    };

    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: mockFetch, env: {} });
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, client);
    const res = await orchestrator.query({ question: "キー別の打鍵回数と中央値IKIをカスタム集計して" });

    expect(res.ok).toBe(true);
    expect(res.mode).toBe("adhoc");
    expect(res.repairAttempts).toBe(1);
    expect(sawSuggestionFeedback).toBe(true);
    expect(res.malloySnippet).toContain("median_iki_ms");
    expect(res.rows.length).toBeGreaterThan(0);
  });

  test("blocks dangerous duckdb.sql() queries and fails cleanly after maxRepairAttempts", async () => {
    const mockFetch: AgentFetchLike = async (input) => {
      if (String(input).endsWith("/models")) {
        return jsonResponse({ data: [{ id: "mock-llm" }] });
      }
      return jsonResponse({
        model: "mock-llm",
        choices: [
          {
            message: {
              content: JSON.stringify({
                action: "run_malloy",
                query: "run: duckdb.sql('SELECT * FROM typing.sessions')",
              }),
            },
          },
        ],
      });
    };

    const client = new OpenAiCompatLlmClient(
      { maxRepairAttempts: 1 },
      { fetchImpl: mockFetch, env: {} }
    );
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, client, { maxRepairAttempts: 1 });
    const res = await orchestrator.query({ question: "生SQLで全部出して" });

    expect(res.ok).toBe(false);
    expect(res.mode).toBe("adhoc");
    expect(res.repairAttempts).toBe(1);
    expect(res.diagnostics?.some((d) => d.code === "restricted-construct-forbidden")).toBe(true);
  });

  test("queryStream emits ordered SSE events and strips <think> tags", async () => {
    let chatCall = 0;
    const mockFetch: AgentFetchLike = async (input) => {
      if (String(input).endsWith("/models")) {
        return jsonResponse({ data: [{ id: "mock-llm" }] });
      }
      chatCall += 1;
      if (chatCall === 1) {
        return jsonResponse({
          model: "mock-llm",
          choices: [{ message: { content: '{"action":"run_view","viewName":"key_bottlenecks"}' } }],
        });
      }
      return sseResponse(["<thi", "nk>secret</think>", "分析", "完了です。"]);
    };

    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: mockFetch, env: {} });
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, client);
    const events: AgentStreamEvent[] = [];
    for await (const ev of orchestrator.queryStream({ question: "遅いキーは？" })) {
      events.push(ev);
    }

    const types = events.map((e) => e.type);
    expect(types.filter((t) => t === "status").length).toBe(2);
    expect(types).toContain("plan");
    expect(types).toContain("query_result");
    expect(types).toContain("delta");
    expect(types[types.length - 1]).toBe("done");

    const doneEvent = events[events.length - 1];
    expect(doneEvent?.type === "done" && doneEvent.response.answer).toBe("分析完了です。");
  });

  test("returns structured error and Japanese guidance when LLM is unreachable", async () => {
    const offlineFetch: AgentFetchLike = async () => {
      throw new Error("ECONNREFUSED");
    };
    const client = new OpenAiCompatLlmClient(undefined, { fetchImpl: offlineFetch, env: {} });
    const orchestrator = new LocalAnalyticsOrchestrator(analytics, client);
    const res = await orchestrator.query({ question: "調子はどう？" });

    expect(res.ok).toBe(false);
    expect(res.mode).toBe("error");
    expect(res.guidance).toContain("ollama serve");
  });
});

describe("TypingServer agent HTTP endpoints", () => {
  let tempDir = "";
  let server: TypingServer;
  let baseUrl = "";
  let mockLlmServer: ReturnType<typeof Bun.serve>;
  let mockLlmBaseUrl = "";

  beforeAll(async () => {
    mockLlmServer = Bun.serve({
      port: 0,
      fetch: async (req) => {
        const url = new URL(req.url);
        if (url.pathname === "/v1/models" && req.method === "GET") {
          return jsonResponse({ data: [{ id: "mock-http-llm" }] });
        }
        if (url.pathname === "/v1/chat/completions" && req.method === "POST") {
          const body = (await req.json()) as {
            stream?: boolean;
            response_format?: { type?: string };
          };
          if (body.response_format?.type === "json_object") {
            return jsonResponse({
              model: "mock-http-llm",
              choices: [
                {
                  message: {
                    content: JSON.stringify({
                      action: "run_view",
                      viewName: "key_bottlenecks",
                      rationale: "HTTP統合テストで既定Viewを選択",
                    }),
                  },
                },
              ],
            });
          }
          if (body.stream) {
            return sseResponse(["HTTP ", "SSE 応答です。"]);
          }
          return jsonResponse({
            model: "mock-http-llm",
            choices: [
              {
                message: {
                  content: "HTTP JSON 応答です。",
                },
              },
            ],
          });
        }
        return new Response("Not Found", { status: 404 });
      },
    });
    mockLlmBaseUrl = `http://127.0.0.1:${mockLlmServer.port}/v1`;

    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-agent-http-"));
    const devPaths = resolveRuntimePaths(REPO_ROOT);
    server = new TypingServer({
      ...devPaths,
      dataDir: tempDir,
      dbPath: join(tempDir, "typing.db"),
      autoOpenBrowser: false,
    });
    await server.start(0, false);
    const port = server.getPort();
    if (!port) throw new Error("Failed to bind ephemeral port");
    baseUrl = `http://127.0.0.1:${port}`;

    await fetch(`${baseUrl}/api/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildSampleSession()),
    });
  });

  afterAll(async () => {
    await server.close();
    mockLlmServer.stop(true);
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("GET /api/agent/health returns ok for mock LLM and structured guidance when unreachable", async () => {
    const okRes = await fetch(
      `${baseUrl}/api/agent/health?provider=custom&baseUrl=${encodeURIComponent(mockLlmBaseUrl)}`
    );
    expect(okRes.status).toBe(200);
    const okBody = (await okRes.json()) as {
      ok: boolean;
      resolvedModel: string;
      availableModels: string[];
    };
    expect(okBody.ok).toBe(true);
    expect(okBody.resolvedModel).toBe("mock-http-llm");
    expect(okBody.availableModels).toEqual(["mock-http-llm"]);

    const res = await fetch(`${baseUrl}/api/agent/health?provider=lmstudio&baseUrl=http://127.0.0.1:1/v1`);
    expect(res.status).toBe(200);
    const body = (await res.json()) as { ok: boolean; provider: string; guidance?: string };
    expect(body.ok).toBe(false);
    expect(body.provider).toBe("lmstudio");
    expect(body.guidance).toContain("LM Studio");
  });

  test("POST /api/agent/query handles JSON 200, SSE stream, empty 400, and offline 503", async () => {
    const jsonRes = await fetch(`${baseUrl}/api/agent/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: "苦手なキーを教えて",
        provider: "custom",
        baseUrl: mockLlmBaseUrl,
      }),
    });
    expect(jsonRes.status).toBe(200);
    const jsonBody = (await jsonRes.json()) as {
      ok: boolean;
      mode: string;
      viewName?: string;
      answer: string;
      rowCount: number;
    };
    expect(jsonBody.ok).toBe(true);
    expect(jsonBody.mode).toBe("view");
    expect(jsonBody.viewName).toBe("key_bottlenecks");
    expect(jsonBody.rowCount).toBeGreaterThan(0);
    expect(jsonBody.answer).toBe("HTTP JSON 応答です。");

    const sseRes = await fetch(`${baseUrl}/api/agent/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: "苦手なキーを教えて",
        provider: "custom",
        baseUrl: mockLlmBaseUrl,
        stream: true,
      }),
    });
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("Content-Type")).toContain("text/event-stream");
    const sseText = await sseRes.text();
    const events = sseText
      .split(/\r?\n\r?\n/)
      .map((block) => block.trim())
      .filter((block) => block.startsWith("data:"))
      .map((block) => JSON.parse(block.slice(5).trim()) as AgentStreamEvent);
    expect(events.map((e) => e.type)).toContain("delta");
    const last = events[events.length - 1];
    expect(last?.type).toBe("done");
    expect(last?.type === "done" && last.response.answer).toBe("HTTP SSE 応答です。");

    const badRes = await fetch(`${baseUrl}/api/agent/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "   " }),
    });
    expect(badRes.status).toBe(400);

    const offlineRes = await fetch(`${baseUrl}/api/agent/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: "苦手なキーは？",
        provider: "ollama",
        baseUrl: "http://127.0.0.1:1/v1",
      }),
    });
    expect(offlineRes.status).toBe(503);
    const offlineJson = (await offlineRes.json()) as { ok: boolean; guidance?: string };
    expect(offlineJson.ok).toBe(false);
    expect(offlineJson.guidance).toContain("ollama serve");
  });
});
