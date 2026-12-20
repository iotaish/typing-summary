import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { InMemoryTransport } from "@modelcontextprotocol/sdk/inMemory.js";
import { createTypingMcpServer } from "../src/mcp/server.ts";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import { TypingServer } from "../src/server/server.ts";
import type { AppConfig, MalloyValidationResult, RomajiTable } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const appConfig = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
) as AppConfig;
const romajiTable = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
) as RomajiTable;

function parseToolJson<T>(result: unknown): T {
  const res = result as { content: Array<{ type: string; text?: string }> };
  const text = res.content[0]?.text;
  if (!text) throw new Error("Expected text content from MCP tool");
  return JSON.parse(text) as T;
}

describe("Typing Summary MCP server (InMemoryTransport)", () => {
  let tempDir: string;
  let db: TypingDatabase;
  let analytics: MalloyAnalyticsService;
  let client: Client;
  let closeMcp: () => Promise<void>;

  beforeAll(async () => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-mcp-test-"));
    db = new TypingDatabase(join(tempDir, "mcp.db"));
    db.seedFromFiles(REPO_ROOT);
    db.saveSession({
      problemSetId: "story-midnight-konbini",
      problemTitle: "MCP検証",
      layoutId: "custom-default",
      startedAt: "2026-12-20T02:00:00.000Z",
      endedAt: "2026-12-20T02:00:10.000Z",
      durationMs: 10000,
      sentenceCount: 1,
      keyCount: 6,
      correctCount: 5,
      mistakeCount: 1,
      accuracy: 5 / 6,
      kps: 0.5,
      inputMode: "romaji",
      keystrokes: [
        { sentenceIndex: 0, seqNo: 1, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: null, ikiMs: 120, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
        { sentenceIndex: 0, seqNo: 2, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "k", ikiMs: 150, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
        { sentenceIndex: 0, seqNo: 3, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "k", ikiMs: 180, keyCategory: "kana", quartile: 2, kanaContext: "あ" },
        { sentenceIndex: 0, seqNo: 4, expectedKey: "a", actualKey: "s", isCorrect: false, prevKey: "k", ikiMs: 420, keyCategory: "kana", quartile: 3, kanaContext: "あ" },
        { sentenceIndex: 0, seqNo: 5, expectedKey: "k", actualKey: "k", isCorrect: true, prevKey: "a", ikiMs: 140, keyCategory: "kana", quartile: 4, kanaContext: "か" },
        { sentenceIndex: 0, seqNo: 6, expectedKey: "k", actualKey: "k", isCorrect: true, prevKey: "a", ikiMs: 160, keyCategory: "kana", quartile: 4, kanaContext: "か" },
      ],
      kanaAttempts: [],
    });

    analytics = new MalloyAnalyticsService(
      db,
      { malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy") },
      romajiTable,
      appConfig
    );

    const server = createTypingMcpServer(analytics);
    client = new Client({ name: "test-client", version: "1.0.0" });
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    await Promise.all([server.connect(serverTransport), client.connect(clientTransport)]);

    closeMcp = async () => {
      await client.close();
      await server.close();
    };
  });

  afterAll(async () => {
    await closeMcp();
    await analytics.close();
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("exposes all 5 tools and typing.malloy resource", async () => {
    const tools = await client.listTools();
    expect(tools.tools.map((t) => t.name).sort()).toEqual([
      "get_model_schema",
      "get_weakness_profile",
      "list_views",
      "run_malloy_query",
      "run_view",
    ]);

    const resources = await client.listResources();
    expect(resources.resources.some((r) => r.uri === "malloy://model/typing.malloy")).toBe(true);

    const modelRes = await client.readResource({ uri: "malloy://model/typing.malloy" });
    const text = (modelRes.contents[0] as { text?: string }).text ?? "";
    expect(text).toContain("source: keystrokes");
    expect(text).toContain("quantile_cont!");
  });

  test("list_views and get_model_schema work for all/single/unknown sources", async () => {
    const listRes = await client.callTool({ name: "list_views", arguments: {} });
    const listJson = parseToolJson<{ engine: string; count: number; views: Array<{ name: string; description?: string }> }>(listRes);
    expect(listJson.engine).toBe("malloy-duckdb");
    expect(listJson.count).toBe(23);
    expect(listJson.views.find((v) => v.name === "key_bottlenecks")?.description).toBeTruthy();

    const singleSchemaRes = await client.callTool({
      name: "get_model_schema",
      arguments: { source: "keystrokes" },
    });
    expect(singleSchemaRes.isError).toBeFalsy();
    const singleSchema = parseToolJson<{ sources: Array<{ name: string }> }>(singleSchemaRes);
    expect(singleSchema.sources).toHaveLength(1);
    expect(singleSchema.sources[0]?.name).toBe("keystrokes");

    const badSchemaRes = await client.callTool({
      name: "get_model_schema",
      arguments: { source: "keystroke" },
    });
    expect(badSchemaRes.isError).toBe(true);
    const badSchema = parseToolJson<{ suggestions: string[] }>(badSchemaRes);
    expect(badSchema.suggestions).toContain("keystrokes");
  });

  test("run_view executes named views, honors limit, and suggests close names on typo", async () => {
    const res = await client.callTool({
      name: "run_view",
      arguments: { viewName: "key_bottlenecks", limit: 1 },
    });
    expect(res.isError).toBeFalsy();
    const data = parseToolJson<{ engine: string; rowCount: number; rows: Array<Record<string, unknown>> }>(res);
    expect(data.engine).toBe("malloy-duckdb");
    expect(data.rowCount).toBe(1);
    expect(data.rows[0]?.expected_key).toBe("a");

    const badRes = await client.callTool({
      name: "run_view",
      arguments: { viewName: "key_bottleneck" },
    });
    expect(badRes.isError).toBe(true);
    const badData = parseToolJson<{ suggestions: string[] }>(badRes);
    expect(badData.suggestions).toContain("key_bottlenecks");
  });

  test("run_malloy_query handles valid queries, validateOnly, blocked SQL, and repair suggestions", async () => {
    const okRes = await client.callTool({
      name: "run_malloy_query",
      arguments: {
        query: "run: keystrokes -> { group_by: expected_key aggregate: press_count, median_iki_ms }",
        limit: 5,
      },
    });
    expect(okRes.isError).toBeFalsy();
    const okData = parseToolJson<{ ok: boolean; rows: Array<Record<string, unknown>> }>(okRes);
    expect(okData.ok).toBe(true);
    expect(okData.rows.length).toBeGreaterThan(0);

    const valRes = await client.callTool({
      name: "run_malloy_query",
      arguments: {
        query: "run: keystrokes -> { group_by: expected_key aggregate: press_count }",
        validateOnly: true,
      },
    });
    expect(valRes.isError).toBeFalsy();
    const valData = parseToolJson<MalloyValidationResult>(valRes);
    expect(valData.valid).toBe(true);
    expect(valData.sql).toContain("SELECT");

    const blockedRes = await client.callTool({
      name: "run_malloy_query",
      arguments: { query: 'run: duckdb.sql("SELECT 1") -> { select: * }' },
    });
    expect(blockedRes.isError).toBe(true);
    const blockedData = parseToolJson<{ diagnostics: Array<{ code: string }> }>(blockedRes);
    expect(blockedData.diagnostics[0]?.code).toBe("restricted-construct-forbidden");

    const repairRes = await client.callTool({
      name: "run_malloy_query",
      arguments: { query: "run: keystrokes -> { group_by: expected_key aggregate: median_iki }" },
    });
    expect(repairRes.isError).toBe(true);
    const repairData = parseToolJson<{ diagnostics: Array<{ suggestions?: string[] }> }>(repairRes);
    expect(repairData.diagnostics[0]?.suggestions).toContain("median_iki_ms");
  });

  test("get_weakness_profile returns structured weakness data", async () => {
    const res = await client.callTool({ name: "get_weakness_profile", arguments: {} });
    expect(res.isError).toBeFalsy();
    const profile = parseToolJson<{ engine: string; targets: unknown[]; weakKeys: string[] }>(res);
    expect(profile.engine).toBe("malloy-duckdb");
    expect(Array.isArray(profile.targets)).toBe(true);
    expect(Array.isArray(profile.weakKeys)).toBe(true);
  });
});

describe("TypingServer POST /api/analytics/malloy/validate", () => {
  test("validates valid and invalid Malloy queries over HTTP", async () => {
    const httpTempDir = mkdtempSync(join(tmpdir(), "typing-summary-validate-http-"));
    const server = new TypingServer({
      mode: "dev",
      clientMode: "dynamic",
      resourcesDir: REPO_ROOT,
      clientDir: join(REPO_ROOT, "src", "client"),
      malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy"),
      dataDir: httpTempDir,
      dbPath: join(httpTempDir, "validate.db"),
      autoOpenBrowser: false,
    });

    try {
      await server.start(0, false);
      const port = server.getPort();
      const baseUrl = `http://127.0.0.1:${port}`;

      const okRes = await fetch(`${baseUrl}/api/analytics/malloy/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customQuery: "run: keystrokes -> { group_by: expected_key aggregate: press_count }",
        }),
      });
      expect(okRes.status).toBe(200);
      const okJson = (await okRes.json()) as MalloyValidationResult;
      expect(okJson.valid).toBe(true);

      const badRes = await fetch(`${baseUrl}/api/analytics/malloy/validate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customQuery: "run: keystrokes -> { aggregate: median_iki }",
        }),
      });
      expect(badRes.status).toBe(200);
      const badJson = (await badRes.json()) as MalloyValidationResult;
      expect(badJson.valid).toBe(false);
      expect(badJson.diagnostics[0]?.suggestions).toContain("median_iki_ms");
    } finally {
      await server.close();
      rmSync(httpTempDir, { recursive: true, force: true });
    }
  });
});
