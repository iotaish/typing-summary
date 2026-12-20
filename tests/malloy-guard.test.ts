import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import {
  MalloyGuard,
  computeFieldSuggestions,
  type RestrictedMalloyCompiler,
} from "../src/server/malloy-guard.ts";
import type { AppConfig, RomajiTable } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const appConfig = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
) as AppConfig;
const romajiTable = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
) as RomajiTable;

describe("computeFieldSuggestions", () => {
  test("ranks substring and Levenshtein matches cleanly", () => {
    const candidates = [
      "expected_key",
      "median_iki_ms",
      "p90_iki_ms",
      "avg_iki_ms",
      "press_count",
      "mistake_count",
    ];
    const suggestions = computeFieldSuggestions("median_iki", candidates);
    expect(suggestions[0]).toBe("median_iki_ms");

    const typoSuggestions = computeFieldSuggestions("mistke_cont", candidates);
    expect(typoSuggestions[0]).toBe("mistake_count");
  });
});

describe("MalloyGuard unit tests (mock compiler)", () => {
  test("enforces timeout with query-timeout diagnostic", async () => {
    const guard = new MalloyGuard({ defaultTimeoutMs: 60 });
    const slowCompiler: RestrictedMalloyCompiler = {
      async compileRestricted() {
        return { ok: true, sql: "SELECT 1", problems: [] };
      },
      async runRestricted() {
        await new Promise((r) => setTimeout(r, 300));
        return [{ ok: 1 }];
      },
    };

    const res = await guard.execute(
      "run: keystrokes -> { aggregate: press_count }",
      slowCompiler,
      [],
      { timeoutMs: 60 }
    );
    expect(res.ok).toBe(false);
    expect(res.diagnostics?.[0]?.code).toBe("query-timeout");
    expect(res.note).toContain("タイムアウト");
  });

  test("caps rowLimit and flags truncated when backend returns extra sentinel row", async () => {
    const guard = new MalloyGuard({ defaultRowLimit: 5, maxRowLimit: 10 });
    let capturedLimit = 0;
    const mockCompiler: RestrictedMalloyCompiler = {
      async compileRestricted() {
        return { ok: true, sql: "SELECT 1", problems: [] };
      },
      async runRestricted(_query, rowLimit) {
        capturedLimit = rowLimit;
        return Array.from({ length: rowLimit }, (_, i) => ({ idx: i }));
      },
    };

    const res = await guard.execute(
      "run: keystrokes -> { group_by: expected_key aggregate: press_count limit: 5000 }",
      mockCompiler,
      [],
      { limit: 999 }
    );
    expect(res.ok).toBe(true);
    expect(res.rowLimit).toBe(10);
    expect(capturedLimit).toBe(11);
    expect(res.rows).toHaveLength(10);
    expect(res.truncated).toBe(true);
  });
});

describe("MalloyGuard integration with Malloy/DuckDB", () => {
  let tempDir: string;
  let db: TypingDatabase;
  let analytics: MalloyAnalyticsService;

  beforeAll(() => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-guard-test-"));
    db = new TypingDatabase(join(tempDir, "guard.db"));
    db.seedFromFiles(REPO_ROOT);
    db.saveSession({
      problemSetId: "story-midnight-konbini",
      problemTitle: "ガード検証",
      layoutId: "custom-default",
      startedAt: "2026-12-20T01:00:00.000Z",
      endedAt: "2026-12-20T01:00:10.000Z",
      durationMs: 10000,
      sentenceCount: 1,
      keyCount: 12,
      correctCount: 11,
      mistakeCount: 1,
      accuracy: 11 / 12,
      kps: 1.1,
      inputMode: "romaji",
      keystrokes: Array.from({ length: 12 }, (_, i) => ({
        sentenceIndex: 0,
        seqNo: i + 1,
        expectedKey: String.fromCharCode(97 + i),
        actualKey: i === 5 ? "z" : String.fromCharCode(97 + i),
        isCorrect: i !== 5,
        prevKey: i === 0 ? null : String.fromCharCode(96 + i),
        ikiMs: 120 + i * 20,
        keyCategory: "kana" as const,
        quartile: Math.min(4, Math.floor(i / 3) + 1),
        kanaContext: "あ",
      })),
      kanaAttempts: [],
    });

    analytics = new MalloyAnalyticsService(
      db,
      {
        malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy"),
        guardOptions: { defaultRowLimit: 5, maxRowLimit: 8 },
      },
      romajiTable,
      appConfig
    );
  });

  afterAll(async () => {
    await analytics.close();
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("executes valid restricted query and respects rowLimit cap and truncation", async () => {
    const okRes = await analytics.runGuardedAdhocQuery(
      "run: keystrokes -> { group_by: expected_key aggregate: press_count, median_iki_ms }",
      { limit: 5000 }
    );
    expect(okRes.ok).toBe(true);
    expect(okRes.engine).toBe("malloy-duckdb");
    expect(okRes.rowLimit).toBe(8);
    expect(okRes.rows).toHaveLength(8);
    expect(okRes.truncated).toBe(true);
    expect(okRes.executionMs).toBeGreaterThanOrEqual(0);
  });

  test("returns structured field-not-found diagnostics with fuzzy suggestions", async () => {
    const val = await analytics.validateAdhocQuery(
      "run: keystrokes -> { group_by: expected_key aggregate: median_iki }"
    );
    expect(val.valid).toBe(false);
    expect(val.diagnostics[0]?.code).toBe("field-not-found");
    expect(val.diagnostics[0]?.suggestions).toContain("median_iki_ms");

    const runRes = await analytics.runGuardedAdhocQuery(
      "run: keystrokes -> { group_by: expected_key aggregate: median_iki }"
    );
    expect(runRes.ok).toBe(false);
    expect(runRes.rows).toEqual([]);
    expect(runRes.diagnostics?.[0]?.suggestions).toContain("median_iki_ms");
  });

  test("returns syntax error diagnostics on malformed Malloy", async () => {
    const val = await analytics.validateAdhocQuery("run: keystrokes -> { group_by: ");
    expect(val.valid).toBe(false);
    expect(val.diagnostics.length).toBeGreaterThan(0);
  });

  test("blocks dangerous directives, raw SQL, imports, multi-run, and oversized queries", async () => {
    const blockedCases = [
      { query: 'run: duckdb.sql("SELECT 1") -> { select: * }', code: "restricted-construct-forbidden" },
      { query: "run: duckdb.table('typing.sessions') -> { select: * }", code: "restricted-construct-forbidden" },
      { query: 'run: keystrokes -> { aggregate: x is sql_number("1") }', code: "restricted-construct-forbidden" },
      { query: "run: keystrokes -> { aggregate: x is median!(iki_ms) }", code: "restricted-construct-forbidden" },
      { query: "##! experimental.sql_functions\nrun: keystrokes -> { aggregate: press_count }", code: "restricted-construct-forbidden" },
      { query: 'import "other.malloy"\nrun: keystrokes -> key_bottlenecks', code: "restricted-construct-forbidden" },
      { query: "run: sessions -> trend\nrun: keystrokes -> key_bottlenecks", code: "multiple-statements" },
      { query: "run: keystrokes -> { " + "a ".repeat(2500) + "}", code: "query-too-long" },
      { query: "   ", code: "empty-query" },
    ];

    for (const tc of blockedCases) {
      const res = await analytics.runGuardedAdhocQuery(tc.query);
      expect(res.ok, tc.query.slice(0, 50)).toBe(false);
      expect(res.diagnostics?.some((d) => d.code === tc.code), tc.query.slice(0, 50)).toBe(true);
    }
  });
});
