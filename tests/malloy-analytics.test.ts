import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import { TypingServer } from "../src/server/server.ts";
import type {
  AppConfig,
  KanaAttemptRecord,
  KeyboardLayout,
  KeystrokeRecord,
  MalloySchemaSummary,
  RomajiTable,
  SessionSubmission,
} from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const appConfig = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
) as AppConfig;
const romajiTable = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
) as RomajiTable;

function exactQuantile(values: number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base]! + rest * (sorted[base + 1]! - sorted[base]!);
  }
  return sorted[base]!;
}

const TEST_LAYOUT: KeyboardLayout = {
  id: "custom-default",
  name: "Test Layout",
  description: "Layout for Malloy analytics parity tests",
  keys: [
    { key: "a", hand: "left", finger: "pinky", row: "home", col: 1 },
    { key: "s", hand: "left", finger: "ring", row: "home", col: 2 },
    { key: "d", hand: "left", finger: "middle", row: "home", col: 3 },
    { key: "f", hand: "left", finger: "index", row: "home", col: 4 },
    { key: "r", hand: "left", finger: "index", row: "top", col: 4 },
    { key: "j", hand: "right", finger: "index", row: "home", col: 7 },
    { key: "k", hand: "right", finger: "middle", row: "home", col: 8 },
    { key: "l", hand: "right", finger: "ring", row: "home", col: 9 },
    { key: "5", hand: "left", finger: "index", row: "num", col: 5 },
    { key: ".", hand: "right", finger: "ring", row: "bottom", col: 9 },
  ],
};

function buildSkewedDataset(): {
  legacySession: SessionSubmission;
  newSession: SessionSubmission;
  summarySession: SessionSubmission;
  expectedKeyAIkis: number[];
  expectedDwells: number[];
  expectedFlights: number[];
  expectedKanaMs: number[];
} {
  // Skewed IKIs for key 'a': avg ~ 394, median = 130, p25 = 110, p75 = 150, iqr = 40, p90 = 1080, max = 1800
  const expectedKeyAIkis = [100, 100, 110, 120, 130, 140, 150, 900, 1800];
  const expectedDwells = [70, 75, 80, 90, 95, 100, 220, 400];
  const expectedFlights = [-60, -25, -10, 20, 40, 60, 80, 350];
  const expectedKanaMs = [120, 130, 140, 150, 160, 800, 1500];

  const legacyStrokes: KeystrokeRecord[] = [
    // ALT (j->a), ROLL (a->s), SFB (f->r), REPEAT (k->k), UNMAPPED (k->x)
    { sentenceIndex: 0, seqNo: 1, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: null, ikiMs: 0, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 2, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 100, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 3, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 100, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 4, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 110, keyCategory: "kana", quartile: 2, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 5, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 120, keyCategory: "kana", quartile: 2, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 6, expectedKey: "s", actualKey: "s", isCorrect: true, prevKey: "a", ikiMs: 160, keyCategory: "kana", quartile: 2, kanaContext: "さ" },
    { sentenceIndex: 0, seqNo: 7, expectedKey: "r", actualKey: "r", isCorrect: true, prevKey: "f", ikiMs: 240, keyCategory: "kana", quartile: 3, kanaContext: "ら" },
    { sentenceIndex: 0, seqNo: 8, expectedKey: "r", actualKey: "r", isCorrect: true, prevKey: "f", ikiMs: 280, keyCategory: "kana", quartile: 3, kanaContext: "ら" },
    { sentenceIndex: 0, seqNo: 9, expectedKey: "k", actualKey: "k", isCorrect: true, prevKey: "k", ikiMs: 190, keyCategory: "kana", quartile: 3, kanaContext: "か" },
    // SHIFT_DROP mistake
    { sentenceIndex: 0, seqNo: 10, expectedKey: "A", actualKey: "a", isCorrect: false, prevKey: "k", ikiMs: 320, keyCategory: "alpha", quartile: 4, kanaContext: "A", shiftKey: true },
    // OFF_BY_ONE_NUM mistake
    { sentenceIndex: 0, seqNo: 11, expectedKey: "5", actualKey: "4", isCorrect: false, prevKey: "f", ikiMs: 410, keyCategory: "number", quartile: 4, kanaContext: "5" },
    // ROW_MEMORY_DRIFT mistake
    { sentenceIndex: 0, seqNo: 12, expectedKey: ".", actualKey: "z", isCorrect: false, prevKey: "k", ikiMs: 350, keyCategory: "symbol", quartile: 4, kanaContext: "." },
    // OTHER_MISS mistake
    { sentenceIndex: 0, seqNo: 13, expectedKey: "k", actualKey: "j", isCorrect: false, prevKey: "a", ikiMs: 260, keyCategory: "kana", quartile: 4, kanaContext: "か" },
    // Sentence pause (excluded by is_valid_iki)
    { sentenceIndex: 1, seqNo: 14, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "s", ikiMs: 2500, keyCategory: "kana", quartile: 4, kanaContext: "あ" },
  ];

  const newStrokes: KeystrokeRecord[] = [
    { sentenceIndex: 0, seqNo: 1, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 130, dwellMs: 70, flightMs: -60, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 2, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 140, dwellMs: 75, flightMs: -25, keyCategory: "kana", quartile: 1, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 3, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 150, dwellMs: 80, flightMs: -10, keyCategory: "kana", quartile: 2, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 4, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 900, dwellMs: 90, flightMs: 20, keyCategory: "kana", quartile: 3, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 5, expectedKey: "a", actualKey: "a", isCorrect: true, prevKey: "j", ikiMs: 1800, dwellMs: 95, flightMs: 40, keyCategory: "kana", quartile: 4, kanaContext: "あ" },
    { sentenceIndex: 0, seqNo: 6, expectedKey: "r", actualKey: "r", isCorrect: true, prevKey: "f", ikiMs: 210, dwellMs: 100, flightMs: 60, keyCategory: "kana", quartile: 2, kanaContext: "ら" },
    { sentenceIndex: 0, seqNo: 7, expectedKey: "r", actualKey: "r", isCorrect: true, prevKey: "f", ikiMs: 230, dwellMs: 220, flightMs: 80, keyCategory: "kana", quartile: 3, kanaContext: "ら" },
    { sentenceIndex: 0, seqNo: 8, expectedKey: "s", actualKey: "s", isCorrect: true, prevKey: "a", ikiMs: 170, dwellMs: 400, flightMs: 350, keyCategory: "kana", quartile: 4, kanaContext: "さ" },
    // Extra row jump samples for SAME_ROW >= 5
    { sentenceIndex: 0, seqNo: 9, expectedKey: "d", actualKey: "d", isCorrect: true, prevKey: "s", ikiMs: 150, dwellMs: null, flightMs: null, keyCategory: "kana", quartile: 1, kanaContext: "だ" },
    { sentenceIndex: 0, seqNo: 10, expectedKey: "f", actualKey: "f", isCorrect: true, prevKey: "d", ikiMs: 145, dwellMs: null, flightMs: null, keyCategory: "kana", quartile: 2, kanaContext: "ふ" },
    { sentenceIndex: 0, seqNo: 11, expectedKey: "j", actualKey: "j", isCorrect: true, prevKey: "f", ikiMs: 135, dwellMs: null, flightMs: null, keyCategory: "kana", quartile: 3, kanaContext: "じ" },
    { sentenceIndex: 0, seqNo: 12, expectedKey: "l", actualKey: "l", isCorrect: true, prevKey: "k", ikiMs: 165, dwellMs: null, flightMs: null, keyCategory: "kana", quartile: 4, kanaContext: "ら" },
    // Unmapped key stroke
    { sentenceIndex: 0, seqNo: 13, expectedKey: "x", actualKey: "x", isCorrect: true, prevKey: "l", ikiMs: 250, dwellMs: 2500, flightMs: 2500, keyCategory: "kana", quartile: 4, kanaContext: "っ" },
    // Another shift-drop for count >= 2
    { sentenceIndex: 0, seqNo: 14, expectedKey: "A", actualKey: "a", isCorrect: false, prevKey: "x", ikiMs: 340, dwellMs: null, flightMs: null, keyCategory: "alpha", quartile: 4, kanaContext: "A", shiftKey: true },
  ];

  const kanaAttempts: KanaAttemptRecord[] = [
    ...expectedKanaMs.map((ms, idx) => ({
      sentenceIndex: 0,
      tokenIndex: idx,
      kana: "か",
      chosenPattern: "ka",
      prevKey: idx === 0 ? null : "a",
      nextKana: null,
      totalMs: ms,
      keyCount: 2,
      mistakeCount: idx === 6 ? 1 : 0,
      isClean: idx !== 6,
      candidateCount: 2,
    })),
    { sentenceIndex: 0, tokenIndex: 10, kana: "しゃ", chosenPattern: "sha", prevKey: "a", nextKana: null, totalMs: 420, keyCount: 3, mistakeCount: 0, isClean: true, candidateCount: 4 },
    { sentenceIndex: 0, tokenIndex: 11, kana: "っ", chosenPattern: "k", prevKey: "a", nextKana: "か", totalMs: 180, keyCount: 1, mistakeCount: 0, isClean: true, candidateCount: 3 },
    { sentenceIndex: 0, tokenIndex: 12, kana: "ん", chosenPattern: "n", prevKey: "a", nextKana: "か", totalMs: 150, keyCount: 1, mistakeCount: 0, isClean: true, candidateCount: 3 },
  ];

  const legacySession: SessionSubmission = {
    problemSetId: "story-midnight-konbini",
    problemTitle: "レガシー練習",
    layoutId: "custom-default",
    startedAt: "2026-12-18T06:15:00.000Z",
    endedAt: "2026-12-18T06:15:10.000Z",
    durationMs: 10000,
    sentenceCount: 2,
    keyCount: legacyStrokes.length,
    correctCount: legacyStrokes.filter((s) => s.isCorrect).length,
    mistakeCount: legacyStrokes.filter((s) => !s.isCorrect).length,
    accuracy: 10 / 14,
    kps: 1.0,
    inputMode: "romaji",
    keystrokes: legacyStrokes,
    kanaAttempts,
  };

  const newSession: SessionSubmission = {
    problemSetId: "drill-numbers",
    problemTitle: "新規計測練習",
    layoutId: "custom-default",
    startedAt: "2026-12-19T14:30:00.000Z",
    endedAt: "2026-12-19T14:30:08.000Z",
    durationMs: 8000,
    sentenceCount: 1,
    keyCount: newStrokes.length,
    correctCount: newStrokes.filter((s) => s.isCorrect).length,
    mistakeCount: newStrokes.filter((s) => !s.isCorrect).length,
    accuracy: 13 / 14,
    kps: 1.62,
    inputMode: "ime",
    compositionCount: 2,
    backspaceCount: 1,
    keystrokes: newStrokes,
    kanaAttempts: [],
  };

  const summarySession: SessionSubmission = {
    problemSetId: "summary-row",
    problemTitle: "集計サマリー",
    layoutId: "custom-default",
    startedAt: "2026-12-19T23:00:00.000Z",
    endedAt: "2026-12-19T23:00:05.000Z",
    durationMs: 5000,
    sentenceCount: 1,
    keyCount: 1,
    correctCount: 1,
    mistakeCount: 0,
    accuracy: 1,
    kps: 9.9,
    inputMode: "summary" as unknown as SessionSubmission["inputMode"],
    keystrokes: [],
    kanaAttempts: [],
  };

  return {
    legacySession,
    newSession,
    summarySession,
    expectedKeyAIkis,
    expectedDwells,
    expectedFlights,
    expectedKanaMs,
  };
}

describe("Malloy semantic layer, exact quantiles, fallback parity, and schema API", () => {
  let tempDir: string;
  let dbPath: string;
  let db: TypingDatabase;
  let analytics: MalloyAnalyticsService;
  const fixture = buildSkewedDataset();

  beforeAll(() => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-malloy-test-"));
    dbPath = join(tempDir, "analytics.db");
    db = new TypingDatabase(dbPath);
    db.seedFromFiles(REPO_ROOT);
    db.saveLayout(TEST_LAYOUT);
    db.saveSession(fixture.legacySession);
    db.saveSession(fixture.newSession);
    db.saveSession(fixture.summarySession);

    analytics = new MalloyAnalyticsService(
      db,
      { malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy") },
      romajiTable,
      appConfig
    );
  });

  afterAll(async () => {
    await analytics.close();
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("computes exact DuckDB quantile_cont metrics (not avg/max approximations)", async () => {
    const keyRes = await analytics.runNamedQuery("key_bottlenecks");
    expect(keyRes.engine).toBe("malloy-duckdb");
    const rowA = keyRes.rows.find((r) => r.expected_key === "a");
    expect(rowA).toBeDefined();

    const expectedMed = Math.round(exactQuantile(fixture.expectedKeyAIkis, 0.5));
    const expectedP90 = Math.round(exactQuantile(fixture.expectedKeyAIkis, 0.9));
    const expectedAvg = Math.round(
      fixture.expectedKeyAIkis.reduce((a, b) => a + b, 0) / fixture.expectedKeyAIkis.length
    );

    expect(Number(rowA?.press_count)).toBe(9);
    expect(Number(rowA?.median_iki_ms)).toBe(expectedMed);
    expect(Number(rowA?.p90_iki_ms)).toBe(expectedP90);
    expect(expectedMed).not.toBe(expectedAvg);
    expect(expectedP90).not.toBe(1800);

    const detailRes = await analytics.runAdhocQuery(
      "run: keystrokes -> { where: is_valid_iki and expected_key = 'a' aggregate: p25_iki_ms, median_iki_ms, p75_iki_ms, iqr_iki_ms, p90_iki_ms }"
    );
    expect(detailRes.note).toBeUndefined();
    expect(Number(detailRes.rows[0]?.p25_iki_ms)).toBe(Math.round(exactQuantile(fixture.expectedKeyAIkis, 0.25)));
    expect(Number(detailRes.rows[0]?.p75_iki_ms)).toBe(Math.round(exactQuantile(fixture.expectedKeyAIkis, 0.75)));
    expect(Number(detailRes.rows[0]?.iqr_iki_ms)).toBe(
      Math.round(exactQuantile(fixture.expectedKeyAIkis, 0.75) - exactQuantile(fixture.expectedKeyAIkis, 0.25))
    );

    const dwellRes = await analytics.runAdhocQuery(
      "run: keystrokes -> { aggregate: dwell_sample_count, median_dwell_ms, p90_dwell_ms, median_flight_ms, rollover_rate }"
    );
    expect(dwellRes.note).toBeUndefined();
    expect(Number(dwellRes.rows[0]?.dwell_sample_count)).toBe(fixture.expectedDwells.length);
    expect(Number(dwellRes.rows[0]?.median_dwell_ms)).toBe(Math.round(exactQuantile(fixture.expectedDwells, 0.5)));
    expect(Number(dwellRes.rows[0]?.p90_dwell_ms)).toBe(Math.round(exactQuantile(fixture.expectedDwells, 0.9)));
    expect(Number(dwellRes.rows[0]?.median_flight_ms)).toBe(Math.round(exactQuantile(fixture.expectedFlights, 0.5)));
    expect(Number(dwellRes.rows[0]?.rollover_rate)).toBeCloseTo(3 / 8, 4);

    const kanaRes = await analytics.runNamedQuery("yoon_vs_single_kana");
    const singleRow = kanaRes.rows.find((r) => r.kana_group === "SINGLE_KANA");
    expect(singleRow).toBeDefined();
    expect(Number(singleRow?.median_ms)).toBe(Math.round(exactQuantile(fixture.expectedKanaMs, 0.5)));
    expect(Number(singleRow?.p90_ms)).toBe(Math.round(exactQuantile(fixture.expectedKanaMs, 0.9)));
    expect(Number(singleRow?.median_ms)).not.toBe(Number(singleRow?.avg_ms));
  });

  test("executes every registered named query via Malloy/DuckDB and serializes safely to JSON", async () => {
    const queries = analytics.getAvailableQueries();
    expect(queries.length).toBe(23);

    for (const q of queries) {
      const res = await analytics.runNamedQuery(q.name);
      expect(res.engine).toBe("malloy-duckdb");
      expect(res.note).toBeUndefined();
      // Must not throw TypeError on BigInt values
      const serialized = JSON.stringify(res);
      expect(serialized.length).toBeGreaterThan(0);
    }

    // Verify summary sessions are excluded from session views
    const recent = await analytics.runNamedQuery("recent_sessions");
    expect(recent.rows).toHaveLength(2);
    expect(recent.rows.every((r) => r.input_mode !== "summary")).toBe(true);
  });

  test("maintains Malloy vs SQLite fallback parity across core views", async () => {
    const parityChecks: Array<{ name: string; keyFn: (r: Record<string, unknown>) => string }> = [
      { name: "key_bottlenecks", keyFn: (r) => String(r.expected_key) },
      { name: "bigram_bottlenecks", keyFn: (r) => `${r.prev_key}->${r.expected_key}` },
      { name: "fatigue_curve", keyFn: (r) => String(r.quartile) },
      { name: "motion_breakdown", keyFn: (r) => String(r.motion_type) },
      { name: "row_breakdown", keyFn: (r) => String(r.row_group) },
      { name: "row_jump_breakdown", keyFn: (r) => String(r.row_jump) },
      { name: "shift_breakdown", keyFn: (r) => String(r.shift_key) },
      { name: "category_breakdown", keyFn: (r) => String(r.key_category) },
      { name: "layout_biomechanics", keyFn: (r) => `${r.hand}:${r.finger}` },
      { name: "error_class_breakdown", keyFn: (r) => String(r.error_class) },
      { name: "shift_drop_mistakes", keyFn: (r) => `${r.expected_key}->${r.actual_key}` },
      { name: "yoon_vs_single_kana", keyFn: (r) => String(r.kana_group) },
      { name: "mode_breakdown", keyFn: (r) => String(r.input_mode) },
      { name: "session_trend", keyFn: (r) => String(r.id) },
    ];

    for (const check of parityChecks) {
      const malloyRes = await analytics.runNamedQuery(check.name);
      const sqliteRows = analytics.runSqliteFallbackQuery(check.name);

      const mMap = new Map(malloyRes.rows.map((r) => [check.keyFn(r), r]));
      const sMap = new Map(sqliteRows.map((r) => [check.keyFn(r), r]));

      expect([...sMap.keys()].sort(), `${check.name} keys`).toEqual([...mMap.keys()].sort());

      for (const [k, mRow] of mMap.entries()) {
        const sRow = sMap.get(k)!;
        for (const col of ["press_count", "mistake_count", "sample_count", "session_count"]) {
          if (mRow[col] !== undefined) {
            expect(Number(sRow[col]), `${check.name}[${k}].${col}`).toBe(Number(mRow[col]));
          }
        }
        if (mRow.error_rate !== undefined) {
          expect(Number(sRow.error_rate), `${check.name}[${k}].error_rate`).toBeCloseTo(
            Number(mRow.error_rate),
            3
          );
        }
        for (const col of ["median_iki_ms", "p90_iki_ms", "median_ms", "p90_ms"]) {
          if (mRow[col] !== undefined && sRow[col] !== undefined) {
            expect(
              Math.abs(Number(sRow[col]) - Number(mRow[col])),
              `${check.name}[${k}].${col}: sqlite=${sRow[col]} malloy=${mRow[col]}`
            ).toBeLessThanOrEqual(1);
          }
        }
      }
    }
  });
});

describe("TypingServer Malloy schema and session HTTP integration", () => {
  test("serves GET /api/analytics/malloy/schema and persists dwellMs/flightMs via POST /api/sessions", async () => {
    const fixture = buildSkewedDataset();
    const httpTempDir = mkdtempSync(join(tmpdir(), "typing-summary-http-test-"));
    const server = new TypingServer({
      mode: "dev",
      clientMode: "dynamic",
      resourcesDir: REPO_ROOT,
      clientDir: join(REPO_ROOT, "src", "client"),
      malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy"),
      dataDir: httpTempDir,
      dbPath: join(httpTempDir, "http.db"),
      autoOpenBrowser: false,
    });

    try {
      await server.start(0, false);
      const port = server.getPort();
      expect(port).not.toBeNull();
      const baseUrl = `http://127.0.0.1:${port}`;

      const schemaRes = await fetch(`${baseUrl}/api/analytics/malloy/schema`);
      expect(schemaRes.status).toBe(200);
      const schema = (await schemaRes.json()) as MalloySchemaSummary;

      expect(schema.engine).toBe("malloy-duckdb");
      expect(schema.modelPath).toBe("src/analytics/typing.malloy");
      expect(schema.sources.map((s) => s.name).sort()).toEqual([
        "kana_attempts",
        "key_layout",
        "keystrokes",
        "sessions",
      ]);

      for (const source of schema.sources) {
        expect(source.description?.length ?? 0).toBeGreaterThan(0);
        for (const view of source.views) {
          expect(view.snippet).toBe(`run: ${source.name} -> ${view.name}`);
          expect(view.description?.length ?? 0).toBeGreaterThan(0);
          expect(view.outputFields.length).toBeGreaterThan(0);
        }
        for (const measure of source.measures) {
          expect(measure.description?.length ?? 0).toBeGreaterThan(0);
        }
      }

      const postRes = await fetch(`${baseUrl}/api/sessions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(fixture.newSession),
      });
      expect(postRes.status).toBe(201);

      const runRes = await fetch(`${baseUrl}/api/analytics/malloy/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ queryName: "dwell_flight_summary" }),
      });
      expect(runRes.status).toBe(200);
      const queryResult = (await runRes.json()) as {
        engine: string;
        rows: Array<Record<string, unknown>>;
        note?: string;
      };
      expect(queryResult.engine).toBe("malloy-duckdb");
      expect(queryResult.note).toBeUndefined();
      expect(queryResult.rows.length).toBeGreaterThan(0);
    } finally {
      await server.close();
      rmSync(httpTempDir, { recursive: true, force: true });
    }
  });
});
