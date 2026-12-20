import { Database } from "bun:sqlite";
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { MalloyAnalyticsService } from "../src/server/analytics.ts";
import { TypingDatabase } from "../src/server/db.ts";
import type { AppConfig, RomajiTable, SessionSubmission } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const appConfig = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "app.yaml"), "utf-8")
) as AppConfig;
const romajiTable = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
) as RomajiTable;

describe("TypingDatabase dwell_ms/flight_ms migration", () => {
  let tempDir: string;
  let dbPath: string;

  beforeEach(() => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-test-"));
    dbPath = join(tempDir, "legacy.db");
  });

  afterEach(() => {
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("migrates legacy keystrokes table without dwell_ms/flight_ms and preserves NULL rows", async () => {
    // 1. Seed a legacy SQLite DB matching the pre-#11 schema
    const raw = new Database(dbPath, { create: true });
    raw.exec(`
      CREATE TABLE layouts (id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL, updated_at TEXT NOT NULL);
      CREATE TABLE key_layout (
        key_id TEXT PRIMARY KEY, layout_id TEXT NOT NULL, key_char TEXT NOT NULL,
        hand TEXT NOT NULL, finger TEXT NOT NULL, row_name TEXT NOT NULL,
        col_index INTEGER, layer TEXT NOT NULL DEFAULT 'base', needs_shift INTEGER NOT NULL DEFAULT 0, label TEXT
      );
      CREATE TABLE problem_sets (id TEXT PRIMARY KEY, title TEXT NOT NULL, theme TEXT NOT NULL, focus_chars_json TEXT NOT NULL, sentences_json TEXT NOT NULL);
      CREATE TABLE sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, ended_at TEXT NOT NULL,
        problem_set_id TEXT NOT NULL, problem_title TEXT NOT NULL, layout_id TEXT NOT NULL,
        duration_ms INTEGER NOT NULL, sentence_count INTEGER NOT NULL, key_count INTEGER NOT NULL,
        correct_count INTEGER NOT NULL, mistake_count INTEGER NOT NULL, accuracy REAL NOT NULL, kps REAL NOT NULL
      );
      CREATE TABLE keystrokes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, sentence_index INTEGER NOT NULL,
        seq_no INTEGER NOT NULL, expected_key TEXT NOT NULL, actual_key TEXT NOT NULL, is_correct INTEGER NOT NULL,
        prev_key TEXT, iki_ms REAL NOT NULL, key_category TEXT NOT NULL, quartile INTEGER NOT NULL,
        kana_context TEXT NOT NULL, layout_id TEXT NOT NULL, layout_key_id TEXT NOT NULL, prev_layout_key_id TEXT NOT NULL
      );
      INSERT INTO sessions (started_at, ended_at, problem_set_id, problem_title, layout_id, duration_ms, sentence_count, key_count, correct_count, mistake_count, accuracy, kps)
        VALUES ('2026-12-01T00:00:00.000Z', '2026-12-01T00:00:05.000Z', 'legacy', '旧セッション', 'custom-default', 5000, 1, 1, 1, 0, 1.0, 0.2);
      INSERT INTO keystrokes (session_id, sentence_index, seq_no, expected_key, actual_key, is_correct, prev_key, iki_ms, key_category, quartile, kana_context, layout_id, layout_key_id, prev_layout_key_id)
        VALUES (1, 0, 1, 'a', 'a', 1, NULL, 180, 'kana', 1, 'あ', 'custom-default', 'custom-default::a', '');
    `);
    raw.close();

    // 2. Open with TypingDatabase to run automatic migration
    const db = new TypingDatabase(dbPath);
    try {
      const cols = db.db
        .query<{ name: string }, []>("PRAGMA table_info(keystrokes)")
        .all()
        .map((c) => c.name);
      expect(cols).toContain("dwell_ms");
      expect(cols).toContain("flight_ms");

      const legacyRow = db.db
        .query<{ dwell_ms: number | null; flight_ms: number | null }, []>(
          "SELECT dwell_ms, flight_ms FROM keystrokes WHERE id = 1"
        )
        .get();
      expect(legacyRow?.dwell_ms).toBeNull();
      expect(legacyRow?.flight_ms).toBeNull();

      // 3. Save a new session with dwellMs, positive/negative flightMs, and out-of-range values
      const submission: SessionSubmission = {
        problemSetId: "story-midnight-konbini",
        problemTitle: "新計測セッション",
        layoutId: "custom-default",
        startedAt: "2026-12-20T02:00:00.000Z",
        endedAt: "2026-12-20T02:00:05.000Z",
        durationMs: 5000,
        sentenceCount: 1,
        keyCount: 3,
        correctCount: 3,
        mistakeCount: 0,
        accuracy: 1,
        kps: 0.6,
        inputMode: "romaji",
        keystrokes: [
          {
            sentenceIndex: 0,
            seqNo: 1,
            expectedKey: "k",
            actualKey: "k",
            isCorrect: true,
            prevKey: null,
            ikiMs: 120,
            dwellMs: 90.5,
            flightMs: null,
            keyCategory: "kana",
            quartile: 1,
            kanaContext: "か",
            physicalCode: "KeyK",
            shiftKey: false,
          },
          {
            sentenceIndex: 0,
            seqNo: 2,
            expectedKey: "a",
            actualKey: "a",
            isCorrect: true,
            prevKey: "k",
            ikiMs: 70,
            dwellMs: 100,
            flightMs: -20.5, // rollover
            keyCategory: "kana",
            quartile: 1,
            kanaContext: "か",
            physicalCode: "KeyA",
            shiftKey: false,
          },
          {
            sentenceIndex: 0,
            seqNo: 3,
            expectedKey: "s",
            actualKey: "s",
            isCorrect: true,
            prevKey: "a",
            ikiMs: 300,
            dwellMs: 9999, // invalid -> NULL
            flightMs: 15000, // clamped -> 10000
            keyCategory: "kana",
            quartile: 1,
            kanaContext: "さ",
            physicalCode: "KeyS",
            shiftKey: false,
          },
        ],
        kanaAttempts: [],
      };
      db.saveSession(submission);

      const savedRows = db.db
        .query<{ seq_no: number; dwell_ms: number | null; flight_ms: number | null }, []>(
          "SELECT seq_no, dwell_ms, flight_ms FROM keystrokes WHERE session_id = 2 ORDER BY seq_no ASC"
        )
        .all();
      expect(savedRows).toEqual([
        { seq_no: 1, dwell_ms: 90.5, flight_ms: null },
        { seq_no: 2, dwell_ms: 100, flight_ms: -20.5 },
        { seq_no: 3, dwell_ms: null, flight_ms: 10000 },
      ]);

      // 4. Verify Malloy/DuckDB queries handle mixed NULL + valid dwell/flight rows cleanly
      const analytics = new MalloyAnalyticsService(
        db,
        { malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy") },
        romajiTable,
        appConfig
      );
      try {
        const res = await analytics.runAdhocQuery(
          "run: keystrokes -> { aggregate: press_count, dwell_sample_count, avg_dwell_ms, avg_flight_ms, rollover_rate }"
        );
        expect(res.engine).toBe("malloy-duckdb");
        expect(res.note).toBeUndefined();
        expect(res.rows).toHaveLength(1);
        expect(Number(res.rows[0]?.press_count)).toBe(4);
        expect(Number(res.rows[0]?.dwell_sample_count)).toBe(2);
        expect(Number(res.rows[0]?.avg_dwell_ms)).toBe(95);
        expect(Number(res.rows[0]?.avg_flight_ms)).toBe(-21);
        expect(Number(res.rows[0]?.rollover_rate)).toBe(1);
      } finally {
        await analytics.close();
      }
    } finally {
      db.close();
    }
  });
});
