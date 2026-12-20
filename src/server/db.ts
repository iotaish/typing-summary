import { Database } from "bun:sqlite";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { sanitizeDwellMs, sanitizeFlightMs } from "../client/biomechanics.ts";
import type {
  KeyboardLayout,
  KeyMappingEntry,
  KeyMappingSource,
  ObservedKeySample,
  PhysicalCodeSpec,
  ProblemSet,
  SessionSubmission,
  SessionSummaryRow,
} from "../shared/types.ts";

const SOURCE_PRIORITY: Record<KeyMappingSource, number> = {
  inferred: 1,
  preset: 2,
  calibrated: 3,
  manual: 4,
};

export class TypingDatabase {
  public readonly db: Database;
  public readonly dbPath: string;

  constructor(dbPath: string) {
    this.dbPath = dbPath;
    mkdirSync(dirname(dbPath), { recursive: true });
    this.db = new Database(dbPath, { create: true });
    this.db.exec("PRAGMA journal_mode = WAL;");
    this.db.exec("PRAGMA foreign_keys = ON;");
    this.initSchema();
    this.runMigrations();
  }

  private initSchema(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS layouts (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS key_layout (
        key_id TEXT PRIMARY KEY,
        layout_id TEXT NOT NULL,
        key_char TEXT NOT NULL,
        hand TEXT NOT NULL,
        finger TEXT NOT NULL,
        row_name TEXT NOT NULL,
        col_index INTEGER,
        layer TEXT NOT NULL DEFAULT 'base',
        needs_shift INTEGER NOT NULL DEFAULT 0,
        label TEXT,
        source TEXT NOT NULL DEFAULT 'manual',
        physical_code TEXT,
        FOREIGN KEY (layout_id) REFERENCES layouts(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_key_layout_lookup
        ON key_layout(layout_id, key_char);

      CREATE TABLE IF NOT EXISTS problem_sets (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        theme TEXT NOT NULL,
        focus_chars_json TEXT NOT NULL,
        sentences_json TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT NOT NULL,
        ended_at TEXT NOT NULL,
        problem_set_id TEXT NOT NULL,
        problem_title TEXT NOT NULL,
        layout_id TEXT NOT NULL,
        duration_ms INTEGER NOT NULL,
        sentence_count INTEGER NOT NULL,
        key_count INTEGER NOT NULL,
        correct_count INTEGER NOT NULL,
        mistake_count INTEGER NOT NULL,
        accuracy REAL NOT NULL,
        kps REAL NOT NULL
      );

      CREATE TABLE IF NOT EXISTS keystrokes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        sentence_index INTEGER NOT NULL,
        seq_no INTEGER NOT NULL,
        expected_key TEXT NOT NULL,
        actual_key TEXT NOT NULL,
        is_correct INTEGER NOT NULL,
        prev_key TEXT,
        iki_ms REAL NOT NULL,
        key_category TEXT NOT NULL,
        quartile INTEGER NOT NULL,
        kana_context TEXT NOT NULL,
        layout_id TEXT NOT NULL,
        layout_key_id TEXT NOT NULL,
        prev_layout_key_id TEXT NOT NULL,
        physical_code TEXT,
        shift_key INTEGER NOT NULL DEFAULT 0,
        dwell_ms REAL,
        flight_ms REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_keystrokes_session
        ON keystrokes(session_id);
      CREATE INDEX IF NOT EXISTS idx_keystrokes_expected
        ON keystrokes(expected_key);
      CREATE INDEX IF NOT EXISTS idx_keystrokes_bigram
        ON keystrokes(prev_key, expected_key);

      CREATE TABLE IF NOT EXISTS kana_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL,
        sentence_index INTEGER NOT NULL,
        token_index INTEGER NOT NULL,
        kana TEXT NOT NULL,
        chosen_pattern TEXT NOT NULL,
        prev_key TEXT,
        next_kana TEXT,
        total_ms REAL NOT NULL,
        key_count INTEGER NOT NULL,
        mistake_count INTEGER NOT NULL,
        is_clean INTEGER NOT NULL,
        candidate_count INTEGER NOT NULL,
        layout_id TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_kana_attempts_kana
        ON kana_attempts(kana, chosen_pattern);
      CREATE INDEX IF NOT EXISTS idx_kana_attempts_prev
        ON kana_attempts(kana, prev_key, chosen_pattern);
    `);
  }

  private runMigrations(): void {
    const ensureColumn = (table: string, column: string, defSql: string) => {
      const cols = this.db
        .query<{ name: string }, []>(`PRAGMA table_info(${table})`)
        .all();
      if (!cols.some((c) => c.name === column)) {
        this.db.exec(`ALTER TABLE ${table} ADD COLUMN ${column} ${defSql}`);
      }
    };

    ensureColumn("problem_sets", "sort_order", "INTEGER NOT NULL DEFAULT 0");
    ensureColumn("key_layout", "source", "TEXT NOT NULL DEFAULT 'manual'");
    ensureColumn("key_layout", "physical_code", "TEXT");
    ensureColumn("keystrokes", "physical_code", "TEXT");
    ensureColumn("keystrokes", "shift_key", "INTEGER NOT NULL DEFAULT 0");
    ensureColumn("keystrokes", "dwell_ms", "REAL");
    ensureColumn("keystrokes", "flight_ms", "REAL");
    ensureColumn("sessions", "input_mode", "TEXT NOT NULL DEFAULT 'romaji'");
    ensureColumn("sessions", "composition_count", "INTEGER NOT NULL DEFAULT 0");
    ensureColumn("sessions", "backspace_count", "INTEGER NOT NULL DEFAULT 0");
    ensureColumn("sessions", "thinking_ms", "INTEGER NOT NULL DEFAULT 0");
    ensureColumn("sessions", "summary_text", "TEXT");
  }

  public seedFromFiles(rootDir: string): void {
    const problemsPath = join(rootDir, "config", "problems.yaml");
    const problems = Bun.YAML.parse(readFileSync(problemsPath, "utf-8")) as ProblemSet[];
    const upsertProblem = this.db.query(`
      INSERT INTO problem_sets (id, title, theme, focus_chars_json, sentences_json, sort_order)
      VALUES ($id, $title, $theme, $focusChars, $sentences, $sortOrder)
      ON CONFLICT(id) DO UPDATE SET
        title = excluded.title,
        theme = excluded.theme,
        focus_chars_json = excluded.focus_chars_json,
        sentences_json = excluded.sentences_json,
        sort_order = excluded.sort_order
    `);

    const seedProblemsTx = this.db.transaction((list: ProblemSet[]) => {
      const activeIds = new Set(list.map((item) => item.id));
      const existingRows = this.db
        .query<{ id: string }, []>("SELECT id FROM problem_sets")
        .all();
      for (const row of existingRows) {
        if (!activeIds.has(row.id)) {
          this.db.query("DELETE FROM problem_sets WHERE id = ?").run(row.id);
        }
      }

      list.forEach((item, index) => {
        upsertProblem.run({
          $id: item.id,
          $title: item.title,
          $theme: item.theme,
          $focusChars: JSON.stringify(item.focusChars),
          $sentences: JSON.stringify(item.sentences),
          $sortOrder: index,
        });
      });
    });
    seedProblemsTx(problems);

    const templatePath = join(rootDir, "config", "layouts", "custom-template.yaml");
    const template = Bun.YAML.parse(readFileSync(templatePath, "utf-8")) as KeyboardLayout;
    const existing = this.db
      .query<{ count: number }, [string]>("SELECT COUNT(*) as count FROM layouts WHERE id = ?")
      .get(template.id);
    if (!existing || existing.count === 0) {
      this.saveLayout(template);
    }
  }

  public getProblemSets(): ProblemSet[] {
    const rows = this.db
      .query<{
        id: string;
        title: string;
        theme: string;
        focus_chars_json: string;
        sentences_json: string;
      }, []>(
        "SELECT id, title, theme, focus_chars_json, sentences_json FROM problem_sets ORDER BY sort_order ASC, rowid ASC"
      )
      .all();

    return rows.map((row) => ({
      id: row.id,
      title: row.title,
      theme: row.theme,
      focusChars: JSON.parse(row.focus_chars_json) as string[],
      sentences: JSON.parse(row.sentences_json) as ProblemSet["sentences"],
    }));
  }

  public getLayout(layoutId: string): KeyboardLayout | null {
    const layout = this.db
      .query<{ id: string; name: string; description: string }, [string]>(
        "SELECT id, name, description FROM layouts WHERE id = ?"
      )
      .get(layoutId);
    if (!layout) return null;

    const keyRows = this.db
      .query<{
        key_char: string;
        hand: KeyMappingEntry["hand"];
        finger: KeyMappingEntry["finger"];
        row_name: KeyMappingEntry["row"];
        col_index: number | null;
        layer: string;
        needs_shift: number;
        label: string | null;
        source: KeyMappingSource | null;
        physical_code: string | null;
      }, [string]>(
        `SELECT key_char, hand, finger, row_name, col_index, layer, needs_shift, label, source, physical_code
         FROM key_layout WHERE layout_id = ? ORDER BY row_name, col_index, hand, finger, key_char`
      )
      .all(layoutId);

    return {
      id: layout.id,
      name: layout.name,
      description: layout.description,
      keys: keyRows.map((k) => ({
        key: k.key_char,
        hand: k.hand,
        finger: k.finger,
        row: k.row_name,
        col: k.col_index ?? undefined,
        layer: k.layer,
        needsShift: k.needs_shift === 1,
        label: k.label ?? undefined,
        source: k.source ?? "manual",
        physicalCode: k.physical_code ?? undefined,
      })),
    };
  }

  public saveLayout(layout: KeyboardLayout): void {
    const now = new Date().toISOString();
    const tx = this.db.transaction((target: KeyboardLayout) => {
      this.db
        .query(
          `INSERT INTO layouts (id, name, description, updated_at)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             name = excluded.name,
             description = excluded.description,
             updated_at = excluded.updated_at`
        )
        .run(target.id, target.name, target.description, now);

      this.db.query("DELETE FROM key_layout WHERE layout_id = ?").run(target.id);

      const insertKey = this.db.query(`
        INSERT INTO key_layout (
          key_id, layout_id, key_char, hand, finger, row_name, col_index, layer, needs_shift, label, source, physical_code
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);

      for (const entry of target.keys) {
        const normalizedKey = entry.key.toLowerCase();
        const keyId = `${target.id}::${normalizedKey}`;
        insertKey.run(
          keyId,
          target.id,
          normalizedKey,
          entry.hand,
          entry.finger,
          entry.row,
          entry.col ?? null,
          entry.layer ?? "base",
          entry.needsShift ? 1 : 0,
          entry.label ?? entry.key,
          entry.source ?? "manual",
          entry.physicalCode ?? null
        );
      }
    });

    tx(layout);
  }

  public mergeObservedKeys(
    layoutId: string,
    samples: ObservedKeySample[],
    physicalCodes: Record<string, PhysicalCodeSpec>,
    source: KeyMappingSource = "inferred"
  ): {
    added: number;
    updated: number;
    totalMapped: number;
    nonQwertyCount: number;
    firmwareRemapSuspected: boolean;
    layout: KeyboardLayout;
  } {
    const current = this.getLayout(layoutId) ?? {
      id: layoutId,
      name: "自動検出配列",
      description: "打鍵時の物理キーコードから自動構築された配列",
      keys: [],
    };

    const existingMap = new Map<string, KeyMappingEntry>();
    for (const k of current.keys) {
      existingMap.set(k.key.toLowerCase(), k);
    }

    let added = 0;
    let updated = 0;
    let alphaCompared = 0;
    let nonQwertyCount = 0;

    for (const sample of samples) {
      if (sample.shiftKey) continue;
      const keyNorm = sample.key.toLowerCase();
      if (keyNorm.length !== 1) continue;
      const spec = physicalCodes[sample.code];
      if (!spec) continue;

      if (/^[a-z]$/.test(keyNorm) && sample.code.startsWith("Key")) {
        alphaCompared++;
        if (sample.code !== `Key${keyNorm.toUpperCase()}`) {
          nonQwertyCount++;
        }
      }

      const prev = existingMap.get(keyNorm);
      const nextEntry: KeyMappingEntry = {
        key: keyNorm,
        hand: spec.hand,
        finger: spec.finger,
        row: spec.row,
        col: spec.col,
        layer: sample.shiftKey ? "shift" : "base",
        needsShift: sample.shiftKey,
        label: keyNorm,
        source,
        physicalCode: sample.code,
      };

      if (!prev) {
        existingMap.set(keyNorm, nextEntry);
        added++;
      } else {
        const prevPrio = SOURCE_PRIORITY[prev.source ?? "manual"] ?? 4;
        const nextPrio = SOURCE_PRIORITY[source] ?? 1;
        if (nextPrio >= prevPrio && prev.physicalCode !== sample.code) {
          existingMap.set(keyNorm, nextEntry);
          updated++;
        }
      }
    }

    const merged: KeyboardLayout = {
      id: current.id,
      name:
        current.keys.length === 0 && nonQwertyCount > 0
          ? "自動検出配列（非QWERTY検知）"
          : current.name,
      description: current.description,
      keys: [...existingMap.values()],
    };

    if (added > 0 || updated > 0) {
      this.saveLayout(merged);
    }

    const firmwareRemapSuspected = alphaCompared >= 6 && nonQwertyCount === 0;
    return {
      added,
      updated,
      totalMapped: merged.keys.length,
      nonQwertyCount,
      firmwareRemapSuspected,
      layout: merged,
    };
  }

  public saveSession(submission: SessionSubmission): number {
    const tx = this.db.transaction((data: SessionSubmission) => {
      const result = this.db
        .query(
          `INSERT INTO sessions (
            started_at, ended_at, problem_set_id, problem_title, layout_id,
            input_mode, duration_ms, sentence_count, key_count, correct_count,
            mistake_count, accuracy, kps, composition_count, backspace_count, thinking_ms, summary_text
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          data.startedAt,
          data.endedAt,
          data.problemSetId,
          data.problemTitle,
          data.layoutId,
          data.inputMode ?? "romaji",
          Math.round(data.durationMs),
          data.sentenceCount,
          data.keyCount,
          data.correctCount,
          data.mistakeCount,
          data.accuracy,
          data.kps,
          data.compositionCount ?? 0,
          data.backspaceCount ?? 0,
          Math.round(data.thinkingMs ?? 0),
          data.summaryText ?? null
        );

      const sessionId = Number(result.lastInsertRowid);

      const insertStroke = this.db.query(`
        INSERT INTO keystrokes (
          session_id, sentence_index, seq_no, expected_key, actual_key, is_correct,
          prev_key, iki_ms, dwell_ms, flight_ms, key_category, quartile, kana_context,
          layout_id, layout_key_id, prev_layout_key_id, physical_code, shift_key
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);

      for (const stroke of data.keystrokes) {
        const expectedNorm = stroke.expectedKey.toLowerCase();
        const prevNorm = stroke.prevKey ? stroke.prevKey.toLowerCase() : "";
        insertStroke.run(
          sessionId,
          stroke.sentenceIndex,
          stroke.seqNo,
          stroke.expectedKey,
          stroke.actualKey,
          stroke.isCorrect ? 1 : 0,
          stroke.prevKey,
          Math.max(0, Math.min(stroke.ikiMs, 10000)),
          sanitizeDwellMs(stroke.dwellMs),
          sanitizeFlightMs(stroke.flightMs),
          stroke.keyCategory,
          stroke.quartile,
          stroke.kanaContext,
          data.layoutId,
          `${data.layoutId}::${expectedNorm}`,
          prevNorm ? `${data.layoutId}::${prevNorm}` : "",
          stroke.physicalCode ?? null,
          stroke.shiftKey ? 1 : 0
        );
      }

      const insertAttempt = this.db.query(`
        INSERT INTO kana_attempts (
          session_id, sentence_index, token_index, kana, chosen_pattern,
          prev_key, next_kana, total_ms, key_count, mistake_count, is_clean,
          candidate_count, layout_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);

      for (const attempt of data.kanaAttempts) {
        insertAttempt.run(
          sessionId,
          attempt.sentenceIndex,
          attempt.tokenIndex,
          attempt.kana,
          attempt.chosenPattern,
          attempt.prevKey,
          attempt.nextKana,
          Math.max(0, Math.min(attempt.totalMs, 15000)),
          attempt.keyCount,
          attempt.mistakeCount,
          attempt.isClean ? 1 : 0,
          attempt.candidateCount,
          data.layoutId
        );
      }

      return sessionId;
    });

    return tx(submission);
  }

  public getRecentSessions(limit = 30): SessionSummaryRow[] {
    return this.db
      .query<SessionSummaryRow, [number]>(
        `SELECT id, started_at, problem_set_id, problem_title, layout_id,
                COALESCE(input_mode, 'romaji') as input_mode,
                duration_ms, key_count, mistake_count, accuracy, kps,
                COALESCE(composition_count, 0) as composition_count,
                COALESCE(backspace_count, 0) as backspace_count,
                COALESCE(thinking_ms, 0) as thinking_ms
         FROM sessions ORDER BY id DESC LIMIT ?`
      )
      .all(limit);
  }

  public close(): void {
    this.db.close();
  }
}
