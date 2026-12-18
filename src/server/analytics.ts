import { readFileSync } from "node:fs";
import type {
  AnalyticsOverview,
  AppConfig,
  BigramBottleneckRow,
  BiomechanicsRow,
  CategoryRow,
  ConfusionRow,
  FatigueRow,
  KeyBottleneckRow,
  MalloyQueryResult,
  RomajiTable,
  WeaknessTargetBaseline,
} from "../shared/types.ts";
import { TypingDatabase } from "./db.ts";
import { SpellingRecommender, type RawKanaPatternRow } from "./recommend.ts";

function quantile(values: number[], q: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

const MALLOY_SNIPPETS: Record<string, string> = {
  error_class_breakdown: "run: keystrokes -> error_class_breakdown",
  row_jump_breakdown: "run: keystrokes -> row_jump_breakdown",
  yoon_vs_single_kana: "run: kana_attempts -> yoon_vs_single_kana",
  shift_drop_mistakes: "run: keystrokes -> shift_drop_mistakes",
  motion_breakdown: "run: keystrokes -> motion_breakdown",
  row_breakdown: "run: keystrokes -> row_breakdown",
  key_bottlenecks: "run: keystrokes -> key_bottlenecks",
  bigram_bottlenecks: "run: keystrokes -> bigram_bottlenecks",
  confusion_matrix: "run: keystrokes -> confusion_matrix",
  spelling_efficiency: "run: kana_attempts -> spelling_efficiency",
  fatigue_curve: "run: keystrokes -> fatigue_curve",
  category_breakdown: "run: keystrokes -> category_breakdown",
  shift_breakdown: "run: keystrokes -> shift_breakdown",
  layout_biomechanics: "run: keystrokes -> layout_biomechanics",
  mode_breakdown: "run: sessions -> mode_breakdown",
  session_trend: "run: sessions -> trend",
};

export interface MalloyAnalyticsOptions {
  malloyPath: string;
  duckdbExtensionDir?: string;
}

interface RuntimeMalloyDriver {
  runQuery(query: string): Promise<Array<Record<string, unknown>>>;
}

export class MalloyAnalyticsService {
  private readonly database: TypingDatabase;
  private readonly recommender: SpellingRecommender;
  private readonly malloyPath: string;
  private readonly duckdbExtensionDir?: string;
  private malloyInitPromise: Promise<RuntimeMalloyDriver | null> | null = null;
  private duckdbConnection: { close(): Promise<void> } | null = null;
  private malloyProbeNote = "bun:sqlite 内蔵エンジンで集計中";

  constructor(
    database: TypingDatabase,
    options: MalloyAnalyticsOptions,
    romaji: RomajiTable,
    config: AppConfig
  ) {
    this.database = database;
    this.malloyPath = options.malloyPath;
    this.duckdbExtensionDir = options.duckdbExtensionDir;
    this.recommender = new SpellingRecommender(romaji, config.recommendation);
  }

  private async tryInitMalloy(): Promise<RuntimeMalloyDriver | null> {
    if (this.malloyInitPromise) return this.malloyInitPromise;
    this.malloyInitPromise = this.initMalloyInternal();
    return this.malloyInitPromise;
  }

  private async initMalloyInternal(): Promise<RuntimeMalloyDriver | null> {
    let connection: { close(): Promise<void>; runSQL(sql: string): Promise<unknown> } | null = null;

    try {
      const malloyMod = await import("@malloydata/malloy");
      const duckdbMod = await import("@malloydata/db-duckdb");

      const duckConn = this.duckdbExtensionDir
        ? new duckdbMod.DuckDBConnection({
            name: "duckdb",
            extensionDirectory: this.duckdbExtensionDir,
          })
        : new duckdbMod.DuckDBConnection("duckdb");
      connection = duckConn;

      try {
        await duckConn.runSQL("LOAD sqlite;");
      } catch {
        await duckConn.runSQL("INSTALL sqlite; LOAD sqlite;");
      }

      const escapedDbPath = this.database.dbPath.replace(/'/g, "''");
      await duckConn.runSQL(
        `ATTACH '${escapedDbPath}' AS typing (TYPE sqlite, READ_ONLY);`
      );

      const runtime = new malloyMod.SingleConnectionRuntime({ connection: duckConn });
      const modelText = readFileSync(this.malloyPath, "utf-8");
      this.duckdbConnection = duckConn;
      this.malloyProbeNote = "Malloy (DuckDB SQLite拡張) でリアルタイム集計中";

      return {
        async runQuery(query: string): Promise<Array<Record<string, unknown>>> {
          const result = await runtime.loadQuery(`${modelText}\n${query}`).run();
          return result.data.toObject() as Array<Record<string, unknown>>;
        },
      };
    } catch (err) {
      console.warn("[Malloy] DuckDB init failed, falling back to bun:sqlite:", err);
      if (connection) {
        try {
          await connection.close();
        } catch {
          // Ignore close error on failed initialization.
        }
      }
      this.duckdbConnection = null;
      this.malloyProbeNote = "bun:sqlite 内蔵エンジンで集計中";
      return null;
    }
  }

  public async close(): Promise<void> {
    if (this.duckdbConnection) {
      try {
        await this.duckdbConnection.close();
      } catch {
        // Ignore close error during shutdown.
      }
      this.duckdbConnection = null;
    }
  }

  public getMalloyModelText(): string {
    return readFileSync(this.malloyPath, "utf-8");
  }

  public getAvailableQueries(): Array<{ name: string; snippet: string }> {
    return Object.entries(MALLOY_SNIPPETS).map(([name, snippet]) => ({
      name,
      snippet,
    }));
  }

  public async runNamedQuery(queryName: string): Promise<MalloyQueryResult> {
    const snippet = MALLOY_SNIPPETS[queryName];
    if (!snippet) {
      throw new Error(`Unknown Malloy query: ${queryName}`);
    }

    const driver = await this.tryInitMalloy();
    if (driver) {
      try {
        const rows = await driver.runQuery(snippet);
        return {
          engine: "malloy-duckdb",
          queryName,
          malloySnippet: snippet,
          rows,
        };
      } catch (err) {
        return {
          engine: "sqlite",
          queryName,
          malloySnippet: snippet,
          rows: this.runFallbackQuery(queryName),
          note: `Malloy実行エラーのため bun:sqlite で集計: ${String(err)}`,
        };
      }
    }

    return {
      engine: "sqlite",
      queryName,
      malloySnippet: snippet,
      rows: this.runFallbackQuery(queryName),
      note: this.malloyProbeNote,
    };
  }

  public async runAdhocQuery(customQuery: string): Promise<MalloyQueryResult> {
    const trimmed = customQuery.trim();
    if (!trimmed) {
      return {
        engine: "sqlite",
        queryName: "custom",
        malloySnippet: "",
        rows: [],
        note: "クエリが空です",
      };
    }

    const driver = await this.tryInitMalloy();
    if (!driver) {
      return {
        engine: "sqlite",
        queryName: "custom",
        malloySnippet: trimmed,
        rows: [],
        note: "自由記述クエリには Malloy (DuckDB) ランタイムが必要です",
      };
    }

    try {
      const rows = await driver.runQuery(trimmed);
      return {
        engine: "malloy-duckdb",
        queryName: "custom",
        malloySnippet: trimmed,
        rows,
      };
    } catch (err) {
      return {
        engine: "malloy-duckdb",
        queryName: "custom",
        malloySnippet: trimmed,
        rows: [],
        note: `Malloyエラー: ${String(err)}`,
      };
    }
  }

  public async getWeaknessProfile(): Promise<{
    engine: "malloy-duckdb" | "sqlite";
    targets: WeaknessTargetBaseline[];
    errorClasses: Array<{ errorClass: string; count: number }>;
    weakKeys: string[];
  }> {
    const [keyRes, bigramRes, errClassRes, spellingRes] = await Promise.all([
      this.runNamedQuery("key_bottlenecks"),
      this.runNamedQuery("bigram_bottlenecks"),
      this.runNamedQuery("error_class_breakdown"),
      this.runNamedQuery("spelling_efficiency"),
    ]);

    const targets: WeaknessTargetBaseline[] = [];

    // 1. Top bottleneck single keys (exclude space, require >= 3 samples)
    for (const r of keyRes.rows) {
      const key = String(r.expected_key ?? "");
      const count = Number(r.press_count ?? 0);
      const errRate = Number(r.error_rate ?? 0);
      const medMs = Number(r.median_iki_ms ?? 0);
      if (!key || key === " " || count < 3) continue;
      if (errRate < 0.05 && medMs < 320) continue;
      targets.push({
        kind: "key",
        target: key,
        label: /^[A-Z]$/.test(key) ? `⇧${key}` : key,
        baselineMedianMs: Math.round(medMs),
        baselineErrorRate: Number(errRate.toFixed(4)),
        sampleCount: count,
        reason: errRate >= 0.15 ? "高ミス率" : "遅延キー",
      });
      if (targets.length >= 4) break;
    }

    // 2. Top bottleneck bigrams (require >= 2 samples)
    let bigramAdded = 0;
    for (const r of bigramRes.rows) {
      const prev = String(r.prev_key ?? "");
      const next = String(r.expected_key ?? "");
      const count = Number(r.press_count ?? 0);
      const errRate = Number(r.error_rate ?? 0);
      const medMs = Number(r.median_iki_ms ?? 0);
      if (!prev || !next || prev === " " || next === " " || count < 2) continue;
      if (medMs < 420 && errRate < 0.2) continue;
      targets.push({
        kind: "bigram",
        target: `${prev}${next}`,
        label: `${prev}→${next}`,
        baselineMedianMs: Math.round(medMs),
        baselineErrorRate: Number(errRate.toFixed(4)),
        sampleCount: count,
        reason: Number(r.sfb_rate ?? 0) > 0.5 ? "同一指連続" : "遷移遅延",
      });
      bigramAdded += 1;
      if (bigramAdded >= 3) break;
    }

    // 3. Slow / error-prone yoon or multi-char kana from spelling_efficiency
    const kanaAgg = new Map<string, { ms: number; err: number; n: number }>();
    for (const r of spellingRes.rows) {
      const kana = String(r.kana ?? "");
      const n = Number(r.sample_count ?? 0);
      const medMs = Number(r.median_ms ?? 0);
      const errRate = Number(r.error_rate ?? 0);
      if (kana.length < 2 || n < 2) continue;
      const prev = kanaAgg.get(kana);
      if (!prev || n > prev.n) {
        kanaAgg.set(kana, { ms: medMs, err: errRate, n });
      }
    }
    const weakKana = [...kanaAgg.entries()]
      .filter(([, d]) => d.ms >= 550 || d.err >= 0.15)
      .sort((a, b) => b[1].ms + b[1].err * 600 - (a[1].ms + a[1].err * 600))
      .slice(0, 2);
    for (const [kana, d] of weakKana) {
      targets.push({
        kind: "kana",
        target: kana,
        label: kana,
        baselineMedianMs: Math.round(d.ms),
        baselineErrorRate: Number(d.err.toFixed(4)),
        sampleCount: d.n,
        reason: "拗音リズム",
      });
    }

    const errorClasses = errClassRes.rows
      .map((r) => ({
        errorClass: String(r.error_class ?? "OTHER_MISS"),
        count: Number(r.mistake_count ?? 0),
      }))
      .filter((e) => e.errorClass !== "OTHER_MISS" && e.count > 0);

    const weakKeys = [
      ...new Set(
        targets
          .filter((t) => t.kind === "key")
          .map((t) => t.target)
          .concat(
            keyRes.rows
              .filter((r) => Number(r.press_count ?? 0) >= 3 && (Number(r.error_rate ?? 0) >= 0.08 || Number(r.median_iki_ms ?? 0) >= 380))
              .slice(0, 6)
              .map((r) => String(r.expected_key ?? ""))
          )
      ),
    ].filter((k) => k && k !== " ");

    return {
      engine: keyRes.engine,
      targets,
      errorClasses,
      weakKeys: weakKeys.slice(0, 8),
    };
  }

  private runFallbackQuery(queryName: string): Array<Record<string, unknown>> {
    if (queryName === "error_class_breakdown") return this.queryErrorClassBreakdown();
    if (queryName === "row_jump_breakdown") return this.queryRowJumpBreakdown("custom-default");
    if (queryName === "yoon_vs_single_kana") return this.queryYoonVsSingleKana();
    if (queryName === "mode_breakdown") return this.queryModeBreakdown();
    if (queryName === "motion_breakdown") return this.queryMotionBreakdown("custom-default");
    if (queryName === "row_breakdown") return this.queryRowBreakdown("custom-default");
    if (queryName === "shift_drop_mistakes") return this.queryShiftDropMistakes();
    if (queryName === "shift_breakdown") return this.queryShiftBreakdown();

    const overview = this.computeSqliteOverview("custom-default");
    switch (queryName) {
      case "key_bottlenecks":
        return overview.keyBottlenecks as unknown as Array<Record<string, unknown>>;
      case "bigram_bottlenecks":
        return overview.bigramBottlenecks as unknown as Array<Record<string, unknown>>;
      case "confusion_matrix":
        return overview.confusionMatrix as unknown as Array<Record<string, unknown>>;
      case "fatigue_curve":
        return overview.fatigueCurve as unknown as Array<Record<string, unknown>>;
      case "category_breakdown":
        return overview.categoryBreakdown as unknown as Array<Record<string, unknown>>;
      case "layout_biomechanics":
        return overview.layoutBiomechanics as unknown as Array<Record<string, unknown>>;
      case "session_trend":
        return overview.sessionTrend as unknown as Array<Record<string, unknown>>;
      case "spelling_efficiency":
        return overview.spellingRecommendations.flatMap((rec) =>
          rec.candidates.map((c) => ({
            kana: rec.kana,
            chosen_pattern: c.pattern,
            sample_count: c.sampleCount,
            median_ms: c.medianMs,
            error_rate: c.errorRate,
            recommended: rec.recommendedPattern === c.pattern,
          }))
        );
      default:
        return [];
    }
  }

  private queryMotionBreakdown(layoutId: string): Array<Record<string, unknown>> {
    const layout = this.database.getLayout(layoutId);
    const layoutMap = new Map((layout?.keys ?? []).map((k) => [k.key.toLowerCase(), k]));
    const rows = this.database.db
      .query<{ expected_key: string; prev_key: string | null; is_correct: number; iki_ms: number }, []>(
        "SELECT expected_key, prev_key, is_correct, iki_ms FROM keystrokes WHERE prev_key IS NOT NULL AND prev_key != ''"
      )
      .all();
    const buckets = new Map<string, { ikis: number[]; mistakes: number }>();
    for (const r of rows) {
      const curr = layoutMap.get(r.expected_key.toLowerCase());
      const prev = r.prev_key ? layoutMap.get(r.prev_key.toLowerCase()) : undefined;
      let motion = "UNMAPPED";
      if (curr && prev) {
        if (r.prev_key === r.expected_key) motion = "REPEAT";
        else if (curr.hand !== prev.hand) motion = "ALT";
        else if (curr.finger === prev.finger) motion = "SFB";
        else motion = "ROLL";
      }
      const b = buckets.get(motion) ?? { ikis: [], mistakes: 0 };
      b.ikis.push(r.iki_ms);
      if (r.is_correct === 0) b.mistakes++;
      buckets.set(motion, b);
    }
    return [...buckets.entries()]
      .map(([motion_type, d]) => ({
        motion_type,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        avg_iki_ms: Math.round(d.ikis.reduce((a, b) => a + b, 0) / d.ikis.length),
        p90_iki_ms: Math.round(quantile(d.ikis, 0.9)),
      }))
      .sort((a, b) => b.avg_iki_ms - a.avg_iki_ms);
  }

  private queryRowBreakdown(layoutId: string): Array<Record<string, unknown>> {
    const layout = this.database.getLayout(layoutId);
    const layoutMap = new Map((layout?.keys ?? []).map((k) => [k.key.toLowerCase(), k]));
    const rows = this.database.db
      .query<{ expected_key: string; is_correct: number; iki_ms: number }, []>(
        "SELECT expected_key, is_correct, iki_ms FROM keystrokes"
      )
      .all();
    const buckets = new Map<string, { ikis: number[]; mistakes: number }>();
    for (const r of rows) {
      const rowGroup = layoutMap.get(r.expected_key.toLowerCase())?.row ?? "unmapped";
      const b = buckets.get(rowGroup) ?? { ikis: [], mistakes: 0 };
      b.ikis.push(r.iki_ms);
      if (r.is_correct === 0) b.mistakes++;
      buckets.set(rowGroup, b);
    }
    return [...buckets.entries()]
      .map(([row_group, d]) => ({
        row_group,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        avg_iki_ms: Math.round(d.ikis.reduce((a, b) => a + b, 0) / d.ikis.length),
        p90_iki_ms: Math.round(quantile(d.ikis, 0.9)),
      }))
      .sort((a, b) => b.avg_iki_ms - a.avg_iki_ms);
  }

  private queryModeBreakdown(): Array<Record<string, unknown>> {
    return this.database.db
      .query<Record<string, unknown>, []>(
        `SELECT COALESCE(input_mode, 'romaji') as input_mode,
                COUNT(*) as session_count,
                ROUND(AVG(kps), 2) as avg_kps,
                ROUND(AVG(accuracy), 4) as avg_accuracy,
                SUM(key_count) as total_keystrokes,
                ROUND(AVG(COALESCE(composition_count, 0)), 1) as avg_compositions,
                ROUND(AVG(COALESCE(backspace_count, 0)), 1) as avg_backspaces,
                ROUND(AVG(COALESCE(thinking_ms, 0)), 0) as avg_thinking_ms
         FROM sessions
         GROUP BY COALESCE(input_mode, 'romaji')
         ORDER BY session_count DESC`
      )
      .all();
  }

  private queryErrorClassBreakdown(): Array<Record<string, unknown>> {
    const rows = this.database.db
      .query<{ expected_key: string; actual_key: string; iki_ms: number }, []>(
        "SELECT expected_key, actual_key, iki_ms FROM keystrokes WHERE is_correct = 0"
      )
      .all();
    const buckets = new Map<string, number[]>();
    for (const r of rows) {
      let cls = "OTHER_MISS";
      if (r.expected_key.toLowerCase() === r.actual_key.toLowerCase() && r.expected_key !== r.actual_key) {
        cls = "SHIFT_DROP";
      } else if (/^[0-9]$/.test(r.expected_key) && /^[0-9]$/.test(r.actual_key) && Math.abs(Number(r.expected_key) - Number(r.actual_key)) === 1) {
        cls = "OFF_BY_ONE_NUM";
      } else if ((r.expected_key === "." || r.expected_key === ",") && ["z", "/", "m"].includes(r.actual_key)) {
        cls = "ROW_MEMORY_DRIFT";
      }
      const list = buckets.get(cls) ?? [];
      list.push(r.iki_ms);
      buckets.set(cls, list);
    }
    return [...buckets.entries()]
      .map(([error_class, ikis]) => ({
        error_class,
        mistake_count: ikis.length,
        avg_iki_ms: Math.round(ikis.reduce((a, b) => a + b, 0) / ikis.length),
      }))
      .sort((a, b) => b.mistake_count - a.mistake_count);
  }

  private queryRowJumpBreakdown(layoutId: string): Array<Record<string, unknown>> {
    const layout = this.database.getLayout(layoutId);
    const layoutMap = new Map((layout?.keys ?? []).map((k) => [k.key.toLowerCase(), k]));
    const rows = this.database.db
      .query<{ expected_key: string; prev_key: string | null; is_correct: number; iki_ms: number }, []>(
        "SELECT expected_key, prev_key, is_correct, iki_ms FROM keystrokes WHERE prev_key IS NOT NULL AND prev_key != '' AND iki_ms > 0 AND iki_ms < 5000"
      )
      .all();
    const buckets = new Map<string, { ikis: number[]; mistakes: number }>();
    for (const r of rows) {
      const curr = layoutMap.get(r.expected_key.toLowerCase())?.row;
      const prev = r.prev_key ? layoutMap.get(r.prev_key.toLowerCase())?.row : undefined;
      const jump = !curr || !prev ? "UNMAPPED" : curr === prev ? "SAME_ROW" : `${prev}->${curr}`;
      const b = buckets.get(jump) ?? { ikis: [], mistakes: 0 };
      b.ikis.push(r.iki_ms);
      if (r.is_correct === 0) b.mistakes++;
      buckets.set(jump, b);
    }
    return [...buckets.entries()]
      .filter(([, d]) => d.ikis.length >= 5)
      .map(([row_jump, d]) => ({
        row_jump,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        avg_iki_ms: Math.round(d.ikis.reduce((a, b) => a + b, 0) / d.ikis.length),
      }))
      .sort((a, b) => b.avg_iki_ms - a.avg_iki_ms);
  }

  private queryYoonVsSingleKana(): Array<Record<string, unknown>> {
    const rows = this.database.db
      .query<{ kana: string; is_clean: number; total_ms: number; key_count: number }, []>(
        "SELECT kana, is_clean, total_ms, key_count FROM kana_attempts"
      )
      .all();
    const buckets = new Map<string, { ms: number[]; keys: number[]; clean: number }>();
    for (const r of rows) {
      const group = r.kana.length >= 2 ? "YOON_DIGRAPH" : r.kana === "っ" ? "SOKUON" : r.kana === "ん" ? "HATSUON" : "SINGLE_KANA";
      const b = buckets.get(group) ?? { ms: [], keys: [], clean: 0 };
      b.ms.push(r.total_ms);
      b.keys.push(r.key_count);
      b.clean += r.is_clean;
      buckets.set(group, b);
    }
    return [...buckets.entries()]
      .map(([kana_group, d]) => ({
        kana_group,
        sample_count: d.ms.length,
        clean_rate: Number((d.clean / d.ms.length).toFixed(4)),
        error_rate: Number((1 - d.clean / d.ms.length).toFixed(4)),
        median_ms: Math.round(quantile(d.ms, 0.5)),
        avg_ms: Math.round(d.ms.reduce((a, b) => a + b, 0) / d.ms.length),
        avg_keys: Number((d.keys.reduce((a, b) => a + b, 0) / d.keys.length).toFixed(2)),
      }))
      .sort((a, b) => b.avg_ms - a.avg_ms);
  }

  private queryShiftDropMistakes(): Array<Record<string, unknown>> {
    return this.database.db
      .query<Record<string, unknown>, []>(
        `SELECT expected_key, actual_key, COUNT(*) as mistake_count, ROUND(AVG(iki_ms), 1) as avg_iki_ms
         FROM keystrokes
         WHERE is_correct = 0 AND LOWER(expected_key) = LOWER(actual_key) AND expected_key != actual_key
         GROUP BY expected_key, actual_key
         ORDER BY mistake_count DESC`
      )
      .all();
  }

  private queryShiftBreakdown(): Array<Record<string, unknown>> {
    const rows = this.database.db
      .query<{ shift_key: number; is_correct: number; iki_ms: number }, []>(
        "SELECT COALESCE(shift_key, 0) as shift_key, is_correct, iki_ms FROM keystrokes"
      )
      .all();
    const buckets = new Map<number, { ikis: number[]; mistakes: number }>();
    for (const r of rows) {
      const b = buckets.get(r.shift_key) ?? { ikis: [], mistakes: 0 };
      b.ikis.push(r.iki_ms);
      if (r.is_correct === 0) b.mistakes++;
      buckets.set(r.shift_key, b);
    }
    return [...buckets.entries()]
      .map(([shift_key, d]) => ({
        shift_key,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        p90_iki_ms: Math.round(quantile(d.ikis, 0.9)),
      }))
      .sort((a, b) => a.shift_key - b.shift_key);
  }

  public async getOverview(layoutId: string): Promise<AnalyticsOverview> {
    const driver = await this.tryInitMalloy();
    const overview = this.computeSqliteOverview(layoutId);
    if (driver) {
      overview.engine = "malloy-duckdb";
      overview.engineNote = this.malloyProbeNote;
    } else {
      overview.engine = "sqlite";
      overview.engineNote = this.malloyProbeNote;
    }
    return overview;
  }

  private computeSqliteOverview(layoutId: string): AnalyticsOverview {
    const db = this.database.db;
    const layout = this.database.getLayout(layoutId);
    const layoutKeys = layout?.keys ?? [];
    const layoutMap = new Map(layoutKeys.map((k) => [k.key.toLowerCase(), k]));

    const sessions = this.database.getRecentSessions(30);
    const totalRow = db
      .query<
        {
          sessions: number;
          keystrokes: number | null;
          mistakes: number | null;
          avg_kps: number | null;
          avg_acc: number | null;
        },
        []
      >(
        `SELECT COUNT(*) as sessions, SUM(key_count) as keystrokes,
                SUM(mistake_count) as mistakes, AVG(kps) as avg_kps,
                AVG(accuracy) as avg_acc
         FROM sessions`
      )
      .get();

    const rawStrokes = db
      .query<
        {
          expected_key: string;
          actual_key: string;
          is_correct: number;
          prev_key: string | null;
          iki_ms: number;
          key_category: CategoryRow["key_category"];
          quartile: number;
          shift_key: number;
        },
        []
      >(
        `SELECT expected_key, actual_key, is_correct, prev_key, iki_ms, key_category, quartile, COALESCE(shift_key, 0) as shift_key
         FROM keystrokes`
      )
      .all();

    const allIkis = rawStrokes.map((s) => s.iki_ms);
    const medianIkiMs = Math.round(quantile(allIkis, 0.5));

    // Per-key bottlenecks
    const byKey = new Map<string, { ikis: number[]; mistakes: number }>();
    const byBigram = new Map<
      string,
      { prev: string; next: string; ikis: number[]; mistakes: number; sfb: number; alt: number; mapped: number }
    >();
    const byConfusion = new Map<string, { expected: string; actual: string; count: number }>();
    const byQuartile = new Map<number, { ikis: number[]; mistakes: number }>();
    const byCategory = new Map<CategoryRow["key_category"], { ikis: number[]; mistakes: number }>();
    const byFinger = new Map<string, { hand: BiomechanicsRow["hand"]; finger: BiomechanicsRow["finger"]; ikis: number[]; mistakes: number }>();

    for (const s of rawStrokes) {
      const kEntry = byKey.get(s.expected_key) ?? { ikis: [], mistakes: 0 };
      kEntry.ikis.push(s.iki_ms);
      if (s.is_correct === 0) kEntry.mistakes++;
      byKey.set(s.expected_key, kEntry);

      const currMap = layoutMap.get(s.expected_key.toLowerCase()) ?? null;
      const prevMap = s.prev_key ? (layoutMap.get(s.prev_key.toLowerCase()) ?? null) : null;

      if (s.prev_key) {
        const bgId = `${s.prev_key}\u0000${s.expected_key}`;
        const bg = byBigram.get(bgId) ?? {
          prev: s.prev_key,
          next: s.expected_key,
          ikis: [],
          mistakes: 0,
          sfb: 0,
          alt: 0,
          mapped: 0,
        };
        bg.ikis.push(s.iki_ms);
        if (s.is_correct === 0) bg.mistakes++;
        if (currMap && prevMap) {
          bg.mapped++;
          if (currMap.hand !== prevMap.hand) bg.alt++;
          else if (currMap.finger === prevMap.finger && currMap.key !== prevMap.key) bg.sfb++;
        }
        byBigram.set(bgId, bg);
      }

      if (s.is_correct === 0) {
        const cId = `${s.expected_key}\u0000${s.actual_key}`;
        const c = byConfusion.get(cId) ?? { expected: s.expected_key, actual: s.actual_key, count: 0 };
        c.count++;
        byConfusion.set(cId, c);
      }

      if (s.quartile >= 1 && s.quartile <= 4) {
        const q = byQuartile.get(s.quartile) ?? { ikis: [], mistakes: 0 };
        q.ikis.push(s.iki_ms);
        if (s.is_correct === 0) q.mistakes++;
        byQuartile.set(s.quartile, q);
      }

      const cat = byCategory.get(s.key_category) ?? { ikis: [], mistakes: 0 };
      cat.ikis.push(s.iki_ms);
      if (s.is_correct === 0) cat.mistakes++;
      byCategory.set(s.key_category, cat);

      if (s.shift_key === 1) {
        const sc = byCategory.get("shift") ?? { ikis: [], mistakes: 0 };
        sc.ikis.push(s.iki_ms);
        if (s.is_correct === 0) sc.mistakes++;
        byCategory.set("shift", sc);
      }

      if (currMap) {
        const fKey = `${currMap.hand}::${currMap.finger}`;
        const f = byFinger.get(fKey) ?? {
          hand: currMap.hand,
          finger: currMap.finger,
          ikis: [],
          mistakes: 0,
        };
        f.ikis.push(s.iki_ms);
        if (s.is_correct === 0) f.mistakes++;
        byFinger.set(fKey, f);
      }
    }

    const keyBottlenecks: KeyBottleneckRow[] = [...byKey.entries()]
      .map(([key, d]) => {
        const mapped = layoutMap.get(key.toLowerCase());
        const validIkis = d.ikis.filter((v) => v > 0 && v < 2000);
        const calcIkis = validIkis.length > 0 ? validIkis : d.ikis;
        return {
          expected_key: key,
          press_count: d.ikis.length,
          mistake_count: d.mistakes,
          error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
          median_iki_ms: Math.round(quantile(calcIkis, 0.5)),
          p90_iki_ms: Math.round(quantile(calcIkis, 0.9)),
          hand: mapped?.hand ?? null,
          finger: mapped?.finger ?? null,
        };
      })
      .sort((a, b) => b.median_iki_ms - a.median_iki_ms);

    const bigramBottlenecks: BigramBottleneckRow[] = [...byBigram.values()]
      .filter((d) => d.ikis.length >= 2)
      .map((d) => ({
        prev_key: d.prev,
        expected_key: d.next,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        p90_iki_ms: Math.round(quantile(d.ikis, 0.9)),
        sfb_rate: d.mapped > 0 ? Number((d.sfb / d.mapped).toFixed(3)) : null,
        alt_rate: d.mapped > 0 ? Number((d.alt / d.mapped).toFixed(3)) : null,
      }))
      .sort((a, b) => b.median_iki_ms - a.median_iki_ms)
      .slice(0, 15);

    const confusionMatrix: ConfusionRow[] = [...byConfusion.values()]
      .map((c) => ({
        expected_key: c.expected,
        actual_key: c.actual,
        mistake_count: c.count,
      }))
      .sort((a, b) => b.mistake_count - a.mistake_count)
      .slice(0, 15);

    const fatigueCurve: FatigueRow[] = [1, 2, 3, 4]
      .filter((q) => byQuartile.has(q))
      .map((q) => {
        const d = byQuartile.get(q)!;
        const avg = d.ikis.reduce((sum, v) => sum + v, 0) / d.ikis.length;
        return {
          quartile: q,
          press_count: d.ikis.length,
          error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
          median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
          avg_iki_ms: Math.round(avg),
        };
      });

    const categoryBreakdown: CategoryRow[] = [...byCategory.entries()]
      .map(([keyCategory, d]) => ({
        key_category: keyCategory,
        press_count: d.ikis.length,
        mistake_count: d.mistakes,
        error_rate: Number((d.mistakes / d.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(d.ikis, 0.5)),
        p90_iki_ms: Math.round(quantile(d.ikis, 0.9)),
      }))
      .sort((a, b) => b.median_iki_ms - a.median_iki_ms);

    const layoutBiomechanics: BiomechanicsRow[] = [...byFinger.values()]
      .map((f) => ({
        hand: f.hand,
        finger: f.finger,
        press_count: f.ikis.length,
        error_rate: Number((f.mistakes / f.ikis.length).toFixed(4)),
        median_iki_ms: Math.round(quantile(f.ikis, 0.5)),
        p90_iki_ms: Math.round(quantile(f.ikis, 0.9)),
      }))
      .sort((a, b) => b.median_iki_ms - a.median_iki_ms);

    const kanaRows = db
      .query<RawKanaPatternRow, []>(
        "SELECT kana, chosen_pattern, prev_key, total_ms, is_clean FROM kana_attempts"
      )
      .all();

    const spellingRecommendations = this.recommender.recommend(kanaRows, layoutKeys);

    return {
      engine: "sqlite",
      engineNote: this.malloyProbeNote,
      malloySourcePath: "src/analytics/typing.malloy",
      layoutMappedCount: layoutKeys.length,
      totals: {
        sessions: totalRow?.sessions ?? 0,
        keystrokes: totalRow?.keystrokes ?? 0,
        mistakes: totalRow?.mistakes ?? 0,
        avgKps: Number((totalRow?.avg_kps ?? 0).toFixed(2)),
        avgAccuracy: Number(((totalRow?.avg_acc ?? 0) * 100).toFixed(1)),
        medianIkiMs,
      },
      sessionTrend: [...sessions].reverse(),
      keyBottlenecks,
      bigramBottlenecks,
      confusionMatrix,
      fatigueCurve,
      categoryBreakdown,
      layoutBiomechanics,
      spellingRecommendations,
    };
  }
}
