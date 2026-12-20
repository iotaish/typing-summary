import type {
  GuardedMalloyQueryResult,
  MalloyDiagnostic,
  MalloyDiagnosticRange,
  MalloySourceSchema,
  MalloyValidationResult,
} from "../shared/types.ts";

export const DEFAULT_ROW_LIMIT = 50;
export const MAX_ROW_LIMIT = 200;
export const DEFAULT_TIMEOUT_MS = 5000;
export const MAX_QUERY_LENGTH = 4000;

export interface MalloyGuardOptions {
  defaultRowLimit?: number;
  maxRowLimit?: number;
  defaultTimeoutMs?: number;
  maxQueryLength?: number;
}

export interface MalloyCompilerProblem {
  code: string;
  severity: string;
  message: string;
  range?: MalloyDiagnosticRange;
}

export interface RestrictedMalloyCompiler {
  compileRestricted(query: string): Promise<{
    ok: boolean;
    sql?: string;
    problems: MalloyCompilerProblem[];
  }>;
  runRestricted(query: string, rowLimit: number): Promise<Array<Record<string, unknown>>>;
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;

  let prev = new Array<number>(n + 1);
  let curr = new Array<number>(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j]! + 1, curr[j - 1]! + 1, prev[j - 1]! + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n]!;
}

/**
 * Ranks candidate Malloy identifiers closest to an unknown token using
 * substring overlap and Levenshtein edit distance.
 */
export function computeFieldSuggestions(
  token: string,
  candidates: string[],
  maxResults = 5
): string[] {
  const needle = token.trim().toLowerCase();
  if (!needle) return [];

  const unique = [...new Set(candidates.filter((c) => c.length > 0))];
  const scored = unique
    .map((candidate) => {
      const lower = candidate.toLowerCase();
      const dist = levenshtein(needle, lower);
      const isSubstring = lower.includes(needle) || needle.includes(lower);
      const maxLen = Math.max(needle.length, lower.length);
      const threshold = Math.max(2, Math.floor(maxLen * 0.55));
      return { candidate, dist, isSubstring, threshold };
    })
    .filter((entry) => entry.isSubstring || entry.dist <= entry.threshold)
    .sort((a, b) => {
      if (a.isSubstring !== b.isSubstring) return a.isSubstring ? -1 : 1;
      if (a.dist !== b.dist) return a.dist - b.dist;
      return a.candidate.localeCompare(b.candidate);
    });

  return scored.slice(0, maxResults).map((entry) => entry.candidate);
}

function collectCandidateNames(schemaSources: MalloySourceSchema[]): string[] {
  const names = new Set<string>();
  for (const source of schemaSources) {
    names.add(source.name);
    for (const join of source.joins) {
      names.add(join.name);
    }
    for (const dim of source.dimensions) {
      names.add(dim.name);
    }
    for (const measure of source.measures) {
      names.add(measure.name);
    }
    for (const view of source.views) {
      names.add(view.name);
    }
  }
  return [...names];
}

function stripCommentsAndStrings(query: string): string {
  return query
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/\/\/[^\n]*/g, " ")
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/"(?:\\.|[^"\\])*"/g, '""');
}

function extractUndefinedIdentifier(message: string): string | null {
  const quoted = /'([^']+)'\s+is not defined/i.exec(message);
  if (quoted?.[1]) return quoted[1];
  const backtick = /`([^`]+)`\s+is not defined/i.exec(message);
  if (backtick?.[1]) return backtick[1];
  const viewErr = /cannot find\s+(?:view|field|source)\s+['`]?([\w.]+)['`]?/i.exec(message);
  if (viewErr?.[1]) return viewErr[1];
  return null;
}

class QueryTimeoutError extends Error {
  constructor(timeoutMs: number) {
    super(`Query execution timed out after ${timeoutMs}ms`);
    this.name = "QueryTimeoutError";
  }
}

export class MalloyGuard {
  private readonly defaultRowLimit: number;
  private readonly maxRowLimit: number;
  private readonly defaultTimeoutMs: number;
  private readonly maxQueryLength: number;

  constructor(options: MalloyGuardOptions = {}) {
    this.defaultRowLimit = options.defaultRowLimit ?? DEFAULT_ROW_LIMIT;
    this.maxRowLimit = options.maxRowLimit ?? MAX_ROW_LIMIT;
    this.defaultTimeoutMs = options.defaultTimeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.maxQueryLength = options.maxQueryLength ?? MAX_QUERY_LENGTH;
  }

  private runStaticChecks(trimmed: string): MalloyDiagnostic[] {
    if (!trimmed) {
      return [
        {
          code: "empty-query",
          severity: "error",
          message: "クエリが空です。",
        },
      ];
    }

    if (trimmed.length > this.maxQueryLength) {
      return [
        {
          code: "query-too-long",
          severity: "error",
          message: `クエリ長が上限（${this.maxQueryLength}文字）を超えています（${trimmed.length}文字）。`,
        },
      ];
    }

    const diagnostics: MalloyDiagnostic[] = [];

    if (/^\s*##!/m.test(trimmed)) {
      diagnostics.push({
        code: "restricted-construct-forbidden",
        severity: "error",
        message: "コンパイラフラグ（##!）は安全実行モードでは使用できません。",
      });
    }

    const sanitized = stripCommentsAndStrings(trimmed);

    const runStatements = sanitized.match(/\brun\s*:/gi) ?? [];
    if (runStatements.length > 1) {
      diagnostics.push({
        code: "multiple-statements",
        severity: "error",
        message: "単一の run: クエリのみ実行できます（複数ステートメントは不可）。",
      });
    }

    if (/(?:^|\n)\s*import\s+/i.test(sanitized)) {
      diagnostics.push({
        code: "restricted-construct-forbidden",
        severity: "error",
        message: "import ディレクティブは安全実行モードでは使用できません。",
      });
    }

    if (/\bduckdb\s*\.\s*(?:sql|table)\s*\(/i.test(sanitized)) {
      diagnostics.push({
        code: "restricted-construct-forbidden",
        severity: "error",
        message: "duckdb.sql(...) / duckdb.table(...) による直接テーブル・生 SQL 参照は禁止されています。定義済み source を使用してください。",
      });
    }

    if (/\bsql_(?:number|string|date|timestamp|boolean)\s*\(/i.test(sanitized)) {
      diagnostics.push({
        code: "restricted-construct-forbidden",
        severity: "error",
        message: "sql_* 関数ファミリー（生 SQL 埋め込み）は禁止されています。",
      });
    }

    if (/\b[a-z_][a-z0-9_]*\s*!\s*(?:[a-z_][a-z0-9_]*\s*)?\(/i.test(sanitized)) {
      diagnostics.push({
        code: "restricted-construct-forbidden",
        severity: "error",
        message: "直接 SQL 関数呼び出し（!）は禁止されています。モデル定義済みのメジャー（median_iki_ms 等）を使用してください。",
      });
    }

    return diagnostics;
  }

  public async validate(
    query: string,
    compiler: RestrictedMalloyCompiler,
    schemaSources: MalloySourceSchema[]
  ): Promise<MalloyValidationResult> {
    const trimmed = query.trim();
    const staticDiagnostics = this.runStaticChecks(trimmed);
    if (staticDiagnostics.length > 0) {
      return {
        valid: false,
        query: trimmed,
        diagnostics: staticDiagnostics,
      };
    }

    const compiled = await compiler.compileRestricted(trimmed);
    const candidates = collectCandidateNames(schemaSources);
    const diagnostics: MalloyDiagnostic[] = compiled.problems.map((problem) => {
      const severity: "error" | "warning" =
        problem.severity === "warn" || problem.severity === "warning" ? "warning" : "error";
      const missingToken = extractUndefinedIdentifier(problem.message);
      const isLookupError =
        problem.code === "field-not-found" ||
        problem.code === "source-not-found" ||
        missingToken !== null;
      const suggestions =
        isLookupError && missingToken ? computeFieldSuggestions(missingToken, candidates) : [];
      return {
        code: problem.code || "compile-error",
        severity,
        message: problem.message,
        ...(problem.range ? { range: problem.range } : {}),
        ...(suggestions.length > 0 ? { suggestions } : {}),
      };
    });

    const hasErrors = !compiled.ok || diagnostics.some((d) => d.severity === "error");
    return {
      valid: !hasErrors,
      query: trimmed,
      diagnostics,
      ...(compiled.sql ? { sql: compiled.sql } : {}),
    };
  }

  public async execute(
    query: string,
    compiler: RestrictedMalloyCompiler,
    schemaSources: MalloySourceSchema[],
    options?: { limit?: number; timeoutMs?: number }
  ): Promise<GuardedMalloyQueryResult> {
    const startedAt = performance.now();
    const trimmed = query.trim();
    const requestedLimit = options?.limit ?? this.defaultRowLimit;
    const rowLimit = Math.max(
      1,
      Math.min(Number.isFinite(requestedLimit) ? Math.floor(requestedLimit) : this.defaultRowLimit, this.maxRowLimit)
    );
    const requestedTimeout = options?.timeoutMs ?? this.defaultTimeoutMs;
    const timeoutMs = Math.max(
      50,
      Number.isFinite(requestedTimeout) ? requestedTimeout : this.defaultTimeoutMs
    );

    const validation = await this.validate(trimmed, compiler, schemaSources);
    if (!validation.valid) {
      const elapsed = Math.round((performance.now() - startedAt) * 100) / 100;
      const firstErr = validation.diagnostics.find((d) => d.severity === "error");
      return {
        ok: false,
        engine: "malloy-duckdb",
        queryName: "custom",
        malloySnippet: trimmed,
        rows: [],
        truncated: false,
        rowLimit,
        executionMs: elapsed,
        diagnostics: validation.diagnostics,
        note: firstErr ? `Malloy検証エラー: ${firstErr.message}` : "Malloy検証エラー",
      };
    }

    let timer: ReturnType<typeof setTimeout> | null = null;
    try {
      const rawRows = await Promise.race([
        compiler.runRestricted(trimmed, rowLimit + 1),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new QueryTimeoutError(timeoutMs)), timeoutMs);
        }),
      ]);
      const elapsed = Math.round((performance.now() - startedAt) * 100) / 100;
      const truncated = rawRows.length > rowLimit;
      const rows = truncated ? rawRows.slice(0, rowLimit) : rawRows;
      return {
        ok: true,
        engine: "malloy-duckdb",
        queryName: "custom",
        malloySnippet: trimmed,
        rows,
        truncated,
        rowLimit,
        executionMs: elapsed,
      };
    } catch (err) {
      const elapsed = Math.round((performance.now() - startedAt) * 100) / 100;
      const isTimeout = err instanceof QueryTimeoutError;
      const message = err instanceof Error ? err.message : String(err);
      const diagnostic: MalloyDiagnostic = {
        code: isTimeout ? "query-timeout" : "execution-error",
        severity: "error",
        message,
      };
      return {
        ok: false,
        engine: "malloy-duckdb",
        queryName: "custom",
        malloySnippet: trimmed,
        rows: [],
        truncated: false,
        rowLimit,
        executionMs: elapsed,
        diagnostics: [diagnostic],
        note: isTimeout ? `クエリタイムアウト（${timeoutMs}ms）` : `Malloyエラー: ${message}`,
      };
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }
}
