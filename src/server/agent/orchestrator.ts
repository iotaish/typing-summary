import type {
  AgentConfig,
  AgentQueryRequest,
  AgentQueryResponse,
  AgentStreamEvent,
  AgentTraceStep,
  LlmProviderId,
  LlmRuntimeOverride,
  MalloyDiagnostic,
  MalloySchemaSummary,
} from "../../shared/types.ts";
import type { MalloyAnalyticsService } from "../analytics.ts";
import { MAX_ROW_LIMIT, computeFieldSuggestions } from "../malloy-guard.ts";
import {
  DEFAULT_AGENT_CONFIG,
  LlmConnectionError,
  OpenAiCompatLlmClient,
  extractJsonObject,
  type ChatMessage,
} from "./llm-client.ts";

interface RoutingDecision {
  action?: string;
  viewName?: string;
  query?: string;
  rationale?: string;
}

interface AdhocDraft {
  query?: string;
  rationale?: string;
}

interface ExecutedQueryState {
  mode: "view" | "adhoc";
  engine: "malloy-duckdb" | "sqlite";
  viewName?: string;
  malloySnippet: string;
  rows: Array<Record<string, unknown>>;
  rowCount: number;
  truncated: boolean;
  repairAttempts: number;
}

function stripMalloyFence(raw: string): string {
  const trimmed = raw.trim();
  const match = /^```(?:malloy|sql)?\s*([\s\S]*?)```$/i.exec(trimmed);
  return (match?.[1] ?? trimmed).trim();
}

function formatDiagnosticsForLlm(diagnostics: MalloyDiagnostic[]): string {
  if (diagnostics.length === 0) return "No diagnostic details.";
  return diagnostics
    .map((d, idx) => {
      const hint =
        d.suggestions && d.suggestions.length > 0 ? ` 候補: ${d.suggestions.join(", ")}` : "";
      return `${idx + 1}. [${d.code}] ${d.message}${hint}`;
    })
    .join("\n");
}

function buildViewCatalogText(
  schema: MalloySchemaSummary,
  availableQueries: Array<{ name: string; snippet: string }>
): string {
  const descMap = new Map<string, string>();
  for (const source of schema.sources) {
    for (const view of source.views) {
      if (view.description) descMap.set(view.snippet, view.description);
    }
  }
  return availableQueries
    .map((q) => {
      const desc = descMap.get(q.snippet) ?? "";
      return `- ${q.name} (${q.snippet})${desc ? `: ${desc}` : ""}`;
    })
    .join("\n");
}

function buildCompactSchemaText(schema: MalloySchemaSummary): string {
  return schema.sources
    .map((source) => {
      const joins = source.joins.map((j) => j.name).join(", ");
      const dims = source.dimensions
        .map((d) => (d.description ? `${d.name}(${d.type}: ${d.description})` : `${d.name}(${d.type})`))
        .join(", ");
      const measures = source.measures
        .map((m) => (m.description ? `${m.name}: ${m.description}` : m.name))
        .join(", ");
      const views = source.views.map((v) => v.name).join(", ");
      return [
        `source: ${source.name}${source.description ? ` — ${source.description}` : ""}`,
        joins ? `  joins: ${joins}` : "",
        `  dimensions: ${dims}`,
        `  measures: ${measures}`,
        views ? `  views: ${views}` : "",
      ]
        .filter(Boolean)
        .join("\n");
    })
    .join("\n\n");
}

/**
 * 3-step local analytics agent orchestrating:
 * 1) Named View Routing -> 2) Guarded Ad-hoc Malloy Generation + Self-Repair -> 3) Grounded Japanese Synthesis.
 */
export class LocalAnalyticsOrchestrator {
  private readonly analytics: MalloyAnalyticsService;
  private readonly llmClient: OpenAiCompatLlmClient;
  private readonly config: AgentConfig;

  constructor(
    analytics: MalloyAnalyticsService,
    llmClient: OpenAiCompatLlmClient,
    config?: Partial<AgentConfig>
  ) {
    this.analytics = analytics;
    this.llmClient = llmClient;
    this.config = {
      ...DEFAULT_AGENT_CONFIG,
      ...config,
      providers: {
        ...DEFAULT_AGENT_CONFIG.providers,
        ...(config?.providers ?? {}),
      },
    };
  }

  private clampRowLimit(requested?: number): number {
    const base =
      requested !== undefined && Number.isFinite(requested)
        ? Math.floor(requested)
        : this.config.defaultRowLimit;
    return Math.max(1, Math.min(base, MAX_ROW_LIMIT));
  }

  private buildOverride(req: AgentQueryRequest): LlmRuntimeOverride {
    return {
      ...(req.provider ? { provider: req.provider } : {}),
      ...(req.baseUrl ? { baseUrl: req.baseUrl } : {}),
      ...(req.model ? { model: req.model } : {}),
      ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
    };
  }

  private buildRoutingMessages(question: string, viewCatalog: string): ChatMessage[] {
    return [
      {
        role: "system",
        content: [
          "あなたは Typing Summary の Malloy 分析ルーターです。",
          "ユーザーの自然言語質問に対して、まず既存の既定 View で回答できるか判定してください。",
          "ハルシネーションを防ぐため、既定 View で足りる場合は必ず action=\"run_view\" を優先してください。",
          "条件絞り込み・カスタム軸・既定 View にない指標が必要な場合のみ action=\"run_malloy\" を選んでください。",
          "必ず次の JSON オブジェクトのみを返してください:",
          '{"action":"run_view"|"run_malloy","viewName":"既定View名(run_view時)","rationale":"判断理由"}',
          "",
          "利用可能な既定 View 一覧:",
          viewCatalog,
        ].join("\n"),
      },
      { role: "user", content: question },
    ];
  }

  private buildAdhocMessages(
    question: string,
    schemaText: string,
    previousQuery?: string,
    diagnostics?: MalloyDiagnostic[]
  ): ChatMessage[] {
    const systemLines = [
      "あなたは Typing Summary の安全な Malloy クエリ生成器です。",
      "必ず単一の `run:` クエリのみを生成し、次の JSON オブジェクトだけを返してください:",
      '{"query":"run: ...","rationale":"簡潔な意図"}',
      "",
      "禁止事項（ガードレールで拒否されます）:",
      "- duckdb.sql(...) / duckdb.table(...) / sql_* 関数 / 生 SQL 関数呼び出し (!)",
      "- import ディレクティブ / ##! フラグ / 複数の run: 文",
      "- モデルに定義されていないフィールド名の創作",
      "",
      "Malloy 構文例:",
      "- run: keystrokes -> { group_by: expected_key; aggregate: press_count, error_rate, median_iki_ms; order_by: error_rate desc; limit: 10 }",
      "- run: keystrokes -> { where: motion_type = 'SFB'; group_by: prev_key, expected_key; aggregate: press_count, median_iki_ms; order_by: median_iki_ms desc; limit: 10 }",
      "",
      "スキーマ要約:",
      schemaText,
    ];

    const messages: ChatMessage[] = [{ role: "system", content: systemLines.join("\n") }];

    if (previousQuery && diagnostics && diagnostics.length > 0) {
      messages.push({
        role: "user",
        content: [
          `元の質問: ${question}`,
          "",
          "前回のクエリ:",
          previousQuery,
          "",
          "Malloy 検証・実行エラー（診断情報と候補）:",
          formatDiagnosticsForLlm(diagnostics),
          "",
          "診断情報と候補に従ってクエリを修正し、JSON のみで返してください。",
        ].join("\n"),
      });
    } else {
      messages.push({ role: "user", content: question });
    }

    return messages;
  }

  private buildSynthesizeMessages(question: string, executed: ExecutedQueryState): ChatMessage[] {
    const contextRows = executed.rows.slice(0, this.config.maxContextRows);
    const metaHeader = [
      `実行モード: ${executed.mode === "view" ? `既定View (${executed.viewName})` : "Ad-hoc Malloy"}`,
      `エンジン: ${executed.engine}`,
      `実行クエリ: ${executed.malloySnippet}`,
      `取得行数: ${executed.rowCount}行${executed.truncated ? "（上限で切り詰め済み）" : ""}`,
      `コンテキスト内表示行数: ${contextRows.length}行`,
    ].join("\n");

    return [
      {
        role: "system",
        content: [
          "あなたは Typing Summary のタイピング分析コーチです。",
          "必ず日本語で、簡潔かつ実践的に回答してください。",
          "厳守ルール:",
          "1. 提供された実測データ JSON に含まれる数値・キー名・項目のみを根拠にすること。",
          "2. データに存在しない数値を推測・捏造しないこと。",
          "3. 行数が 0 件の場合はデータ不足であることを素直に伝えること。",
          "4. 最後に、実測データに基づいた短い練習・改善アクションを 1〜3 点提案すること。",
        ].join("\n"),
      },
      {
        role: "user",
        content: [
          `質問: ${question}`,
          "",
          metaHeader,
          "",
          "実測データ JSON:",
          JSON.stringify(contextRows, null, 2),
        ].join("\n"),
      },
    ];
  }

  private async runRoutingAndQuery(
    question: string,
    override: LlmRuntimeOverride,
    rowLimit: number,
    onEvent?: (event: AgentStreamEvent) => void
  ): Promise<{
    executed?: ExecutedQueryState;
    trace: AgentTraceStep[];
    diagnostics?: MalloyDiagnostic[];
    repairAttempts: number;
    provider: LlmProviderId;
    baseUrl: string;
    model: string;
    failureMessage?: string;
  }> {
    const trace: AgentTraceStep[] = [];
    const schema = await this.analytics.getModelSchema();
    const availableQueries = this.analytics.getAvailableQueries();
    const availableViewNames = availableQueries.map((q) => q.name);
    const viewCatalog = buildViewCatalogText(schema, availableQueries);

    onEvent?.({ type: "status", step: "routing", message: "既定 View で回答できるか判定中..." });
    const routeRes = await this.llmClient.chatCompletion(
      this.buildRoutingMessages(question, viewCatalog),
      { ...override, jsonMode: true, maxTokens: 300 }
    );
    const provider = routeRes.provider;
    const baseUrl = routeRes.baseUrl;
    let model = routeRes.model;

    const decision = extractJsonObject<RoutingDecision>(routeRes.content);
    const requestedView = decision?.viewName?.trim();

    if (decision?.action === "run_view" && requestedView) {
      if (availableViewNames.includes(requestedView)) {
        trace.push({
          step: "routing",
          ok: true,
          detail: decision.rationale || `既定 View "${requestedView}" を選択`,
          viewName: requestedView,
        });
        onEvent?.({
          type: "plan",
          mode: "view",
          viewName: requestedView,
          rationale: decision.rationale,
        });

        const startedAt = performance.now();
        const viewResult = await this.analytics.runNamedQuery(requestedView);
        const executionMs = Math.round((performance.now() - startedAt) * 100) / 100;
        const truncated = viewResult.rows.length > rowLimit;
        const rows = truncated ? viewResult.rows.slice(0, rowLimit) : viewResult.rows;

        trace.push({
          step: "view_exec",
          ok: true,
          detail: `View "${requestedView}" を実行（${rows.length}行）`,
          viewName: requestedView,
          query: viewResult.malloySnippet,
          rowCount: rows.length,
          executionMs,
        });

        const executed: ExecutedQueryState = {
          mode: "view",
          engine: viewResult.engine,
          viewName: requestedView,
          malloySnippet: viewResult.malloySnippet,
          rows,
          rowCount: rows.length,
          truncated,
          repairAttempts: 0,
        };
        onEvent?.({
          type: "query_result",
          engine: executed.engine,
          viewName: executed.viewName,
          malloySnippet: executed.malloySnippet,
          rows: executed.rows,
          rowCount: executed.rowCount,
          truncated: executed.truncated,
          repairAttempts: 0,
        });

        return { executed, trace, repairAttempts: 0, provider, baseUrl, model };
      }

      const suggestions = computeFieldSuggestions(requestedView, availableViewNames);
      trace.push({
        step: "routing",
        ok: false,
        detail: `未知の View "${requestedView}" が返されたため Ad-hoc Malloy 生成へ切替`,
        viewName: requestedView,
        diagnostics: [
          {
            code: "unknown-view",
            severity: "warning",
            message: `Unknown view: ${requestedView}`,
            suggestions,
          },
        ],
      });
    } else {
      trace.push({
        step: "routing",
        ok: true,
        detail: decision?.rationale || "Ad-hoc Malloy クエリ生成を選択",
      });
    }

    // Step 2: Guarded Ad-hoc Malloy generation + self-repair loop
    const schemaText = buildCompactSchemaText(schema);
    const maxAttempts = 1 + Math.max(0, this.config.maxRepairAttempts);
    let candidateQuery = decision?.action === "run_malloy" && decision.query ? stripMalloyFence(decision.query) : "";
    let lastDiagnostics: MalloyDiagnostic[] = [];
    let repairAttempts = 0;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (attempt > 0) {
        repairAttempts += 1;
        onEvent?.({
          type: "status",
          step: "repair",
          message: `Malloy クエリを自動修復中（${repairAttempts}/${this.config.maxRepairAttempts}）...`,
        });
      }

      if (attempt > 0 || !candidateQuery) {
        const draftRes = await this.llmClient.chatCompletion(
          this.buildAdhocMessages(
            question,
            schemaText,
            attempt > 0 ? candidateQuery : undefined,
            attempt > 0 ? lastDiagnostics : undefined
          ),
          { ...override, jsonMode: true, maxTokens: 500 }
        );
        model = draftRes.model;
        const draft = extractJsonObject<AdhocDraft>(draftRes.content);
        candidateQuery = draft?.query ? stripMalloyFence(draft.query) : stripMalloyFence(draftRes.content);

        trace.push({
          step: attempt > 0 ? "repair" : "adhoc_generate",
          ok: candidateQuery.length > 0,
          detail:
            attempt > 0
              ? `修復案 #${attempt} を生成`
              : draft?.rationale || "Ad-hoc Malloy クエリを生成",
          query: candidateQuery,
        });
      }

      onEvent?.({
        type: "plan",
        mode: "adhoc",
        query: candidateQuery,
      });

      const execRes = await this.analytics.runGuardedAdhocQuery(candidateQuery, {
        limit: rowLimit,
      });

      if (execRes.ok) {
        trace.push({
          step: "adhoc_exec",
          ok: true,
          detail: `Ad-hoc Malloy を実行（${execRes.rows.length}行）`,
          query: execRes.malloySnippet,
          rowCount: execRes.rows.length,
          executionMs: execRes.executionMs,
        });

        const executed: ExecutedQueryState = {
          mode: "adhoc",
          engine: execRes.engine,
          malloySnippet: execRes.malloySnippet,
          rows: execRes.rows,
          rowCount: execRes.rows.length,
          truncated: execRes.truncated,
          repairAttempts,
        };
        onEvent?.({
          type: "query_result",
          engine: executed.engine,
          malloySnippet: executed.malloySnippet,
          rows: executed.rows,
          rowCount: executed.rowCount,
          truncated: executed.truncated,
          repairAttempts,
        });

        return { executed, trace, repairAttempts, provider, baseUrl, model };
      }

      lastDiagnostics = execRes.diagnostics ?? [
        {
          code: "execution-error",
          severity: "error",
          message: execRes.note ?? "Malloy query execution failed",
        },
      ];
      trace.push({
        step: "adhoc_exec",
        ok: false,
        detail: execRes.note ?? "Malloy クエリ検証/実行に失敗",
        query: candidateQuery,
        executionMs: execRes.executionMs,
        diagnostics: lastDiagnostics,
      });
    }

    return {
      trace,
      diagnostics: lastDiagnostics,
      repairAttempts,
      provider,
      baseUrl,
      model,
      failureMessage: `Malloy クエリの生成・自動修復が上限（${this.config.maxRepairAttempts}回）に達しました。質問を具体化するか既定 View をお試しください。`,
    };
  }

  public async query(req: AgentQueryRequest): Promise<AgentQueryResponse> {
    const question = req.question.trim();
    const override = this.buildOverride(req);
    const target = this.llmClient.resolveTarget(override);
    const rowLimit = this.clampRowLimit(req.limit);

    try {
      const outcome = await this.runRoutingAndQuery(question, override, rowLimit);
      if (!outcome.executed) {
        return {
          ok: false,
          question,
          answer: outcome.failureMessage ?? "分析クエリの実行に失敗しました。",
          mode: "adhoc",
          rows: [],
          rowCount: 0,
          truncated: false,
          repairAttempts: outcome.repairAttempts,
          provider: outcome.provider,
          baseUrl: outcome.baseUrl,
          model: outcome.model,
          trace: outcome.trace,
          ...(outcome.diagnostics ? { diagnostics: outcome.diagnostics } : {}),
          error: outcome.failureMessage,
        };
      }

      const synthRes = await this.llmClient.chatCompletion(
        this.buildSynthesizeMessages(question, outcome.executed),
        { ...override, jsonMode: false }
      );
      outcome.trace.push({
        step: "synthesize",
        ok: true,
        detail: `実測データ（${outcome.executed.rowCount}行）を根拠に回答を合成`,
        executionMs: synthRes.latencyMs,
      });

      return {
        ok: true,
        question,
        answer: synthRes.content,
        mode: outcome.executed.mode,
        engine: outcome.executed.engine,
        ...(outcome.executed.viewName ? { viewName: outcome.executed.viewName } : {}),
        malloySnippet: outcome.executed.malloySnippet,
        rows: outcome.executed.rows,
        rowCount: outcome.executed.rowCount,
        truncated: outcome.executed.truncated,
        repairAttempts: outcome.repairAttempts,
        provider: synthRes.provider,
        baseUrl: synthRes.baseUrl,
        model: synthRes.model,
        trace: outcome.trace,
      };
    } catch (err) {
      if (err instanceof LlmConnectionError) {
        return {
          ok: false,
          question,
          answer: err.guidance,
          mode: "error",
          rows: [],
          rowCount: 0,
          truncated: false,
          repairAttempts: 0,
          provider: err.provider,
          baseUrl: err.baseUrl,
          model: target.configuredModel,
          trace: [],
          error: err.message,
          guidance: err.guidance,
        };
      }
      const message = err instanceof Error ? err.message : String(err);
      return {
        ok: false,
        question,
        answer: `分析エージェントエラー: ${message}`,
        mode: "error",
        rows: [],
        rowCount: 0,
        truncated: false,
        repairAttempts: 0,
        provider: target.provider,
        baseUrl: target.baseUrl,
        model: target.configuredModel,
        trace: [],
        error: message,
      };
    }
  }

  public async *queryStream(req: AgentQueryRequest): AsyncGenerator<AgentStreamEvent> {
    const question = req.question.trim();
    const override = this.buildOverride(req);
    const target = this.llmClient.resolveTarget(override);
    const rowLimit = this.clampRowLimit(req.limit);
    const bufferedEvents: AgentStreamEvent[] = [];

    try {
      const outcome = await this.runRoutingAndQuery(question, override, rowLimit, (ev) => {
        bufferedEvents.push(ev);
      });
      for (const ev of bufferedEvents) {
        yield ev;
      }

      if (!outcome.executed) {
        const failureResponse: AgentQueryResponse = {
          ok: false,
          question,
          answer: outcome.failureMessage ?? "分析クエリの実行に失敗しました。",
          mode: "adhoc",
          rows: [],
          rowCount: 0,
          truncated: false,
          repairAttempts: outcome.repairAttempts,
          provider: outcome.provider,
          baseUrl: outcome.baseUrl,
          model: outcome.model,
          trace: outcome.trace,
          ...(outcome.diagnostics ? { diagnostics: outcome.diagnostics } : {}),
          error: outcome.failureMessage,
        };
        yield {
          type: "error",
          error: failureResponse.error ?? failureResponse.answer,
          response: failureResponse,
        };
        return;
      }

      yield { type: "status", step: "synthesize", message: "実測データから回答を生成中..." };
      const startedAt = performance.now();
      let fullAnswer = "";
      for await (const delta of this.llmClient.streamChatCompletion(
        this.buildSynthesizeMessages(question, outcome.executed),
        { ...override, jsonMode: false }
      )) {
        fullAnswer += delta;
        yield { type: "delta", text: delta };
      }

      const executionMs = Math.round((performance.now() - startedAt) * 100) / 100;
      outcome.trace.push({
        step: "synthesize",
        ok: true,
        detail: `実測データ（${outcome.executed.rowCount}行）を根拠にストリーミング回答を合成`,
        executionMs,
      });

      const response: AgentQueryResponse = {
        ok: true,
        question,
        answer: fullAnswer.trim(),
        mode: outcome.executed.mode,
        engine: outcome.executed.engine,
        ...(outcome.executed.viewName ? { viewName: outcome.executed.viewName } : {}),
        malloySnippet: outcome.executed.malloySnippet,
        rows: outcome.executed.rows,
        rowCount: outcome.executed.rowCount,
        truncated: outcome.executed.truncated,
        repairAttempts: outcome.repairAttempts,
        provider: outcome.provider,
        baseUrl: outcome.baseUrl,
        model: outcome.model,
        trace: outcome.trace,
      };
      yield { type: "done", response };
    } catch (err) {
      if (err instanceof LlmConnectionError) {
        const failureResponse: AgentQueryResponse = {
          ok: false,
          question,
          answer: err.guidance,
          mode: "error",
          rows: [],
          rowCount: 0,
          truncated: false,
          repairAttempts: 0,
          provider: err.provider,
          baseUrl: err.baseUrl,
          model: target.configuredModel,
          trace: [],
          error: err.message,
          guidance: err.guidance,
        };
        yield {
          type: "error",
          error: err.message,
          guidance: err.guidance,
          response: failureResponse,
        };
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      yield { type: "error", error: message };
    }
  }
}
