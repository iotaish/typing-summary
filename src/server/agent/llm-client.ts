import type {
  AgentConfig,
  LlmHealthStatus,
  LlmProviderId,
  LlmRuntimeOverride,
} from "../../shared/types.ts";

export type AgentFetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface ChatCompletionOptions extends LlmRuntimeOverride {
  jsonMode?: boolean;
  maxTokens?: number;
  timeoutMs?: number;
}

export interface ChatCompletionResult {
  content: string;
  provider: LlmProviderId;
  baseUrl: string;
  model: string;
  latencyMs: number;
}

export interface ResolvedLlmTarget {
  provider: LlmProviderId;
  baseUrl: string;
  configuredModel: string;
  apiKey?: string;
  temperature: number;
}

export const DEFAULT_AGENT_CONFIG: AgentConfig = {
  defaultProvider: "ollama",
  providers: {
    ollama: {
      label: "Ollama (ローカル)",
      baseUrl: "http://127.0.0.1:11434/v1",
      defaultModel: "",
    },
    lmstudio: {
      label: "LM Studio (予備)",
      baseUrl: "http://127.0.0.1:1234/v1",
      defaultModel: "",
    },
  },
  temperature: 0.1,
  maxRepairAttempts: 2,
  requestTimeoutMs: 60000,
  defaultRowLimit: 50,
  maxContextRows: 30,
};

export class LlmConnectionError extends Error {
  public readonly provider: LlmProviderId;
  public readonly baseUrl: string;
  public readonly guidance: string;

  constructor(message: string, provider: LlmProviderId, baseUrl: string, guidance: string) {
    super(message);
    this.name = "LlmConnectionError";
    this.provider = provider;
    this.baseUrl = baseUrl;
    this.guidance = guidance;
  }
}

export function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return "http://127.0.0.1:11434/v1";
  try {
    const parsed = new URL(trimmed);
    if (parsed.pathname === "/" || parsed.pathname === "") {
      parsed.pathname = "/v1";
      return parsed.toString().replace(/\/+$/, "");
    }
    return trimmed;
  } catch {
    return trimmed;
  }
}

export function stripThinkBlocks(text: string): string {
  return text
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/<think>[\s\S]*$/gi, "")
    .trim();
}

function extractBalancedJsonObject(input: string): string | null {
  const start = input.indexOf("{");
  if (start < 0) return null;

  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < input.length; i++) {
    const ch = input[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inString) {
      if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return input.slice(start, i + 1);
      }
    }
  }
  return null;
}

export function extractJsonObject<T>(rawText: string): T | null {
  const cleaned = stripThinkBlocks(rawText);
  if (!cleaned) return null;

  const candidates: string[] = [cleaned];
  const fenceMatch = /```(?:json)?\s*([\s\S]*?)```/i.exec(cleaned);
  if (fenceMatch?.[1]) {
    candidates.unshift(fenceMatch[1].trim());
  }

  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return parsed as T;
      }
    } catch {
      const balanced = extractBalancedJsonObject(candidate);
      if (balanced) {
        try {
          const parsed = JSON.parse(balanced) as unknown;
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            return parsed as T;
          }
        } catch {
          // Try next candidate.
        }
      }
    }
  }
  return null;
}

function buildGuidance(provider: LlmProviderId, baseUrl: string, noModels = false): string {
  if (noModels) {
    if (provider === "ollama") {
      return `Ollama (${baseUrl}) は起動していますが利用可能なモデルが見つかりません。\`ollama pull qwen2.5:7b\` 等でモデルを取得してください。`;
    }
    if (provider === "lmstudio") {
      return `LM Studio (${baseUrl}) にロード済みモデルが見つかりません。LM Studio でチャットモデルをロードしてから再試行してください。`;
    }
    return `ローカル LLM (${baseUrl}) に利用可能なモデルが見つかりません。モデルをロードするか model 名を明示指定してください。`;
  }

  if (provider === "ollama") {
    return `Ollama (${baseUrl}) に接続できませんでした。\`ollama serve\` で起動しているか確認するか、予備の LM Studio (${DEFAULT_AGENT_CONFIG.providers.lmstudio!.baseUrl}) を provider="lmstudio" で指定してください。`;
  }
  if (provider === "lmstudio") {
    return `LM Studio (${baseUrl}) に接続できませんでした。LM Studio の Local Server を起動し、URL が ${baseUrl} であることを確認してください。`;
  }
  return `OpenAI 互換エンドポイント (${baseUrl}) に接続できませんでした。サーバーの起動状態と URL 設定を確認してください。`;
}

function isProviderId(value: string | undefined): value is LlmProviderId {
  return value === "ollama" || value === "lmstudio" || value === "custom";
}

function pickDefaultModel(models: string[]): string {
  const nonEmbedding = models.find((id) => !/embed/i.test(id));
  return nonEmbedding ?? models[0] ?? "";
}

/**
 * OpenAI-compatible HTTP client targeting local LLM servers (Ollama default, LM Studio backup).
 * Supports config/app.yaml, environment variables, per-request overrides, JSON mode fallback,
 * and SSE streaming with `<think>` block suppression.
 */
export class OpenAiCompatLlmClient {
  private readonly config: AgentConfig;
  private readonly fetchImpl: AgentFetchLike;
  private readonly env: Record<string, string | undefined>;

  constructor(
    config?: Partial<AgentConfig>,
    options?: {
      fetchImpl?: AgentFetchLike;
      env?: Record<string, string | undefined>;
    }
  ) {
    this.config = {
      ...DEFAULT_AGENT_CONFIG,
      ...config,
      providers: {
        ...DEFAULT_AGENT_CONFIG.providers,
        ...(config?.providers ?? {}),
      },
    };
    this.fetchImpl = options?.fetchImpl ?? ((input, init) => fetch(input, init));
    this.env = options?.env ?? (typeof Bun !== "undefined" ? Bun.env : process.env);
  }

  public getConfig(): AgentConfig {
    return this.config;
  }

  public resolveTarget(override?: LlmRuntimeOverride): ResolvedLlmTarget {
    const envProvider = this.env.TYPING_SUMMARY_LLM_PROVIDER?.trim().toLowerCase();
    const provider: LlmProviderId = override?.provider
      ? override.provider
      : isProviderId(envProvider)
        ? envProvider
        : isProviderId(this.config.defaultProvider)
          ? this.config.defaultProvider
          : "ollama";

    const preset = this.config.providers[provider] ?? DEFAULT_AGENT_CONFIG.providers[provider];
    const rawBaseUrl =
      override?.baseUrl?.trim() ||
      this.env.TYPING_SUMMARY_LLM_BASE_URL?.trim() ||
      preset?.baseUrl ||
      DEFAULT_AGENT_CONFIG.providers.ollama!.baseUrl;

    const configuredModel =
      override?.model?.trim() ||
      this.env.TYPING_SUMMARY_LLM_MODEL?.trim() ||
      preset?.defaultModel?.trim() ||
      "";

    const apiKey =
      override?.apiKey?.trim() || this.env.TYPING_SUMMARY_LLM_API_KEY?.trim() || undefined;

    const temperature =
      override?.temperature !== undefined && Number.isFinite(override.temperature)
        ? override.temperature
        : this.config.temperature;

    return {
      provider,
      baseUrl: normalizeBaseUrl(rawBaseUrl),
      configuredModel,
      ...(apiKey ? { apiKey } : {}),
      temperature,
    };
  }

  private buildHeaders(target: ResolvedLlmTarget): Record<string, string> {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (target.apiKey) {
      headers["Authorization"] = `Bearer ${target.apiKey}`;
    }
    return headers;
  }

  public async checkHealth(override?: LlmRuntimeOverride): Promise<LlmHealthStatus> {
    const target = this.resolveTarget(override);
    const startedAt = performance.now();

    try {
      const res = await this.fetchImpl(`${target.baseUrl}/models`, {
        method: "GET",
        headers: this.buildHeaders(target),
        signal: AbortSignal.timeout(5000),
      });
      const latencyMs = Math.round((performance.now() - startedAt) * 100) / 100;

      if (!res.ok) {
        return {
          ok: false,
          provider: target.provider,
          baseUrl: target.baseUrl,
          configuredModel: target.configuredModel,
          resolvedModel: "",
          availableModels: [],
          latencyMs,
          error: `HTTP ${res.status} ${res.statusText}`.trim(),
          guidance: buildGuidance(target.provider, target.baseUrl),
        };
      }

      const payload = (await res.json()) as { data?: Array<{ id?: unknown }> };
      const availableModels = (payload.data ?? [])
        .map((item) => (typeof item.id === "string" ? item.id.trim() : ""))
        .filter((id) => id.length > 0);

      const resolvedModel = target.configuredModel || pickDefaultModel(availableModels);
      if (!resolvedModel) {
        return {
          ok: false,
          provider: target.provider,
          baseUrl: target.baseUrl,
          configuredModel: target.configuredModel,
          resolvedModel: "",
          availableModels,
          latencyMs,
          error: "No models available on local LLM server",
          guidance: buildGuidance(target.provider, target.baseUrl, true),
        };
      }

      return {
        ok: true,
        provider: target.provider,
        baseUrl: target.baseUrl,
        configuredModel: target.configuredModel,
        resolvedModel,
        availableModels,
        latencyMs,
      };
    } catch (err) {
      const latencyMs = Math.round((performance.now() - startedAt) * 100) / 100;
      const message = err instanceof Error ? err.message : String(err);
      return {
        ok: false,
        provider: target.provider,
        baseUrl: target.baseUrl,
        configuredModel: target.configuredModel,
        resolvedModel: "",
        availableModels: [],
        latencyMs,
        error: message,
        guidance: buildGuidance(target.provider, target.baseUrl),
      };
    }
  }

  public async resolveModel(override?: LlmRuntimeOverride): Promise<{ target: ResolvedLlmTarget; model: string }> {
    const target = this.resolveTarget(override);
    if (target.configuredModel) {
      return { target, model: target.configuredModel };
    }
    const health = await this.checkHealth(override);
    if (!health.ok || !health.resolvedModel) {
      throw new LlmConnectionError(
        health.error ?? "Local LLM is unavailable",
        target.provider,
        target.baseUrl,
        health.guidance ?? buildGuidance(target.provider, target.baseUrl)
      );
    }
    return { target, model: health.resolvedModel };
  }

  public async chatCompletion(
    messages: ChatMessage[],
    options?: ChatCompletionOptions
  ): Promise<ChatCompletionResult> {
    const { target, model } = await this.resolveModel(options);
    const timeoutMs = options?.timeoutMs ?? this.config.requestTimeoutMs;
    const startedAt = performance.now();

    const doRequest = async (useJsonFormat: boolean): Promise<Response> => {
      const body: Record<string, unknown> = {
        model,
        messages,
        temperature: target.temperature,
        stream: false,
      };
      if (options?.maxTokens !== undefined) {
        body["max_tokens"] = options.maxTokens;
      }
      if (useJsonFormat) {
        body["response_format"] = { type: "json_object" };
      }

      try {
        return await this.fetchImpl(`${target.baseUrl}/chat/completions`, {
          method: "POST",
          headers: this.buildHeaders(target),
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(timeoutMs),
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        throw new LlmConnectionError(
          message,
          target.provider,
          target.baseUrl,
          buildGuidance(target.provider, target.baseUrl)
        );
      }
    };

    let res = await doRequest(Boolean(options?.jsonMode));
    if (options?.jsonMode && (res.status === 400 || res.status === 422)) {
      res = await doRequest(false);
    }

    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      throw new LlmConnectionError(
        `LLM API error (${res.status}): ${errText.slice(0, 300)}`.trim(),
        target.provider,
        target.baseUrl,
        buildGuidance(target.provider, target.baseUrl)
      );
    }

    const payload = (await res.json()) as {
      choices?: Array<{ message?: { content?: string | null } }>;
      model?: string;
    };
    const rawContent = payload.choices?.[0]?.message?.content ?? "";
    const content = stripThinkBlocks(rawContent);
    const latencyMs = Math.round((performance.now() - startedAt) * 100) / 100;

    return {
      content,
      provider: target.provider,
      baseUrl: target.baseUrl,
      model: payload.model || model,
      latencyMs,
    };
  }

  public async *streamChatCompletion(
    messages: ChatMessage[],
    options?: ChatCompletionOptions
  ): AsyncGenerator<string, { provider: LlmProviderId; baseUrl: string; model: string }> {
    const { target, model } = await this.resolveModel(options);
    const timeoutMs = options?.timeoutMs ?? this.config.requestTimeoutMs;
    const body: Record<string, unknown> = {
      model,
      messages,
      temperature: target.temperature,
      stream: true,
    };
    if (options?.maxTokens !== undefined) {
      body["max_tokens"] = options.maxTokens;
    }

    let res: Response;
    try {
      res = await this.fetchImpl(`${target.baseUrl}/chat/completions`, {
        method: "POST",
        headers: this.buildHeaders(target),
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      throw new LlmConnectionError(
        message,
        target.provider,
        target.baseUrl,
        buildGuidance(target.provider, target.baseUrl)
      );
    }

    if (!res.ok || !res.body) {
      const errText = await res.text().catch(() => "");
      throw new LlmConnectionError(
        `LLM stream error (${res.status}): ${errText.slice(0, 300)}`.trim(),
        target.provider,
        target.baseUrl,
        buildGuidance(target.provider, target.baseUrl)
      );
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let lineBuffer = "";
    let thinkBuffer = "";
    let inThink = false;

    const flushVisible = (incoming: string, finalize = false): string => {
      thinkBuffer += incoming;
      let out = "";

      while (thinkBuffer.length > 0) {
        if (inThink) {
          const closeIdx = thinkBuffer.toLowerCase().indexOf("</think>");
          if (closeIdx >= 0) {
            thinkBuffer = thinkBuffer.slice(closeIdx + "</think>".length);
            inThink = false;
            continue;
          }
          if (finalize) {
            thinkBuffer = "";
          } else if (thinkBuffer.length > 8) {
            thinkBuffer = thinkBuffer.slice(-8);
          }
          break;
        }

        const openIdx = thinkBuffer.toLowerCase().indexOf("<think>");
        if (openIdx >= 0) {
          out += thinkBuffer.slice(0, openIdx);
          thinkBuffer = thinkBuffer.slice(openIdx + "<think>".length);
          inThink = true;
          continue;
        }

        if (!finalize) {
          const ltIdx = thinkBuffer.lastIndexOf("<");
          if (ltIdx >= 0 && ltIdx >= thinkBuffer.length - 7) {
            const tail = thinkBuffer.slice(ltIdx).toLowerCase();
            if ("<think>".startsWith(tail)) {
              out += thinkBuffer.slice(0, ltIdx);
              thinkBuffer = thinkBuffer.slice(ltIdx);
              break;
            }
          }
        }

        out += thinkBuffer;
        thinkBuffer = "";
      }

      return out;
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        lineBuffer += decoder.decode(value, { stream: true });

        const lines = lineBuffer.split(/\r?\n/);
        lineBuffer = lines.pop() ?? "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const dataStr = line.slice(5).trim();
          if (!dataStr || dataStr === "[DONE]") continue;
          try {
            const chunk = JSON.parse(dataStr) as {
              choices?: Array<{ delta?: { content?: string | null } }>;
            };
            const deltaText = chunk.choices?.[0]?.delta?.content ?? "";
            if (deltaText) {
              const visible = flushVisible(deltaText, false);
              if (visible) yield visible;
            }
          } catch {
            // Skip malformed SSE data lines.
          }
        }
      }

      const trailing = flushVisible("", true);
      if (trailing) yield trailing;
    } finally {
      reader.releaseLock();
    }

    return { provider: target.provider, baseUrl: target.baseUrl, model };
  }
}
