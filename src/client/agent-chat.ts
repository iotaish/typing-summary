import type {
  AgentConfig,
  AgentPresetQuestion,
  AgentQueryResponse,
  AgentStreamEvent,
  CustomDrillRequest,
  LlmHealthStatus,
  LlmProviderId,
} from "../shared/types.ts";

const SETTINGS_STORAGE_KEY = "ts_agent_settings";

export interface AgentClientSettings {
  provider: LlmProviderId;
  baseUrl: string;
  model: string;
}

export interface AgentChatCallbacks {
  onLaunchDrill: (req: CustomDrillRequest) => Promise<void>;
  fetchImpl?: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
}

/**
 * Extracts drillable single keys and bigrams from Malloy query result rows
 * for one-click weakness drill launch from agent responses.
 */
export function extractDrillTargetsFromRows(rows: Array<Record<string, unknown>>): {
  keys: string[];
  bigrams: string[];
} {
  const keys: string[] = [];
  const bigrams: string[] = [];
  const keySet = new Set<string>();
  const bigramSet = new Set<string>();

  for (const row of rows) {
    const prev = row["prev_key"];
    const exp = row["expected_key"];

    if (typeof prev === "string" && prev.length === 1 && typeof exp === "string" && exp.length === 1) {
      const bg = `${prev}${exp}`;
      if (!bigramSet.has(bg) && bigrams.length < 4) {
        bigramSet.add(bg);
        bigrams.push(bg);
      }
    }
    if (typeof exp === "string" && exp.length === 1 && !keySet.has(exp) && keys.length < 5) {
      keySet.add(exp);
      keys.push(exp);
    }
  }

  return { keys, bigrams };
}

/**
 * Parses SSE `data: ...` frames incrementally while preserving partial trailing chunks.
 */
export function parseSseChunkBuffer(buffer: string): {
  events: AgentStreamEvent[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const events: AgentStreamEvent[] = [];

  for (const block of blocks) {
    const line = block
      .split("\n")
      .map((l) => l.trim())
      .find((l) => l.startsWith("data:"));
    if (!line) continue;
    const raw = line.slice(5).trim();
    if (!raw || raw === "[DONE]") continue;
    try {
      const parsed = JSON.parse(raw) as AgentStreamEvent;
      if (parsed && typeof parsed === "object" && "type" in parsed) {
        events.push(parsed);
      }
    } catch {
      // Skip malformed SSE payloads.
    }
  }

  return { events, remainder };
}

function formatCellValue(val: unknown): string {
  if (val === null || val === undefined) return "-";
  if (typeof val === "number") {
    return Number.isInteger(val) ? String(val) : val.toFixed(3);
  }
  if (typeof val === "object") return JSON.stringify(val);
  return String(val);
}

/**
 * Vanilla TS OOP controller for the Dashboard Local LLM analysis chat card.
 * Uses `<template class="...">` cloning and `data-*` state attributes only (zero `classList`).
 */
export class AgentChatController {
  private readonly callbacks: AgentChatCallbacks;
  private readonly fetchImpl: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
  private readonly healthBadge: HTMLOutputElement;
  private readonly providerSelect: HTMLSelectElement;
  private readonly baseUrlInput: HTMLInputElement;
  private readonly modelInput: HTMLInputElement;
  private readonly modelList: HTMLDataListElement;
  private readonly presetsNav: HTMLElement;
  private readonly messagesHost: HTMLElement;
  private readonly form: HTMLFormElement;
  private readonly questionInput: HTMLInputElement;
  private readonly submitBtn: HTMLButtonElement;
  private readonly chipTemplate: HTMLTemplateElement;
  private readonly messageTemplate: HTMLTemplateElement;

  private agentConfig: AgentConfig | null = null;
  private settings: AgentClientSettings = {
    provider: "ollama",
    baseUrl: "http://127.0.0.1:11434/v1",
    model: "",
  };
  private isBusy = false;

  constructor(callbacks: AgentChatCallbacks) {
    this.callbacks = callbacks;
    this.fetchImpl = callbacks.fetchImpl ?? ((input, init) => fetch(input, init));

    this.healthBadge = document.querySelector('[data-role="agent-health-badge"]')!;
    this.providerSelect = document.querySelector('[data-input="agent-provider"]')!;
    this.baseUrlInput = document.querySelector('[data-input="agent-base-url"]')!;
    this.modelInput = document.querySelector('[data-input="agent-model"]')!;
    this.modelList = document.querySelector('[data-role="agent-model-list"]')!;
    this.presetsNav = document.querySelector('[data-role="agent-presets"]')!;
    this.messagesHost = document.querySelector('[data-role="agent-messages"]')!;
    this.form = document.querySelector('[data-role="agent-form"]')!;
    this.questionInput = document.querySelector('[data-input="agent-question"]')!;
    this.submitBtn = document.querySelector('[data-action="agent-submit"]')!;
    this.chipTemplate = document.querySelector("template.agent-chip-tpl")!;
    this.messageTemplate = document.querySelector("template.agent-message-tpl")!;

    this.loadSavedSettings();
    this.bindEvents();
  }

  public configure(config?: AgentConfig): void {
    this.agentConfig = config ?? null;
    if (config && !this.hasSavedSettings()) {
      const defProvider = config.defaultProvider;
      const preset = config.providers[defProvider];
      this.settings = {
        provider: defProvider,
        baseUrl: preset?.baseUrl ?? "http://127.0.0.1:11434/v1",
        model: preset?.defaultModel ?? "",
      };
      this.syncSettingsInputs();
    }
    this.renderPresets(config?.presetQuestions ?? []);
  }

  private hasSavedSettings(): boolean {
    try {
      return localStorage.getItem(SETTINGS_STORAGE_KEY) !== null;
    } catch {
      return false;
    }
  }

  private loadSavedSettings(): void {
    try {
      const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<AgentClientSettings>;
        if (parsed.provider === "ollama" || parsed.provider === "lmstudio" || parsed.provider === "custom") {
          this.settings.provider = parsed.provider;
        }
        if (typeof parsed.baseUrl === "string" && parsed.baseUrl.trim()) {
          this.settings.baseUrl = parsed.baseUrl.trim();
        }
        if (typeof parsed.model === "string") {
          this.settings.model = parsed.model.trim();
        }
      }
    } catch {
      // Ignore storage errors.
    }
    this.syncSettingsInputs();
  }

  private saveSettings(): void {
    try {
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(this.settings));
    } catch {
      // Ignore storage errors.
    }
  }

  private syncSettingsInputs(): void {
    this.providerSelect.value = this.settings.provider;
    this.baseUrlInput.value = this.settings.baseUrl;
    this.modelInput.value = this.settings.model;
  }

  private bindEvents(): void {
    document.querySelector('[data-action="agent-check-health"]')?.addEventListener("click", () => {
      void this.checkHealth();
    });

    this.providerSelect.addEventListener("change", () => {
      const next = this.providerSelect.value as LlmProviderId;
      this.settings.provider = next;
      const preset = this.agentConfig?.providers[next];
      if (preset?.baseUrl) {
        this.settings.baseUrl = preset.baseUrl;
      } else if (next === "ollama") {
        this.settings.baseUrl = "http://127.0.0.1:11434/v1";
      } else if (next === "lmstudio") {
        this.settings.baseUrl = "http://127.0.0.1:1234/v1";
      }
      this.syncSettingsInputs();
      this.saveSettings();
      void this.checkHealth();
    });

    this.baseUrlInput.addEventListener("change", () => {
      this.settings.baseUrl = this.baseUrlInput.value.trim();
      this.saveSettings();
    });

    this.modelInput.addEventListener("change", () => {
      this.settings.model = this.modelInput.value.trim();
      this.saveSettings();
    });

    this.form.addEventListener("submit", (event) => {
      event.preventDefault();
      const q = this.questionInput.value.trim();
      if (!q || this.isBusy) return;
      this.questionInput.value = "";
      void this.ask(q);
    });
  }

  private renderPresets(presets: AgentPresetQuestion[]): void {
    this.presetsNav.replaceChildren();
    for (const item of presets) {
      const frag = this.chipTemplate.content.cloneNode(true) as DocumentFragment;
      const btn = frag.querySelector("button")!;
      btn.textContent = item.label;
      btn.title = item.question;
      btn.dataset.presetId = item.id;
      btn.addEventListener("click", () => {
        if (this.isBusy) return;
        this.questionInput.value = "";
        void this.ask(item.question);
      });
      this.presetsNav.appendChild(frag);
    }
  }

  public async checkHealth(): Promise<LlmHealthStatus | null> {
    this.healthBadge.dataset.health = "checking";
    this.healthBadge.textContent = "接続確認中...";
    const params = new URLSearchParams({ provider: this.settings.provider });
    if (this.settings.baseUrl) params.set("baseUrl", this.settings.baseUrl);
    if (this.settings.model) params.set("model", this.settings.model);

    try {
      const res = await this.fetchImpl(`/api/agent/health?${params.toString()}`);
      const health = (await res.json()) as LlmHealthStatus;
      this.modelList.replaceChildren();
      for (const id of health.availableModels) {
        const opt = document.createElement("option");
        opt.value = id;
        this.modelList.appendChild(opt);
      }

      if (health.ok) {
        this.healthBadge.dataset.health = "ok";
        this.healthBadge.textContent = `${health.provider}: ${health.resolvedModel} (${health.latencyMs}ms)`;
      } else {
        this.healthBadge.dataset.health = "offline";
        this.healthBadge.textContent = `${health.provider}: 未接続`;
        this.healthBadge.title = health.guidance ?? health.error ?? "";
      }
      return health;
    } catch {
      this.healthBadge.dataset.health = "offline";
      this.healthBadge.textContent = "接続確認に失敗";
      return null;
    }
  }

  private createTurnElement(question: string): {
    article: HTMLElement;
    status: HTMLOutputElement;
    answer: HTMLElement;
    evidence: HTMLDetailsElement;
    queryPre: HTMLElement;
    thead: HTMLTableSectionElement;
    tbody: HTMLTableSectionElement;
    drillBtn: HTMLButtonElement;
  } {
    const frag = this.messageTemplate.content.cloneNode(true) as DocumentFragment;
    const article = frag.querySelector('article[data-role="agent-turn"]') as HTMLElement;
    frag.querySelector('[data-cell="question"]')!.textContent = question;
    const status = frag.querySelector('[data-cell="status"]') as HTMLOutputElement;
    const answer = frag.querySelector('[data-cell="answer"]') as HTMLElement;
    const evidence = frag.querySelector('details[data-role="agent-evidence"]') as HTMLDetailsElement;
    const queryPre = frag.querySelector('[data-cell="malloy-query"]') as HTMLElement;
    const thead = frag.querySelector('[data-cell="evidence-thead"]') as HTMLTableSectionElement;
    const tbody = frag.querySelector('[data-cell="evidence-tbody"]') as HTMLTableSectionElement;
    const drillBtn = frag.querySelector('[data-action="agent-launch-drill"]') as HTMLButtonElement;

    this.messagesHost.appendChild(frag);
    return { article, status, answer, evidence, queryPre, thead, tbody, drillBtn };
  }

  private renderEvidenceTable(
    thead: HTMLTableSectionElement,
    tbody: HTMLTableSectionElement,
    rows: Array<Record<string, unknown>>
  ): void {
    thead.replaceChildren();
    tbody.replaceChildren();
    if (rows.length === 0) return;

    const cols = Object.keys(rows[0]!);
    const headTr = document.createElement("tr");
    for (const col of cols) {
      const th = document.createElement("th");
      th.textContent = col;
      headTr.appendChild(th);
    }
    thead.appendChild(headTr);

    for (const row of rows.slice(0, 20)) {
      const tr = document.createElement("tr");
      for (const col of cols) {
        const td = document.createElement("td");
        td.textContent = formatCellValue(row[col]);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  private applyFinalResponse(
    turn: ReturnType<AgentChatController["createTurnElement"]>,
    response: AgentQueryResponse
  ): void {
    turn.article.dataset.state = response.ok ? "done" : "error";
    turn.answer.textContent = response.answer;
    if (response.ok) {
      const modeLabel = response.viewName ? `View: ${response.viewName}` : "Ad-hoc Malloy";
      const repairNote = response.repairAttempts > 0 ? ` · 自動修復 ${response.repairAttempts}回` : "";
      turn.status.textContent = `${modeLabel} · ${response.rowCount}行${repairNote}`;
    } else {
      turn.status.textContent = response.guidance ? "LLM 未起動" : "エラー";
    }

    if (response.malloySnippet) {
      turn.evidence.dataset.visible = "true";
      turn.queryPre.textContent = response.malloySnippet;
      this.renderEvidenceTable(turn.thead, turn.tbody, response.rows);
    }

    const targets = extractDrillTargetsFromRows(response.rows);
    if (response.ok && (targets.keys.length > 0 || targets.bigrams.length > 0)) {
      turn.drillBtn.dataset.visible = "true";
      turn.drillBtn.textContent = `弱点ドリルを起動（${[...targets.bigrams.map((b) => `${b[0]}→${b[1]}`), ...targets.keys].slice(0, 4).join(" / ")}）`;
      turn.drillBtn.onclick = () => {
        void this.callbacks.onLaunchDrill({
          keys: targets.keys,
          bigrams: targets.bigrams,
          label: "分析エージェント提案",
        });
      };
    }
  }

  public async ask(question: string): Promise<void> {
    if (this.isBusy) return;
    this.isBusy = true;
    this.submitBtn.disabled = true;

    const turn = this.createTurnElement(question);
    turn.article.dataset.state = "loading";
    turn.status.textContent = "分析中...";

    try {
      const res = await this.fetchImpl("/api/agent/query", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          question,
          provider: this.settings.provider,
          ...(this.settings.baseUrl ? { baseUrl: this.settings.baseUrl } : {}),
          ...(this.settings.model ? { model: this.settings.model } : {}),
          stream: true,
        }),
      });

      if (!res.ok || !res.body) {
        const errPayload = (await res.json().catch(() => null)) as AgentQueryResponse | null;
        if (errPayload) {
          this.applyFinalResponse(turn, errPayload);
        } else {
          turn.article.dataset.state = "error";
          turn.status.textContent = `HTTP ${res.status}`;
          turn.answer.textContent = "ローカル分析エージェントへのリクエストに失敗しました。";
        }
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let answerAccum = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parsed = parseSseChunkBuffer(buffer);
        buffer = parsed.remainder;

        for (const ev of parsed.events) {
          if (ev.type === "status") {
            turn.status.textContent = ev.message;
          } else if (ev.type === "query_result") {
            turn.evidence.dataset.visible = "true";
            turn.queryPre.textContent = ev.malloySnippet;
            this.renderEvidenceTable(turn.thead, turn.tbody, ev.rows);
          } else if (ev.type === "delta") {
            answerAccum += ev.text;
            turn.answer.textContent = answerAccum;
          } else if (ev.type === "done") {
            this.applyFinalResponse(turn, ev.response);
          } else if (ev.type === "error") {
            if (ev.response) {
              this.applyFinalResponse(turn, ev.response);
            } else {
              turn.article.dataset.state = "error";
              turn.status.textContent = "エラー";
              turn.answer.textContent = ev.guidance ?? ev.error;
            }
          }
        }
      }
      reader.releaseLock();
    } catch (err) {
      turn.article.dataset.state = "error";
      turn.status.textContent = "通信エラー";
      turn.answer.textContent = err instanceof Error ? err.message : String(err);
    } finally {
      this.isBusy = false;
      this.submitBtn.disabled = false;
    }
  }
}
