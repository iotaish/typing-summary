import type {
  AgentConfig,
  AnalyticsOverview,
  CustomDrillRequest,
  FatigueRow,
  KeyMappingEntry,
  MalloyQueryResult,
  MlStatusResponse,
  SessionSummaryRow,
} from "../shared/types.ts";
import { AgentChatController } from "./agent-chat.ts";
import type { TypingRiskPredictor } from "./ml/predictor.ts";

const SVG_NS = "http://www.w3.org/2000/svg";

function createSvgElement<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number>
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

export class DashboardView {
  private readonly onRefresh: () => Promise<AnalyticsOverview>;
  private readonly onRunMalloy: (queryName: string, customQuery?: string) => Promise<MalloyQueryResult>;
  private readonly onFetchMlStatus?: () => Promise<MlStatusResponse>;
  private readonly agentChat: AgentChatController;
  private predictor: TypingRiskPredictor | null = null;
  private agentHealthChecked = false;
  private readonly engineBadge: HTMLElement;
  private readonly mlModelCard: HTMLElement;
  private readonly mlModelBadge: HTMLElement;
  private readonly mlModelNote: HTMLElement;
  private readonly mlMetricNodes: Record<string, HTMLElement>;
  private readonly kpiNodes: Record<string, HTMLElement>;
  private readonly lists: Record<string, HTMLTableSectionElement>;
  private readonly templates: Record<string, HTMLTemplateElement>;
  private readonly trendChart: HTMLElement;
  private readonly fatigueChart: HTMLElement;
  private readonly heatmapHost: HTMLElement;
  private readonly malloySelect: HTMLSelectElement;
  private readonly malloyEditor: HTMLTextAreaElement;
  private readonly malloyStatus: HTMLElement;
  private readonly malloyThead: HTMLTableSectionElement;
  private readonly malloyTbody: HTMLTableSectionElement;
  private readonly malloyOutput: HTMLElement;

  private heatmapMode: "iki" | "error" = "iki";
  private layoutKeys: KeyMappingEntry[] = [];
  private latestOverview: AnalyticsOverview | null = null;

  constructor(
    onRefresh: () => Promise<AnalyticsOverview>,
    onRunMalloy: (queryName: string, customQuery?: string) => Promise<MalloyQueryResult>,
    onFetchMlStatus?: () => Promise<MlStatusResponse>,
    onLaunchCustomDrill?: (req: CustomDrillRequest) => Promise<void>
  ) {
    this.onRefresh = onRefresh;
    this.onRunMalloy = onRunMalloy;
    this.onFetchMlStatus = onFetchMlStatus;
    this.agentChat = new AgentChatController({
      onLaunchDrill: onLaunchCustomDrill ?? (async () => {}),
    });

    this.engineBadge = document.querySelector('[data-role="engine-badge"]')!;
    this.mlModelCard = document.querySelector('[data-role="ml-model-card"]')!;
    this.mlModelBadge = document.querySelector('[data-role="ml-model-badge"]')!;
    this.mlModelNote = document.querySelector('[data-role="ml-model-note"]')!;
    this.mlMetricNodes = {
      arch: document.querySelector('[data-ml-metric="arch"]')!,
      version: document.querySelector('[data-ml-metric="version"]')!,
      samples: document.querySelector('[data-ml-metric="samples"]')!,
      size: document.querySelector('[data-ml-metric="size"]')!,
      prAuc: document.querySelector('[data-ml-metric="prAuc"]')!,
      latency: document.querySelector('[data-ml-metric="latency"]')!,
    };
    this.kpiNodes = {
      sessions: document.querySelector('[data-kpi="sessions"]')!,
      keystrokes: document.querySelector('[data-kpi="keystrokes"]')!,
      avgKps: document.querySelector('[data-kpi="avgKps"]')!,
      avgAccuracy: document.querySelector('[data-kpi="avgAccuracy"]')!,
      medianIki: document.querySelector('[data-kpi="medianIki"]')!,
      mappedKeys: document.querySelector('[data-kpi="mappedKeys"]')!,
    };

    this.lists = {
      spelling: document.querySelector('[data-list="spelling-recommendations"]')!,
      keys: document.querySelector('[data-list="key-bottlenecks"]')!,
      bigrams: document.querySelector('[data-list="bigram-bottlenecks"]')!,
      confusion: document.querySelector('[data-list="confusion-matrix"]')!,
      category: document.querySelector('[data-list="category-breakdown"]')!,
    };

    this.templates = {
      heatmapKey: document.querySelector('[data-template="heatmap-key"]')!,
      spelling: document.querySelector('[data-template="spelling-row"]')!,
      key: document.querySelector('[data-template="key-bottleneck-row"]')!,
      bigram: document.querySelector('[data-template="bigram-bottleneck-row"]')!,
      confusion: document.querySelector('[data-template="confusion-row"]')!,
      category: document.querySelector('[data-template="category-row"]')!,
      empty: document.querySelector('[data-template="empty-row"]')!,
    };

    this.trendChart = document.querySelector('[data-chart="trend"]')!;
    this.fatigueChart = document.querySelector('[data-chart="fatigue"]')!;
    this.heatmapHost = document.querySelector('[data-role="keyboard-heatmap"]')!;
    this.malloySelect = document.querySelector('[data-role="malloy-query-select"]')!;
    this.malloyEditor = document.querySelector('[data-role="malloy-editor"]')!;
    this.malloyStatus = document.querySelector('[data-role="malloy-status"]')!;
    this.malloyThead = document.querySelector('[data-role="malloy-thead"]')!;
    this.malloyTbody = document.querySelector('[data-role="malloy-tbody"]')!;
    this.malloyOutput = document.querySelector('[data-role="malloy-output"]')!;

    document
      .querySelector('[data-action="refresh-analytics"]')!
      .addEventListener("click", () => {
        void this.load();
      });

    document.querySelectorAll('button[data-heatmap-mode]').forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = (btn as HTMLButtonElement).dataset.heatmapMode as "iki" | "error";
        this.heatmapMode = mode;
        document.querySelectorAll('button[data-heatmap-mode]').forEach((b) => {
          const el = b as HTMLButtonElement;
          el.dataset.active = el.dataset.heatmapMode === mode ? "true" : "false";
        });
        this.renderHeatmap();
      });
    });

    document
      .querySelector('[data-role="malloy-form"]')!
      .addEventListener("submit", (e) => {
        e.preventDefault();
        void this.executeMalloy(this.malloySelect.value, this.malloyEditor.value);
      });

    this.malloyEditor.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        void this.executeMalloy(this.malloySelect.value, this.malloyEditor.value);
      }
    });
  }

  public setLayoutKeys(keys: KeyMappingEntry[]): void {
    this.layoutKeys = keys;
    if (this.latestOverview) this.renderHeatmap();
  }

  public setMalloyQueries(queries: Array<{ name: string; snippet: string }>): void {
    this.malloySelect.replaceChildren();
    for (const q of queries) {
      const opt = document.createElement("option");
      opt.value = q.name;
      opt.textContent = q.name;
      opt.dataset.snippet = q.snippet;
      this.malloySelect.appendChild(opt);
    }
    if (queries.length > 0) {
      this.malloyEditor.value = queries[0].snippet;
    }
    this.malloySelect.addEventListener("change", () => {
      const sel = this.malloySelect.selectedOptions[0];
      this.malloyEditor.value = sel?.dataset.snippet ?? "";
    });
  }

  public setPredictor(predictor: TypingRiskPredictor): void {
    this.predictor = predictor;
    this.updateMlLatency();
  }

  public updateMlLatency(): void {
    const stats = this.predictor?.getLatencyStats();
    this.mlMetricNodes.latency.textContent =
      stats && stats.count > 0
        ? `${stats.p50Ms.toFixed(2)} / ${stats.p99Ms.toFixed(2)}ms`
        : "未計測";
  }

  private renderMlStatus(status: MlStatusResponse): void {
    this.mlModelCard.dataset.available = status.available ? "true" : "false";
    const summary = status.manifestSummary;
    if (!status.available || !summary) {
      this.mlModelBadge.textContent = "未配置（フォールバック中）";
      this.mlMetricNodes.arch.textContent = "-";
      this.mlMetricNodes.version.textContent = "-";
      this.mlMetricNodes.samples.textContent = "-";
      this.mlMetricNodes.size.textContent = "-";
      this.mlMetricNodes.prAuc.textContent = "-";
      this.mlModelNote.textContent =
        "data/ml/ に学習済みモデル（model.onnx / model-manifest.json）を配置すると有効化されます。";
      this.updateMlLatency();
      return;
    }

    this.mlModelBadge.textContent = "ローカル WASM 有効";
    this.mlMetricNodes.arch.textContent = String(summary.model_arch ?? summary.selected_model ?? "-");
    this.mlMetricNodes.version.textContent = summary.model_version ? `v${summary.model_version}` : "-";
    const sampleCount = summary.train_samples ?? summary.global_samples;
    this.mlMetricNodes.samples.textContent = sampleCount !== undefined ? `${sampleCount}件` : "-";
    this.mlMetricNodes.size.textContent =
      summary.model_size_bytes !== undefined
        ? `${(summary.model_size_bytes / 1024).toFixed(1)} KB`
        : "-";
    this.mlMetricNodes.prAuc.textContent =
      typeof summary.pr_auc === "number" ? summary.pr_auc.toFixed(3) : "-";
    this.mlModelNote.textContent = summary.created_at ? `作成日時: ${summary.created_at}` : "";
    this.updateMlLatency();
  }

  public configureAgent(config?: AgentConfig): void {
    this.agentChat.configure(config);
  }

  public async load(): Promise<void> {
    const [data, mlStatus] = await Promise.all([
      this.onRefresh(),
      this.onFetchMlStatus ? this.onFetchMlStatus().catch(() => null) : Promise.resolve(null),
    ]);
    this.latestOverview = data;
    this.render(data);
    if (mlStatus) this.renderMlStatus(mlStatus);
    if (!this.agentHealthChecked) {
      this.agentHealthChecked = true;
      void this.agentChat.checkHealth();
    }
  }

  private renderEmpty(target: HTMLTableSectionElement, message: string): void {
    target.replaceChildren();
    const frag = this.templates.empty.content.cloneNode(true) as DocumentFragment;
    frag.querySelector('[data-cell="message"]')!.textContent = message;
    target.appendChild(frag);
  }

  private renderHeatmap(): void {
    this.heatmapHost.replaceChildren();
    if (this.layoutKeys.length === 0) {
      const p = document.createElement("p");
      p.textContent = "配列が未登録です。「なぞり登録」を行うと自分の配列そのままでヒートマップが表示されます。";
      this.heatmapHost.appendChild(p);
      return;
    }

    const statMap = new Map<string, { iki: number; error: number; count: number }>();
    if (this.latestOverview) {
      for (const row of this.latestOverview.keyBottlenecks) {
        if (row.expected_key !== row.expected_key.toLowerCase()) continue;
        statMap.set(row.expected_key, {
          iki: row.median_iki_ms,
          error: row.error_rate,
          count: row.press_count,
        });
      }
    }

    const values = [...statMap.values()].map((s) => (this.heatmapMode === "iki" ? s.iki : s.error));
    const minVal = values.length > 0 ? Math.min(...values) : 0;
    const maxVal = values.length > 0 ? Math.max(...values) : 1;
    const span = Math.max(maxVal - minVal, 0.0001);

    const rowOrder: Array<"num" | "top" | "home" | "bottom"> = ["num", "top", "home", "bottom"];
    for (const rowName of rowOrder) {
      const keys = this.layoutKeys
        .filter((k) => k.row === rowName)
        .sort((a, b) => (a.col ?? 99) - (b.col ?? 99));
      if (keys.length === 0) continue;

      const rowSection = document.createElement("section");
      rowSection.dataset.role = "heatmap-row";
      rowSection.dataset.row = rowName;

      let prevHand: string | null = null;
      for (const k of keys) {
        const frag = this.templates.heatmapKey.content.cloneNode(true) as DocumentFragment;
        const fig = frag.querySelector('[data-role="keycap"]') as HTMLElement;
        if (prevHand === "left" && k.hand === "right") {
          fig.dataset.split = "right";
        }
        prevHand = k.hand;

        frag.querySelector('[data-cell="char"]')!.textContent = k.key;
        const stat = statMap.get(k.key.toLowerCase());
        if (stat) {
          const val = this.heatmapMode === "iki" ? stat.iki : stat.error;
          const level = Math.min(5, Math.max(1, Math.round(((val - minVal) / span) * 4) + 1));
          fig.dataset.heat = String(level);
          frag.querySelector('[data-cell="metric"]')!.textContent =
            this.heatmapMode === "iki" ? `${stat.iki}ms` : `${(stat.error * 100).toFixed(0)}%`;
        } else {
          fig.dataset.heat = "0";
          frag.querySelector('[data-cell="metric"]')!.textContent = "-";
        }

        rowSection.appendChild(frag);
      }

      this.heatmapHost.appendChild(rowSection);
    }
  }

  private render(data: AnalyticsOverview): void {
    this.engineBadge.dataset.engine = data.engine;
    this.engineBadge.textContent = `${data.engine} — ${data.engineNote}`;

    this.kpiNodes.sessions.textContent = String(data.totals.sessions);
    this.kpiNodes.keystrokes.textContent = String(data.totals.keystrokes);
    this.kpiNodes.avgKps.textContent = data.totals.avgKps.toFixed(2);
    this.kpiNodes.avgAccuracy.textContent = `${data.totals.avgAccuracy.toFixed(1)}%`;
    this.kpiNodes.medianIki.textContent = `${data.totals.medianIkiMs}ms`;
    this.kpiNodes.mappedKeys.textContent = `${data.layoutMappedCount}キー`;

    this.renderHeatmap();

    // 1. Spelling recommendations
    this.lists.spelling.replaceChildren();
    if (data.spellingRecommendations.length === 0) {
      this.renderEmpty(this.lists.spelling, "複数綴りの記録データがまだありません。練習後に表示されます。");
    } else {
      for (const rec of data.spellingRecommendations) {
        const frag = this.templates.spelling.content.cloneNode(true) as DocumentFragment;
        frag.querySelector('[data-cell="kana"]')!.textContent = rec.kana;
        frag.querySelector('[data-cell="recommended"]')!.textContent = rec.recommendedPattern;

        const conf = frag.querySelector('[data-cell="confidence"]') as HTMLElement;
        conf.dataset.confidence = rec.confidence;
        const confLabels = { high: "高", medium: "中", low: "低(データ少)", theoretical: "配列推定" };
        conf.textContent = confLabels[rec.confidence];

        const candText = rec.candidates
          .map((c) => {
            const med = c.medianMs !== null ? `${c.medianMs}ms` : "-";
            const err = c.errorRate !== null ? `${(c.errorRate * 100).toFixed(1)}%` : "-";
            const sfb = c.layoutMapped ? ` SFB:${c.sfbCount}` : "";
            return `${c.pattern}(${med} / ${err} / n=${c.sampleCount}${sfb})`;
          })
          .join(" , ");
        frag.querySelector('[data-cell="candidates"]')!.textContent = candText;

        const hintText =
          rec.contextHints.length > 0
            ? ` / 直前別: ${rec.contextHints.map((h) => `${h.prevKey}→${h.bestPattern}(${h.medianMs}ms)`).join(", ")}`
            : "";
        frag.querySelector('[data-cell="reason"]')!.textContent = rec.reason + hintText;

        this.lists.spelling.appendChild(frag);
      }
    }

    // 2. Key bottlenecks
    this.lists.keys.replaceChildren();
    if (data.keyBottlenecks.length === 0) {
      this.renderEmpty(this.lists.keys, "打鍵データがありません。");
    } else {
      for (const row of data.keyBottlenecks.slice(0, 10)) {
        const frag = this.templates.key.content.cloneNode(true) as DocumentFragment;
        const displayKey = /^[A-Z]$/.test(row.expected_key)
          ? `⇧${row.expected_key}`
          : row.expected_key === " "
            ? "␣"
            : row.expected_key;
        frag.querySelector('[data-cell="key"]')!.textContent = displayKey;
        frag.querySelector('[data-cell="median"]')!.textContent = `${row.median_iki_ms}ms`;
        frag.querySelector('[data-cell="p90"]')!.textContent = `${row.p90_iki_ms}ms`;
        frag.querySelector('[data-cell="errorRate"]')!.textContent = `${(row.error_rate * 100).toFixed(1)}%`;
        frag.querySelector('[data-cell="count"]')!.textContent = String(row.press_count);
        frag.querySelector('[data-cell="finger"]')!.textContent =
          row.hand && row.finger ? `${row.hand}/${row.finger}` : "未マップ";
        this.lists.keys.appendChild(frag);
      }
    }

    // 3. Bigram bottlenecks
    this.lists.bigrams.replaceChildren();
    if (data.bigramBottlenecks.length === 0) {
      this.renderEmpty(this.lists.bigrams, "2回以上出現した遷移がまだありません。");
    } else {
      for (const row of data.bigramBottlenecks.slice(0, 10)) {
        const frag = this.templates.bigram.content.cloneNode(true) as DocumentFragment;
        frag.querySelector('[data-cell="bigram"]')!.textContent = `${row.prev_key}→${row.expected_key}`;
        frag.querySelector('[data-cell="median"]')!.textContent = `${row.median_iki_ms}ms`;
        frag.querySelector('[data-cell="p90"]')!.textContent = `${row.p90_iki_ms}ms`;
        frag.querySelector('[data-cell="errorRate"]')!.textContent = `${(row.error_rate * 100).toFixed(1)}%`;
        frag.querySelector('[data-cell="count"]')!.textContent = String(row.press_count);
        frag.querySelector('[data-cell="sfb"]')!.textContent =
          row.sfb_rate !== null ? `${Math.round(row.sfb_rate * 100)}%` : "-";
        this.lists.bigrams.appendChild(frag);
      }
    }

    // 4. Confusion matrix
    this.lists.confusion.replaceChildren();
    if (data.confusionMatrix.length === 0) {
      this.renderEmpty(this.lists.confusion, "誤入力データはありません。");
    } else {
      for (const row of data.confusionMatrix.slice(0, 10)) {
        const frag = this.templates.confusion.content.cloneNode(true) as DocumentFragment;
        frag.querySelector('[data-cell="expected"]')!.textContent = row.expected_key;
        frag.querySelector('[data-cell="actual"]')!.textContent = row.actual_key;
        frag.querySelector('[data-cell="count"]')!.textContent = String(row.mistake_count);
        this.lists.confusion.appendChild(frag);
      }
    }

    // 5. Category breakdown
    this.lists.category.replaceChildren();
    if (data.categoryBreakdown.length === 0) {
      this.renderEmpty(this.lists.category, "データがありません。");
    } else {
      for (const row of data.categoryBreakdown) {
        const frag = this.templates.category.content.cloneNode(true) as DocumentFragment;
        frag.querySelector('[data-cell="category"]')!.textContent = row.key_category;
        frag.querySelector('[data-cell="median"]')!.textContent = `${row.median_iki_ms}ms`;
        frag.querySelector('[data-cell="p90"]')!.textContent = `${row.p90_iki_ms}ms`;
        frag.querySelector('[data-cell="errorRate"]')!.textContent = `${(row.error_rate * 100).toFixed(1)}%`;
        frag.querySelector('[data-cell="count"]')!.textContent = String(row.press_count);
        this.lists.category.appendChild(frag);
      }
    }

    this.renderTrendChart(data.sessionTrend);
    this.renderFatigueChart(data.fatigueCurve);
  }

  private renderTrendChart(sessions: SessionSummaryRow[]): void {
    this.trendChart.replaceChildren();
    if (sessions.length === 0) {
      const p = document.createElement("p");
      p.textContent = "セッションを記録すると推移グラフが表示されます。";
      this.trendChart.appendChild(p);
      return;
    }

    const w = 460;
    const h = 180;
    const pad = 28;
    const svg = createSvgElement("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "KPS推移" });
    const maxKps = Math.max(4, ...sessions.map((s) => s.kps)) * 1.15;

    const points = sessions.map((s, idx) => {
      const x =
        sessions.length === 1 ? w / 2 : pad + (idx / (sessions.length - 1)) * (w - pad * 2);
      const y = h - pad - (s.kps / maxKps) * (h - pad * 2);
      return { x, y, s };
    });

    svg.appendChild(
      createSvgElement("line", {
        x1: pad,
        y1: h - pad,
        x2: w - pad,
        y2: h - pad,
        stroke: "var(--border)",
      })
    );
    svg.appendChild(
      createSvgElement("polyline", {
        fill: "none",
        stroke: "var(--accent)",
        "stroke-width": 2.5,
        points: points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "),
      })
    );

    for (const p of points) {
      svg.appendChild(createSvgElement("circle", { cx: p.x, cy: p.y, r: 4, fill: "var(--accent)" }));
      const label = createSvgElement("text", {
        x: p.x,
        y: p.y - 8,
        "text-anchor": "middle",
        "font-size": 10,
        fill: "var(--ink-soft)",
      });
      label.textContent = p.s.kps.toFixed(1);
      svg.appendChild(label);
    }

    this.trendChart.appendChild(svg);
  }

  private renderFatigueChart(rows: FatigueRow[]): void {
    this.fatigueChart.replaceChildren();
    if (rows.length === 0) {
      const p = document.createElement("p");
      p.textContent = "セッションを記録するとQ1〜Q4の疲労カーブが表示されます。";
      this.fatigueChart.appendChild(p);
      return;
    }

    const w = 460;
    const h = 180;
    const pad = 28;
    const svg = createSvgElement("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": "疲労カーブ" });
    const maxIki = Math.max(200, ...rows.map((r) => r.median_iki_ms)) * 1.15;
    const barW = 64;

    rows.forEach((r, idx) => {
      const slotW = (w - pad * 2) / rows.length;
      const x = pad + slotW * idx + (slotW - barW) / 2;
      const barH = (r.median_iki_ms / maxIki) * (h - pad * 2);
      const y = h - pad - barH;

      svg.appendChild(
        createSvgElement("rect", {
          x,
          y,
          width: barW,
          height: barH,
          rx: 5,
          fill: r.quartile === 4 ? "var(--danger)" : "var(--accent)",
          opacity: 0.85,
        })
      );

      const val = createSvgElement("text", {
        x: x + barW / 2,
        y: y - 6,
        "text-anchor": "middle",
        "font-size": 10,
        fill: "var(--ink)",
      });
      val.textContent = `${r.median_iki_ms}ms`;
      svg.appendChild(val);

      const qLabel = createSvgElement("text", {
        x: x + barW / 2,
        y: h - 10,
        "text-anchor": "middle",
        "font-size": 11,
        fill: "var(--ink-soft)",
      });
      qLabel.textContent = `Q${r.quartile}`;
      svg.appendChild(qLabel);
    });

    this.fatigueChart.appendChild(svg);
  }

  private formatMalloyCell(val: unknown): string {
    if (val === null || val === undefined) return "-";
    if (typeof val === "number") {
      return Number.isInteger(val) ? String(val) : val.toFixed(3);
    }
    if (typeof val === "object") return JSON.stringify(val);
    return String(val);
  }

  private renderMalloyTable(rows: Array<Record<string, unknown>>): void {
    this.malloyThead.replaceChildren();
    this.malloyTbody.replaceChildren();
    if (rows.length === 0) return;

    const cols = Object.keys(rows[0]);
    const headTr = document.createElement("tr");
    for (const col of cols) {
      const th = document.createElement("th");
      th.textContent = col;
      headTr.appendChild(th);
    }
    this.malloyThead.appendChild(headTr);

    for (const row of rows.slice(0, 50)) {
      const tr = document.createElement("tr");
      for (const col of cols) {
        const td = document.createElement("td");
        td.textContent = this.formatMalloyCell(row[col]);
        tr.appendChild(td);
      }
      this.malloyTbody.appendChild(tr);
    }
  }

  private async executeMalloy(queryName: string, customQuery?: string): Promise<void> {
    this.malloyStatus.textContent = "実行中…";
    const result = await this.onRunMalloy(queryName, customQuery);
    this.malloyStatus.textContent = result.note
      ? `エンジン: ${result.engine}（${result.note}）`
      : `エンジン: ${result.engine} / ${result.rows.length}行`;
    this.renderMalloyTable(result.rows);
    this.malloyOutput.textContent = JSON.stringify(result.rows.slice(0, 50), null, 2);
  }
}
