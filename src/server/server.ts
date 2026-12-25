import { existsSync, appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import type {
  AgentQueryRequest,
  AppConfig,
  CalibrationConfig,
  CustomDrillRequest,
  FingerName,
  HandSide,
  KeyboardLayout,
  KeyMappingEntry,
  LayoutPresetDefinition,
  LlmProviderId,
  ObservedKeySample,
  PhysicalCodeSpec,
  ProblemSet,
  RomajiTable,
  SessionSubmission,
  WeaknessTargetBaseline,
} from "../shared/types.ts";
import { OpenAiCompatLlmClient } from "./agent/llm-client.ts";
import { LocalAnalyticsOrchestrator } from "./agent/orchestrator.ts";
import { MalloyAnalyticsService } from "./analytics.ts";
import { TypingDatabase } from "./db.ts";
import { resolveRuntimePaths, syncMissingFiles, type RuntimePaths } from "./paths.ts";

function appendLog(
  logPath: string | undefined,
  level: "info" | "error",
  message: string
): void {
  if (level === "error") {
    console.error(message);
  } else {
    console.log(message);
  }
  if (!logPath) return;
  try {
    mkdirSync(dirname(logPath), { recursive: true });
    appendFileSync(logPath, `[${new Date().toISOString()}] [${level}] ${message}\n`);
  } catch {
    // Logging should never abort server execution.
  }
}

function openBrowser(url: string): void {
  try {
    Bun.spawn(["/usr/bin/open", url], {
      stdout: "ignore",
      stderr: "ignore",
    });
  } catch {
    // Ignore browser launch failures on headless environments.
  }
}

async function probeRunningApp(port: number): Promise<boolean> {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/api/health`, {
      signal: AbortSignal.timeout(500),
    });
    if (!res.ok) return false;
    const data = (await res.json()) as { ok?: boolean; app?: string };
    return data.ok === true && data.app === "typing-summary";
  } catch {
    return false;
  }
}

function isAddressInUseError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const code = "code" in err ? String((err as { code?: unknown }).code) : "";
  const message = err instanceof Error ? err.message : String(err);
  return code === "EADDRINUSE" || message.includes("EADDRINUSE") || message.includes("in use");
}

const COL_TO_HAND_FINGER: Array<{ hand: HandSide; finger: FingerName }> = [
  { hand: "left", finger: "pinky" },
  { hand: "left", finger: "ring" },
  { hand: "left", finger: "middle" },
  { hand: "left", finger: "index" },
  { hand: "left", finger: "index" },
  { hand: "right", finger: "index" },
  { hand: "right", finger: "index" },
  { hand: "right", finger: "middle" },
  { hand: "right", finger: "ring" },
  { hand: "right", finger: "pinky" },
];

export class TypingServer {
  private readonly paths: RuntimePaths;
  private readonly appConfig: AppConfig;
  private readonly romajiTable: RomajiTable;
  private readonly physicalCodes: Record<string, PhysicalCodeSpec>;
  private readonly presets: LayoutPresetDefinition[];
  private readonly calibration: CalibrationConfig;
  private readonly database: TypingDatabase;
  private readonly analytics: MalloyAnalyticsService;
  private readonly llmClient: OpenAiCompatLlmClient;
  private readonly agentOrchestrator: LocalAnalyticsOrchestrator;
  private staticClientJsCache: string | null = null;
  private staticWorkerJsCache: string | null = null;
  private httpServer: ReturnType<typeof Bun.serve> | null = null;
  private isShuttingDown = false;

  constructor(paths: RuntimePaths) {
    this.paths = paths;
    const configDir = join(paths.resourcesDir, "config");
    this.appConfig = Bun.YAML.parse(
      readFileSync(join(configDir, "app.yaml"), "utf-8")
    ) as AppConfig;
    this.romajiTable = Bun.YAML.parse(
      readFileSync(join(configDir, "romaji.yaml"), "utf-8")
    ) as RomajiTable;
    this.physicalCodes = Bun.YAML.parse(
      readFileSync(join(configDir, "physical-codes.yaml"), "utf-8")
    ) as Record<string, PhysicalCodeSpec>;
    this.presets = Bun.YAML.parse(
      readFileSync(join(configDir, "layouts", "presets.yaml"), "utf-8")
    ) as LayoutPresetDefinition[];
    this.calibration = Bun.YAML.parse(
      readFileSync(join(configDir, "calibration.yaml"), "utf-8")
    ) as CalibrationConfig;

    this.database = new TypingDatabase(paths.dbPath);
    this.database.seedFromFiles(paths.resourcesDir);

    if (paths.bundledExtensionsDir && paths.duckdbExtensionsDir) {
      syncMissingFiles(paths.bundledExtensionsDir, paths.duckdbExtensionsDir);
    }

    if (paths.bundledMlDir) {
      syncMissingFiles(paths.bundledMlDir, paths.mlDataDir ?? join(paths.dataDir, "ml"));
    }

    this.analytics = new MalloyAnalyticsService(
      this.database,
      {
        malloyPath: paths.malloyPath,
        duckdbExtensionDir: paths.duckdbExtensionsDir,
      },
      this.romajiTable,
      this.appConfig
    );
    this.llmClient = new OpenAiCompatLlmClient(this.appConfig.agent);
    this.agentOrchestrator = new LocalAnalyticsOrchestrator(
      this.analytics,
      this.llmClient,
      this.appConfig.agent
    );
  }

  private expandPreset(preset: LayoutPresetDefinition, targetLayoutId: string): KeyboardLayout {
    const keys: KeyMappingEntry[] = [];
    const numChars = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"];
    numChars.forEach((ch, idx) => {
      const assignment = COL_TO_HAND_FINGER[idx] ?? { hand: "right", finger: "pinky" };
      keys.push({
        key: ch,
        hand: assignment.hand,
        finger: assignment.finger,
        row: "num",
        col: idx + 1,
        layer: "base",
        needsShift: false,
        label: ch,
        source: "preset",
        physicalCode: `Digit${ch}`,
      });
    });

    const rowOrder: Array<"top" | "home" | "bottom"> = ["top", "home", "bottom"];
    for (const rowName of rowOrder) {
      const chars = preset.rows[rowName] ?? [];
      chars.forEach((ch, idx) => {
        const assignment = COL_TO_HAND_FINGER[idx] ?? { hand: "right", finger: "pinky" };
        keys.push({
          key: ch.toLowerCase(),
          hand: assignment.hand,
          finger: assignment.finger,
          row: rowName,
          col: idx + 1,
          layer: "base",
          needsShift: false,
          label: ch,
          source: "preset",
        });
      });
    }
    return {
      id: targetLayoutId,
      name: preset.name,
      description: preset.description,
      keys,
    };
  }

  private async buildClient(): Promise<string> {
    const result = await Bun.build({
      entrypoints: [join(this.paths.clientDir, "app.ts")],
      target: "browser",
      format: "esm",
      minify: false,
      sourcemap: "inline",
    });
    if (!result.success) {
      const msgs = result.logs.map((l) => l.message).join("\n");
      throw new Error(`Client build failed:\n${msgs}`);
    }
    return await result.outputs[0].text();
  }

  private async getClientJs(): Promise<string> {
    if (this.paths.clientMode === "static") {
      if (this.staticClientJsCache === null) {
        this.staticClientJsCache = readFileSync(
          join(this.paths.clientDir, "app.js"),
          "utf-8"
        );
      }
      return this.staticClientJsCache;
    }
    return this.buildClient();
  }

  private async buildMlWorker(): Promise<string> {
    const result = await Bun.build({
      entrypoints: [join(this.paths.clientDir, "ml", "inference-worker.ts")],
      target: "browser",
      format: "esm",
      minify: false,
    });
    if (!result.success) {
      const msgs = result.logs.map((l) => l.message).join("\n");
      throw new Error(`ML worker build failed:\n${msgs}`);
    }
    return await result.outputs[0].text();
  }

  private async getMlWorkerJs(): Promise<string> {
    if (this.paths.clientMode === "static") {
      if (this.staticWorkerJsCache === null) {
        this.staticWorkerJsCache = readFileSync(
          join(this.paths.clientDir, "ml-worker.js"),
          "utf-8"
        );
      }
      return this.staticWorkerJsCache;
    }
    return this.buildMlWorker();
  }

  private getMlArtifactPaths(): { modelPath: string; manifestPath: string } {
    const mlDir = this.paths.mlDataDir ?? join(this.paths.dataDir, "ml");
    return {
      modelPath: join(mlDir, "model.onnx"),
      manifestPath: join(mlDir, "model-manifest.json"),
    };
  }

  private json(data: unknown, status = 200): Response {
    return new Response(JSON.stringify(data), {
      status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  private expandPrimaryRomaji(reading: string): string {
    let out = "";
    let i = 0;
    while (i < reading.length) {
      const pair = reading.slice(i, i + 2);
      if (pair.length === 2 && this.romajiTable.digraphs[pair]?.[0]) {
        out += this.romajiTable.digraphs[pair][0];
        i += 2;
        continue;
      }
      const ch = reading[i];
      if (ch === "っ" && i + 1 < reading.length) {
        const nextPair = reading.slice(i + 1, i + 3);
        const nextRomaji =
          this.romajiTable.digraphs[nextPair]?.[0] ??
          this.romajiTable.kana[reading[i + 1]]?.[0] ??
          "";
        if (nextRomaji && this.romajiTable.doubleConsonantAllowed.includes(nextRomaji[0])) {
          out += nextRomaji[0];
        } else {
          out += "xtu";
        }
        i += 1;
        continue;
      }
      const mapped = this.romajiTable.kana[ch]?.[0];
      out += mapped ?? ch;
      i += 1;
    }
    return out;
  }

  private buildWeaknessDrill(profile: {
    targets: WeaknessTargetBaseline[];
    errorClasses: Array<{ errorClass: string; count: number }>;
    weakKeys: string[];
  }): ProblemSet {
    const allSets = this.database.getProblemSets();
    const allSentences = allSets.flatMap((s) => s.sentences);
    const errSet = new Set(profile.errorClasses.map((e) => e.errorClass));

    const scored = allSentences
      .map((s) => {
        const romaji = this.expandPrimaryRomaji(s.reading);
        const combined = `${romaji} ${s.display}`;
        let score = 0;

        for (const t of profile.targets) {
          if (t.kind === "key") {
            const hits = combined.split(t.target).length - 1;
            if (hits > 0) score += Math.min(hits, 4) * (2.5 + t.baselineErrorRate * 4);
          } else if (t.kind === "bigram") {
            const hits = combined.split(t.target).length - 1;
            if (hits > 0) score += Math.min(hits, 3) * 5;
          } else if (t.kind === "kana") {
            const hits = s.reading.split(t.target).length - 1;
            if (hits > 0) score += Math.min(hits, 3) * 4.5;
          }
        }

        if (errSet.has("SHIFT_DROP") && /[A-Z!?%()_+*<>]/.test(combined)) score += 3.5;
        if (errSet.has("OFF_BY_ONE_NUM") && /[0-9]/.test(combined)) score += 3.5;
        if (errSet.has("ROW_MEMORY_DRIFT") && /[.,]/.test(combined)) score += 3;

        return { sentence: s, score };
      })
      .sort((a, b) => b.score - a.score);

    const selected = scored
      .slice(0, this.appConfig.drill.defaultMaxSentences)
      .map((x) => x.sentence);
    const labels = profile.targets.slice(0, 5).map((t) => t.label);

    return {
      id: `weakness-drill-${Date.now()}`,
      title: `弱点特訓（${labels.join(" / ") || "総合"}）`,
      theme: "Malloy自動処方",
      focusChars: profile.weakKeys,
      sentences: selected.length > 0 ? selected : allSentences.slice(0, 5),
      weaknessTargets: profile.targets,
      weaknessSummary: labels.join(" · "),
    };
  }

  public getPort(): number | null {
    return this.httpServer?.port ?? null;
  }

  public async close(): Promise<void> {
    if (this.isShuttingDown) return;
    this.isShuttingDown = true;
    try {
      this.httpServer?.stop(true);
    } catch {
      // Ignore HTTP stop error during close.
    }
    await this.analytics.close();
    this.database.close();
  }

  public async shutdown(exitCode = 0): Promise<void> {
    if (this.isShuttingDown) return;
    await this.close();
    appendLog(this.paths.logPath, "info", "Typing Summary shut down cleanly");
    process.exit(exitCode);
  }

  public async start(preferredPort = 3000, allowFallbackPort = false): Promise<void> {
    const createServer = (listenPort: number) =>
      Bun.serve({
        port: listenPort,
        ...(this.paths.mode === "app" ? { hostname: "127.0.0.1" } : {}),
        fetch: async (req) => {
          const url = new URL(req.url);
          const path = url.pathname;

          try {
            if (path === "/api/health" && req.method === "GET") {
              return this.json({
                ok: true,
                app: "typing-summary",
                mode: this.paths.mode,
                pid: process.pid,
              });
            }

            if (path === "/api/app/shutdown" && req.method === "POST") {
              if (this.paths.mode !== "app") {
                return this.json({ error: "Shutdown endpoint is only enabled in app mode" }, 403);
              }
              setTimeout(() => {
                void this.shutdown(0);
              }, 50);
              return this.json({ shuttingDown: true });
            }
            if (path === "/api/bootstrap" && req.method === "GET") {
              const layoutId = url.searchParams.get("layoutId") ?? this.appConfig.defaults.layoutId;
              const weakness = await this.analytics.getWeaknessProfile();
              return this.json({
                config: this.appConfig,
                romaji: this.romajiTable,
                problems: this.database.getProblemSets(),
                layout: this.database.getLayout(layoutId),
                presets: this.presets,
                physicalCodes: this.physicalCodes,
                calibration: this.calibration,
                weaknessKeys: weakness.weakKeys,
              });
            }

            if (path === "/api/sessions" && req.method === "POST") {
              const payload = (await req.json()) as SessionSubmission;
              if (!payload.keystrokes || payload.keystrokes.length === 0) {
                return this.json({ error: "No keystrokes recorded" }, 400);
              }
              const id = this.database.saveSession(payload);

              // Auto-infer layout mappings from physical KeyboardEvent.code observed during the session
              const observed: ObservedKeySample[] = payload.keystrokes
                .filter((k) => k.isCorrect && k.physicalCode)
                .map((k) => ({
                  key: k.actualKey,
                  code: k.physicalCode!,
                  shiftKey: Boolean(k.shiftKey),
                }));

              const inferred = this.database.mergeObservedKeys(
                payload.layoutId,
                observed,
                this.physicalCodes,
                "inferred"
              );

              return this.json({ id, inferred }, 201);
            }

            if (path === "/api/layout/infer" && req.method === "POST") {
              const body = (await req.json()) as {
                layoutId?: string;
                samples: ObservedKeySample[];
              };
              const layoutId = body.layoutId ?? this.appConfig.defaults.layoutId;
              const res = this.database.mergeObservedKeys(
                layoutId,
                body.samples ?? [],
                this.physicalCodes,
                "inferred"
              );
              return this.json(res);
            }

            if (path === "/api/layout/preset" && req.method === "POST") {
              const body = (await req.json()) as {
                presetId: string;
                layoutId?: string;
              };
              const preset = this.presets.find((p) => p.id === body.presetId);
              if (!preset) {
                return this.json({ error: "Preset not found" }, 404);
              }
              const targetId = body.layoutId ?? this.appConfig.defaults.layoutId;
              const expanded = this.expandPreset(preset, targetId);
              this.database.saveLayout(expanded);
              return this.json({ saved: true, layout: expanded });
            }

            if (path === "/api/analytics/overview" && req.method === "GET") {
              const layoutId = url.searchParams.get("layoutId") ?? this.appConfig.defaults.layoutId;
              const overview = await this.analytics.getOverview(layoutId);
              return this.json(overview);
            }

            if (path === "/api/analytics/malloy" && req.method === "GET") {
              return this.json({
                modelPath: "src/analytics/typing.malloy",
                modelText: this.analytics.getMalloyModelText(),
                queries: this.analytics.getAvailableQueries(),
              });
            }

            if (path === "/api/analytics/malloy/schema" && req.method === "GET") {
              return this.json(await this.analytics.getModelSchema());
            }

            if (path === "/api/analytics/malloy/validate" && req.method === "POST") {
              const body = (await req.json()) as { customQuery?: string };
              return this.json(await this.analytics.validateAdhocQuery(body.customQuery ?? ""));
            }

            if (path === "/api/analytics/malloy/run" && req.method === "POST") {
              const body = (await req.json()) as {
                queryName?: string;
                customQuery?: string;
                limit?: number;
              };
              const custom = body.customQuery?.trim();
              const presets = this.analytics.getAvailableQueries();
              const matchedPreset = body.queryName
                ? presets.find((q) => q.name === body.queryName)
                : undefined;
              const result =
                custom && (!matchedPreset || custom !== matchedPreset.snippet.trim())
                  ? await this.analytics.runAdhocQuery(custom, { limit: body.limit })
                  : await this.analytics.runNamedQuery(body.queryName ?? "key_bottlenecks");
              return this.json(result);
            }

            if (path === "/api/agent/health" && req.method === "GET") {
              const rawProvider = url.searchParams.get("provider")?.trim();
              const provider =
                rawProvider === "ollama" || rawProvider === "lmstudio" || rawProvider === "custom"
                  ? (rawProvider as LlmProviderId)
                  : undefined;
              const baseUrl = url.searchParams.get("baseUrl")?.trim() || undefined;
              const model = url.searchParams.get("model")?.trim() || undefined;
              const health = await this.llmClient.checkHealth({
                ...(provider ? { provider } : {}),
                ...(baseUrl ? { baseUrl } : {}),
                ...(model ? { model } : {}),
              });
              return this.json(health);
            }

            if (path === "/api/agent/query" && req.method === "POST") {
              const body = (await req.json()) as Partial<AgentQueryRequest>;
              const question = typeof body.question === "string" ? body.question.trim() : "";
              if (!question) {
                return this.json({ ok: false, error: "question is required" }, 400);
              }
              const agentReq: AgentQueryRequest = {
                question,
                ...(body.provider ? { provider: body.provider } : {}),
                ...(body.baseUrl ? { baseUrl: body.baseUrl } : {}),
                ...(body.model ? { model: body.model } : {}),
                ...(body.temperature !== undefined ? { temperature: body.temperature } : {}),
                ...(body.limit !== undefined ? { limit: body.limit } : {}),
                ...(body.stream !== undefined ? { stream: body.stream } : {}),
              };
              const wantsStream =
                agentReq.stream === true ||
                (req.headers.get("Accept") ?? "").includes("text/event-stream");

              if (wantsStream) {
                const orchestrator = this.agentOrchestrator;
                const encoder = new TextEncoder();
                const stream = new ReadableStream({
                  async start(controller) {
                    try {
                      for await (const event of orchestrator.queryStream(agentReq)) {
                        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
                      }
                    } catch (err) {
                      const message = err instanceof Error ? err.message : String(err);
                      controller.enqueue(
                        encoder.encode(`data: ${JSON.stringify({ type: "error", error: message })}\n\n`)
                      );
                    } finally {
                      controller.close();
                    }
                  },
                });
                return new Response(stream, {
                  headers: {
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-store",
                    Connection: "keep-alive",
                  },
                });
              }

              const result = await this.agentOrchestrator.query(agentReq);
              const status = result.ok ? 200 : result.guidance ? 503 : 422;
              return this.json(result, status);
            }

            if (path === "/api/drill/weakness" && req.method === "GET") {
              const profile = await this.analytics.getWeaknessProfile();
              return this.json(this.buildWeaknessDrill(profile));
            }

            if (path === "/api/drill/custom" && req.method === "POST") {
              const body = (await req.json()) as Partial<CustomDrillRequest>;
              const reqKeys = Array.isArray(body.keys)
                ? body.keys.filter((k): k is string => typeof k === "string" && k.trim().length > 0).slice(0, 8)
                : [];
              const reqBigrams = Array.isArray(body.bigrams)
                ? body.bigrams.filter((b): b is string => typeof b === "string" && b.trim().length >= 2).slice(0, 8)
                : [];

              const baseProfile = await this.analytics.getWeaknessProfile();
              if (reqKeys.length === 0 && reqBigrams.length === 0) {
                return this.json(this.buildWeaknessDrill(baseProfile));
              }

              const targetByKey = new Map(
                baseProfile.targets.filter((t) => t.kind === "key").map((t) => [t.target, t])
              );
              const targetByBigram = new Map(
                baseProfile.targets.filter((t) => t.kind === "bigram").map((t) => [t.target, t])
              );
              const targets: WeaknessTargetBaseline[] = [];

              for (const k of reqKeys) {
                const existing = targetByKey.get(k);
                targets.push(
                  existing ?? {
                    kind: "key",
                    target: k,
                    label: k === " " ? "Space" : k,
                    baselineMedianMs: 250,
                    baselineErrorRate: 0.1,
                    sampleCount: 0,
                    reason: body.label ?? "分析エージェント提案",
                  }
                );
              }
              for (const bg of reqBigrams) {
                const existing = targetByBigram.get(bg);
                targets.push(
                  existing ?? {
                    kind: "bigram",
                    target: bg,
                    label: `${bg[0]}→${bg[1]}`,
                    baselineMedianMs: 280,
                    baselineErrorRate: 0.1,
                    sampleCount: 0,
                    reason: body.label ?? "分析エージェント提案",
                  }
                );
              }

              return this.json(
                this.buildWeaknessDrill({
                  targets,
                  errorClasses: baseProfile.errorClasses,
                  weakKeys: reqKeys.length > 0 ? reqKeys : baseProfile.weakKeys,
                })
              );
            }

            if (path === "/api/layout" && req.method === "GET") {
              const layoutId = url.searchParams.get("layoutId") ?? this.appConfig.defaults.layoutId;
              return this.json(this.database.getLayout(layoutId));
            }

            if (path === "/api/layout" && req.method === "PUT") {
              const payload = (await req.json()) as KeyboardLayout;
              if (!payload.id || !payload.name || !Array.isArray(payload.keys)) {
                return this.json({ error: "Invalid layout JSON" }, 400);
              }
              this.database.saveLayout(payload);
              return this.json({ saved: true, count: payload.keys.length });
            }

            if (path === "/api/ml/status" && req.method === "GET") {
              const { modelPath, manifestPath } = this.getMlArtifactPaths();
              const available = existsSync(modelPath) && existsSync(manifestPath);
              let manifestSummary: Record<string, unknown> | undefined;
              if (available) {
                try {
                  const parsed = JSON.parse(readFileSync(manifestPath, "utf-8")) as Record<string, unknown>;
                  const benchmark = parsed.benchmark as
                    | {
                        split?: { train_samples?: number };
                        sample_counts?: { train?: number };
                        models?: Record<string, { pr_auc?: number | null; roc_auc?: number | null; ece?: number | null }>;
                      }
                    | undefined;
                  const baseline = parsed.baseline as
                    | { global_stats?: { sample_count?: number } }
                    | undefined;
                  const selectedName =
                    typeof parsed.selected_model === "string" ? parsed.selected_model : undefined;
                  const selectedMetrics = selectedName ? benchmark?.models?.[selectedName] : undefined;
                  const trainSamples =
                    benchmark?.split?.train_samples ?? benchmark?.sample_counts?.train;

                  manifestSummary = {
                    schema_version: parsed.schema_version,
                    model_version: parsed.model_version,
                    model_arch: parsed.model_arch,
                    selected_model: parsed.selected_model,
                    model_size_bytes: parsed.model_size_bytes,
                    created_at: parsed.created_at,
                    ...(trainSamples !== undefined ? { train_samples: trainSamples } : {}),
                    ...(baseline?.global_stats?.sample_count !== undefined
                      ? { global_samples: baseline.global_stats.sample_count }
                      : {}),
                    ...(selectedMetrics?.pr_auc !== undefined ? { pr_auc: selectedMetrics.pr_auc } : {}),
                    ...(selectedMetrics?.roc_auc !== undefined ? { roc_auc: selectedMetrics.roc_auc } : {}),
                    ...(selectedMetrics?.ece !== undefined ? { ece: selectedMetrics.ece } : {}),
                  };
                } catch {
                  // Ignore malformed manifest summary fields.
                }
              }
              return this.json({
                available,
                modelUrl: "/ml/model/model.onnx",
                manifestUrl: "/ml/model/model-manifest.json",
                wasmPaths: "/ml/wasm/",
                ...(manifestSummary ? { manifestSummary } : {}),
              });
            }

            if (path === "/ml-worker.js" && req.method === "GET") {
              const js = await this.getMlWorkerJs();
              return new Response(js, {
                headers: {
                  "Content-Type": "application/javascript; charset=utf-8",
                  "Cache-Control": "no-store",
                },
              });
            }

            if (path.startsWith("/ml/wasm/") && req.method === "GET") {
              const rawName = path.slice("/ml/wasm/".length);
              let decodedName = rawName;
              try {
                decodedName = decodeURIComponent(rawName);
              } catch {
                return this.json({ error: "Invalid WASM asset path" }, 400);
              }
              if (
                !decodedName ||
                decodedName !== basename(decodedName) ||
                !/^[a-zA-Z0-9._-]+\.(wasm|mjs|js)$/.test(decodedName)
              ) {
                return this.json({ error: "Invalid WASM asset path" }, 400);
              }
              const wasmDir =
                this.paths.clientMode === "static"
                  ? join(this.paths.clientDir, "ml-wasm")
                  : join(this.paths.resourcesDir, "node_modules", "onnxruntime-web", "dist");
              const filePath = join(wasmDir, decodedName);
              if (!existsSync(filePath)) {
                return this.json({ error: "WASM asset not found" }, 404);
              }
              const contentType = decodedName.endsWith(".wasm")
                ? "application/wasm"
                : "application/javascript; charset=utf-8";
              return new Response(Bun.file(filePath), {
                headers: {
                  "Content-Type": contentType,
                  "Cache-Control": "no-store",
                },
              });
            }

            if (path.startsWith("/ml/model/") && req.method === "GET") {
              const rawName = path.slice("/ml/model/".length);
              if (rawName !== "model.onnx" && rawName !== "model-manifest.json") {
                return this.json({ error: "ML artifact not found" }, 404);
              }
              const { modelPath, manifestPath } = this.getMlArtifactPaths();
              const targetPath = rawName === "model.onnx" ? modelPath : manifestPath;
              if (!existsSync(targetPath)) {
                return this.json({ available: false, error: "ML model artifact not found" }, 404);
              }
              const contentType =
                rawName === "model.onnx"
                  ? "application/octet-stream"
                  : "application/json; charset=utf-8";
              return new Response(Bun.file(targetPath), {
                headers: {
                  "Content-Type": contentType,
                  "Cache-Control": "no-store",
                },
              });
            }

            if (path === "/app.js") {
              const js = await this.getClientJs();
              return new Response(js, {
                headers: {
                  "Content-Type": "application/javascript; charset=utf-8",
                  "Cache-Control": "no-store",
                },
              });
            }

            if (path === "/styles.css") {
              const css = readFileSync(join(this.paths.clientDir, "styles.css"), "utf-8");
              return new Response(css, {
                headers: {
                  "Content-Type": "text/css; charset=utf-8",
                  "Cache-Control": "no-store",
                },
              });
            }

            if (path === "/" || path === "/index.html") {
              const html = readFileSync(join(this.paths.clientDir, "index.html"), "utf-8");
              return new Response(html, {
                headers: {
                  "Content-Type": "text/html; charset=utf-8",
                  "Cache-Control": "no-store",
                },
              });
            }

            return new Response("Not Found", { status: 404 });
          } catch (err) {
            return this.json({ error: String(err) }, 500);
          }
        },
      });

    let server: ReturnType<typeof Bun.serve>;
    try {
      server = createServer(preferredPort);
    } catch (err) {
      if (allowFallbackPort && isAddressInUseError(err)) {
        server = createServer(0);
      } else {
        throw err;
      }
    }

    this.httpServer = server;
    const boundPort = server.port ?? preferredPort;
    const host = this.paths.mode === "app" ? "127.0.0.1" : "localhost";
    const baseUrl = `http://${host}:${boundPort}`;

    process.on("SIGINT", () => {
      void this.shutdown(0);
    });
    process.on("SIGTERM", () => {
      void this.shutdown(0);
    });

    appendLog(this.paths.logPath, "info", `Typing Summary (${this.paths.mode}) running at ${baseUrl}`);
    if (this.paths.autoOpenBrowser) {
      openBrowser(baseUrl);
    }
  }
}

async function main(): Promise<void> {
  const devRootDir = resolve(import.meta.dir, "..", "..");
  const paths = resolveRuntimePaths(devRootDir);
  const explicitPort = Bun.env.PORT ? Number(Bun.env.PORT) : undefined;
  const preferredPort =
    explicitPort !== undefined && Number.isFinite(explicitPort) ? explicitPort : 3000;

  const watchParentStdin = Bun.env.TYPING_SUMMARY_WATCH_STDIN === "1";

  if (paths.mode === "app" && !watchParentStdin && (await probeRunningApp(preferredPort))) {
    const existingUrl = `http://127.0.0.1:${preferredPort}`;
    appendLog(paths.logPath, "info", `Existing instance detected at ${existingUrl}`);
    if (paths.autoOpenBrowser) {
      openBrowser(existingUrl);
    }
    return;
  }

  try {
    const server = new TypingServer(paths);
    await server.start(preferredPort, explicitPort === undefined);
    if (watchParentStdin) {
      let triggered = false;
      const onParentGone = () => {
        if (triggered) return;
        triggered = true;
        appendLog(paths.logPath, "info", "Parent stdin closed; shutting down sidecar");
        void server.shutdown(0);
      };
      process.stdin.resume();
      process.stdin.once("end", onParentGone);
      process.stdin.once("close", onParentGone);
    }
  } catch (err) {
    const detail = err instanceof Error ? err.stack ?? err.message : String(err);
    appendLog(paths.logPath, "error", `Fatal startup error: ${detail}`);
    process.exit(1);
  }
}

if (import.meta.main) {
  await main();
}
