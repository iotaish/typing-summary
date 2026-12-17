import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type {
  AppConfig,
  CalibrationConfig,
  FingerName,
  HandSide,
  KeyboardLayout,
  KeyMappingEntry,
  LayoutPresetDefinition,
  ObservedKeySample,
  PhysicalCodeSpec,
  ProblemSet,
  RomajiTable,
  SessionSubmission,
  WeaknessTargetBaseline,
} from "../shared/types.ts";
import { MalloyAnalyticsService } from "./analytics.ts";
import { TypingDatabase } from "./db.ts";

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

class TypingServer {
  private readonly rootDir: string;
  private readonly appConfig: AppConfig;
  private readonly romajiTable: RomajiTable;
  private readonly physicalCodes: Record<string, PhysicalCodeSpec>;
  private readonly presets: LayoutPresetDefinition[];
  private readonly calibration: CalibrationConfig;
  private readonly database: TypingDatabase;
  private readonly analytics: MalloyAnalyticsService;

  constructor(rootDir: string) {
    this.rootDir = rootDir;
    this.appConfig = Bun.YAML.parse(
      readFileSync(join(rootDir, "config", "app.yaml"), "utf-8")
    ) as AppConfig;
    this.romajiTable = Bun.YAML.parse(
      readFileSync(join(rootDir, "config", "romaji.yaml"), "utf-8")
    ) as RomajiTable;
    this.physicalCodes = Bun.YAML.parse(
      readFileSync(join(rootDir, "config", "physical-codes.yaml"), "utf-8")
    ) as Record<string, PhysicalCodeSpec>;
    this.presets = Bun.YAML.parse(
      readFileSync(join(rootDir, "config", "layouts", "presets.yaml"), "utf-8")
    ) as LayoutPresetDefinition[];
    this.calibration = Bun.YAML.parse(
      readFileSync(join(rootDir, "config", "calibration.yaml"), "utf-8")
    ) as CalibrationConfig;

    this.database = new TypingDatabase(join(rootDir, "data", "typing.db"));
    this.database.seedFromFiles(rootDir);

    this.analytics = new MalloyAnalyticsService(
      this.database,
      rootDir,
      this.romajiTable,
      this.appConfig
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
      entrypoints: [join(this.rootDir, "src", "client", "app.ts")],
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

  public async start(port = 3000): Promise<void> {

    const server = Bun.serve({
      port,
      fetch: async (req) => {
        const url = new URL(req.url);
        const path = url.pathname;

        try {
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

          if (path === "/api/analytics/malloy/run" && req.method === "POST") {
            const body = (await req.json()) as { queryName?: string; customQuery?: string };
            const custom = body.customQuery?.trim();
            const presets = this.analytics.getAvailableQueries();
            const matchedPreset = body.queryName
              ? presets.find((q) => q.name === body.queryName)
              : undefined;
            const result =
              custom && (!matchedPreset || custom !== matchedPreset.snippet.trim())
                ? await this.analytics.runAdhocQuery(custom)
                : await this.analytics.runNamedQuery(body.queryName ?? "key_bottlenecks");
            return this.json(result);
          }

          if (path === "/api/drill/weakness" && req.method === "GET") {
            const profile = await this.analytics.getWeaknessProfile();
            return this.json(this.buildWeaknessDrill(profile));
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

          if (path === "/app.js") {
            const js = await this.buildClient();
            return new Response(js, {
              headers: {
                "Content-Type": "application/javascript; charset=utf-8",
                "Cache-Control": "no-store",
              },
            });
          }

          if (path === "/styles.css") {
            const css = readFileSync(join(this.rootDir, "src", "client", "styles.css"), "utf-8");
            return new Response(css, {
              headers: {
                "Content-Type": "text/css; charset=utf-8",
                "Cache-Control": "no-store",
              },
            });
          }

          if (path === "/" || path === "/index.html") {
            const html = readFileSync(join(this.rootDir, "src", "client", "index.html"), "utf-8");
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

    console.log(`Typing Summary running at http://localhost:${server.port}`);
  }
}

const rootDir = resolve(import.meta.dir, "..", "..");
const port = Number(Bun.env.PORT ?? 3000);
const server = new TypingServer(rootDir);
await server.start(port);
