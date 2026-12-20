import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { buildStaticClient, stageBundledMlModel } from "../scripts/build-app.ts";
import {
  buildRiskTimelineModel,
  classifyFatigueLevel,
  classifyRiskLevel,
} from "../src/client/ml/ui-helpers.ts";
import { TypingServer } from "../src/server/server.ts";
import type { KeystrokeRecord, MlPrediction, MlStatusResponse } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const FIXTURE_DIR = join(REPO_ROOT, "tests", "fixtures", "ml");

function makeKeystroke(seqNo: number, expectedKey: string, isCorrect: boolean): KeystrokeRecord {
  return {
    sentenceIndex: 0,
    seqNo,
    expectedKey,
    actualKey: isCorrect ? expectedKey : "x",
    isCorrect,
    prevKey: seqNo === 0 ? null : "a",
    ikiMs: seqNo === 0 ? 0 : 180,
    dwellMs: 80,
    flightMs: seqNo === 0 ? null : 100,
    keyCategory: "alpha",
    quartile: 1,
    kanaContext: "あ",
  };
}

function makePred(stepIndex: number, slipProb: number, fatigueScore: number): MlPrediction {
  return {
    stepIndex,
    nextExpectedKey: "k",
    slipLogit: 0,
    slipProb,
    nextLogIkiPred: 0,
    fatigueScore,
    tempoDrift: 0,
    dwellDrift: 0,
    inferenceMs: 0.15,
    timestampMs: Date.now(),
  };
}

describe("ML UI helpers", () => {
  test("classifies risk and fatigue levels cleanly", () => {
    expect(classifyRiskLevel(0.1)).toBe("low");
    expect(classifyRiskLevel(0.25)).toBe("medium");
    expect(classifyRiskLevel(0.49)).toBe("medium");
    expect(classifyRiskLevel(0.5)).toBe("high");
    expect(classifyRiskLevel(Number.NaN)).toBe("low");

    expect(classifyFatigueLevel(0.2)).toBe("low");
    expect(classifyFatigueLevel(0.4)).toBe("medium");
    expect(classifyFatigueLevel(0.65)).toBe("high");
  });

  test("buildRiskTimelineModel computes pre-mistake lead-time detections within horizonK", () => {
    const strokes = [
      makeKeystroke(0, "a", true),
      makeKeystroke(1, "k", true),
      makeKeystroke(2, "u", true),
      makeKeystroke(3, "i", false), // mistake #1: preceded by high risk at step 1 (distance 2 <= 3)
      makeKeystroke(4, "n", true),
      makeKeystroke(5, "o", true),
      makeKeystroke(6, "t", true),
      makeKeystroke(7, "e", false), // mistake #2: no high risk in [4, 6]
    ];
    const preds = [
      makePred(0, 0.12, 0.2),
      makePred(1, 0.62, 0.45),
      makePred(2, 0.30, 0.48),
      makePred(3, 0.22, 0.50),
      makePred(4, 0.18, 0.52),
      makePred(5, 0.20, 0.54),
      makePred(6, 0.35, 0.55),
    ];

    const summary = buildRiskTimelineModel(strokes, preds, { highThreshold: 0.5, horizonK: 3 });
    expect(summary.points).toHaveLength(7);
    expect(summary.totalMistakes).toBe(2);
    expect(summary.flaggedBeforeMistake).toBe(1);
    expect(summary.maxSlipProb).toBeCloseTo(0.62, 5);
    expect(summary.avgFatigue).toBeGreaterThan(0.4);

    const empty = buildRiskTimelineModel(strokes, []);
    expect(empty.points).toHaveLength(0);
    expect(empty.totalMistakes).toBe(2);
    expect(empty.flaggedBeforeMistake).toBe(0);
  });
});

describe("Offline desktop bundle staging & static ML serving", () => {
  let tempRoot = "";
  let staticClientDir = "";
  let dataDir = "";
  let mlDataDir = "";
  let bundledMlDir = "";
  let server: TypingServer;
  let baseUrl = "";

  beforeAll(async () => {
    tempRoot = mkdtempSync(join(tmpdir(), "typing-summary-offline-"));
    staticClientDir = join(tempRoot, "client");
    dataDir = join(tempRoot, "data");
    mlDataDir = join(dataDir, "ml");
    bundledMlDir = join(tempRoot, "bundled-ml");

    await buildStaticClient(REPO_ROOT, staticClientDir);

    // Stage using a synthetic project root containing data/ml/ from tests/fixtures/ml
    const fakeProject = join(tempRoot, "fake-proj");
    mkdirSync(join(fakeProject, "data", "ml"), { recursive: true });
    writeFileSync(
      join(fakeProject, "data", "ml", "model.onnx"),
      readFileSync(join(FIXTURE_DIR, "model.onnx"))
    );
    writeFileSync(
      join(fakeProject, "data", "ml", "model-manifest.json"),
      readFileSync(join(FIXTURE_DIR, "model-manifest.json"))
    );
    const staged = stageBundledMlModel(fakeProject, bundledMlDir);
    expect(staged.bundled).toBe(true);

    // Verify empty data/ml returns bundled: false
    const emptyProj = join(tempRoot, "empty-proj");
    mkdirSync(emptyProj, { recursive: true });
    const emptyStaged = stageBundledMlModel(emptyProj, join(tempRoot, "empty-ml-out"));
    expect(emptyStaged.bundled).toBe(false);

    server = new TypingServer({
      mode: "app",
      clientMode: "static",
      resourcesDir: REPO_ROOT,
      clientDir: staticClientDir,
      malloyPath: join(REPO_ROOT, "src", "analytics", "typing.malloy"),
      dataDir,
      dbPath: join(dataDir, "typing.db"),
      mlDataDir,
      bundledMlDir,
      autoOpenBrowser: false,
    });
    await server.start(0, false);
    const port = server.getPort();
    if (!port) throw new Error("Failed to bind offline server port");
    baseUrl = `http://127.0.0.1:${port}`;
  });

  afterAll(async () => {
    await server.close();
    rmSync(tempRoot, { recursive: true, force: true });
  });

  test("stages static client, worker bundle, WASM runtime, and auto-syncs bundled ML model", () => {
    expect(existsSync(join(staticClientDir, "app.js"))).toBe(true);
    expect(existsSync(join(staticClientDir, "ml-worker.js"))).toBe(true);
    expect(existsSync(join(staticClientDir, "index.html"))).toBe(true);
    expect(existsSync(join(staticClientDir, "styles.css"))).toBe(true);
    expect(existsSync(join(staticClientDir, "ml-wasm", "ort-wasm-simd-threaded.wasm"))).toBe(true);
    expect(existsSync(join(staticClientDir, "ml-wasm", "ort-wasm-simd-threaded.mjs"))).toBe(true);
    expect(existsSync(join(mlDataDir, "model.onnx"))).toBe(true);
    expect(existsSync(join(mlDataDir, "model-manifest.json"))).toBe(true);
  });

  test("serves all ML assets offline in static app mode and enriches /api/ml/status", async () => {
    const appRes = await fetch(`${baseUrl}/app.js`);
    expect(appRes.status).toBe(200);
    const workerRes = await fetch(`${baseUrl}/ml-worker.js`);
    expect(workerRes.status).toBe(200);
    const workerText = await workerRes.text();
    expect(workerText).not.toContain("https://cdn.jsdelivr.net");

    const wasmRes = await fetch(`${baseUrl}/ml/wasm/ort-wasm-simd-threaded.wasm`);
    expect(wasmRes.status).toBe(200);
    expect(wasmRes.headers.get("Content-Type")).toBe("application/wasm");
    const mjsRes = await fetch(`${baseUrl}/ml/wasm/ort-wasm-simd-threaded.mjs`);
    expect(mjsRes.status).toBe(200);

    const modelRes = await fetch(`${baseUrl}/ml/model/model.onnx`);
    expect(modelRes.status).toBe(200);
    expect((await modelRes.arrayBuffer()).byteLength).toBeGreaterThan(1000);

    const statusRes = await fetch(`${baseUrl}/api/ml/status`);
    expect(statusRes.status).toBe(200);
    const status = (await statusRes.json()) as MlStatusResponse;
    expect(status.available).toBe(true);
    expect(status.manifestSummary?.model_arch).toBeDefined();
    expect(status.manifestSummary?.train_samples).toBeGreaterThan(0);
    expect(typeof status.manifestSummary?.pr_auc).toBe("number");
  });

  test("does not overwrite existing user model in mlDataDir during startup sync", async () => {
    const sentinelDir = join(tempRoot, "sentinel-data");
    const sentinelMlDir = join(sentinelDir, "ml");
    mkdirSync(sentinelMlDir, { recursive: true });
    writeFileSync(join(sentinelMlDir, "model.onnx"), "USER_MODEL_SENTINEL");

    const { syncMissingFiles } = await import("../src/server/paths.ts");
    syncMissingFiles(bundledMlDir, sentinelMlDir);

    expect(readFileSync(join(sentinelMlDir, "model.onnx"), "utf-8")).toBe("USER_MODEL_SENTINEL");
    expect(existsSync(join(sentinelMlDir, "model-manifest.json"))).toBe(true);
  });
});

describe("Frontend coding conventions guard (ML UI)", () => {
  test("styles.css contains no #id selectors and ML/view TS files do not mutate classList", () => {
    const css = readFileSync(join(REPO_ROOT, "src", "client", "styles.css"), "utf-8");
    const cssWithoutCommentsAndStrings = css
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/"(?:\\.|[^"\\])*"/g, '""')
      .replace(/'(?:\\.|[^'\\])*'/g, "''");
    const idSelectorLines = cssWithoutCommentsAndStrings
      .split(/\r?\n/)
      .filter((line) => /^\s*#[a-zA-Z_-][\w-]*[\s,{.:[]/.test(line) || /,\s*#[a-zA-Z_-]/.test(line));
    expect(idSelectorLines).toEqual([]);

    const tsFiles = [
      "src/client/typing-view.ts",
      "src/client/dashboard-view.ts",
      "src/client/ml/ui-helpers.ts",
      "src/client/ml/predictor.ts",
      "src/client/ml/feature-extractor.ts",
      "src/client/ml/inference-worker.ts",
    ];
    for (const rel of tsFiles) {
      const source = readFileSync(join(REPO_ROOT, rel), "utf-8");
      expect(source).not.toContain(".classList");
    }
  });
});
