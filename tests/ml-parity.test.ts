import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import * as ort from "onnxruntime-web/wasm";
import {
  FatigueScoreTracker,
  MlFeatureExtractor,
  calibratedSlipProb,
} from "../src/client/ml/feature-extractor.ts";
import {
  LatencyRecorder,
  TypingRiskPredictor,
  type MlWorkerLike,
} from "../src/client/ml/predictor.ts";
import { resolveRuntimePaths } from "../src/server/paths.ts";
import { TypingServer } from "../src/server/server.ts";
import type {
  MlModelManifest,
  MlStrokeInput,
  MlWorkerRequest,
  MlWorkerResponse,
} from "../src/shared/types.ts";

interface GoldenExpected {
  slip_logit: number;
  slip_prob: number;
  next_log_iki_pred: number;
  fatigue_score: number;
}

interface GoldenVector {
  id: string;
  session_id: number;
  step_index: number;
  total_strokes: number;
  elapsed_ms: number;
  raw_window: MlStrokeInput[];
  next_stroke: MlStrokeInput;
  seq_features: number[][];
  next_key_features: number[];
  expected: GoldenExpected;
}

interface GoldenStreamingStep {
  step_index: number;
  elapsed_ms: number;
  actual_next_log_iki: number;
  next_key_features: number[];
  expected: GoldenExpected;
}

interface GoldenPayload {
  schema_version: string;
  model_version: string;
  model_arch: string;
  temperature: number;
  atol: number;
  vectors: GoldenVector[];
  streaming_session?: {
    session_id: number;
    strokes: MlStrokeInput[];
    steps: GoldenStreamingStep[];
  };
}

const REPO_ROOT = resolve(import.meta.dir, "..");
const FIXTURE_DIR = join(REPO_ROOT, "tests", "fixtures", "ml");
const WASM_DIST_DIR = join(REPO_ROOT, "node_modules", "onnxruntime-web", "dist") + "/";

function flatten2d(rows: number[][]): Float32Array {
  const numRows = rows.length;
  const numCols = rows[0]?.length ?? 0;
  const out = new Float32Array(numRows * numCols);
  for (let r = 0; r < numRows; r++) {
    const row = rows[r]!;
    for (let c = 0; c < numCols; c++) {
      out[r * numCols + c] = row[c]!;
    }
  }
  return out;
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): { maxDiff: number; index: number } {
  let maxDiff = 0;
  let index = -1;
  for (let i = 0; i < a.length; i++) {
    const diff = Math.abs(a[i]! - b[i]!);
    if (diff > maxDiff) {
      maxDiff = diff;
      index = i;
    }
  }
  return { maxDiff, index };
}

describe("ONNX Runtime Web (WASM) cross-language parity", () => {
  let manifest: MlModelManifest;
  let golden: GoldenPayload;
  let session: ort.InferenceSession;
  let atol = 1e-5;

  beforeAll(async () => {
    manifest = JSON.parse(readFileSync(join(FIXTURE_DIR, "model-manifest.json"), "utf-8")) as MlModelManifest;
    golden = JSON.parse(readFileSync(join(FIXTURE_DIR, "golden-vectors.json"), "utf-8")) as GoldenPayload;
    atol = golden.atol;

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = WASM_DIST_DIR;

    const modelBytes = new Uint8Array(readFileSync(join(FIXTURE_DIR, "model.onnx")));
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  });

  afterAll(async () => {
    await session.release();
  });

  test("Test A: all golden vectors match PyTorch outputs via ONNX WASM", async () => {
    expect(golden.vectors.length).toBeGreaterThan(0);
    const channels = manifest.tensors.seq_features.channels.length;
    const windowSize = manifest.scope.window_size;
    const nextDim = manifest.tensors.next_key_features.features.length;

    for (const vec of golden.vectors) {
      const seq = flatten2d(vec.seq_features);
      const nxt = Float32Array.from(vec.next_key_features);
      const outputs = await session.run({
        seq_features: new ort.Tensor("float32", seq, [1, channels, windowSize]),
        next_key_features: new ort.Tensor("float32", nxt, [1, nextDim]),
      });
      const slipLogit = Number((outputs["slip_logit"]!.data as Float32Array)[0]);
      const nextLogIkiPred = Number((outputs["next_log_iki_pred"]!.data as Float32Array)[0]);
      const slipProb = calibratedSlipProb(slipLogit, golden.temperature);

      expect(Math.abs(slipLogit - vec.expected.slip_logit)).toBeLessThanOrEqual(atol);
      expect(Math.abs(slipProb - vec.expected.slip_prob)).toBeLessThanOrEqual(atol);
      expect(Math.abs(nextLogIkiPred - vec.expected.next_log_iki_pred)).toBeLessThanOrEqual(atol);
    }
  });

  test("Test B: early vectors (step_index < window_size) match TS FeatureExtractor + ONNX WASM", async () => {
    const windowSize = manifest.scope.window_size;
    const earlyVectors = golden.vectors.filter((v) => v.step_index < windowSize);
    expect(earlyVectors.length).toBeGreaterThan(0);

    const channels = manifest.tensors.seq_features.channels.length;
    const nextDim = manifest.tensors.next_key_features.features.length;

    for (const vec of earlyVectors) {
      const extractor = new MlFeatureExtractor(manifest);
      for (const stroke of vec.raw_window) {
        extractor.pushStroke(stroke);
      }
      const tensors = extractor.buildTensors({
        expectedKey: vec.next_stroke.expectedKey,
        hand: vec.next_stroke.hand,
        finger: vec.next_stroke.finger,
        rowName: vec.next_stroke.rowName,
        needsShift: vec.next_stroke.needsShift,
      });

      const pySeq = flatten2d(vec.seq_features);
      const seqDiff = maxAbsDiff(tensors.seqFeatures, pySeq);
      expect(seqDiff.maxDiff).toBeLessThanOrEqual(atol);

      const nextDiff = maxAbsDiff(tensors.nextKeyFeatures, vec.next_key_features);
      expect(nextDiff.maxDiff).toBeLessThanOrEqual(atol);

      const outputs = await session.run({
        seq_features: new ort.Tensor("float32", tensors.seqFeatures, [1, channels, windowSize]),
        next_key_features: new ort.Tensor("float32", tensors.nextKeyFeatures, [1, nextDim]),
      });
      const slipLogit = Number((outputs["slip_logit"]!.data as Float32Array)[0]);
      const nextLogIkiPred = Number((outputs["next_log_iki_pred"]!.data as Float32Array)[0]);
      const slipProb = calibratedSlipProb(slipLogit, golden.temperature);

      expect(Math.abs(slipLogit - vec.expected.slip_logit)).toBeLessThanOrEqual(atol);
      expect(Math.abs(slipProb - vec.expected.slip_prob)).toBeLessThanOrEqual(atol);
      expect(Math.abs(nextLogIkiPred - vec.expected.next_log_iki_pred)).toBeLessThanOrEqual(atol);
    }
  });

  test("Test C: full streaming session crossing window_size matches Python features, ONNX, and EMA fatigue", async () => {
    const stream = golden.streaming_session;
    expect(stream).toBeDefined();
    expect(stream!.strokes.length).toBeGreaterThan(manifest.scope.window_size);

    const channels = manifest.tensors.seq_features.channels.length;
    const windowSize = manifest.scope.window_size;
    const nextDim = manifest.tensors.next_key_features.features.length;

    const extractor = new MlFeatureExtractor(manifest);
    const fatigue = new FatigueScoreTracker(manifest.tensors.fatigue_score);

    for (const step of stream!.steps) {
      const t = step.step_index;
      const stroke = stream!.strokes[t]!;
      const nextStroke = stream!.strokes[t + 1]!;
      const tensors = extractor.pushAndBuild(stroke, {
        expectedKey: nextStroke.expectedKey,
        hand: nextStroke.hand,
        finger: nextStroke.finger,
        rowName: nextStroke.rowName,
        needsShift: nextStroke.needsShift,
      });

      const nextDiff = maxAbsDiff(tensors.nextKeyFeatures, step.next_key_features);
      expect(nextDiff.maxDiff).toBeLessThanOrEqual(atol);

      const outputs = await session.run({
        seq_features: new ort.Tensor("float32", tensors.seqFeatures, [1, channels, windowSize]),
        next_key_features: new ort.Tensor("float32", tensors.nextKeyFeatures, [1, nextDim]),
      });
      const slipLogit = Number((outputs["slip_logit"]!.data as Float32Array)[0]);
      const nextLogIkiPred = Number((outputs["next_log_iki_pred"]!.data as Float32Array)[0]);
      const slipProb = calibratedSlipProb(slipLogit, golden.temperature);
      const fatigueScore = fatigue.step({
        slipProb,
        actualLogIki: step.actual_next_log_iki,
        predLogIki: nextLogIkiPred,
        tempoDrift: tensors.tempoDrift,
        dwellDrift: tensors.dwellDrift,
      });

      expect(Math.abs(slipLogit - step.expected.slip_logit)).toBeLessThanOrEqual(atol);
      expect(Math.abs(slipProb - step.expected.slip_prob)).toBeLessThanOrEqual(atol);
      expect(Math.abs(nextLogIkiPred - step.expected.next_log_iki_pred)).toBeLessThanOrEqual(atol);
      expect(Math.abs(fatigueScore - step.expected.fatigue_score)).toBeLessThanOrEqual(atol);
    }
  });

  test("single-stroke WASM inference latency stays below 5ms p99 after warmup", async () => {
    const channels = manifest.tensors.seq_features.channels.length;
    const windowSize = manifest.scope.window_size;
    const nextDim = manifest.tensors.next_key_features.features.length;
    const seq = flatten2d(golden.vectors[0]!.seq_features);
    const nxt = Float32Array.from(golden.vectors[0]!.next_key_features);

    for (let i = 0; i < 10; i++) {
      await session.run({
        seq_features: new ort.Tensor("float32", seq, [1, channels, windowSize]),
        next_key_features: new ort.Tensor("float32", nxt, [1, nextDim]),
      });
    }

    const recorder = new LatencyRecorder();
    for (let i = 0; i < 50; i++) {
      const t0 = performance.now();
      await session.run({
        seq_features: new ort.Tensor("float32", seq, [1, channels, windowSize]),
        next_key_features: new ort.Tensor("float32", nxt, [1, nextDim]),
      });
      recorder.record(performance.now() - t0);
    }

    const stats = recorder.getStats();
    console.log(
      `[ml-parity] WASM latency (n=${stats.count}): p50=${stats.p50Ms}ms p95=${stats.p95Ms}ms p99=${stats.p99Ms}ms max=${stats.maxMs}ms`
    );
    expect(stats.p99Ms).toBeLessThan(5);
  });
});

describe("TypingRiskPredictor lifecycle", () => {
  test("degrades gracefully to unavailable when manifest returns 404", async () => {
    const predictor = new TypingRiskPredictor({
      fetchImpl: async () => new Response(JSON.stringify({ available: false }), { status: 404 }),
    });

    const status = await predictor.init();
    expect(status).toBe("unavailable");
    expect(predictor.getStatus()).toBe("unavailable");

    const pred = await predictor.onKeystroke(
      {
        sentenceIndex: 0,
        seqNo: 0,
        expectedKey: "a",
        actualKey: "a",
        isCorrect: true,
        prevKey: null,
        ikiMs: 0,
        keyCategory: "alpha",
        quartile: 1,
        kanaContext: "あ",
      },
      "k"
    );
    expect(pred).toBeNull();
  });

  test("runs init -> onKeystroke -> latency stats -> resetSession -> dispose with mock worker", async () => {
    const manifest = JSON.parse(readFileSync(join(FIXTURE_DIR, "model-manifest.json"), "utf-8")) as MlModelManifest;
    let terminated = false;

    const mockWorker: MlWorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(message: MlWorkerRequest) {
        queueMicrotask(() => {
          const reply = (res: MlWorkerResponse) => {
            mockWorker.onmessage?.({ data: res } as MessageEvent<MlWorkerResponse>);
          };
          if (message.type === "init") {
            reply({ type: "ready", id: message.id });
          } else if (message.type === "predict") {
            reply({
              type: "prediction",
              id: message.id,
              slipLogit: -0.4,
              slipProb: 0.4013,
              nextLogIkiPred: 0.12,
              inferenceMs: 0.42,
            });
          } else if (message.type === "dispose") {
            reply({ type: "disposed", id: message.id });
          }
        });
      },
      terminate() {
        terminated = true;
      },
    };

    const predictor = new TypingRiskPredictor({
      fetchImpl: async () => new Response(JSON.stringify(manifest), { status: 200 }),
      workerFactory: () => mockWorker,
    });

    expect(await predictor.init()).toBe("ready");
    predictor.setLayoutKeys([
      { key: "a", hand: "left", finger: "pinky", row: "home", col: 1 },
      { key: "k", hand: "right", finger: "middle", row: "home", col: 8 },
    ]);

    const p1 = await predictor.onKeystroke(
      {
        sentenceIndex: 0,
        seqNo: 0,
        expectedKey: "a",
        actualKey: "a",
        isCorrect: true,
        prevKey: null,
        ikiMs: 0,
        dwellMs: 80,
        flightMs: null,
        keyCategory: "alpha",
        quartile: 1,
        kanaContext: "あ",
      },
      "k"
    );
    expect(p1).not.toBeNull();
    expect(p1!.nextExpectedKey).toBe("k");
    expect(p1!.inferenceMs).toBeCloseTo(0.42, 4);
    expect(predictor.getLatencyStats().count).toBe(1);
    expect(predictor.getHistory()).toHaveLength(1);

    predictor.resetSession();
    expect(predictor.getHistory()).toHaveLength(0);

    predictor.dispose();
    expect(terminated).toBe(true);
    expect(predictor.getStatus()).toBe("idle");
  });
});

describe("ML local static endpoints (TypingServer)", () => {
  let tempDir = "";
  let server: TypingServer;
  let baseUrl = "";

  beforeAll(async () => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-ml-http-"));
    const devPaths = resolveRuntimePaths(REPO_ROOT);
    server = new TypingServer({
      ...devPaths,
      dataDir: tempDir,
      dbPath: join(tempDir, "typing.db"),
      mlDataDir: join(tempDir, "ml"),
      autoOpenBrowser: false,
    });
    await server.start(0, false);
    const port = server.getPort();
    if (!port) throw new Error("Failed to bind ephemeral server port");
    baseUrl = `http://127.0.0.1:${port}`;
  });

  afterAll(async () => {
    await server.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("serves /ml-worker.js bundle without CDN references", async () => {
    const res = await fetch(`${baseUrl}/ml-worker.js`);
    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toContain("javascript");
    const body = await res.text();
    expect(body.length).toBeGreaterThan(1000);
    expect(body).toContain("slip_logit");
    expect(body).not.toContain("https://cdn.jsdelivr.net");
  });

  test("serves local WASM binaries and blocks path traversal", async () => {
    const wasmRes = await fetch(`${baseUrl}/ml/wasm/ort-wasm-simd-threaded.wasm`);
    expect(wasmRes.status).toBe(200);
    expect(wasmRes.headers.get("Content-Type")).toBe("application/wasm");
    const bytes = new Uint8Array(await wasmRes.arrayBuffer());
    expect(bytes.slice(0, 4)).toEqual(new Uint8Array([0x00, 0x61, 0x73, 0x6d]));

    const mjsRes = await fetch(`${baseUrl}/ml/wasm/ort-wasm-simd-threaded.mjs`);
    expect(mjsRes.status).toBe(200);
    expect(mjsRes.headers.get("Content-Type")).toContain("javascript");

    const badRes = await fetch(`${baseUrl}/ml/wasm/..%2Fpackage.json`);
    expect([400, 404]).toContain(badRes.status);
  });

  test("reports unavailable before artifacts exist and serves them after copy", async () => {
    const statusBefore = await fetch(`${baseUrl}/api/ml/status`);
    expect(statusBefore.status).toBe(200);
    const beforeJson = (await statusBefore.json()) as { available: boolean };
    expect(beforeJson.available).toBe(false);

    const missingModel = await fetch(`${baseUrl}/ml/model/model.onnx`);
    expect(missingModel.status).toBe(404);
    expect(((await missingModel.json()) as { available: boolean }).available).toBe(false);

    const mlDir = join(tempDir, "ml");
    mkdirSync(mlDir, { recursive: true });
    copyFileSync(join(FIXTURE_DIR, "model.onnx"), join(mlDir, "model.onnx"));
    copyFileSync(join(FIXTURE_DIR, "model-manifest.json"), join(mlDir, "model-manifest.json"));

    const statusAfter = await fetch(`${baseUrl}/api/ml/status`);
    expect(statusAfter.status).toBe(200);
    const afterJson = (await statusAfter.json()) as { available: boolean; manifestSummary?: { model_arch?: string } };
    expect(afterJson.available).toBe(true);
    expect(afterJson.manifestSummary?.model_arch).toBeDefined();

    const modelRes = await fetch(`${baseUrl}/ml/model/model.onnx`);
    expect(modelRes.status).toBe(200);
    expect(modelRes.headers.get("Content-Type")).toBe("application/octet-stream");
    expect((await modelRes.arrayBuffer()).byteLength).toBeGreaterThan(1000);

    const manifestRes = await fetch(`${baseUrl}/ml/model/model-manifest.json`);
    expect(manifestRes.status).toBe(200);
    expect(manifestRes.headers.get("Content-Type")).toContain("application/json");

    const blockedFile = await fetch(`${baseUrl}/ml/model/golden-vectors.json`);
    expect(blockedFile.status).toBe(404);
  });
});
