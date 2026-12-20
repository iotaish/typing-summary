import type {
  KeyMappingEntry,
  KeystrokeRecord,
  MlLatencyStats,
  MlModelManifest,
  MlNextKeyHint,
  MlPrediction,
  MlPredictorStatus,
  MlStrokeInput,
  MlWorkerRequest,
  MlWorkerResponse,
} from "../../shared/types.ts";
import { FatigueScoreTracker, MlFeatureExtractor } from "./feature-extractor.ts";

export class LatencyRecorder {
  private readonly maxSamples: number;
  private readonly samples: number[] = [];

  constructor(maxSamples = 500) {
    this.maxSamples = maxSamples;
  }

  public record(ms: number): void {
    if (!Number.isFinite(ms) || ms < 0) return;
    this.samples.push(ms);
    if (this.samples.length > this.maxSamples) {
      this.samples.shift();
    }
  }

  public reset(): void {
    this.samples.length = 0;
  }

  public getStats(): MlLatencyStats {
    if (this.samples.length === 0) {
      return { count: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0 };
    }
    const sorted = [...this.samples].sort((a, b) => a - b);
    const pick = (q: number) => {
      const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1));
      return Math.round(sorted[idx]! * 1000) / 1000;
    };
    return {
      count: sorted.length,
      p50Ms: pick(0.5),
      p95Ms: pick(0.95),
      p99Ms: pick(0.99),
      maxMs: Math.round(sorted[sorted.length - 1]! * 1000) / 1000,
    };
  }
}

export interface MlWorkerLike {
  onmessage: ((event: MessageEvent<MlWorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  postMessage(message: MlWorkerRequest, transfer?: Transferable[]): void;
  terminate(): void;
}

export type MlFetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export interface TypingRiskPredictorOptions {
  manifestUrl?: string;
  modelUrl?: string;
  workerUrl?: string;
  wasmPaths?: string;
  fetchImpl?: MlFetchLike;
  workerFactory?: (url: string) => MlWorkerLike;
  onPrediction?: (prediction: MlPrediction) => void;
}

interface PendingPrediction {
  slipProb: number;
  predLogIki: number;
  tempoDrift: number;
  dwellDrift: number;
}

function isKeystrokeRecord(stroke: KeystrokeRecord | MlStrokeInput): stroke is KeystrokeRecord {
  return "seqNo" in stroke;
}

/**
 * Loosely coupled browser client API for non-blocking Web Worker ONNX risk inference.
 * Degrades cleanly to `status === "unavailable"` when model artifacts are absent.
 */
export class TypingRiskPredictor {
  private readonly manifestUrl: string;
  private readonly modelUrl: string;
  private readonly workerUrl: string;
  private readonly wasmPaths: string;
  private readonly fetchImpl: MlFetchLike;
  private readonly workerFactory: (url: string) => MlWorkerLike;
  private readonly onPrediction?: (prediction: MlPrediction) => void;

  private status: MlPredictorStatus = "idle";
  private manifest: MlModelManifest | null = null;
  private extractor: MlFeatureExtractor | null = null;
  private fatigueTracker: FatigueScoreTracker | null = null;
  private worker: MlWorkerLike | null = null;
  private layoutLookup = new Map<string, KeyMappingEntry>();
  private latency = new LatencyRecorder();
  private history: MlPrediction[] = [];
  private pendingForFatigue: PendingPrediction | null = null;
  private lastError: string | null = null;

  private nextRequestId = 1;
  private pendingRequests = new Map<
    number,
    {
      resolve: (msg: MlWorkerResponse) => void;
      reject: (err: Error) => void;
    }
  >();
  private activePredictId = 0;

  constructor(options: TypingRiskPredictorOptions = {}) {
    this.manifestUrl = options.manifestUrl ?? "/ml/model/model-manifest.json";
    this.modelUrl = options.modelUrl ?? "/ml/model/model.onnx";
    this.workerUrl = options.workerUrl ?? "/ml-worker.js";
    this.wasmPaths = options.wasmPaths ?? "/ml/wasm/";
    this.fetchImpl = options.fetchImpl ?? ((input, init) => fetch(input, init));
    this.workerFactory =
      options.workerFactory ?? ((url) => new Worker(url, { type: "module" }) as unknown as MlWorkerLike);
    this.onPrediction = options.onPrediction;
  }

  public getStatus(): MlPredictorStatus {
    return this.status;
  }

  public getManifest(): MlModelManifest | null {
    return this.manifest;
  }

  public getLastError(): string | null {
    return this.lastError;
  }

  public getLatencyStats(): MlLatencyStats {
    return this.latency.getStats();
  }

  public getHistory(): MlPrediction[] {
    return [...this.history];
  }

  public setLayoutKeys(keys: KeyMappingEntry[]): void {
    const map = new Map<string, KeyMappingEntry>();
    for (const entry of keys) {
      map.set(entry.key, entry);
      map.set(entry.key.toLowerCase(), entry);
    }
    this.layoutLookup = map;
  }

  public resetSession(): void {
    this.extractor?.reset();
    this.fatigueTracker?.reset();
    this.history = [];
    this.pendingForFatigue = null;
    this.activePredictId = 0;
  }

  private rejectAllPending(reason: string): void {
    for (const [, entry] of this.pendingRequests) {
      entry.reject(new Error(reason));
    }
    this.pendingRequests.clear();
  }

  private sendRequest(msg: MlWorkerRequest, transfer?: Transferable[]): Promise<MlWorkerResponse> {
    if (!this.worker) {
      return Promise.reject(new Error("Inference worker is not available"));
    }
    return new Promise((resolve, reject) => {
      this.pendingRequests.set(msg.id, { resolve, reject });
      if (transfer && transfer.length > 0) {
        this.worker!.postMessage(msg, transfer);
      } else {
        this.worker!.postMessage(msg);
      }
    });
  }

  public async init(): Promise<MlPredictorStatus> {
    if (this.status === "ready") return this.status;
    this.status = "loading";
    this.lastError = null;

    try {
      const manifestRes = await this.fetchImpl(this.manifestUrl);
      if (manifestRes.status === 404) {
        this.status = "unavailable";
        return this.status;
      }
      if (!manifestRes.ok) {
        this.lastError = `Failed to load ML manifest (${manifestRes.status})`;
        this.status = "error";
        return this.status;
      }
      const payload = (await manifestRes.json()) as Partial<MlModelManifest> & { available?: boolean };
      if (payload.available === false || !payload.tensors || !payload.scope || !payload.baseline) {
        this.status = "unavailable";
        return this.status;
      }

      const manifest = payload as MlModelManifest;
      const worker = this.workerFactory(this.workerUrl);
      worker.onmessage = (event: MessageEvent<MlWorkerResponse>) => {
        const msg = event.data;
        const entry = this.pendingRequests.get(msg.id);
        if (!entry) return;
        this.pendingRequests.delete(msg.id);
        if (msg.type === "error") {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      };
      worker.onerror = (event: ErrorEvent) => {
        this.lastError = event.message || "Inference worker runtime error";
        this.status = "error";
        this.rejectAllPending(this.lastError);
      };

      this.worker = worker;
      const initId = this.nextRequestId++;
      await this.sendRequest({
        type: "init",
        id: initId,
        modelUrl: this.modelUrl,
        wasmPaths: this.wasmPaths,
        temperature: manifest.calibration?.temperature ?? 1.0,
        windowSize: manifest.scope.window_size,
        numChannels: manifest.tensors.seq_features.channels.length,
        numNextFeatures: manifest.tensors.next_key_features.features.length,
      });

      this.manifest = manifest;
      this.extractor = new MlFeatureExtractor(manifest);
      this.fatigueTracker = new FatigueScoreTracker(manifest.tensors.fatigue_score);
      this.status = "ready";
      return this.status;
    } catch (err) {
      this.dispose();
      this.lastError = err instanceof Error ? err.message : String(err);
      this.status = "error";
      return this.status;
    }
  }

  public async onKeystroke(
    stroke: KeystrokeRecord | MlStrokeInput,
    nextExpectedKey: string | MlNextKeyHint | null
  ): Promise<MlPrediction | null> {
    if (this.status !== "ready" || !this.extractor || !this.fatigueTracker || !this.manifest) {
      return null;
    }
    if (nextExpectedKey === null) {
      return null;
    }

    const mlStroke: MlStrokeInput = isKeystrokeRecord(stroke)
      ? {
          expectedKey: stroke.expectedKey,
          actualKey: stroke.actualKey,
          isCorrect: stroke.isCorrect,
          prevKey: stroke.prevKey,
          ikiMs: stroke.ikiMs,
          dwellMs: stroke.dwellMs ?? null,
          flightMs: stroke.flightMs ?? null,
          shiftKey: stroke.shiftKey,
        }
      : stroke;

    const pushed = this.extractor.pushStroke(mlStroke, this.layoutLookup);

    // Advance EMA causally using the previous step's prediction and the now-observed iki_z.
    if (this.pendingForFatigue !== null) {
      this.fatigueTracker.step({
        slipProb: this.pendingForFatigue.slipProb,
        actualLogIki: pushed.ikiZ,
        predLogIki: this.pendingForFatigue.predLogIki,
        tempoDrift: this.pendingForFatigue.tempoDrift,
        dwellDrift: this.pendingForFatigue.dwellDrift,
      });
      this.pendingForFatigue = null;
    }

    const nextHint: MlNextKeyHint =
      typeof nextExpectedKey === "string" ? { expectedKey: nextExpectedKey } : nextExpectedKey;
    const tensors = this.extractor.buildTensors(nextHint, this.layoutLookup);

    const requestId = this.nextRequestId++;
    this.activePredictId = requestId;

    try {
      const response = await this.sendRequest(
        {
          type: "predict",
          id: requestId,
          seqFeatures: tensors.seqFeatures,
          nextKeyFeatures: tensors.nextKeyFeatures,
          windowSize: this.manifest.scope.window_size,
          numChannels: this.manifest.tensors.seq_features.channels.length,
          numNextFeatures: this.manifest.tensors.next_key_features.features.length,
        },
        [tensors.seqFeatures.buffer, tensors.nextKeyFeatures.buffer]
      );

      if (response.type !== "prediction") {
        return null;
      }

      this.latency.record(response.inferenceMs);

      // Coalesce stale in-flight predictions when typing outpaces inference.
      if (requestId !== this.activePredictId) {
        return null;
      }

      const fatigueScore = this.fatigueTracker.preview({
        slipProb: response.slipProb,
        actualLogIki: tensors.currentIkiZ,
        predLogIki: response.nextLogIkiPred,
        tempoDrift: tensors.tempoDrift,
        dwellDrift: tensors.dwellDrift,
      });

      this.pendingForFatigue = {
        slipProb: response.slipProb,
        predLogIki: response.nextLogIkiPred,
        tempoDrift: tensors.tempoDrift,
        dwellDrift: tensors.dwellDrift,
      };

      const prediction: MlPrediction = {
        stepIndex: tensors.stepIndex,
        nextExpectedKey: nextHint.expectedKey,
        slipLogit: response.slipLogit,
        slipProb: response.slipProb,
        nextLogIkiPred: response.nextLogIkiPred,
        fatigueScore,
        tempoDrift: tensors.tempoDrift,
        dwellDrift: tensors.dwellDrift,
        inferenceMs: response.inferenceMs,
        timestampMs: Date.now(),
      };
      this.history.push(prediction);
      this.onPrediction?.(prediction);
      return prediction;
    } catch {
      return null;
    }
  }

  public dispose(): void {
    this.rejectAllPending("TypingRiskPredictor disposed");
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // Ignore termination failures.
      }
      this.worker = null;
    }
    this.extractor = null;
    this.fatigueTracker = null;
    this.manifest = null;
    this.pendingForFatigue = null;
    this.activePredictId = 0;
    if (this.status === "ready" || this.status === "loading") {
      this.status = "idle";
    }
  }
}
