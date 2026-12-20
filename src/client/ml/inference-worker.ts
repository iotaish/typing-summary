import * as ort from "onnxruntime-web/wasm";
import type { MlWorkerRequest, MlWorkerResponse } from "../../shared/types.ts";
import { calibratedSlipProb } from "./feature-extractor.ts";

interface WorkerGlobalLike {
  onmessage: ((event: MessageEvent<MlWorkerRequest>) => void) | null;
  postMessage(message: MlWorkerResponse): void;
}

const workerScope = globalThis as unknown as WorkerGlobalLike;

export class OnnxInferenceEngine {
  private session: ort.InferenceSession | null = null;
  private temperature = 1.0;

  public async init(params: {
    modelUrl: string;
    wasmPaths: string;
    temperature: number;
    windowSize: number;
    numChannels: number;
    numNextFeatures: number;
  }): Promise<void> {
    if (this.session) {
      await this.dispose();
    }

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = params.wasmPaths;

    const response = await fetch(params.modelUrl);
    if (!response.ok) {
      throw new Error(`Failed to fetch ONNX model (${response.status}): ${params.modelUrl}`);
    }
    const modelBytes = new Uint8Array(await response.arrayBuffer());

    this.session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    this.temperature = params.temperature;

    // Warm up WASM JIT before the first real keystroke arrives.
    const dummySeq = new Float32Array(params.numChannels * params.windowSize);
    const dummyNext = new Float32Array(params.numNextFeatures);
    await this.predict({
      seqFeatures: dummySeq,
      nextKeyFeatures: dummyNext,
      windowSize: params.windowSize,
      numChannels: params.numChannels,
      numNextFeatures: params.numNextFeatures,
    });
  }

  public async predict(params: {
    seqFeatures: Float32Array;
    nextKeyFeatures: Float32Array;
    windowSize: number;
    numChannels: number;
    numNextFeatures: number;
  }): Promise<{
    slipLogit: number;
    slipProb: number;
    nextLogIkiPred: number;
    inferenceMs: number;
  }> {
    if (!this.session) {
      throw new Error("ONNX session is not initialized");
    }
    const t0 = performance.now();
    const seqTensor = new ort.Tensor("float32", params.seqFeatures, [
      1,
      params.numChannels,
      params.windowSize,
    ]);
    const nextTensor = new ort.Tensor("float32", params.nextKeyFeatures, [
      1,
      params.numNextFeatures,
    ]);

    const outputs = await this.session.run({
      seq_features: seqTensor,
      next_key_features: nextTensor,
    });
    const slipOut = outputs["slip_logit"];
    const ikiOut = outputs["next_log_iki_pred"];
    if (!slipOut || !ikiOut) {
      throw new Error("ONNX model outputs missing expected keys (slip_logit, next_log_iki_pred)");
    }

    const slipData = slipOut.data as Float32Array;
    const ikiData = ikiOut.data as Float32Array;
    const slipLogit = Number(slipData[0] ?? 0);
    const nextLogIkiPred = Number(ikiData[0] ?? 0);
    const slipProb = calibratedSlipProb(slipLogit, this.temperature);
    const inferenceMs = performance.now() - t0;

    return {
      slipLogit,
      slipProb,
      nextLogIkiPred,
      inferenceMs,
    };
  }

  public async dispose(): Promise<void> {
    if (this.session) {
      const current = this.session;
      this.session = null;
      await current.release();
    }
  }
}

const engine = new OnnxInferenceEngine();

workerScope.onmessage = (event: MessageEvent<MlWorkerRequest>) => {
  const msg = event.data;
  void (async () => {
    try {
      if (msg.type === "init") {
        await engine.init(msg);
        workerScope.postMessage({ type: "ready", id: msg.id });
      } else if (msg.type === "predict") {
        const result = await engine.predict(msg);
        workerScope.postMessage({
          type: "prediction",
          id: msg.id,
          slipLogit: result.slipLogit,
          slipProb: result.slipProb,
          nextLogIkiPred: result.nextLogIkiPred,
          inferenceMs: result.inferenceMs,
        });
      } else if (msg.type === "dispose") {
        await engine.dispose();
        workerScope.postMessage({ type: "disposed", id: msg.id });
      }
    } catch (err) {
      workerScope.postMessage({
        type: "error",
        id: msg.id,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  })();
};
