import type {
  KeyMappingEntry,
  MlBaselineStats,
  MlExtractedTensors,
  MlModelManifest,
  MlNextKeyHint,
  MlStrokeInput,
  MlTimingBoundsSpec,
} from "../../shared/types.ts";

const SHIFT_EXPECTED_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ!?%()_+*<>"#$&~|={}:@^';

function hasOwn(obj: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

function isValidTiming(value: number | null | undefined, bounds: MlTimingBoundsSpec): value is number {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return false;
  }
  if (bounds.valid_min_exclusive != null && value <= bounds.valid_min_exclusive) {
    return false;
  }
  if (bounds.valid_max_exclusive != null && value >= bounds.valid_max_exclusive) {
    return false;
  }
  if (bounds.valid_min_inclusive != null && value < bounds.valid_min_inclusive) {
    return false;
  }
  if (bounds.valid_max_inclusive != null && value > bounds.valid_max_inclusive) {
    return false;
  }
  return true;
}

function signedLogFlight(flightMs: number, scaleMs: number): number {
  const sign = flightMs < 0 ? -1 : flightMs > 0 ? 1 : 0;
  return sign * Math.log1p(Math.abs(flightMs) / scaleMs);
}

function clip(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value;
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-Math.min(x, 40));
    return 1 / (1 + z);
  }
  const z = Math.exp(Math.max(x, -40));
  return z / (1 + z);
}

export function calibratedSlipProb(slipLogit: number, temperature: number): number {
  const scaled = clip(slipLogit / Math.max(temperature, 1e-4), -40, 40);
  return Math.fround(1 / (1 + Math.exp(-scaled)));
}

export function computeMotionType(
  prevKey: string | null | undefined,
  expectedKey: string,
  hand: string | null | undefined,
  finger: string | null | undefined,
  prevHand: string | null | undefined,
  prevFinger: string | null | undefined
): string {
  if (!prevKey || hand === null || hand === undefined || prevHand === null || prevHand === undefined) {
    return "UNMAPPED";
  }
  if (prevKey === expectedKey) {
    return "REPEAT";
  }
  if (prevHand !== hand) {
    return "ALT";
  }
  if (prevFinger === finger) {
    return "SFB";
  }
  return "ROLL";
}

export function computeRowJumpAbs(
  rowName: string | null | undefined,
  prevRowName: string | null | undefined,
  rowIndices: Record<string, number>,
  divisor: number
): number {
  if (!rowName || !prevRowName) {
    return 0;
  }
  if (!hasOwn(rowIndices, rowName) || !hasOwn(rowIndices, prevRowName)) {
    return 0;
  }
  return Math.abs(rowIndices[rowName]! - rowIndices[prevRowName]!) / divisor;
}

export function isShiftExpected(expectedKey: string, needsShift?: boolean): boolean {
  if (needsShift === true) {
    return true;
  }
  return expectedKey.length === 1 && SHIFT_EXPECTED_CHARS.includes(expectedKey);
}

export interface FatigueStepParams {
  slipProb: number;
  actualLogIki: number;
  predLogIki: number;
  tempoDrift: number;
  dwellDrift: number;
}

export class FatigueScoreTracker {
  private readonly cfg: MlModelManifest["tensors"]["fatigue_score"];
  private emaValue: number | null = null;

  constructor(config: MlModelManifest["tensors"]["fatigue_score"]) {
    this.cfg = config;
  }

  public reset(): void {
    this.emaValue = null;
  }

  private computeNext(params: FatigueStepParams): number {
    const w = this.cfg.weights;
    const [lo, hi] = this.cfg.range;
    const alpha = this.cfg.ema_alpha;
    const raw =
      w.slip_prob * params.slipProb +
      w.iki_residual * sigmoid((params.actualLogIki - params.predLogIki) / 0.5) +
      w.tempo_drift * sigmoid(params.tempoDrift) +
      w.dwell_drift * sigmoid(params.dwellDrift);
    const clamped = clip(raw, lo, hi);
    return this.emaValue === null ? clamped : alpha * clamped + (1 - alpha) * this.emaValue;
  }

  public preview(params: FatigueStepParams): number {
    return this.computeNext(params);
  }

  public step(params: FatigueStepParams): number {
    this.emaValue = this.computeNext(params);
    return this.emaValue;
  }
}

interface BufferedStroke {
  encoded: Float32Array;
  ikiZ: number;
  ikiOk: boolean;
  dwellZ: number;
  dwellOk: boolean;
}

interface PreviousStrokeMeta {
  expectedKey: string;
  hand: string | null;
  finger: string | null;
  rowName: string | null;
}

export interface PushStrokeResult {
  encoded: Float32Array;
  ikiZ: number;
  ikiOk: boolean;
  dwellZ: number;
  dwellOk: boolean;
  stepIndex: number;
  elapsedMs: number;
}

/**
 * Ring-buffer Feature Contract extractor producing float32 NCW sequence tensors
 * and next-key feature vectors strictly matching `ml/src/typing_ml/features.py`.
 */
export class MlFeatureExtractor {
  private readonly manifest: MlModelManifest;
  private readonly windowSize: number;
  private readonly numChannels: number;
  private readonly numNextFeatures: number;
  private readonly unmappedMotionIndex: number;

  private windowBuffer: BufferedStroke[] = [];
  private prevStroke: PreviousStrokeMeta | null = null;
  private totalPushed = 0;
  private elapsedMs = 0;

  private openingIkiSum = 0;
  private openingIkiCount = 0;
  private openingDwellSum = 0;
  private openingDwellCount = 0;

  constructor(manifest: MlModelManifest) {
    this.manifest = manifest;
    this.windowSize = manifest.scope.window_size;
    this.numChannels = manifest.tensors.seq_features.channels.length;
    this.numNextFeatures = manifest.tensors.next_key_features.features.length;
    this.unmappedMotionIndex = manifest.categorical_mappings.motion_types.indexOf("UNMAPPED");
  }

  public reset(): void {
    this.windowBuffer = [];
    this.prevStroke = null;
    this.totalPushed = 0;
    this.elapsedMs = 0;
    this.openingIkiSum = 0;
    this.openingIkiCount = 0;
    this.openingDwellSum = 0;
    this.openingDwellCount = 0;
  }

  public resolveBaseline(expectedKey: string, motionType: string): MlBaselineStats {
    const minSamples = this.manifest.baseline_normalization.min_key_samples;
    const { key_stats, motion_stats, global_stats, cold_start_stats } = this.manifest.baseline;

    if (hasOwn(key_stats, expectedKey)) {
      const stat = key_stats[expectedKey]!;
      if (stat.sample_count >= minSamples) {
        return stat;
      }
    }
    if (hasOwn(motion_stats, motionType)) {
      const stat = motion_stats[motionType]!;
      if (stat.sample_count >= minSamples) {
        return stat;
      }
    }
    if (global_stats.sample_count > 0) {
      return global_stats;
    }
    return cold_start_stats;
  }

  private normZ(value: number, median: number, mad: number): number {
    const norm = this.manifest.baseline_normalization;
    const scale = Math.max(mad * norm.mad_scale_factor, norm.min_scale_log);
    return clip((value - median) / scale, norm.clip_z[0], norm.clip_z[1]);
  }

  private resolveLayoutMeta(
    key: string,
    explicit: {
      hand?: string | null;
      finger?: string | null;
      rowName?: string | null;
      needsShift?: boolean;
    },
    layoutLookup?: Map<string, KeyMappingEntry>
  ): {
    hand: string | null;
    finger: string | null;
    rowName: string | null;
    needsShift: boolean;
  } {
    const entry = layoutLookup?.get(key.toLowerCase()) ?? layoutLookup?.get(key);
    return {
      hand: explicit.hand !== undefined ? explicit.hand : (entry?.hand ?? null),
      finger: explicit.finger !== undefined ? explicit.finger : (entry?.finger ?? null),
      rowName: explicit.rowName !== undefined ? explicit.rowName : (entry?.row ?? null),
      needsShift: explicit.needsShift !== undefined ? explicit.needsShift : Boolean(entry?.needsShift),
    };
  }

  public pushStroke(
    stroke: MlStrokeInput,
    layoutLookup?: Map<string, KeyMappingEntry>
  ): PushStrokeResult {
    const norm = this.manifest.baseline_normalization;
    const bounds = this.manifest.clamping_and_validity;
    const cats = this.manifest.categorical_mappings;

    const meta = this.resolveLayoutMeta(stroke.expectedKey, stroke, layoutLookup);
    const prev = this.prevStroke;
    const motionType =
      stroke.motionType ??
      computeMotionType(
        stroke.prevKey,
        stroke.expectedKey,
        meta.hand,
        meta.finger,
        prev?.hand,
        prev?.finger
      );
    const rowJumpAbs =
      stroke.rowJumpAbs ??
      computeRowJumpAbs(meta.rowName, prev?.rowName, cats.row_indices, cats.row_jump_divisor);

    const stats = this.resolveBaseline(stroke.expectedKey, motionType);
    const vec = new Float32Array(this.numChannels);

    if (isValidTiming(stroke.ikiMs, bounds.iki_ms)) {
      const logIki = Math.log(stroke.ikiMs + norm.eps_ms);
      vec[0] = this.normZ(logIki, stats.log_iki_median, stats.log_iki_mad);
      vec[1] = 1.0;
    } else {
      vec[0] = 0.0;
      vec[1] = 0.0;
    }

    if (isValidTiming(stroke.dwellMs, bounds.dwell_ms)) {
      const logDwell = Math.log(stroke.dwellMs + norm.eps_ms);
      vec[2] = this.normZ(logDwell, stats.log_dwell_median, stats.log_dwell_mad);
      vec[3] = 0.0;
    } else {
      vec[2] = 0.0;
      vec[3] = 1.0;
    }

    if (isValidTiming(stroke.flightMs, bounds.flight_ms)) {
      const slog = signedLogFlight(stroke.flightMs, norm.flight_log_scale_ms);
      vec[4] = this.normZ(slog, stats.flight_slog_median, stats.flight_slog_mad);
      vec[5] = 0.0;
      vec[6] = stroke.flightMs < 0 ? 1.0 : 0.0;
    } else {
      vec[4] = 0.0;
      vec[5] = 1.0;
      vec[6] = 0.0;
    }

    vec[7] = stroke.isCorrect ? 0.0 : 1.0;
    vec[8] = stroke.shiftKey ? 1.0 : 0.0;

    const motionIdx = cats.motion_types.indexOf(motionType);
    if (motionIdx >= 0) {
      vec[9 + motionIdx] = 1.0;
    } else if (this.unmappedMotionIndex >= 0) {
      vec[9 + this.unmappedMotionIndex] = 1.0;
    }

    vec[14] = rowJumpAbs;

    if (meta.hand !== null) {
      const handIdx = cats.hands.indexOf(meta.hand);
      if (handIdx >= 0) {
        vec[15 + handIdx] = 1.0;
      }
    }
    if (meta.finger !== null) {
      const fingerIdx = cats.fingers.indexOf(meta.finger);
      if (fingerIdx >= 0) {
        vec[17 + fingerIdx] = 1.0;
      }
    }

    vec[22] = 0.0; // is_padding

    const stepIndex = this.totalPushed;
    if (stepIndex > 0 && Number.isFinite(stroke.ikiMs)) {
      this.elapsedMs += Math.max(0, Math.min(stroke.ikiMs, bounds.iki_ms.storage_max));
    }

    const ikiZ = vec[0]!;
    const ikiOk = vec[1]! > 0.5;
    const dwellZ = vec[2]!;
    const dwellOk = vec[3]! < 0.5;

    // Strictly causal opening baseline over prefix up to min(t + 1, window_size)
    if (stepIndex < this.windowSize) {
      if (ikiOk) {
        this.openingIkiSum += ikiZ;
        this.openingIkiCount += 1;
      }
      if (dwellOk) {
        this.openingDwellSum += dwellZ;
        this.openingDwellCount += 1;
      }
    }

    this.windowBuffer.push({ encoded: vec, ikiZ, ikiOk, dwellZ, dwellOk });
    if (this.windowBuffer.length > this.windowSize) {
      this.windowBuffer.shift();
    }

    this.prevStroke = {
      expectedKey: stroke.expectedKey,
      hand: meta.hand,
      finger: meta.finger,
      rowName: meta.rowName,
    };
    this.totalPushed += 1;

    return {
      encoded: vec,
      ikiZ,
      ikiOk,
      dwellZ,
      dwellOk,
      stepIndex,
      elapsedMs: this.elapsedMs,
    };
  }

  public buildTensors(
    nextKey: MlNextKeyHint,
    layoutLookup?: Map<string, KeyMappingEntry>
  ): MlExtractedTensors {
    if (this.totalPushed === 0 || this.prevStroke === null) {
      throw new Error("Cannot build ML tensors before at least one stroke has been pushed");
    }

    const cats = this.manifest.categorical_mappings;
    const stepIndex = this.totalPushed - 1;

    const seqFeatures = new Float32Array(this.numChannels * this.windowSize);
    const winLen = this.windowBuffer.length;
    const padLen = this.windowSize - winLen;

    for (let pos = 0; pos < padLen; pos++) {
      seqFeatures[22 * this.windowSize + pos] = 1.0;
    }
    for (let i = 0; i < winLen; i++) {
      const col = padLen + i;
      const encoded = this.windowBuffer[i]!.encoded;
      for (let c = 0; c < this.numChannels; c++) {
        seqFeatures[c * this.windowSize + col] = encoded[c]!;
      }
    }

    const prev = this.prevStroke;
    const nextMeta = this.resolveLayoutMeta(nextKey.expectedKey, nextKey, layoutLookup);
    const nextMotion = computeMotionType(
      prev.expectedKey,
      nextKey.expectedKey,
      nextMeta.hand,
      nextMeta.finger,
      prev.hand,
      prev.finger
    );
    const nextRowJump = computeRowJumpAbs(
      nextMeta.rowName,
      prev.rowName,
      cats.row_indices,
      cats.row_jump_divisor
    );
    const nextStats = this.resolveBaseline(nextKey.expectedKey, nextMotion);

    const nextKeyFeatures = new Float32Array(this.numNextFeatures);
    const nextMotionIdx = cats.motion_types.indexOf(nextMotion);
    if (nextMotionIdx >= 0) {
      nextKeyFeatures[nextMotionIdx] = 1.0;
    } else if (this.unmappedMotionIndex >= 0) {
      nextKeyFeatures[this.unmappedMotionIndex] = 1.0;
    }
    nextKeyFeatures[5] = nextRowJump;
    nextKeyFeatures[6] = isShiftExpected(nextKey.expectedKey, nextMeta.needsShift) ? 1.0 : 0.0;
    if (nextMeta.hand !== null) {
      const handIdx = cats.hands.indexOf(nextMeta.hand);
      if (handIdx >= 0) {
        nextKeyFeatures[7 + handIdx] = 1.0;
      }
    }
    if (nextMeta.finger !== null) {
      const fingerIdx = cats.fingers.indexOf(nextMeta.finger);
      if (fingerIdx >= 0) {
        nextKeyFeatures[9 + fingerIdx] = 1.0;
      }
    }
    nextKeyFeatures[14] = nextStats.log_iki_median - this.manifest.baseline.global_stats.log_iki_median;
    nextKeyFeatures[15] = nextStats.error_rate;
    nextKeyFeatures[16] = Math.min((stepIndex + 1) / 300.0, 1.0);
    nextKeyFeatures[17] = Math.min(this.elapsedMs / 300000.0, 1.0);

    let mistakeSum = 0;
    let recentIkiSum = 0;
    let recentIkiCount = 0;
    let recentDwellSum = 0;
    let recentDwellCount = 0;

    for (let i = 0; i < winLen; i++) {
      const item = this.windowBuffer[i]!;
      mistakeSum += item.encoded[7]!;
      if (item.ikiOk) {
        recentIkiSum += item.ikiZ;
        recentIkiCount += 1;
      }
      if (item.dwellOk) {
        recentDwellSum += item.dwellZ;
        recentDwellCount += 1;
      }
    }

    const openingIkiMean = this.openingIkiCount > 0 ? this.openingIkiSum / this.openingIkiCount : 0;
    const openingDwellMean =
      this.openingDwellCount > 0 ? this.openingDwellSum / this.openingDwellCount : 0;
    const recentIkiMean = recentIkiCount > 0 ? recentIkiSum / recentIkiCount : 0;
    const recentDwellMean = recentDwellCount > 0 ? recentDwellSum / recentDwellCount : 0;

    const tempoDrift = clip(recentIkiMean - openingIkiMean, -5.0, 5.0);
    const dwellDrift = clip(recentDwellMean - openingDwellMean, -5.0, 5.0);

    nextKeyFeatures[18] = mistakeSum / winLen;
    nextKeyFeatures[19] = tempoDrift;
    nextKeyFeatures[20] = dwellDrift;

    const lastBuffered = this.windowBuffer[winLen - 1]!;

    return {
      seqFeatures,
      nextKeyFeatures,
      currentIkiZ: lastBuffered.ikiZ,
      tempoDrift: nextKeyFeatures[19]!,
      dwellDrift: nextKeyFeatures[20]!,
      stepIndex,
      elapsedMs: this.elapsedMs,
    };
  }

  public pushAndBuild(
    stroke: MlStrokeInput,
    nextKey: MlNextKeyHint,
    layoutLookup?: Map<string, KeyMappingEntry>
  ): MlExtractedTensors {
    this.pushStroke(stroke, layoutLookup);
    return this.buildTensors(nextKey, layoutLookup);
  }
}
