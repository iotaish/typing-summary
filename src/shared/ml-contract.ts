export interface TimingBoundsSpec {
  storage_min: number;
  storage_max: number;
  valid_min_exclusive?: number;
  valid_max_exclusive?: number;
  valid_min_inclusive?: number;
  valid_max_inclusive?: number;
}

export interface MlFeatureContract {
  schema_version: string;
  contract_name: string;
  scope: {
    input_modes: string[];
    min_session_keystrokes: number;
    window_size: number;
    horizon_k: number;
  };
  clamping_and_validity: {
    iki_ms: TimingBoundsSpec;
    dwell_ms: TimingBoundsSpec;
    flight_ms: TimingBoundsSpec;
  };
  baseline_normalization: {
    eps_ms: number;
    flight_log_scale_ms: number;
    min_key_samples: number;
    fallback_hierarchy: string[];
    mad_scale_factor: number;
    min_scale_log: number;
    clip_z: [number, number];
    cold_start_defaults: {
      iki_ms: number;
      dwell_ms: number;
      flight_ms: number;
    };
    formulas: {
      iki_log_rel: string;
      dwell_log_rel: string;
      flight_signed_log: string;
      flight_rel: string;
    };
  };
  categorical_mappings: {
    row_indices: Record<string, number>;
    row_jump_divisor: number;
    motion_types: string[];
    hands: string[];
    fingers: string[];
  };
  tensors: {
    seq_features: {
      dtype: string;
      layout: string;
      shape: [string, number, number];
      padding: string;
      channels: string[];
    };
    next_key_features: {
      dtype: string;
      shape: [string, number];
      features: string[];
    };
    outputs: {
      slip_logit: {
        dtype: string;
        shape: [string, number];
        calibration: string;
      };
      next_log_iki_pred: {
        dtype: string;
        shape: [string, number];
      };
    };
    fatigue_score: {
      range: [number, number];
      ema_alpha: number;
      weights: {
        slip_prob: number;
        iki_residual: number;
        tempo_drift: number;
        dwell_drift: number;
      };
      formula: string;
    };
  };
  edge_cases: Record<string, string>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function assertString(obj: Record<string, unknown>, key: string, ctx: string): string {
  const value = obj[key];
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`Invalid ML feature contract: ${ctx}.${key} must be a non-empty string`);
  }
  return value;
}

function assertFiniteNumber(obj: Record<string, unknown>, key: string, ctx: string): number {
  const value = obj[key];
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`Invalid ML feature contract: ${ctx}.${key} must be a finite number`);
  }
  return value;
}

function assertStringArray(obj: Record<string, unknown>, key: string, ctx: string): string[] {
  const value = obj[key];
  if (!Array.isArray(value) || value.length === 0 || !value.every((v) => typeof v === "string" && v.length > 0)) {
    throw new Error(`Invalid ML feature contract: ${ctx}.${key} must be a non-empty string array`);
  }
  return value;
}

function assertNoDuplicates(names: string[], ctx: string): void {
  const seen = new Set<string>();
  for (const name of names) {
    if (seen.has(name)) {
      throw new Error(`Invalid ML feature contract: duplicate entry "${name}" in ${ctx}`);
    }
    seen.add(name);
  }
}

function assertBounds(raw: unknown, ctx: string): void {
  if (!isRecord(raw)) {
    throw new Error(`Invalid ML feature contract: ${ctx} must be an object`);
  }
  const storageMin = assertFiniteNumber(raw, "storage_min", ctx);
  const storageMax = assertFiniteNumber(raw, "storage_max", ctx);
  if (storageMin >= storageMax) {
    throw new Error(`Invalid ML feature contract: ${ctx}.storage_min must be < storage_max`);
  }
}

/**
 * Validates a parsed `config/ml-features.yaml` object to guarantee Python/TS parity
 * before training or browser inference runs.
 */
export function validateMlFeatureContract(raw: unknown): MlFeatureContract {
  if (!isRecord(raw)) {
    throw new Error("Invalid ML feature contract: root must be an object");
  }

  const schemaVersion = assertString(raw, "schema_version", "root");
  if (!/^\d+\.\d+\.\d+$/.test(schemaVersion)) {
    throw new Error(`Invalid ML feature contract: schema_version "${schemaVersion}" must be semver`);
  }
  assertString(raw, "contract_name", "root");

  const scope = raw.scope;
  if (!isRecord(scope)) {
    throw new Error("Invalid ML feature contract: scope must be an object");
  }
  assertStringArray(scope, "input_modes", "scope");
  const minSession = assertFiniteNumber(scope, "min_session_keystrokes", "scope");
  const windowSize = assertFiniteNumber(scope, "window_size", "scope");
  const horizonK = assertFiniteNumber(scope, "horizon_k", "scope");
  if (!Number.isInteger(windowSize) || windowSize < 16 || windowSize > 32) {
    throw new Error(`Invalid ML feature contract: scope.window_size (${windowSize}) must be an integer in [16, 32]`);
  }
  if (!Number.isInteger(minSession) || minSession < 1) {
    throw new Error(`Invalid ML feature contract: scope.min_session_keystrokes (${minSession}) must be >= 1`);
  }
  if (!Number.isInteger(horizonK) || horizonK < 1) {
    throw new Error(`Invalid ML feature contract: scope.horizon_k (${horizonK}) must be >= 1`);
  }

  const bounds = raw.clamping_and_validity;
  if (!isRecord(bounds)) {
    throw new Error("Invalid ML feature contract: clamping_and_validity must be an object");
  }
  assertBounds(bounds.iki_ms, "clamping_and_validity.iki_ms");
  assertBounds(bounds.dwell_ms, "clamping_and_validity.dwell_ms");
  assertBounds(bounds.flight_ms, "clamping_and_validity.flight_ms");

  const norm = raw.baseline_normalization;
  if (!isRecord(norm)) {
    throw new Error("Invalid ML feature contract: baseline_normalization must be an object");
  }
  const epsMs = assertFiniteNumber(norm, "eps_ms", "baseline_normalization");
  const flightScale = assertFiniteNumber(norm, "flight_log_scale_ms", "baseline_normalization");
  const minScaleLog = assertFiniteNumber(norm, "min_scale_log", "baseline_normalization");
  if (epsMs <= 0 || flightScale <= 0 || minScaleLog <= 0) {
    throw new Error("Invalid ML feature contract: baseline_normalization scales must be > 0");
  }
  assertFiniteNumber(norm, "min_key_samples", "baseline_normalization");
  assertFiniteNumber(norm, "mad_scale_factor", "baseline_normalization");
  assertStringArray(norm, "fallback_hierarchy", "baseline_normalization");
  if (!Array.isArray(norm.clip_z) || norm.clip_z.length !== 2 || typeof norm.clip_z[0] !== "number" || typeof norm.clip_z[1] !== "number" || norm.clip_z[0] >= norm.clip_z[1]) {
    throw new Error("Invalid ML feature contract: baseline_normalization.clip_z must be [min, max] with min < max");
  }

  const cats = raw.categorical_mappings;
  if (!isRecord(cats)) {
    throw new Error("Invalid ML feature contract: categorical_mappings must be an object");
  }
  if (!isRecord(cats.row_indices) || Object.keys(cats.row_indices).length === 0) {
    throw new Error("Invalid ML feature contract: categorical_mappings.row_indices must be a non-empty object");
  }
  const rowJumpDivisor = assertFiniteNumber(cats, "row_jump_divisor", "categorical_mappings");
  if (rowJumpDivisor <= 0) {
    throw new Error("Invalid ML feature contract: categorical_mappings.row_jump_divisor must be > 0");
  }
  assertNoDuplicates(assertStringArray(cats, "motion_types", "categorical_mappings"), "categorical_mappings.motion_types");
  assertNoDuplicates(assertStringArray(cats, "hands", "categorical_mappings"), "categorical_mappings.hands");
  assertNoDuplicates(assertStringArray(cats, "fingers", "categorical_mappings"), "categorical_mappings.fingers");

  const tensors = raw.tensors;
  if (!isRecord(tensors)) {
    throw new Error("Invalid ML feature contract: tensors must be an object");
  }

  const seq = tensors.seq_features;
  if (!isRecord(seq)) {
    throw new Error("Invalid ML feature contract: tensors.seq_features must be an object");
  }
  assertString(seq, "dtype", "tensors.seq_features");
  assertString(seq, "layout", "tensors.seq_features");
  assertString(seq, "padding", "tensors.seq_features");
  const channels = assertStringArray(seq, "channels", "tensors.seq_features");
  assertNoDuplicates(channels, "tensors.seq_features.channels");
  if (!Array.isArray(seq.shape) || seq.shape.length !== 3 || seq.shape[1] !== channels.length || seq.shape[2] !== windowSize) {
    throw new Error(
      `Invalid ML feature contract: tensors.seq_features.shape must be [batch, ${channels.length}, ${windowSize}]`
    );
  }

  const nextKey = tensors.next_key_features;
  if (!isRecord(nextKey)) {
    throw new Error("Invalid ML feature contract: tensors.next_key_features must be an object");
  }
  assertString(nextKey, "dtype", "tensors.next_key_features");
  const features = assertStringArray(nextKey, "features", "tensors.next_key_features");
  assertNoDuplicates(features, "tensors.next_key_features.features");
  if (!Array.isArray(nextKey.shape) || nextKey.shape.length !== 2 || nextKey.shape[1] !== features.length) {
    throw new Error(
      `Invalid ML feature contract: tensors.next_key_features.shape must be [batch, ${features.length}]`
    );
  }

  const fatigue = tensors.fatigue_score;
  if (!isRecord(fatigue) || !isRecord(fatigue.weights)) {
    throw new Error("Invalid ML feature contract: tensors.fatigue_score.weights must be an object");
  }
  const alpha = assertFiniteNumber(fatigue, "ema_alpha", "tensors.fatigue_score");
  if (alpha <= 0 || alpha > 1) {
    throw new Error("Invalid ML feature contract: tensors.fatigue_score.ema_alpha must be in (0, 1]");
  }
  const weightSum =
    assertFiniteNumber(fatigue.weights, "slip_prob", "tensors.fatigue_score.weights") +
    assertFiniteNumber(fatigue.weights, "iki_residual", "tensors.fatigue_score.weights") +
    assertFiniteNumber(fatigue.weights, "tempo_drift", "tensors.fatigue_score.weights") +
    assertFiniteNumber(fatigue.weights, "dwell_drift", "tensors.fatigue_score.weights");
  if (Math.abs(weightSum - 1.0) > 1e-6) {
    throw new Error(`Invalid ML feature contract: fatigue_score weights must sum to 1.0 (got ${weightSum})`);
  }

  return raw as unknown as MlFeatureContract;
}
