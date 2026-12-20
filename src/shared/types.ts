export type HandSide = "left" | "right" | "thumb";
export type FingerName = "pinky" | "ring" | "middle" | "index" | "thumb";
export type RowName = "num" | "top" | "home" | "bottom" | "thumb" | "layer";
export type KeyCategory = "kana" | "alpha" | "number" | "symbol" | "shift" | "other";
export type GuideMode = "romaji" | "kana" | "off";
export type InputMode = "romaji" | "ime";
export type KeyMappingSource = "manual" | "calibrated" | "preset" | "inferred";

export interface AppConfig {
  appTitle: string;
  appSubtitle: string;
  navigation: Array<{ id: string; label: string }>;
  recommendation: {
    minSamplesForConfidence: number;
    mistakePenaltyMs: number;
    sameFingerPenaltyMs: number;
    sameHandRollBonusMs: number;
    alternationBonusMs: number;
    layerShiftPenaltyMs: number;
    minDeltaMsToRecommend: number;
  };
  drill: {
    defaultMaxSentences: number;
    topBottleneckKeys: number;
    topBottleneckBigrams: number;
  };
  defaults: {
    guideMode: GuideMode;
    layoutId: string;
    problemSetId: string;
  };
  agent?: AgentConfig;
}

export type LlmProviderId = "ollama" | "lmstudio" | "custom";

export interface AgentProviderConfig {
  label: string;
  baseUrl: string;
  defaultModel: string;
}

export interface AgentPresetQuestion {
  id: string;
  label: string;
  question: string;
}

export interface CustomDrillRequest {
  keys?: string[];
  bigrams?: string[];
  label?: string;
}

export interface AgentConfig {
  defaultProvider: LlmProviderId;
  providers: Record<string, AgentProviderConfig>;
  temperature: number;
  maxRepairAttempts: number;
  requestTimeoutMs: number;
  defaultRowLimit: number;
  maxContextRows: number;
  presetQuestions?: AgentPresetQuestion[];
}

export interface LlmRuntimeOverride {
  provider?: LlmProviderId;
  baseUrl?: string;
  model?: string;
  apiKey?: string;
  temperature?: number;
}

export interface LlmHealthStatus {
  ok: boolean;
  provider: LlmProviderId;
  baseUrl: string;
  configuredModel: string;
  resolvedModel: string;
  availableModels: string[];
  latencyMs: number;
  error?: string;
  guidance?: string;
}

export interface AgentQueryRequest {
  question: string;
  provider?: LlmProviderId;
  baseUrl?: string;
  model?: string;
  temperature?: number;
  limit?: number;
  stream?: boolean;
}

export interface AgentTraceStep {
  step: "routing" | "view_exec" | "adhoc_generate" | "adhoc_exec" | "repair" | "synthesize";
  ok: boolean;
  detail: string;
  query?: string;
  viewName?: string;
  rowCount?: number;
  executionMs?: number;
  diagnostics?: MalloyDiagnostic[];
}

export interface AgentQueryResponse {
  ok: boolean;
  question: string;
  answer: string;
  mode: "view" | "adhoc" | "error";
  engine?: "malloy-duckdb" | "sqlite";
  viewName?: string;
  malloySnippet?: string;
  rows: Array<Record<string, unknown>>;
  rowCount: number;
  truncated: boolean;
  repairAttempts: number;
  provider: LlmProviderId;
  baseUrl: string;
  model: string;
  trace: AgentTraceStep[];
  diagnostics?: MalloyDiagnostic[];
  error?: string;
  guidance?: string;
}

export type AgentStreamEvent =
  | { type: "status"; step: string; message: string }
  | { type: "plan"; mode: "view" | "adhoc"; viewName?: string; query?: string; rationale?: string }
  | {
      type: "query_result";
      engine: "malloy-duckdb" | "sqlite";
      viewName?: string;
      malloySnippet: string;
      rows: Array<Record<string, unknown>>;
      rowCount: number;
      truncated: boolean;
      repairAttempts: number;
    }
  | { type: "delta"; text: string }
  | { type: "done"; response: AgentQueryResponse }
  | { type: "error"; error: string; guidance?: string; response?: AgentQueryResponse };

export interface RomajiTable {
  kana: Record<string, string[]>;
  digraphs: Record<string, string[]>;
  singleNBlockedAfter: string[];
  doubleConsonantAllowed: string[];
}

export interface KeyMappingEntry {
  key: string;
  hand: HandSide;
  finger: FingerName;
  row: RowName;
  col?: number;
  layer?: string;
  needsShift?: boolean;
  label?: string;
  source?: KeyMappingSource;
  physicalCode?: string;
}

export interface KeyboardLayout {
  id: string;
  name: string;
  description: string;
  keys: KeyMappingEntry[];
}

export interface PhysicalCodeSpec {
  hand: HandSide;
  finger: FingerName;
  row: RowName;
  col: number;
}

export interface LayoutPresetDefinition {
  id: string;
  name: string;
  description: string;
  rows: {
    top: string[];
    home: string[];
    bottom: string[];
  };
}

export interface CalibrationStep {
  hand: HandSide;
  finger: FingerName;
  row: RowName;
  col: number;
  prompt: string;
}

export interface CalibrationConfig {
  stages: Array<{
    id: string;
    label: string;
    steps: CalibrationStep[];
  }>;
}

export interface ObservedKeySample {
  key: string;
  code: string;
  shiftKey: boolean;
}

export interface LayoutInferResponse {
  added: number;
  updated: number;
  totalMapped: number;
  nonQwertyCount: number;
  firmwareRemapSuspected: boolean;
  layout: KeyboardLayout;
}

export interface ProblemSentence {
  display: string;
  reading: string;
  translation?: string;
}

export interface WeaknessTargetBaseline {
  kind: "key" | "bigram" | "kana";
  target: string;
  label: string;
  baselineMedianMs: number;
  baselineErrorRate: number;
  sampleCount: number;
  reason?: string;
}

export interface ProblemSet {
  id: string;
  title: string;
  theme: string;
  focusChars: string[];
  sentences: ProblemSentence[];
  weaknessTargets?: WeaknessTargetBaseline[];
  weaknessSummary?: string;
}


export interface KeystrokeRecord {
  sentenceIndex: number;
  seqNo: number;
  expectedKey: string;
  actualKey: string;
  isCorrect: boolean;
  prevKey: string | null;
  ikiMs: number;
  dwellMs?: number | null;
  flightMs?: number | null;
  keyCategory: KeyCategory;
  quartile: number;
  kanaContext: string;
  physicalCode?: string;
  shiftKey?: boolean;
}

export interface KanaAttemptRecord {
  sentenceIndex: number;
  tokenIndex: number;
  kana: string;
  chosenPattern: string;
  prevKey: string | null;
  nextKana: string | null;
  totalMs: number;
  keyCount: number;
  mistakeCount: number;
  isClean: boolean;
  candidateCount: number;
}

export interface SessionSubmission {
  problemSetId: string;
  problemTitle: string;
  layoutId: string;
  startedAt: string;
  endedAt: string;
  durationMs: number;
  sentenceCount: number;
  keyCount: number;
  correctCount: number;
  mistakeCount: number;
  accuracy: number;
  kps: number;
  inputMode?: InputMode;
  compositionCount?: number;
  backspaceCount?: number;
  thinkingMs?: number;
  summaryText?: string;
  keystrokes: KeystrokeRecord[];
  kanaAttempts: KanaAttemptRecord[];
}

export interface SessionSummaryRow {
  id: number;
  started_at: string;
  problem_set_id: string;
  problem_title: string;
  layout_id: string;
  input_mode?: InputMode;
  duration_ms: number;
  key_count: number;
  mistake_count: number;
  accuracy: number;
  kps: number;
  composition_count?: number;
  backspace_count?: number;
  thinking_ms?: number;
}

export interface KeyBottleneckRow {
  expected_key: string;
  press_count: number;
  mistake_count: number;
  error_rate: number;
  median_iki_ms: number;
  p90_iki_ms: number;
  hand: string | null;
  finger: string | null;
}

export interface BigramBottleneckRow {
  prev_key: string;
  expected_key: string;
  press_count: number;
  mistake_count: number;
  error_rate: number;
  median_iki_ms: number;
  p90_iki_ms: number;
  sfb_rate: number | null;
  alt_rate: number | null;
}

export interface ConfusionRow {
  expected_key: string;
  actual_key: string;
  mistake_count: number;
}

export interface FatigueRow {
  quartile: number;
  press_count: number;
  error_rate: number;
  median_iki_ms: number;
  avg_iki_ms: number;
}

export interface CategoryRow {
  key_category: KeyCategory;
  press_count: number;
  mistake_count: number;
  error_rate: number;
  median_iki_ms: number;
  p90_iki_ms: number;
}

export interface BiomechanicsRow {
  hand: HandSide;
  finger: FingerName;
  press_count: number;
  error_rate: number;
  median_iki_ms: number;
  p90_iki_ms: number;
}

export interface SpellingCandidateStat {
  pattern: string;
  sampleCount: number;
  medianMs: number | null;
  avgMs: number | null;
  errorRate: number | null;
  effectiveScoreMs: number | null;
  layoutMapped: boolean;
  sfbCount: number;
  alternationCount: number;
  layerShiftCount: number;
  keyLength: number;
}

export interface SpellingRecommendation {
  kana: string;
  recommendedPattern: string;
  confidence: "high" | "medium" | "low" | "theoretical";
  reason: string;
  deltaMs: number | null;
  candidates: SpellingCandidateStat[];
  contextHints: Array<{
    prevKey: string;
    bestPattern: string;
    sampleCount: number;
    medianMs: number;
  }>;
}

export interface AnalyticsOverview {
  engine: "malloy-duckdb" | "sqlite";
  engineNote: string;
  malloySourcePath: string;
  layoutMappedCount: number;
  totals: {
    sessions: number;
    keystrokes: number;
    mistakes: number;
    avgKps: number;
    avgAccuracy: number;
    medianIkiMs: number;
  };
  sessionTrend: SessionSummaryRow[];
  keyBottlenecks: KeyBottleneckRow[];
  bigramBottlenecks: BigramBottleneckRow[];
  confusionMatrix: ConfusionRow[];
  fatigueCurve: FatigueRow[];
  categoryBreakdown: CategoryRow[];
  layoutBiomechanics: BiomechanicsRow[];
  spellingRecommendations: SpellingRecommendation[];
}

export interface MalloyQueryResult {
  engine: "malloy-duckdb" | "sqlite";
  queryName: string;
  malloySnippet: string;
  rows: Array<Record<string, unknown>>;
  note?: string;
}

export interface MalloyFieldSchema {
  name: string;
  kind: "dimension" | "measure";
  type: string;
  description?: string;
}

export interface MalloyJoinSchema {
  name: string;
  description?: string;
}

export interface MalloyViewFieldSchema {
  name: string;
  type: string;
}

export interface MalloyViewSchema {
  name: string;
  snippet: string;
  description?: string;
  outputFields: MalloyViewFieldSchema[];
  limit?: number;
}

export interface MalloySourceSchema {
  name: string;
  description?: string;
  joins: MalloyJoinSchema[];
  dimensions: MalloyFieldSchema[];
  measures: MalloyFieldSchema[];
  views: MalloyViewSchema[];
}

export interface MalloySchemaSummary {
  engine: "malloy-duckdb" | "sqlite";
  modelPath: string;
  note?: string;
  sources: MalloySourceSchema[];
}

export interface MalloyDiagnosticRange {
  start: { line: number; character: number };
  end: { line: number; character: number };
}

export interface MalloyDiagnostic {
  code: string;
  severity: "error" | "warning";
  message: string;
  range?: MalloyDiagnosticRange;
  suggestions?: string[];
}

export interface MalloyValidationResult {
  valid: boolean;
  query: string;
  diagnostics: MalloyDiagnostic[];
  sql?: string;
}

export interface GuardedMalloyQueryResult extends MalloyQueryResult {
  ok: boolean;
  truncated: boolean;
  rowLimit: number;
  executionMs: number;
  diagnostics?: MalloyDiagnostic[];
}

export interface MlBaselineStats {
  log_iki_median: number;
  log_iki_mad: number;
  log_dwell_median: number;
  log_dwell_mad: number;
  flight_slog_median: number;
  flight_slog_mad: number;
  error_rate: number;
  sample_count: number;
}

export interface MlPersonalBaseline {
  key_stats: Record<string, MlBaselineStats>;
  motion_stats: Record<string, MlBaselineStats>;
  global_stats: MlBaselineStats;
  cold_start_stats: MlBaselineStats;
}

export interface MlCalibrationInfo {
  temperature: number;
  val_ece_before: number;
  val_ece_after: number;
  val_brier_before: number;
  val_brier_after: number;
}

export interface MlTimingBoundsSpec {
  storage_min: number;
  storage_max: number;
  valid_min_exclusive?: number | null;
  valid_max_exclusive?: number | null;
  valid_min_inclusive?: number | null;
  valid_max_inclusive?: number | null;
}

export interface MlModelManifest {
  schema_version: string;
  contract_name: string;
  model_version: string;
  model_arch: string;
  selected_model: string;
  created_at: string;
  onnx_file: string;
  model_size_bytes: number;
  onnx_opset: number;
  onnx_max_abs_diff: number;
  scope: {
    input_modes: string[];
    min_session_keystrokes: number;
    window_size: number;
    horizon_k: number;
  };
  clamping_and_validity: {
    iki_ms: MlTimingBoundsSpec;
    dwell_ms: MlTimingBoundsSpec;
    flight_ms: MlTimingBoundsSpec;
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
  calibration: MlCalibrationInfo;
  baseline: MlPersonalBaseline;
  benchmark: Record<string, unknown>;
}

export interface MlStrokeInput {
  expectedKey: string;
  actualKey: string;
  isCorrect: boolean;
  prevKey: string | null;
  ikiMs: number;
  dwellMs?: number | null;
  flightMs?: number | null;
  shiftKey?: boolean;
  hand?: string | null;
  finger?: string | null;
  rowName?: string | null;
  needsShift?: boolean;
  motionType?: string;
  rowJumpAbs?: number;
}

export interface MlNextKeyHint {
  expectedKey: string;
  hand?: string | null;
  finger?: string | null;
  rowName?: string | null;
  needsShift?: boolean;
}

export interface MlExtractedTensors {
  seqFeatures: Float32Array;
  nextKeyFeatures: Float32Array;
  currentIkiZ: number;
  tempoDrift: number;
  dwellDrift: number;
  stepIndex: number;
  elapsedMs: number;
}

export interface MlPrediction {
  stepIndex: number;
  nextExpectedKey: string;
  slipLogit: number;
  slipProb: number;
  nextLogIkiPred: number;
  fatigueScore: number;
  tempoDrift: number;
  dwellDrift: number;
  inferenceMs: number;
  timestampMs: number;
}

export interface MlLatencyStats {
  count: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  maxMs: number;
}

export type MlPredictorStatus = "idle" | "loading" | "ready" | "unavailable" | "error";

export interface MlStatusResponse {
  available: boolean;
  modelUrl: string;
  manifestUrl: string;
  wasmPaths: string;
  manifestSummary?: {
    schema_version?: string;
    model_version?: string;
    model_arch?: string;
    selected_model?: string;
    model_size_bytes?: number;
    created_at?: string;
    train_samples?: number;
    global_samples?: number;
    pr_auc?: number | null;
    roc_auc?: number | null;
    ece?: number | null;
  };
}

export type MlWorkerRequest =
  | {
      type: "init";
      id: number;
      modelUrl: string;
      wasmPaths: string;
      temperature: number;
      windowSize: number;
      numChannels: number;
      numNextFeatures: number;
    }
  | {
      type: "predict";
      id: number;
      seqFeatures: Float32Array;
      nextKeyFeatures: Float32Array;
      windowSize: number;
      numChannels: number;
      numNextFeatures: number;
    }
  | {
      type: "dispose";
      id: number;
    };

export type MlWorkerResponse =
  | {
      type: "ready";
      id: number;
    }
  | {
      type: "prediction";
      id: number;
      slipLogit: number;
      slipProb: number;
      nextLogIkiPred: number;
      inferenceMs: number;
    }
  | {
      type: "disposed";
      id: number;
    }
  | {
      type: "error";
      id: number;
      message: string;
    };
