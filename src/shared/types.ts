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
}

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
