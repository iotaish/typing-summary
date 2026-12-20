import { readFileSync } from "node:fs";
import { TypingDatabase } from "../src/server/db.ts";
import type {
  AgentQueryResponse,
  KanaAttemptRecord,
  KeyboardLayout,
  KeystrokeRecord,
  SessionSubmission,
} from "../src/shared/types.ts";

export interface EvalQuestionSpec {
  id: string;
  category: "view_routing" | "adhoc_malloy";
  question: string;
  expectedMode: "view" | "adhoc";
  expectedViews: string[];
  referenceMalloy: string;
  keyField: string;
  numericFields: string[];
}

export interface EvalCaseResult {
  id: string;
  category: "view_routing" | "adhoc_malloy";
  question: string;
  executionOk: boolean;
  routeMatched: boolean;
  numericMatchRate: number;
  groundedInAnswer: boolean;
  repairAttempts: number;
  latencyMs: number;
  mode: string;
  viewName?: string;
  malloySnippet?: string;
  error?: string;
}

export interface EvalSuiteReport {
  model: string;
  provider: string;
  totalCases: number;
  executionRate: number;
  routeAccuracy: number;
  avgNumericMatchRate: number;
  groundingRate: number;
  avgRepairAttempts: number;
  avgLatencyMs: number;
  p95LatencyMs: number;
  results: EvalCaseResult[];
}

export function loadEvalQuestions(yamlPath: string): EvalQuestionSpec[] {
  const raw = Bun.YAML.parse(readFileSync(yamlPath, "utf-8"));
  if (!Array.isArray(raw)) {
    throw new Error(`Invalid eval questions YAML: expected array in ${yamlPath}`);
  }
  return raw as EvalQuestionSpec[];
}

function buildEvalLayout(): KeyboardLayout {
  return {
    id: "custom-default",
    name: "Eval Layout",
    description: "Deterministic layout for eval suite",
    keys: [
      { key: "a", hand: "left", finger: "pinky", row: "home", col: 1 },
      { key: "s", hand: "left", finger: "ring", row: "home", col: 2 },
      { key: "d", hand: "left", finger: "middle", row: "home", col: 3 },
      { key: "f", hand: "left", finger: "index", row: "home", col: 4 },
      { key: "g", hand: "left", finger: "index", row: "home", col: 5 },
      { key: "e", hand: "left", finger: "middle", row: "top", col: 3 },
      { key: "r", hand: "left", finger: "index", row: "top", col: 4 },
      { key: "c", hand: "left", finger: "middle", row: "bottom", col: 3 },
      { key: "j", hand: "right", finger: "index", row: "home", col: 6 },
      { key: "k", hand: "right", finger: "middle", row: "home", col: 7 },
      { key: "l", hand: "right", finger: "ring", row: "home", col: 8 },
      { key: "u", hand: "right", finger: "index", row: "top", col: 6 },
      { key: "i", hand: "right", finger: "middle", row: "top", col: 7 },
      { key: "n", hand: "right", finger: "index", row: "bottom", col: 6 },
      { key: "o", hand: "right", finger: "ring", row: "top", col: 8 },
      { key: ".", hand: "right", finger: "ring", row: "bottom", col: 8 },
      { key: "1", hand: "left", finger: "pinky", row: "num", col: 1 },
      { key: "2", hand: "left", finger: "ring", row: "num", col: 2 },
    ],
  };
}

/**
 * Seeds a deterministic multi-session SQLite DB covering SFB/ALT/ROLL,
 * rollover overlap, SHIFT_DROP, OFF_BY_ONE_NUM, ROW_MEMORY_DRIFT, quartiles Q1-Q4,
 * and yoon vs single kana attempts so every eval reference query returns rows.
 */
export function seedEvalFixtureDatabase(dbPath: string, repoRoot: string): void {
  const db = new TypingDatabase(dbPath);
  try {
    db.seedFromFiles(repoRoot);
    db.saveLayout(buildEvalLayout());

    const basePattern: Array<{
      expected: string;
      actual: string;
      correct: boolean;
      iki: number;
      dwell: number;
      flight: number;
      shift: boolean;
      category: "alpha" | "number" | "symbol";
    }> = [
      { expected: "a", actual: "a", correct: true, iki: 165, dwell: 80, flight: 85, shift: false, category: "alpha" },
      { expected: "e", actual: "e", correct: true, iki: 220, dwell: 85, flight: 135, shift: false, category: "alpha" },
      { expected: "d", actual: "d", correct: true, iki: 280, dwell: 92, flight: 188, shift: false, category: "alpha" }, // SFB e->d
      { expected: "c", actual: "x", correct: false, iki: 340, dwell: 110, flight: 230, shift: false, category: "alpha" }, // SFB d->c
      { expected: "k", actual: "k", correct: true, iki: 150, dwell: 95, flight: -25, shift: false, category: "alpha" }, // rollover ALT
      { expected: "i", actual: "i", correct: true, iki: 230, dwell: 88, flight: 142, shift: false, category: "alpha" }, // SFB k->i
      { expected: "u", actual: "j", correct: false, iki: 310, dwell: 105, flight: 205, shift: false, category: "alpha" },
      { expected: "j", actual: "j", correct: true, iki: 255, dwell: 90, flight: -15, shift: false, category: "alpha" }, // rollover SFB u->j
      { expected: "A", actual: "a", correct: false, iki: 360, dwell: 100, flight: 260, shift: true, category: "alpha" }, // SHIFT_DROP
      { expected: "f", actual: "f", correct: true, iki: 175, dwell: 82, flight: 93, shift: false, category: "alpha" },
      { expected: "r", actual: "r", correct: true, iki: 245, dwell: 86, flight: 159, shift: false, category: "alpha" }, // SFB f->r
      { expected: "g", actual: "g", correct: true, iki: 265, dwell: 94, flight: 171, shift: false, category: "alpha" }, // SFB r->g
      { expected: "n", actual: "n", correct: true, iki: 140, dwell: 96, flight: -30, shift: false, category: "alpha" }, // rollover ALT
      { expected: "o", actual: "o", correct: true, iki: 190, dwell: 84, flight: 106, shift: false, category: "alpha" },
      { expected: ".", actual: "z", correct: false, iki: 390, dwell: 108, flight: 282, shift: false, category: "symbol" }, // ROW_MEMORY_DRIFT
      { expected: "1", actual: "2", correct: false, iki: 320, dwell: 95, flight: 225, shift: false, category: "number" }, // OFF_BY_ONE_NUM
      { expected: "s", actual: "s", correct: true, iki: 180, dwell: 78, flight: 102, shift: false, category: "alpha" },
      { expected: "l", actual: "l", correct: true, iki: 170, dwell: 76, flight: 94, shift: false, category: "alpha" },
    ];

    for (let sIdx = 0; sIdx < 3; sIdx++) {
      const keystrokes: KeystrokeRecord[] = [];
      let prevKey: string | null = null;
      let seqNo = 0;

      for (let q = 1; q <= 4; q++) {
        const fatigueOffset = (q - 1) * 28 + sIdx * 10;
        for (const item of basePattern) {
          const isFirst = seqNo === 0;
          const ikiMs = isFirst ? 0 : item.iki + fatigueOffset;
          const flightMs = isFirst ? null : item.flight + (item.flight < 0 ? 0 : Math.floor(fatigueOffset / 2));
          keystrokes.push({
            sentenceIndex: q - 1,
            seqNo,
            expectedKey: item.expected,
            actualKey: item.actual,
            isCorrect: item.correct,
            prevKey,
            ikiMs,
            dwellMs: item.dwell + Math.floor(fatigueOffset / 4),
            flightMs,
            keyCategory: item.category,
            quartile: q,
            kanaContext: "あ",
            shiftKey: item.shift,
          });
          prevKey = item.expected;
          seqNo += 1;
        }
      }

      const kanaAttempts: KanaAttemptRecord[] = [
        { sentenceIndex: 0, tokenIndex: 0, kana: "あ", chosenPattern: "a", prevKey: null, nextKana: "しゃ", totalMs: 170, keyCount: 1, mistakeCount: 0, isClean: true, candidateCount: 1 },
        { sentenceIndex: 0, tokenIndex: 1, kana: "しゃ", chosenPattern: "sya", prevKey: "a", nextKana: "か", totalMs: 490 + sIdx * 20, keyCount: 3, mistakeCount: sIdx === 0 ? 1 : 0, isClean: sIdx !== 0, candidateCount: 2 },
        { sentenceIndex: 1, tokenIndex: 0, kana: "きょ", chosenPattern: "kyo", prevKey: "a", nextKana: "う", totalMs: 520 + sIdx * 15, keyCount: 3, mistakeCount: 1, isClean: false, candidateCount: 1 },
        { sentenceIndex: 1, tokenIndex: 1, kana: "ん", chosenPattern: "nn", prevKey: "o", nextKana: "あ", totalMs: 260, keyCount: 2, mistakeCount: 0, isClean: true, candidateCount: 2 },
        { sentenceIndex: 2, tokenIndex: 0, kana: "っ", chosenPattern: "t", prevKey: "a", nextKana: "た", totalMs: 210, keyCount: 1, mistakeCount: 0, isClean: true, candidateCount: 2 },
      ];

      const correctCount = keystrokes.filter((k) => k.isCorrect).length;
      const mistakeCount = keystrokes.length - correctCount;
      const durationMs = keystrokes.reduce((acc, k) => acc + k.ikiMs, 0);
      const submission: SessionSubmission = {
        problemSetId: `eval-set-${sIdx + 1}`,
        problemTitle: `評価フィクスチャ #${sIdx + 1}`,
        layoutId: "custom-default",
        startedAt: `2026-12-1${sIdx + 5}T0${sIdx + 1}:00:00.000Z`,
        endedAt: `2026-12-1${sIdx + 5}T0${sIdx + 1}:00:25.000Z`,
        durationMs: Math.max(durationMs, 1000),
        sentenceCount: 4,
        keyCount: keystrokes.length,
        correctCount,
        mistakeCount,
        accuracy: correctCount / keystrokes.length,
        kps: correctCount / Math.max(durationMs / 1000, 1),
        inputMode: "romaji",
        keystrokes,
        kanaAttempts,
      };
      db.saveSession(submission);
    }
  } finally {
    db.close();
  }
}

function numbersClose(a: number, b: number): boolean {
  const absDiff = Math.abs(a - b);
  if (absDiff <= 0.015) return true;
  const denom = Math.max(Math.abs(a), Math.abs(b), 1);
  return absDiff / denom <= 0.02;
}

function answerContainsNumber(answer: string, value: number): boolean {
  const candidates = new Set<string>([
    String(value),
    Number.isInteger(value) ? String(value) : value.toFixed(1),
    Number.isInteger(value) ? String(value) : value.toFixed(2),
    Number.isInteger(value) ? String(value) : value.toFixed(3),
    String(Math.round(value)),
    String(Math.round(value * 100)), // percentage formatting
  ]);
  for (const token of candidates) {
    if (token.length > 0 && answer.includes(token)) return true;
  }
  return false;
}

export function scoreEvalCase(
  spec: EvalQuestionSpec,
  response: AgentQueryResponse,
  referenceRows: Array<Record<string, unknown>>,
  latencyMs: number
): EvalCaseResult {
  const executionOk = response.ok && response.rows.length > 0;

  let routeMatched = false;
  if (spec.expectedMode === "view") {
    routeMatched =
      response.mode === "view" &&
      response.viewName !== undefined &&
      spec.expectedViews.includes(response.viewName);
  } else {
    routeMatched =
      (response.mode === "adhoc" && response.ok) ||
      (response.mode === "view" &&
        response.viewName !== undefined &&
        spec.expectedViews.includes(response.viewName));
  }

  let matchedChecks = 0;
  let totalChecks = 0;
  let groundedChecks = 0;
  let groundingTotal = 0;

  const refTop = referenceRows.slice(0, 3);
  for (const refRow of refTop) {
    const keyVal = refRow[spec.keyField];
    const matchedRow = response.rows.find((row) => String(row[spec.keyField]) === String(keyVal));
    for (const field of spec.numericFields) {
      const refNum = refRow[field];
      if (typeof refNum !== "number" || !Number.isFinite(refNum)) continue;
      totalChecks += 1;
      const gotNum = matchedRow?.[field];
      if (typeof gotNum === "number" && numbersClose(gotNum, refNum)) {
        matchedChecks += 1;
      }
      if (refRow === refTop[0]) {
        groundingTotal += 1;
        if (answerContainsNumber(response.answer, refNum)) {
          groundedChecks += 1;
        }
      }
    }
  }

  const numericMatchRate = totalChecks > 0 ? matchedChecks / totalChecks : executionOk ? 1 : 0;
  const groundedInAnswer = groundingTotal === 0 ? executionOk : groundedChecks > 0;

  return {
    id: spec.id,
    category: spec.category,
    question: spec.question,
    executionOk,
    routeMatched,
    numericMatchRate: Math.round(numericMatchRate * 1000) / 1000,
    groundedInAnswer,
    repairAttempts: response.repairAttempts,
    latencyMs: Math.round(latencyMs * 100) / 100,
    mode: response.mode,
    ...(response.viewName ? { viewName: response.viewName } : {}),
    ...(response.malloySnippet ? { malloySnippet: response.malloySnippet } : {}),
    ...(response.error ? { error: response.error } : {}),
  };
}

export function summarizeSuiteReport(
  model: string,
  provider: string,
  results: EvalCaseResult[]
): EvalSuiteReport {
  const n = Math.max(results.length, 1);
  const latencies = results.map((r) => r.latencyMs).sort((a, b) => a - b);
  const p95Idx = Math.min(latencies.length - 1, Math.max(0, Math.ceil(0.95 * latencies.length) - 1));
  return {
    model,
    provider,
    totalCases: results.length,
    executionRate: Math.round((results.filter((r) => r.executionOk).length / n) * 1000) / 1000,
    routeAccuracy: Math.round((results.filter((r) => r.routeMatched).length / n) * 1000) / 1000,
    avgNumericMatchRate:
      Math.round((results.reduce((acc, r) => acc + r.numericMatchRate, 0) / n) * 1000) / 1000,
    groundingRate: Math.round((results.filter((r) => r.groundedInAnswer).length / n) * 1000) / 1000,
    avgRepairAttempts:
      Math.round((results.reduce((acc, r) => acc + r.repairAttempts, 0) / n) * 100) / 100,
    avgLatencyMs: Math.round((results.reduce((acc, r) => acc + r.latencyMs, 0) / n) * 100) / 100,
    p95LatencyMs: latencies[p95Idx] ?? 0,
    results,
  };
}

export function formatEvalReportMarkdown(reports: EvalSuiteReport[]): string {
  const lines: string[] = [
    "# Typing Summary Local LLM Eval Report",
    "",
    "| Model | Provider | Cases | Exec Rate | Route Acc | Numeric Match | Grounding | Avg Repairs | Avg ms | p95 ms |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];

  for (const r of reports) {
    lines.push(
      `| \`${r.model}\` | ${r.provider} | ${r.totalCases} | ${(r.executionRate * 100).toFixed(1)}% | ${(r.routeAccuracy * 100).toFixed(1)}% | ${(r.avgNumericMatchRate * 100).toFixed(1)}% | ${(r.groundingRate * 100).toFixed(1)}% | ${r.avgRepairAttempts.toFixed(2)} | ${r.avgLatencyMs.toFixed(1)} | ${r.p95LatencyMs.toFixed(1)} |`
    );
  }

  for (const r of reports) {
    const failures = r.results.filter((c) => !c.executionOk || !c.routeMatched || c.numericMatchRate < 0.9);
    if (failures.length === 0) continue;
    lines.push("", `## Deviations (${r.model})`, "");
    for (const f of failures) {
      lines.push(
        `- **${f.id}** (${f.category}): exec=${f.executionOk}, route=${f.routeMatched} (mode=${f.mode}, view=${f.viewName ?? "-"}), num=${(f.numericMatchRate * 100).toFixed(0)}%, repairs=${f.repairAttempts}${f.error ? ` — ${f.error}` : ""}`
      );
    }
  }

  return lines.join("\n") + "\n";
}
