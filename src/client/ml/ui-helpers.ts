import type { KeystrokeRecord, MlPrediction } from "../../shared/types.ts";

export type RiskLevel = "low" | "medium" | "high";
export type FatigueLevel = "low" | "medium" | "high";

export function classifyRiskLevel(slipProb: number): RiskLevel {
  if (!Number.isFinite(slipProb) || slipProb < 0.25) return "low";
  if (slipProb < 0.5) return "medium";
  return "high";
}

export function classifyFatigueLevel(fatigueScore: number): FatigueLevel {
  if (!Number.isFinite(fatigueScore) || fatigueScore < 0.4) return "low";
  if (fatigueScore < 0.65) return "medium";
  return "high";
}

export interface RiskTimelinePoint {
  strokeIndex: number;
  slipProb: number;
  fatigueScore: number;
  nextExpectedKey: string;
  isMistake: boolean;
  expectedKey: string;
  actualKey: string;
  ikiMs: number;
}

export interface RiskTimelineSummary {
  points: RiskTimelinePoint[];
  totalMistakes: number;
  flaggedBeforeMistake: number;
  maxSlipProb: number;
  avgFatigue: number;
  horizonK: number;
}

/**
 * Projects live ML predictions onto recorded session keystrokes for post-session
 * replay visualization and pre-mistake lead-time warning metrics.
 */
export function buildRiskTimelineModel(
  keystrokes: KeystrokeRecord[],
  predictions: MlPrediction[],
  options?: { highThreshold?: number; horizonK?: number }
): RiskTimelineSummary {
  const highThreshold = options?.highThreshold ?? 0.5;
  const horizonK = Math.max(1, Math.floor(options?.horizonK ?? 3));

  if (predictions.length === 0) {
    return {
      points: [],
      totalMistakes: keystrokes.filter((k) => !k.isCorrect).length,
      flaggedBeforeMistake: 0,
      maxSlipProb: 0,
      avgFatigue: 0,
      horizonK,
    };
  }

  const predByStep = new Map<number, MlPrediction>();
  for (const pred of predictions) {
    predByStep.set(pred.stepIndex, pred);
  }

  const points: RiskTimelinePoint[] = [];
  let maxSlipProb = 0;
  let fatigueSum = 0;

  for (const pred of predictions) {
    const stroke = keystrokes[pred.stepIndex];
    const point: RiskTimelinePoint = {
      strokeIndex: pred.stepIndex,
      slipProb: pred.slipProb,
      fatigueScore: pred.fatigueScore,
      nextExpectedKey: pred.nextExpectedKey,
      isMistake: stroke ? !stroke.isCorrect : false,
      expectedKey: stroke?.expectedKey ?? pred.nextExpectedKey,
      actualKey: stroke?.actualKey ?? "",
      ikiMs: stroke?.ikiMs ?? 0,
    };
    points.push(point);
    if (pred.slipProb > maxSlipProb) maxSlipProb = pred.slipProb;
    fatigueSum += pred.fatigueScore;
  }

  points.sort((a, b) => a.strokeIndex - b.strokeIndex);

  let totalMistakes = 0;
  let flaggedBeforeMistake = 0;
  for (let i = 0; i < keystrokes.length; i++) {
    const stroke = keystrokes[i]!;
    if (stroke.isCorrect) continue;
    totalMistakes += 1;

    const start = Math.max(0, i - horizonK);
    let flagged = false;
    for (let j = start; j < i; j++) {
      const prevPred = predByStep.get(j);
      if (prevPred && prevPred.slipProb >= highThreshold) {
        flagged = true;
        break;
      }
    }
    if (flagged) flaggedBeforeMistake += 1;
  }

  return {
    points,
    totalMistakes,
    flaggedBeforeMistake,
    maxSlipProb,
    avgFatigue: fatigueSum / points.length,
    horizonK,
  };
}
