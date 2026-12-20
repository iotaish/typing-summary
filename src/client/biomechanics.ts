import type { KeystrokeRecord } from "../shared/types.ts";

export const DWELL_MIN_MS = 0;
export const DWELL_MAX_MS = 5000;
export const FLIGHT_MIN_MS = -2000;
export const FLIGHT_MAX_MS = 10000;

function roundTimingMs(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Sanitizes dwell time (keyup - keydown) to match config/ml-features.yaml.
 * Values outside [0, 5000] ms or non-finite values become null (missed keyup).
 */
export function sanitizeDwellMs(value: number | null | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  if (value < DWELL_MIN_MS || value > DWELL_MAX_MS) return null;
  return roundTimingMs(value);
}

/**
 * Sanitizes flight time (keydown[t] - keyup[t-1]) to match config/ml-features.yaml.
 * Values below -2000 ms or non-finite values become null; values above 10000 ms are clamped.
 */
export function sanitizeFlightMs(value: number | null | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  if (value < FLIGHT_MIN_MS) return null;
  const clamped = Math.min(value, FLIGHT_MAX_MS);
  return roundTimingMs(clamped);
}

function normalizeMatchKey(code: string | undefined, key: string): string {
  if (code && code.length > 0) return `code:${code}`;
  return `key:${key.toLowerCase()}`;
}

interface TrackedStroke {
  record: KeystrokeRecord;
  keydownPerfMs: number;
  keyupPerfMs: number | null;
  matchKey: string;
  nextStroke: TrackedStroke | null;
}

/**
 * Tracks keydown/keyup lifecycles to compute dwell time and flight time,
 * including retroactive negative flight time for N-key rollover typing.
 */
export class KeystrokeBiomechanicsTracker {
  private readonly activeByKey = new Map<string, TrackedStroke>();
  private lastStroke: TrackedStroke | null = null;

  public onKeyDown(
    record: KeystrokeRecord,
    perfMs: number,
    code?: string,
    key = record.actualKey
  ): void {
    record.dwellMs = null;
    record.flightMs = null;

    const matchKey = normalizeMatchKey(code, key);
    if (this.activeByKey.has(matchKey)) {
      this.activeByKey.delete(matchKey);
    }

    const entry: TrackedStroke = {
      record,
      keydownPerfMs: perfMs,
      keyupPerfMs: null,
      matchKey,
      nextStroke: null,
    };

    if (this.lastStroke !== null) {
      if (this.lastStroke.keyupPerfMs !== null) {
        record.flightMs = sanitizeFlightMs(perfMs - this.lastStroke.keyupPerfMs);
      } else {
        this.lastStroke.nextStroke = entry;
      }
    }

    this.activeByKey.set(matchKey, entry);
    this.lastStroke = entry;
  }

  public onKeyUp(perfMs: number, code?: string, key = ""): void {
    const matchKey = normalizeMatchKey(code, key);
    const entry = this.activeByKey.get(matchKey);
    if (!entry) return;

    this.activeByKey.delete(matchKey);
    entry.keyupPerfMs = perfMs;
    entry.record.dwellMs = sanitizeDwellMs(perfMs - entry.keydownPerfMs);

    if (entry.nextStroke !== null) {
      entry.nextStroke.record.flightMs = sanitizeFlightMs(
        entry.nextStroke.keydownPerfMs - perfMs
      );
      entry.nextStroke = null;
    }
  }

  public onWindowBlur(): void {
    this.activeByKey.clear();
  }

  public reset(): void {
    this.activeByKey.clear();
    this.lastStroke = null;
  }
}
