import { describe, expect, test } from "bun:test";
import {
  KeystrokeBiomechanicsTracker,
  sanitizeDwellMs,
  sanitizeFlightMs,
} from "../src/client/biomechanics.ts";
import type { KeystrokeRecord } from "../src/shared/types.ts";

function makeRecord(seqNo: number, key: string, ikiMs: number, code?: string): KeystrokeRecord {
  return {
    sentenceIndex: 0,
    seqNo,
    expectedKey: key,
    actualKey: key,
    isCorrect: true,
    prevKey: null,
    ikiMs,
    keyCategory: "kana",
    quartile: 1,
    kanaContext: key,
    physicalCode: code,
    shiftKey: false,
  };
}

describe("timing sanitizers", () => {
  test("sanitizeDwellMs enforces [0, 5000] bounds and rounds to 2 decimals", () => {
    expect(sanitizeDwellMs(82.345)).toBe(82.35);
    expect(sanitizeDwellMs(0)).toBe(0);
    expect(sanitizeDwellMs(5000)).toBe(5000);
    expect(sanitizeDwellMs(-0.1)).toBeNull();
    expect(sanitizeDwellMs(5000.1)).toBeNull();
    expect(sanitizeDwellMs(Number.NaN)).toBeNull();
    expect(sanitizeDwellMs(Number.POSITIVE_INFINITY)).toBeNull();
    expect(sanitizeDwellMs(null)).toBeNull();
    expect(sanitizeDwellMs(undefined)).toBeNull();
  });

  test("sanitizeFlightMs preserves negative rollover, rejects < -2000, and clamps > 10000", () => {
    expect(sanitizeFlightMs(-42.678)).toBe(-42.68);
    expect(sanitizeFlightMs(-2000)).toBe(-2000);
    expect(sanitizeFlightMs(-2000.1)).toBeNull();
    expect(sanitizeFlightMs(125.4)).toBe(125.4);
    expect(sanitizeFlightMs(12345)).toBe(10000);
    expect(sanitizeFlightMs(Number.NaN)).toBeNull();
    expect(sanitizeFlightMs(null)).toBeNull();
  });
});

describe("KeystrokeBiomechanicsTracker", () => {
  test("tracks sequential typing with positive flightMs and identity dwell+flight == iki", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "k", 0, "KeyK");
    const r2 = makeRecord(2, "a", 180, "KeyA");

    tracker.onKeyDown(r1, 1000, "KeyK", "k");
    tracker.onKeyUp(1075.25, "KeyK", "k");
    tracker.onKeyDown(r2, 1180, "KeyA", "a");
    tracker.onKeyUp(1265, "KeyA", "a");

    expect(r1.dwellMs).toBe(75.25);
    expect(r1.flightMs).toBeNull();
    expect(r2.dwellMs).toBe(85);
    expect(r2.flightMs).toBe(104.75);
    expect((r1.dwellMs ?? 0) + (r2.flightMs ?? 0)).toBeCloseTo(r2.ikiMs, 2);
  });

  test("tracks 2-key and 3-key rollover with retroactive negative flightMs", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "k", 0, "KeyK");
    const r2 = makeRecord(2, "a", 70, "KeyA");
    const r3 = makeRecord(3, "s", 60, "KeyS");

    // Hold K, press A before K release, press S before A release
    tracker.onKeyDown(r1, 1000, "KeyK", "k");
    tracker.onKeyDown(r2, 1070, "KeyA", "a");
    tracker.onKeyDown(r3, 1130, "KeyS", "s");

    // Flight times are pending until previous keys are released
    expect(r2.flightMs).toBeNull();
    expect(r3.flightMs).toBeNull();

    // Release out of order: A released first, then K, then S
    tracker.onKeyUp(1180, "KeyA", "a");
    expect(r2.dwellMs).toBe(110);
    expect(r3.flightMs).toBe(-50); // 1130 - 1180

    tracker.onKeyUp(1120, "KeyK", "k");
    expect(r1.dwellMs).toBe(120);
    expect(r2.flightMs).toBe(-50); // 1070 - 1120

    tracker.onKeyUp(1230, "KeyS", "s");
    expect(r3.dwellMs).toBe(100);

    expect((r1.dwellMs ?? 0) + (r2.flightMs ?? 0)).toBeCloseTo(r2.ikiMs, 2);
    expect((r2.dwellMs ?? 0) + (r3.flightMs ?? 0)).toBeCloseTo(r3.ikiMs, 2);
  });

  test("matches keyup by physicalCode even when Shift is released before letter key", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "A", 0, "KeyA");

    tracker.onKeyDown(r1, 500, "KeyA", "A");
    tracker.onKeyUp(590, "KeyA", "a");

    expect(r1.dwellMs).toBe(90);
  });

  test("falls back to lowercase key matching when physicalCode is empty", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "B", 0, "");

    tracker.onKeyDown(r1, 200, "", "B");
    tracker.onKeyUp(265, "", "b");

    expect(r1.dwellMs).toBe(65);
  });

  test("handles missed keyup (>5000ms -> null) and repeated press without corrupting dwell", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "k", 0, "KeyK");
    tracker.onKeyDown(r1, 100, "KeyK", "k");
    tracker.onKeyUp(5200, "KeyK", "k");
    expect(r1.dwellMs).toBeNull();

    const r2 = makeRecord(2, "a", 150, "KeyA");
    const r3 = makeRecord(3, "a", 120, "KeyA");
    tracker.onKeyDown(r2, 6000, "KeyA", "a");
    // Missed keyup for r2 before pressing A again
    tracker.onKeyDown(r3, 6120, "KeyA", "a");
    tracker.onKeyUp(6200, "KeyA", "a");

    expect(r2.dwellMs).toBeNull();
    expect(r3.dwellMs).toBe(80);
    expect(r3.flightMs).toBeNull();
  });

  test("clears active holds on blur and clears all state on reset", () => {
    const tracker = new KeystrokeBiomechanicsTracker();
    const r1 = makeRecord(1, "k", 0, "KeyK");
    tracker.onKeyDown(r1, 100, "KeyK", "k");
    tracker.onWindowBlur();
    tracker.onKeyUp(200, "KeyK", "k");
    expect(r1.dwellMs).toBeNull();

    const r2 = makeRecord(2, "a", 100, "KeyA");
    tracker.onKeyDown(r2, 300, "KeyA", "a");
    tracker.onKeyUp(350, "KeyA", "a");
    tracker.reset();

    const r3 = makeRecord(3, "s", 100, "KeyS");
    tracker.onKeyDown(r3, 500, "KeyS", "s");
    expect(r3.flightMs).toBeNull();
  });
});
