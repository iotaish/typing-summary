import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { RomajiAutomaton } from "../src/client/engine.ts";
import { TypingDatabase } from "../src/server/db.ts";
import type { RomajiTable, SessionSubmission } from "../src/shared/types.ts";

const REPO_ROOT = resolve(import.meta.dir, "..");
const romajiTable = Bun.YAML.parse(
  readFileSync(join(REPO_ROOT, "config", "romaji.yaml"), "utf-8")
) as RomajiTable;

describe("RomajiAutomaton", () => {
  test("tokenizes digraphs, sokuon, single-n candidates, and punctuation", () => {
    const automaton = new RomajiAutomaton(romajiTable);
    const tokens = automaton.tokenize("しゃっかん。");

    expect(tokens.map((t) => t.kana)).toEqual(["しゃ", "っ", "か", "ん", "。"]);
    expect(tokens[0]?.candidates).toContain("sha");
    expect(tokens[0]?.candidates).toContain("sya");
    expect(tokens[1]?.candidates).toContain("k");
    expect(tokens[1]?.candidates).toContain("xtu");
    expect(tokens[4]?.category).toBe("symbol");
  });

  test("handles normal feedKey progression, primary expected char, and sentence completion", () => {
    const automaton = new RomajiAutomaton(romajiTable);
    automaton.loadSentence("かき");

    expect(automaton.getPrimaryExpectedChar()).toBe("k");
    const r1 = automaton.feedKey("k");
    expect(r1.accepted).toBe(true);
    expect(r1.completedToken).toBeNull();
    expect(automaton.getPrimaryExpectedChar()).toBe("a");

    const miss = automaton.feedKey("x");
    expect(miss.accepted).toBe(false);
    expect(miss.expectedChar).toBe("a");

    const r2 = automaton.feedKey("a");
    expect(r2.accepted).toBe(true);
    expect(r2.completedToken?.kana).toBe("か");
    expect(r2.completedToken?.chosenPattern).toBe("ka");
    expect(r2.sentenceDone).toBe(false);

    expect(automaton.feedKey("k").accepted).toBe(true);
    const r4 = automaton.feedKey("i");
    expect(r4.accepted).toBe(true);
    expect(r4.completedToken?.kana).toBe("き");
    expect(r4.sentenceDone).toBe(true);
  });

  test("resolves implicit single 'n' before safe consonant", () => {
    const automaton = new RomajiAutomaton(romajiTable);
    automaton.loadSentence("かんた");

    expect(automaton.feedKey("k").accepted).toBe(true);
    expect(automaton.feedKey("a").accepted).toBe(true);

    // First 'n' is ambiguous between 'n' and 'nn'
    const n1 = automaton.feedKey("n");
    expect(n1.accepted).toBe(true);
    expect(n1.completedToken).toBeNull();

    // Typing 't' directly triggers implicit resolution of 'ん' -> 'n'
    const directT = automaton.feedKey("t");
    expect(directT.accepted).toBe(false);

    const implicit = automaton.tryImplicitN("t");
    expect(implicit).not.toBeNull();
    expect(implicit?.accepted).toBe(true);
    expect(implicit?.completedToken?.kana).toBe("ん");
    expect(implicit?.completedToken?.chosenPattern).toBe("n");
    expect(automaton.getPrimaryExpectedChar()).toBe("a");

    const finalA = automaton.feedKey("a");
    expect(finalA.accepted).toBe(true);
    expect(finalA.sentenceDone).toBe(true);
  });

  test("excludes single 'n' candidate before vowel or blocked char during tokenization", () => {
    const automaton = new RomajiAutomaton(romajiTable);
    const vowelNext = automaton.tokenize("たんい");
    expect(vowelNext[1]?.kana).toBe("ん");
    expect(vowelNext[1]?.candidates).not.toContain("n");
    expect(vowelNext[1]?.candidates).toContain("nn");

    const consonantNext = automaton.tokenize("かんた");
    expect(consonantNext[1]?.kana).toBe("ん");
    expect(consonantNext[1]?.candidates[0]).toBe("n");
  });
});

describe("TypingDatabase", () => {
  let tempDir: string;
  let db: TypingDatabase;

  beforeEach(() => {
    tempDir = mkdtempSync(join(tmpdir(), "typing-summary-test-"));
    db = new TypingDatabase(join(tempDir, "test.db"));
  });

  afterEach(() => {
    db.close();
    rmSync(tempDir, { recursive: true, force: true });
  });

  test("initializes schema and seeds problem sets and default layout", () => {
    db.seedFromFiles(REPO_ROOT);

    const problems = db.getProblemSets();
    expect(problems.length).toBeGreaterThan(0);

    const layout = db.getLayout("custom-default");
    expect(layout).not.toBeNull();
    expect(layout?.id).toBe("custom-default");
  });

  test("saves a session and returns it from getRecentSessions", () => {
    db.seedFromFiles(REPO_ROOT);

    const submission: SessionSubmission = {
      problemSetId: "story-midnight-konbini",
      problemTitle: "テスト問題",
      layoutId: "custom-default",
      startedAt: "2026-12-20T01:00:00.000Z",
      endedAt: "2026-12-20T01:00:05.000Z",
      durationMs: 5000,
      sentenceCount: 1,
      keyCount: 2,
      correctCount: 2,
      mistakeCount: 0,
      accuracy: 1,
      kps: 0.4,
      inputMode: "romaji",
      keystrokes: [
        {
          sentenceIndex: 0,
          seqNo: 1,
          expectedKey: "k",
          actualKey: "k",
          isCorrect: true,
          prevKey: null,
          ikiMs: 0,
          keyCategory: "kana",
          quartile: 1,
          kanaContext: "か",
          physicalCode: "KeyK",
          shiftKey: false,
        },
        {
          sentenceIndex: 0,
          seqNo: 2,
          expectedKey: "a",
          actualKey: "a",
          isCorrect: true,
          prevKey: "k",
          ikiMs: 180,
          keyCategory: "kana",
          quartile: 1,
          kanaContext: "か",
          physicalCode: "KeyA",
          shiftKey: false,
        },
      ],
      kanaAttempts: [
        {
          sentenceIndex: 0,
          tokenIndex: 0,
          kana: "か",
          chosenPattern: "ka",
          prevKey: null,
          nextKana: null,
          totalMs: 180,
          keyCount: 2,
          mistakeCount: 0,
          isClean: true,
          candidateCount: 2,
        },
      ],
    };

    const sessionId = db.saveSession(submission);
    expect(sessionId).toBe(1);

    const recent = db.getRecentSessions(10);
    expect(recent).toHaveLength(1);
    expect(recent[0]?.id).toBe(1);
    expect(recent[0]?.problem_set_id).toBe("story-midnight-konbini");
    expect(recent[0]?.key_count).toBe(2);
    expect(recent[0]?.input_mode).toBe("romaji");

    const strokeCount = db.db
      .query<{ cnt: number }, []>("SELECT COUNT(*) AS cnt FROM keystrokes")
      .get();
    expect(strokeCount?.cnt).toBe(2);
  });
});
