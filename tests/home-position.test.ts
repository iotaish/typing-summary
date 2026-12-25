import { describe, expect, test } from "bun:test";
import { computeHomePositions } from "../src/client/home-position.ts";
import type { FingerName, HandSide, KeyMappingEntry } from "../src/shared/types.ts";

const COL_TO_HAND_FINGER: Array<{ hand: HandSide; finger: FingerName }> = [
  { hand: "left", finger: "pinky" },
  { hand: "left", finger: "ring" },
  { hand: "left", finger: "middle" },
  { hand: "left", finger: "index" },
  { hand: "left", finger: "index" },
  { hand: "right", finger: "index" },
  { hand: "right", finger: "index" },
  { hand: "right", finger: "middle" },
  { hand: "right", finger: "ring" },
  { hand: "right", finger: "pinky" },
];

function expandRows(rows: Record<string, string[]>): KeyMappingEntry[] {
  const keys: KeyMappingEntry[] = [];
  for (const [rowName, chars] of Object.entries(rows)) {
    chars.forEach((ch, idx) => {
      const assignment = COL_TO_HAND_FINGER[idx] ?? { hand: "right", finger: "pinky" };
      keys.push({
        key: ch.toLowerCase(),
        hand: assignment.hand,
        finger: assignment.finger,
        row: rowName as KeyMappingEntry["row"],
        col: idx + 1,
        layer: "base",
        needsShift: false,
        source: "preset",
      });
    });
  }
  return keys;
}

const QWERTY_ROWS = {
  top: ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
  home: ["a", "s", "d", "f", "g", "h", "j", "k", "l", ";"],
  bottom: ["z", "x", "c", "v", "b", "n", "m", ",", ".", "/"],
};

const DVORAK_ROWS = {
  top: ["'", ",", ".", "p", "y", "f", "g", "c", "r", "l"],
  home: ["a", "o", "e", "u", "i", "d", "h", "t", "n", "s"],
  bottom: [";", "q", "j", "k", "x", "b", "m", "w", "v", "z"],
};

function markedKeys(keys: KeyMappingEntry[]): string[] {
  return computeHomePositions(keys)
    .map((mark) => mark.key)
    .sort();
}

describe("computeHomePositions", () => {
  test("QWERTY では左右人差し指の定位置2キー（F / J）だけに印が付き、他の指や G / H は除外される", () => {
    const marks = computeHomePositions(expandRows(QWERTY_ROWS));
    expect(markedKeys(expandRows(QWERTY_ROWS))).toEqual(["f", "j"]);
    const byKey = new Map(marks.map((m) => [m.key, m]));
    expect(byKey.get("f")).toEqual({ key: "f", hand: "left", finger: "index" });
    expect(byKey.get("j")).toEqual({ key: "j", hand: "right", finger: "index" });
    expect(byKey.has("g")).toBe(false);
    expect(byKey.has("h")).toBe(false);
    expect(byKey.has("a")).toBe(false);
    expect(byKey.has("s")).toBe(false);
    expect(byKey.has("d")).toBe(false);
    expect(byKey.has("k")).toBe(false);
    expect(byKey.has("l")).toBe(false);
    expect(byKey.has(";")).toBe(false);
  });

  test("Dvorak では左右人差し指の U / H だけが定位置となり、他の指や I / D は除外される", () => {
    expect(markedKeys(expandRows(DVORAK_ROWS))).toEqual(["h", "u"]);
  });

  test("人差し指が1列のみのカスタム配列でもその2キーだけが定位置になる", () => {
    // QWERTY のホーム段から G/H（人差し指のストレッチ列）を除いた8キー配置
    const keys = expandRows(QWERTY_ROWS).filter(
      (k) => !(k.row === "home" && (k.key === "g" || k.key === "h"))
    );
    expect(markedKeys(keys)).toEqual(["f", "j"]);
  });

  test("ホーム段がなければ空を返す", () => {
    expect(computeHomePositions(expandRows({ top: ["q", "w"] }))).toEqual([]);
    expect(computeHomePositions([])).toEqual([]);
  });

  test("Shift 必要のホーム段キーは定位置から除外される", () => {
    const keys = expandRows(QWERTY_ROWS).map((k) =>
      k.key === "f" ? { ...k, needsShift: true } : k
    );
    const marks = markedKeys(keys);
    expect(marks).not.toContain("f");
    expect(marks).toContain("g");
  });

  test("中指のホームキーがない配列ではその手のホーム段列の平均を基準に導出する", () => {
    const keys = expandRows(QWERTY_ROWS).filter(
      (k) => !(k.row === "home" && k.finger === "middle")
    );
    const marks = markedKeys(keys);
    // 左手のホーム段列は 1,2,4,5（平均3）→ 左人差し指は col4 の f が最近
    expect(marks).toContain("f");
    expect(marks).not.toContain("g");
    // 右手のホーム段列は 6,7,9,10（平均8）→ 右人差し指は col7 の j が最近
    expect(marks).toContain("j");
    expect(marks).not.toContain("h");
  });
});
