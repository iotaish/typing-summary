import { describe, expect, test } from "bun:test";
import { buildSweepEntriesFromRows } from "../src/client/calibration-view.ts";

describe("buildSweepEntriesFromRows", () => {
  test("数字段を明示入力した場合は入力内容そのままを calibrated として登録し、1〜0 を自動補完しない", () => {
    const entries = buildSweepEntriesFromRows({
      num: "1234567890-=",
      top: "qwertyuiop",
      home: "asdfghjkl;",
      bottom: "zxcvbnm,./",
    });
    const numKeys = entries.filter((e) => e.row === "num");
    expect(numKeys.map((e) => e.key)).toEqual([
      "1",
      "2",
      "3",
      "4",
      "5",
      "6",
      "7",
      "8",
      "9",
      "0",
      "-",
      "=",
    ]);
    expect(numKeys.every((e) => e.source === "calibrated")).toBe(true);
    expect(numKeys[10]).toMatchObject({ key: "-", hand: "right", finger: "pinky", col: 11 });
    expect(numKeys[11]).toMatchObject({ key: "=", hand: "right", finger: "pinky", col: 12 });
  });

  test("数字段が空欄かつ他の段が入力されている場合は、未使用の 1〜0 を preset として自動補完する", () => {
    const entries = buildSweepEntriesFromRows({
      num: "",
      top: "qwertyuiop",
      home: "asdfghjkl1",
      bottom: "zxcvbnm,./",
    });
    const numKeys = entries.filter((e) => e.row === "num");
    expect(numKeys.map((e) => e.key)).toEqual(["2", "3", "4", "5", "6", "7", "8", "9", "0"]);
    expect(numKeys.every((e) => e.source === "preset")).toBe(true);
  });

  test("短縮数字段を明示入力した場合は余計な数字キーを自動補完しない", () => {
    const entries = buildSweepEntriesFromRows({
      num: "67890",
      home: "asdfghjkl;",
    });
    const numKeys = entries.filter((e) => e.row === "num");
    expect(numKeys.map((e) => e.key)).toEqual(["6", "7", "8", "9", "0"]);
    expect(numKeys.every((e) => e.source === "calibrated")).toBe(true);
  });

  test("全段が空欄の場合は空配列を返す", () => {
    expect(buildSweepEntriesFromRows({})).toEqual([]);
    expect(buildSweepEntriesFromRows({ num: "   ", top: "", home: "", bottom: "" })).toEqual([]);
  });
});
