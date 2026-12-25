import type { FingerName, HandSide, KeyMappingEntry } from "../shared/types.ts";

export interface HomePositionMark {
  key: string;
  hand: HandSide;
  finger: FingerName;
}

const MISSING_COL = 99;

function colOf(entry: KeyMappingEntry): number {
  return entry.col ?? MISSING_COL;
}

/**
 * 配列データ（hand / finger / row / col）から、左右の人差し指のホームポジション
 * （突起キーに相当する F / J 位置）を導出する。
 *
 * - 対象は `row === "home"` かつ Shift 不要の左右人差し指（`finger === "index"`）のキー。
 * - 人差し指が複数列を担当する配列では、同手の中指のホームキーに最も近い列を定位置とする
 *   （QWERTY なら左人差し指=`F`、右人差し指=`J`。内側の `G` / `H` はストレッチのため除外）。
 * - 同手に中指のホームキーがないカスタム配列では、その手のホーム段キーの列の平均を基準とする。
 * - 基準からの距離が同点の場合は、左手は小さい列、右手は大きい列（いずれも中指側）を優先する。
 */
export function computeHomePositions(keys: KeyMappingEntry[]): HomePositionMark[] {
  const homeKeys = keys.filter(
    (k) => k.row === "home" && !k.needsShift && k.hand !== "thumb" && k.finger !== "thumb"
  );

  const anchorByHand = new Map<HandSide, number>();
  for (const hand of ["left", "right"] as const) {
    const handKeys = homeKeys.filter((k) => k.hand === hand);
    if (handKeys.length === 0) continue;
    const middleKeys = handKeys.filter((k) => k.finger === "middle");
    const basis = middleKeys.length > 0 ? middleKeys : handKeys;
    const mean = basis.reduce((sum, k) => sum + colOf(k), 0) / basis.length;
    anchorByHand.set(hand, mean);
  }

  const indexHomeKeys = homeKeys.filter((k) => k.finger === "index");
  const groups = new Map<string, KeyMappingEntry[]>();
  for (const entry of indexHomeKeys) {
    const groupId = `${entry.hand}:${entry.finger}`;
    const group = groups.get(groupId);
    if (group) {
      group.push(entry);
    } else {
      groups.set(groupId, [entry]);
    }
  }

  const marks: HomePositionMark[] = [];
  for (const group of groups.values()) {
    const hand = group[0].hand;
    const anchor = anchorByHand.get(hand) ?? 0;
    let best = group[0];
    for (const candidate of group) {
      const distance = Math.abs(colOf(candidate) - anchor);
      const bestDistance = Math.abs(colOf(best) - anchor);
      const closerInner =
        distance === bestDistance &&
        (hand === "left" ? colOf(candidate) < colOf(best) : colOf(candidate) > colOf(best));
      if (distance < bestDistance || closerInner) {
        best = candidate;
      }
    }
    marks.push({ key: best.key.toLowerCase(), hand: best.hand, finger: best.finger });
  }
  return marks;
}
