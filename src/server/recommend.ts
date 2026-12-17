import type {
  AppConfig,
  KeyMappingEntry,
  RomajiTable,
  SpellingCandidateStat,
  SpellingRecommendation,
} from "../shared/types.ts";

export interface RawKanaPatternRow {
  kana: string;
  chosen_pattern: string;
  prev_key: string | null;
  total_ms: number;
  is_clean: number;
}

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

function average(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

export class SpellingRecommender {
  private readonly romaji: RomajiTable;
  private readonly cfg: AppConfig["recommendation"];

  constructor(romaji: RomajiTable, config: AppConfig["recommendation"]) {
    this.romaji = romaji;
    this.cfg = config;
  }

  private getMultiPatternCandidates(): Map<string, string[]> {
    const map = new Map<string, string[]>();
    const add = (kana: string, patterns: string[]) => {
      if (patterns.length >= 2) {
        map.set(kana, patterns);
      }
    };

    for (const [k, p] of Object.entries(this.romaji.kana)) {
      add(k, p);
    }
    for (const [k, p] of Object.entries(this.romaji.digraphs)) {
      add(k, p);
    }
    return map;
  }

  private analyzeErgonomics(
    pattern: string,
    layoutMap: Map<string, KeyMappingEntry>
  ): {
    layoutMapped: boolean;
    sfbCount: number;
    alternationCount: number;
    layerShiftCount: number;
    ergonomicDeltaMs: number;
  } {
    const chars = [...pattern.toLowerCase()];
    const entries = chars.map((ch) => layoutMap.get(ch) ?? null);
    const allMapped = entries.length > 0 && entries.every((e) => e !== null);

    let sfbCount = 0;
    let alternationCount = 0;
    let layerShiftCount = 0;
    let ergonomicDeltaMs = 0;

    for (let i = 0; i < entries.length; i++) {
      const curr = entries[i];
      if (!curr) continue;
      if (curr.needsShift || (curr.layer && curr.layer !== "base")) {
        layerShiftCount++;
        ergonomicDeltaMs += this.cfg.layerShiftPenaltyMs;
      }
      if (i > 0 && entries[i - 1]) {
        const prev = entries[i - 1]!;
        if (prev.hand !== curr.hand) {
          alternationCount++;
          ergonomicDeltaMs -= this.cfg.alternationBonusMs;
        } else if (prev.finger === curr.finger && prev.key !== curr.key) {
          sfbCount++;
          ergonomicDeltaMs += this.cfg.sameFingerPenaltyMs;
        } else if (prev.hand === curr.hand && prev.finger !== curr.finger) {
          ergonomicDeltaMs -= this.cfg.sameHandRollBonusMs;
        }
      }
    }

    return {
      layoutMapped: allMapped,
      sfbCount,
      alternationCount,
      layerShiftCount,
      ergonomicDeltaMs,
    };
  }

  public recommend(
    attempts: RawKanaPatternRow[],
    layoutKeys: KeyMappingEntry[]
  ): SpellingRecommendation[] {
    const multiMap = this.getMultiPatternCandidates();
    const layoutMap = new Map<string, KeyMappingEntry>();
    for (const k of layoutKeys) {
      layoutMap.set(k.key.toLowerCase(), k);
    }

    const byKana = new Map<string, RawKanaPatternRow[]>();
    for (const row of attempts) {
      if (!multiMap.has(row.kana)) continue;
      const list = byKana.get(row.kana) ?? [];
      list.push(row);
      byKana.set(row.kana, list);
    }

    const recommendations: SpellingRecommendation[] = [];

    for (const [kana, candidatePatterns] of multiMap.entries()) {
      const rows = byKana.get(kana) ?? [];
      // Only include kana that either have recorded data or core priority multi-pattern kana when layout is mapped
      const isCore = ["し", "ち", "つ", "ふ", "じ", "ん", "しゃ", "ちゃ", "じゃ", "っ"].includes(kana);
      if (rows.length === 0 && (!isCore || layoutKeys.length === 0)) continue;

      const byPattern = new Map<string, RawKanaPatternRow[]>();
      for (const p of candidatePatterns) byPattern.set(p, []);
      for (const r of rows) {
        const list = byPattern.get(r.chosen_pattern) ?? [];
        list.push(r);
        byPattern.set(r.chosen_pattern, list);
      }

      const candidates: SpellingCandidateStat[] = candidatePatterns.map((pattern) => {
        const pRows = byPattern.get(pattern) ?? [];
        const durations = pRows.map((r) => r.total_ms);
        const mistakes = pRows.filter((r) => r.is_clean === 0).length;
        const med = median(durations);
        const avg = average(durations);
        const errRate = pRows.length > 0 ? mistakes / pRows.length : null;
        const ergo = this.analyzeErgonomics(pattern, layoutMap);

        // Empirical effective time adds expected mistake penalty
        const effectiveScoreMs =
          med !== null && errRate !== null
            ? med + this.cfg.mistakePenaltyMs * errRate
            : null;

        return {
          pattern,
          sampleCount: pRows.length,
          medianMs: med !== null ? Math.round(med) : null,
          avgMs: avg !== null ? Math.round(avg) : null,
          errorRate: errRate !== null ? Number(errRate.toFixed(4)) : null,
          effectiveScoreMs:
            effectiveScoreMs !== null ? Math.round(effectiveScoreMs) : null,
          layoutMapped: ergo.layoutMapped,
          sfbCount: ergo.sfbCount,
          alternationCount: ergo.alternationCount,
          layerShiftCount: ergo.layerShiftCount,
          keyLength: pattern.length,
        };
      });

      const measured = candidates.filter((c) => c.effectiveScoreMs !== null);
      let recommendedPattern = candidates[0].pattern;
      let confidence: SpellingRecommendation["confidence"] = "theoretical";
      let reason = "";
      let deltaMs: number | null = null;

      if (measured.length >= 2) {
        measured.sort((a, b) => (a.effectiveScoreMs ?? 0) - (b.effectiveScoreMs ?? 0));
        const best = measured[0];
        const second = measured[1];
        deltaMs = Math.round(
          (second.effectiveScoreMs ?? 0) - (best.effectiveScoreMs ?? 0)
        );
        recommendedPattern = best.pattern;

        const minSamples = this.cfg.minSamplesForConfidence;
        if (best.sampleCount >= minSamples && second.sampleCount >= minSamples) {
          confidence = deltaMs >= this.cfg.minDeltaMsToRecommend ? "high" : "medium";
        } else {
          confidence = "low";
        }

        const ergoNote = best.layoutMapped
          ? best.sfbCount < second.sfbCount
            ? "・SFB回避"
            : best.alternationCount > second.alternationCount
              ? "・交互打鍵増"
              : ""
          : "";

        reason = `${second.pattern} より実効時間 ${deltaMs}ms 短縮${ergoNote}`;
      } else if (measured.length === 1) {
        const only = measured[0];
        recommendedPattern = only.pattern;
        confidence = "low";
        const other = candidates.find((c) => c.pattern !== only.pattern);
        if (only.layoutMapped && other?.layoutMapped) {
          const onlyErgo = this.analyzeErgonomics(only.pattern, layoutMap);
          const otherErgo = this.analyzeErgonomics(other.pattern, layoutMap);
          if (otherErgo.sfbCount < onlyErgo.sfbCount) {
            reason = `現在は ${only.pattern} のみ計測済。配列上は ${other.pattern} のほうがSFBが少ないため比較試行を推奨`;
          } else {
            reason = `${only.pattern} のみ計測済（比較対象 ${other.pattern} のサンプル不足）`;
          }
        } else {
          reason = `${only.pattern} のみ計測済（他候補の試行データ待ち）`;
        }
      } else {
        // Purely layout-ergonomic score when user has configured custom layout
        const scored = [...candidates].sort((a, b) => {
          const ea = this.analyzeErgonomics(a.pattern, layoutMap);
          const eb = this.analyzeErgonomics(b.pattern, layoutMap);
          const sa = a.keyLength * 95 + ea.ergonomicDeltaMs;
          const sb = b.keyLength * 95 + eb.ergonomicDeltaMs;
          return sa - sb;
        });
        recommendedPattern = scored[0].pattern;
        confidence = "theoretical";
        reason = `カスタム配列の運指コスト推定（SFB ${scored[0].sfbCount}・交互 ${scored[0].alternationCount}・${scored[0].keyLength}打）`;
      }

      // Context-aware recommendations keyed by preceding key
      const byPrev = new Map<string, Map<string, number[]>>();
      for (const r of rows) {
        if (!r.prev_key) continue;
        const pMap = byPrev.get(r.prev_key) ?? new Map<string, number[]>();
        const list = pMap.get(r.chosen_pattern) ?? [];
        list.push(r.total_ms);
        pMap.set(r.chosen_pattern, list);
        byPrev.set(r.prev_key, pMap);
      }

      const contextHints: SpellingRecommendation["contextHints"] = [];
      for (const [prevKey, pMap] of byPrev.entries()) {
        if (pMap.size < 2) continue;
        let bestPattern = "";
        let bestMedian = Infinity;
        let bestCount = 0;
        for (const [pat, durs] of pMap.entries()) {
          if (durs.length < 2) continue;
          const m = median(durs);
          if (m !== null && m < bestMedian) {
            bestMedian = m;
            bestPattern = pat;
            bestCount = durs.length;
          }
        }
        if (bestPattern) {
          contextHints.push({
            prevKey,
            bestPattern,
            sampleCount: bestCount,
            medianMs: Math.round(bestMedian),
          });
        }
      }

      recommendations.push({
        kana,
        recommendedPattern,
        confidence,
        reason,
        deltaMs,
        candidates,
        contextHints: contextHints.slice(0, 4),
      });
    }

    // Sort by measured sample volume descending, then confidence
    const confRank = { high: 3, medium: 2, low: 1, theoretical: 0 };
    recommendations.sort((a, b) => {
      const ca = confRank[a.confidence];
      const cb = confRank[b.confidence];
      if (ca !== cb) return cb - ca;
      const sa = a.candidates.reduce((sum, c) => sum + c.sampleCount, 0);
      const sb = b.candidates.reduce((sum, c) => sum + c.sampleCount, 0);
      return sb - sa;
    });

    return recommendations;
  }
}
