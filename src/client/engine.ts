import type {
  KeyCategory,
  RomajiTable,
} from "../shared/types.ts";

export interface RomajiToken {
  kana: string;
  candidates: string[];
  category: KeyCategory;
}

export interface KeyInputResult {
  accepted: boolean;
  expectedChar: string;
  completedToken: {
    kana: string;
    chosenPattern: string;
    candidateCount: number;
    category: KeyCategory;
    nextKana: string | null;
  } | null;
  sentenceDone: boolean;
}

export class RomajiAutomaton {
  private readonly table: RomajiTable;
  private tokens: RomajiToken[] = [];
  private tokenIndex = 0;
  private typedInToken = "";
  private activeCandidates: string[] = [];
  private completedRomaji = "";

  constructor(table: RomajiTable) {
    this.table = table;
  }

  public classifyChar(ch: string): KeyCategory {
    if (/^[0-9]$/.test(ch)) return "number";
    if (/^[a-zA-Z]$/.test(ch)) return "alpha";
    if (/^[\s.,:;!?()[\]{}<>@#$%^&*+=_\-/\\'"`~|]$/.test(ch)) return "symbol";
    return "other";
  }

  public tokenize(reading: string): RomajiToken[] {
    const tokens: RomajiToken[] = [];
    let i = 0;
    const len = reading.length;

    while (i < len) {
      const two = reading.slice(i, i + 2);
      const one = reading[i];

      // 1. Digraph (拗音など)
      if (two.length === 2 && this.table.digraphs[two]) {
        tokens.push({
          kana: two,
          candidates: [...this.table.digraphs[two]],
          category: "kana",
        });
        i += 2;
        continue;
      }

      // 2. Sokuon (っ) — prioritize doubled consonant of next token, then allow explicit ltu/xtu
      if (one === "っ" && i + 1 < len) {
        const nextTwo = reading.slice(i + 1, i + 3);
        const nextOne = reading[i + 1];
        const nextPatterns =
          (nextTwo.length === 2 && this.table.digraphs[nextTwo]) ||
          this.table.kana[nextOne] ||
          [];
        const candidates = new Set<string>();
        for (const p of nextPatterns) {
          const head = p[0];
          if (head && this.table.doubleConsonantAllowed.includes(head)) {
            candidates.add(head);
          }
        }
        for (const explicit of this.table.kana["っ"] ?? ["ltu", "xtu"]) {
          candidates.add(explicit);
        }
        tokens.push({
          kana: "っ",
          candidates: [...candidates],
          category: "kana",
        });
        i += 1;
        continue;
      }

      // 3. Single 'n' rule for ん when followed by safe consonant
      if (one === "ん") {
        const base = [...(this.table.kana["ん"] ?? ["nn", "xn"])];
        if (i + 1 < len) {
          const nextTwo = reading.slice(i + 1, i + 3);
          const nextOne = reading[i + 1];
          const nextPatterns =
            (nextTwo.length === 2 && this.table.digraphs[nextTwo]) ||
            this.table.kana[nextOne] ||
            null;
          if (nextPatterns && nextPatterns.length > 0) {
            const firstChar = nextPatterns[0][0];
            if (
              firstChar &&
              !this.table.singleNBlockedAfter.includes(firstChar) &&
              /^[a-z]$/.test(firstChar)
            ) {
              base.unshift("n");
            }
          }
        }
        tokens.push({
          kana: "ん",
          candidates: base,
          category: "kana",
        });
        i += 1;
        continue;
      }

      // 4. Single kana / mapped punctuation
      if (this.table.kana[one]) {
        const isPunct = /[、。「」！？・：；（）ー]/.test(one);
        tokens.push({
          kana: one,
          candidates: [...this.table.kana[one]],
          category: isPunct ? "symbol" : "kana",
        });
        i += 1;
        continue;
      }

      // 5. Direct ASCII / number / symbol
      tokens.push({
        kana: one,
        candidates: [one],
        category: this.classifyChar(one),
      });
      i += 1;
    }

    return tokens;
  }

  public loadSentence(reading: string): void {
    this.tokens = this.tokenize(reading);
    this.tokenIndex = 0;
    this.typedInToken = "";
    this.completedRomaji = "";
    this.activeCandidates = this.tokens[0] ? [...this.tokens[0].candidates] : [];
  }

  public getCurrentToken(): RomajiToken | null {
    return this.tokens[this.tokenIndex] ?? null;
  }

  public getActiveCandidates(): string[] {
    return this.activeCandidates;
  }

  public getGuideParts(): { typed: string; remaining: string } {
    const current = this.getCurrentToken();
    if (!current) {
      return { typed: this.completedRomaji, remaining: "" };
    }
    const primary = this.activeCandidates[0] ?? current.candidates[0] ?? "";
    const currRem = primary.slice(this.typedInToken.length);
    let tail = "";
    for (let i = this.tokenIndex + 1; i < this.tokens.length; i++) {
      tail += this.tokens[i].candidates[0] ?? "";
    }
    return {
      typed: this.completedRomaji + this.typedInToken,
      remaining: currRem + tail,
    };
  }

  public getPrimaryExpectedChar(): string {
    const primary = this.activeCandidates[0] ?? "";
    return primary[this.typedInToken.length] ?? "";
  }

  public feedKey(rawKey: string): KeyInputResult {
    const current = this.getCurrentToken();
    if (!current) {
      return { accepted: false, expectedChar: "", completedToken: null, sentenceDone: true };
    }

    const input = rawKey.length === 1 && current.category === "kana"
      ? rawKey.toLowerCase()
      : rawKey;

    const nextTyped = this.typedInToken + input;
    // Special guard: for doubled-consonant っ (single char), it must match the start of next token
    let matching = this.activeCandidates.filter((c) => c.startsWith(nextTyped));

    if (matching.length === 0) {
      return {
        accepted: false,
        expectedChar: this.getPrimaryExpectedChar(),
        completedToken: null,
        sentenceDone: false,
      };
    }

    this.typedInToken = nextTyped;
    this.activeCandidates = matching;

    // Exact completion check (prefer shortest exact match if it doesn't collide with longer needed input)
    const exactMatch = matching.find((c) => c === this.typedInToken);
    if (exactMatch) {
      // If current token is 'ん' and user typed 'n', wait if they might type 'nn' unless next token doesn't allow conflict
      const isAmbiguousN = current.kana === "ん" && exactMatch === "n" && matching.some((c) => c === "nn");
      if (!isAmbiguousN) {
        const nextToken = this.tokens[this.tokenIndex + 1] ?? null;
        this.completedRomaji += exactMatch;
        const completed = {
          kana: current.kana,
          chosenPattern: exactMatch,
          candidateCount: current.candidates.length,
          category: current.category,
          nextKana: nextToken?.kana ?? null,
        };

        this.tokenIndex += 1;
        this.typedInToken = "";
        this.activeCandidates = nextToken ? [...nextToken.candidates] : [];

        return {
          accepted: true,
          expectedChar: input,
          completedToken: completed,
          sentenceDone: this.tokenIndex >= this.tokens.length,
        };
      }
    }

    return {
      accepted: true,
      expectedChar: input,
      completedToken: null,
      sentenceDone: false,
    };
  }

  // Handle single 'n' resolved implicitly when the user directly starts typing the next token
  public tryImplicitN(rawKey: string): KeyInputResult | null {
    const current = this.getCurrentToken();
    const nextToken = this.tokens[this.tokenIndex + 1] ?? null;
    if (!current || current.kana !== "ん" || this.typedInToken !== "n" || !nextToken) {
      return null;
    }
    const input = rawKey.toLowerCase();
    if (!nextToken.candidates.some((c) => c.startsWith(input))) {
      return null;
    }

    this.completedRomaji += "n";
    const resolvedN = {
      kana: "ん",
      chosenPattern: "n",
      candidateCount: current.candidates.length,
      category: current.category,
      nextKana: nextToken.kana,
    };

    this.tokenIndex += 1;
    this.typedInToken = "";
    this.activeCandidates = [...nextToken.candidates];

    const inner = this.feedKey(rawKey);
    return {
      accepted: inner.accepted,
      expectedChar: inner.expectedChar,
      completedToken: inner.completedToken ?? resolvedN,
      sentenceDone: inner.sentenceDone,
    };
  }
}
