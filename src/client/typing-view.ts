import type {
  GuideMode,
  InputMode,
  KanaAttemptRecord,
  KeyMappingEntry,
  KeystrokeRecord,
  LayoutInferResponse,
  MlPrediction,
  ProblemSet,
  RomajiTable,
  SessionSubmission,
} from "../shared/types.ts";
import { KeystrokeBiomechanicsTracker } from "./biomechanics.ts";
import { RomajiAutomaton } from "./engine.ts";
import { computeHomePositions } from "./home-position.ts";
import type { TypingRiskPredictor } from "./ml/predictor.ts";
import {
  buildRiskTimelineModel,
  classifyFatigueLevel,
  classifyRiskLevel,
} from "./ml/ui-helpers.ts";
import { TactileAudioEngine, type SoundProfile } from "./sound.ts";

export interface TypingViewCallbacks {
  onSessionCompleted: (
    submission: SessionSubmission
  ) => Promise<{ id: number; inferred?: LayoutInferResponse }>;
  onOpenDashboard: () => void;
  onRequestDrill: () => Promise<ProblemSet>;
  onStartCalibration: () => void;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export class TypingView {
  private readonly automaton: RomajiAutomaton;
  private readonly audio: TactileAudioEngine;
  private readonly biomechanics = new KeystrokeBiomechanicsTracker();
  private readonly callbacks: TypingViewCallbacks;
  private predictor: TypingRiskPredictor | null = null;
  private mlEnabled = true;
  private latestPrediction: MlPrediction | null = null;
  private problems: ProblemSet[] = [];
  private currentSet: ProblemSet | null = null;
  private inputMode: InputMode = "romaji";
  private layoutId = "custom-default";
  private layoutKeys: KeyMappingEntry[] = [];
  private layoutPanMap = new Map<string, number>();
  private liveKeyMap = new Map<string, HTMLElement>();
  private keyFlashTimers = new Map<string, number>();
  private weakKeySet = new Set<string>();

  private sentenceIndex = 0;
  private tokenIndex = 0;
  private started = false;
  private startedAtIso = "";
  private startPerfMs = 0;
  private lastKeyPerfMs = 0;
  private tokenStartPerfMs = 0;
  private tokenKeyCount = 0;
  private tokenMistakeCount = 0;
  private prevKey: string | null = null;
  private seqNo = 0;
  private correctCount = 0;
  private mistakeCount = 0;
  private compositionCount = 0;
  private backspaceCount = 0;
  private isImeComposing = false;
  private imeCommittedPrefix = "";
  private imeStrokeStack: Array<{
    key: string;
    bar: HTMLSpanElement;
    record: KeystrokeRecord;
  }> = [];
  private streak = 0;
  private recentIkis: number[] = [];
  private keystrokes: KeystrokeRecord[] = [];
  private kanaAttempts: KanaAttemptRecord[] = [];
  private timerId: number | null = null;
  private mistypeTimerId: number | null = null;
  private ghostTimerId: number | null = null;
  private breakthroughTimerId: number | null = null;
  private lastCaretX = 0;
  private lastCaretY = 0;

  private readonly controlsForm: HTMLFormElement;
  private readonly problemSelect: HTMLSelectElement;
  private readonly guideSelect: HTMLSelectElement;
  private readonly soundSelect: HTMLSelectElement;
  private readonly stage: HTMLElement;
  private readonly progressBar: HTMLProgressElement;
  private readonly sentenceDisplay: HTMLElement;
  private readonly sentenceTranslation: HTMLElement;
  private readonly sentenceReading: HTMLElement;
  private readonly sentenceNext: HTMLElement;
  private readonly romajiTrack: HTMLElement;
  private readonly romajiChars: HTMLElement;
  private readonly smoothCaret: HTMLElement;
  private readonly mistakeGhost: HTMLOutputElement;
  private readonly imeDiff: HTMLElement;
  private readonly imeInput: HTMLInputElement;
  private readonly statusLine: HTMLOutputElement;
  private readonly patternBadge: HTMLOutputElement;
  private readonly imeWarning: HTMLElement;
  private readonly resultCard: HTMLElement;
  private readonly resultSaveStatus: HTMLElement;
  private readonly resultInferStatus: HTMLElement;
  private readonly resultSparkline: HTMLElement;
  private readonly resultRiskTimeline: HTMLElement;
  private readonly resultDragTop3: HTMLElement;
  private readonly resultDeltaList: HTMLElement;
  private readonly mlToggleBtn: HTMLButtonElement;
  private readonly mlAmbient: HTMLElement;
  private readonly mlRiskFill: HTMLElement;
  private readonly mlRiskLabel: HTMLOutputElement;
  private readonly mlFatigueFill: HTMLElement;
  private readonly mlFatigueLabel: HTMLOutputElement;
  private readonly liveRhythm: HTMLElement;
  private readonly liveKeyboard: HTMLElement;

  private readonly statOutputs: Record<string, HTMLOutputElement>;
  private readonly resultFields: Record<string, HTMLElement>;

  constructor(romaji: RomajiTable, audio: TactileAudioEngine, callbacks: TypingViewCallbacks) {
    this.automaton = new RomajiAutomaton(romaji);
    this.audio = audio;
    this.callbacks = callbacks;

    this.controlsForm = document.querySelector('form[data-role="practice-controls"]')!;
    this.problemSelect = document.querySelector('[data-role="problem-select"]')!;
    this.guideSelect = document.querySelector('[data-role="guide-select"]')!;
    this.soundSelect = document.querySelector('[data-role="sound-select"]')!;
    this.stage = document.querySelector('[data-role="typing-stage"]')!;
    this.progressBar = document.querySelector('[data-role="sentence-progress"]')!;
    this.sentenceDisplay = document.querySelector('[data-role="sentence-display"]')!;
    this.sentenceTranslation = document.querySelector('[data-role="sentence-translation"]')!;
    this.sentenceReading = document.querySelector('[data-role="sentence-reading"]')!;
    this.sentenceNext = document.querySelector('[data-role="sentence-next"]')!;
    this.romajiTrack = document.querySelector('[data-role="romaji-track"]')!;
    this.romajiChars = document.querySelector('[data-role="romaji-chars"]')!;
    this.smoothCaret = document.querySelector('[data-role="smooth-caret"]')!;
    this.mistakeGhost = document.querySelector('[data-role="mistake-ghost"]')!;
    this.imeDiff = document.querySelector('[data-role="ime-diff"]')!;
    this.imeInput = document.querySelector('[data-role="ime-input"]')!;
    this.statusLine = document.querySelector('[data-role="status-line"]')!;
    this.patternBadge = document.querySelector('[data-role="pattern-badge"]')!;
    this.imeWarning = document.querySelector('[data-role="ime-warning"]')!;
    this.resultCard = document.querySelector('[data-role="session-result"]')!;
    this.resultSaveStatus = document.querySelector('[data-role="result-save-status"]')!;
    this.resultInferStatus = document.querySelector('[data-role="result-infer-status"]')!;
    this.resultSparkline = document.querySelector('[data-role="result-sparkline"]')!;
    this.resultRiskTimeline = document.querySelector('[data-role="result-risk-timeline"]')!;
    this.resultDragTop3 = document.querySelector('[data-role="result-drag-top3"]')!;
    this.resultDeltaList = document.querySelector('[data-role="result-delta-list"]')!;
    this.mlToggleBtn = document.querySelector('[data-action="toggle-ml"]')!;
    this.mlAmbient = document.querySelector('[data-role="ml-ambient"]')!;
    this.mlRiskFill = document.querySelector('[data-role="ml-risk-fill"]')!;
    this.mlRiskLabel = document.querySelector('[data-role="ml-risk-label"]')!;
    this.mlFatigueFill = document.querySelector('[data-role="ml-fatigue-fill"]')!;
    this.mlFatigueLabel = document.querySelector('[data-role="ml-fatigue-label"]')!;
    this.liveRhythm = document.querySelector('[data-role="live-rhythm"]')!;
    this.liveKeyboard = document.querySelector('[data-role="live-keyboard"]')!;

    this.statOutputs = {
      progress: document.querySelector('[data-stat="progress"]')!,
      kps: document.querySelector('[data-stat="kps"]')!,
      accuracy: document.querySelector('[data-stat="accuracy"]')!,
      streak: document.querySelector('[data-stat="streak"]')!,
      elapsed: document.querySelector('[data-stat="elapsed"]')!,
    };

    this.resultFields = {
      kps: document.querySelector('[data-result="kps"]')!,
      accuracy: document.querySelector('[data-result="accuracy"]')!,
      duration: document.querySelector('[data-result="duration"]')!,
      keys: document.querySelector('[data-result="keys"]')!,
      mistakes: document.querySelector('[data-result="mistakes"]')!,
    };

    this.soundSelect.value = this.audio.getProfile();
    const volumeInput = document.querySelector('[data-role="sound-volume"]') as HTMLInputElement | null;
    if (volumeInput) {
      volumeInput.value = String(Math.round(this.audio.getVolume() * 100));
      volumeInput.addEventListener("input", () => {
        this.audio.setVolume(Number(volumeInput.value) / 100);
      });
      volumeInput.addEventListener("change", () => {
        this.audio.playKey(0);
        this.focusActiveInput();
      });
    }
    this.bindEvents();
  }

  public setWeakKeys(keys: string[]): void {
    this.weakKeySet = new Set(keys);
    this.syncWeakKeysToKeyboard();
  }

  private async launchWeaknessDrill(): Promise<void> {
    const drill = await this.callbacks.onRequestDrill();
    if (drill.focusChars.length > 0) {
      this.setWeakKeys(drill.focusChars);
    }
    this.loadProblemSet(drill);
    if (this.inputMode === "ime") this.imeInput.focus();
    else this.stage.focus();
  }

  private bindEvents(): void {
    document.querySelectorAll('nav[data-role="input-mode-tabs"] button').forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = (btn as HTMLButtonElement).dataset.inputMode as InputMode;
        this.setInputMode(mode);
      });
    });

    this.problemSelect.addEventListener("change", () => {
      const selected = this.problems.find((p) => p.id === this.problemSelect.value);
      if (selected) this.loadProblemSet(selected);
    });

    this.guideSelect.addEventListener("change", () => {
      this.stage.dataset.guide = this.guideSelect.value as GuideMode;
      this.focusActiveInput();
    });

    this.soundSelect.addEventListener("change", () => {
      this.audio.setProfile(this.soundSelect.value as SoundProfile);
      this.focusActiveInput();
    });

    try {
      const savedMl = localStorage.getItem("ts_ml_enabled");
      if (savedMl === "false") this.mlEnabled = false;
    } catch {
      // Ignore storage errors.
    }
    this.mlToggleBtn.dataset.enabled = this.mlEnabled ? "true" : "false";
    this.mlToggleBtn.addEventListener("click", () => {
      this.mlEnabled = !this.mlEnabled;
      try {
        localStorage.setItem("ts_ml_enabled", String(this.mlEnabled));
      } catch {
        // Ignore storage errors.
      }
      this.syncPredictorStatus();
      this.highlightNextLiveKey();
      this.focusActiveInput();
    });

    document
      .querySelector('[data-action="restart-session"]')!
      .addEventListener("click", () => {
        this.abortSession();
      });

    document
      .querySelector('[data-action="next-retry"]')!
      .addEventListener("click", () => {
        if (this.currentSet) this.loadProblemSet(this.currentSet);
      });

    document
      .querySelector('[data-action="result-drill"]')
      ?.addEventListener("click", () => {
        void this.launchWeaknessDrill();
      });

    document
      .querySelector('[data-action="open-dashboard"]')!
      .addEventListener("click", () => {
        this.callbacks.onOpenDashboard();
      });

    document
      .querySelector('[data-action="start-drill"]')!
      .addEventListener("click", () => {
        void this.launchWeaknessDrill();
      });

    // IME input bindings
    this.imeInput.addEventListener("pointerdown", () => {
      this.enterTypingFocus();
    });
    this.imeInput.addEventListener("compositionstart", () => {
      this.isImeComposing = true;
      this.enterTypingFocus();
    });
    this.imeInput.addEventListener("compositionend", () => {
      this.isImeComposing = false;
      this.compositionCount += 1;
      this.evaluateImeInput();
    });
    this.imeInput.addEventListener("input", () => {
      this.evaluateImeInput();
    });
    this.imeInput.addEventListener("keydown", (event) => {
      this.handleImeKeyDown(event);
    });
    this.imeInput.addEventListener("blur", () => {
      if (!this.started) {
        document.body.dataset.typingFocus = "false";
      }
    });

    this.stage.addEventListener("pointerdown", () => {
      if (this.resultCard.dataset.visible !== "true") {
        this.enterTypingFocus();
      }
    });

    window.addEventListener("mousemove", (event) => {
      if (document.body.dataset.typingFocus !== "true") return;
      if (event.clientY <= 44) {
        document.body.dataset.typingFocus = "false";
      }
    });

    window.addEventListener("resize", () => this.positionCaret());

    window.addEventListener("compositionstart", () => {
      if (document.body.dataset.activeView === "typing" && this.inputMode === "romaji") {
        this.imeWarning.dataset.visible = "true";
      }
    });

    window.addEventListener("blur", () => {
      this.biomechanics.onWindowBlur();
    });

    window.addEventListener("keyup", (event) => {
      if (this.started && this.resultCard.dataset.visible !== "true") {
        this.biomechanics.onKeyUp(performance.now(), event.code, event.key);
      }
      if (event.key === "Shift") {
        this.stage.dataset.shift = "false";
        const shiftEl = this.liveKeyMap.get("shift");
        if (shiftEl) shiftEl.dataset.pressed = "false";
      }
    });

    window.addEventListener("keydown", (event) => {
      if (document.body.dataset.activeView !== "typing") return;
      if (document.body.dataset.calibrating === "true") return;

      // Keyboard-only actions on session result card
      if (this.resultCard.dataset.visible === "true") {
        if (event.metaKey || event.ctrlKey || event.altKey) return;
        if (event.key === "Enter") {
          event.preventDefault();
          if (this.currentSet) this.loadProblemSet(this.currentSet);
          return;
        }
        if (event.key === "d" || event.key === "D") {
          event.preventDefault();
          void this.launchWeaknessDrill();
          return;
        }
        if (event.key === "a" || event.key === "A") {
          event.preventDefault();
          this.callbacks.onOpenDashboard();
          return;
        }
        return;
      }

      if (event.key === "Shift") {
        this.stage.dataset.shift = "true";
        const shiftEl = this.liveKeyMap.get("shift");
        if (shiftEl) shiftEl.dataset.pressed = "true";
        return;
      }

      const isEsc = event.key === "Escape";
      const isCtrlC =
        event.ctrlKey && !event.metaKey && !event.altKey && event.key.toLowerCase() === "c";
      const hasSelection = (window.getSelection()?.toString() ?? "").length > 0;

      if (isEsc || (isCtrlC && !hasSelection)) {
        if (this.inputMode === "ime" && this.isImeComposing && isEsc) {
          return;
        }
        event.preventDefault();
        this.abortSession();
        return;
      }

      if (this.inputMode !== "romaji") return;

      if (event.code === "Lang2" || event.key === "Alphanumeric" || event.key === "Eisu") {
        this.imeWarning.dataset.visible = "false";
        return;
      }

      if (event.isComposing || event.key === "Process" || event.keyCode === 229) {
        this.imeWarning.dataset.visible = "true";
        return;
      }

      const target = event.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA")
      ) {
        return;
      }
      this.imeWarning.dataset.visible = "false";
      this.handleRomajiKeyDown(event);
    });
  }

  public setInputMode(mode: InputMode): void {
    this.inputMode = mode;
    this.controlsForm.dataset.inputMode = mode;
    this.stage.dataset.inputMode = mode;
    this.imeWarning.dataset.visible = "false";

    document.querySelectorAll('nav[data-role="input-mode-tabs"] button').forEach((btn) => {
      const el = btn as HTMLButtonElement;
      el.dataset.active = el.dataset.inputMode === mode ? "true" : "false";
    });

    if (this.currentSet) {
      this.loadProblemSet(this.currentSet);
    }
    this.syncPredictorStatus();
  }

  public setPredictor(predictor: TypingRiskPredictor): void {
    this.predictor = predictor;
    if (this.layoutKeys.length > 0) {
      this.predictor.setLayoutKeys(this.layoutKeys);
    }
    this.syncPredictorStatus();
  }

  public syncPredictorStatus(): void {
    const status = this.predictor?.getStatus() ?? "unavailable";
    this.mlToggleBtn.dataset.enabled = this.mlEnabled ? "true" : "false";
    this.mlToggleBtn.dataset.mlStatus = status;
    const showAmbient = this.inputMode === "romaji" && this.mlEnabled && status === "ready";
    this.mlAmbient.dataset.visible = showAmbient ? "true" : "false";
  }

  private resetAmbientMlDisplay(): void {
    this.latestPrediction = null;
    this.mlAmbient.dataset.riskLevel = "low";
    this.mlAmbient.dataset.fatigueLevel = "low";
    this.mlRiskFill.style.width = "0%";
    this.mlFatigueFill.style.width = "0%";
    this.mlRiskLabel.textContent = "予兆 --";
    this.mlFatigueLabel.textContent = "疲労 --";
  }

  private applyLiveMlPrediction(prediction: MlPrediction): void {
    this.latestPrediction = prediction;
    const riskLevel = classifyRiskLevel(prediction.slipProb);
    const fatigueLevel = classifyFatigueLevel(prediction.fatigueScore);
    const riskPct = Math.round(Math.max(0, Math.min(1, prediction.slipProb)) * 100);
    const fatiguePct = Math.round(Math.max(0, Math.min(1, prediction.fatigueScore)) * 100);

    this.mlAmbient.dataset.riskLevel = riskLevel;
    this.mlAmbient.dataset.fatigueLevel = fatigueLevel;
    this.mlRiskFill.style.width = `${riskPct}%`;
    this.mlFatigueFill.style.width = `${fatiguePct}%`;
    this.mlRiskLabel.textContent = `予兆 ${riskPct}%`;
    this.mlFatigueLabel.textContent = `疲労 ${fatiguePct}%`;
    this.highlightNextLiveKey();
  }

  private enterTypingFocus(): void {
    if (document.body.dataset.typingFocus === "true") return;
    document.body.dataset.typingFocus = "true";
    if (window.scrollY > 0) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  private abortSession(): void {
    const wasRunning = this.started;
    if (this.currentSet) {
      this.loadProblemSet(this.currentSet);
    }
    if (wasRunning) {
      this.audio.playAbort();
      this.statusLine.textContent = "中断 · Esc / Ctrl+C";
    }
  }

  public setLayoutKeys(keys: KeyMappingEntry[]): void {
    this.layoutKeys = keys;
    this.predictor?.setLayoutKeys(keys);
    this.layoutPanMap.clear();
    for (const k of keys) {
      const col = k.col ?? (k.hand === "left" ? 3 : 8);
      const pan = ((col - 6) / 6) * 0.45;
      this.layoutPanMap.set(k.key.toLowerCase(), pan);
    }
    this.renderLiveKeyboard();
  }

  private renderLiveKeyboard(): void {
    this.liveKeyboard.replaceChildren();
    this.liveKeyMap.clear();

    const homeMarks = new Map(
      computeHomePositions(this.layoutKeys).map((mark) => [mark.key, mark])
    );

    const rowOrder = ["num", "top", "home", "bottom"] as const;
    const frag = document.createDocumentFragment();

    for (const rowName of rowOrder) {
      const rowKeys = this.layoutKeys
        .filter((k) => k.row === rowName && !k.needsShift)
        .sort((a, b) => (a.col ?? 99) - (b.col ?? 99));
      if (rowKeys.length === 0) continue;

      const rowEl = document.createElement("section");
      rowEl.dataset.role = "live-key-row";
      rowEl.dataset.row = rowName;

      let rightSplitAdded = false;
      for (const entry of rowKeys) {
        const kbd = document.createElement("kbd");
        kbd.dataset.role = "live-key";
        const lower = entry.key.toLowerCase();
        kbd.dataset.key = lower;
        kbd.textContent = /^[a-z]$/.test(lower) ? lower.toUpperCase() : entry.key;

        if (!rightSplitAdded && entry.hand === "right") {
          kbd.dataset.split = "right";
          rightSplitAdded = true;
        }
        if (this.isWeakKey(entry.key)) {
          kbd.dataset.weak = "true";
        }
        if (homeMarks.has(lower)) {
          kbd.dataset.home = "true";
        }

        this.liveKeyMap.set(lower, kbd);
        rowEl.appendChild(kbd);
      }
      frag.appendChild(rowEl);
    }

    const thumbRow = document.createElement("section");
    thumbRow.dataset.role = "live-key-row";
    thumbRow.dataset.row = "thumb";

    const shiftKey = document.createElement("kbd");
    shiftKey.dataset.role = "live-key";
    shiftKey.dataset.wide = "shift";
    shiftKey.textContent = "⇧ Shift";
    this.liveKeyMap.set("shift", shiftKey);
    thumbRow.appendChild(shiftKey);

    const spaceKey = document.createElement("kbd");
    spaceKey.dataset.role = "live-key";
    spaceKey.dataset.wide = "space";
    spaceKey.textContent = "␣ Space";
    this.liveKeyMap.set(" ", spaceKey);
    thumbRow.appendChild(spaceKey);

    frag.appendChild(thumbRow);
    this.liveKeyboard.appendChild(frag);
    this.highlightNextLiveKey();
  }

  private isWeakKey(key: string): boolean {
    if (key === "shift") {
      return [...this.weakKeySet].some((k) => /^[A-Z!?%()_+*<>"#$&~|={}:@^]$/.test(k));
    }
    return this.weakKeySet.has(key);
  }

  private syncWeakKeysToKeyboard(): void {
    for (const [k, el] of this.liveKeyMap.entries()) {
      if (k === " ") continue;
      el.dataset.weak = this.isWeakKey(k) ? "true" : "false";
    }
  }

  private highlightNextLiveKey(): void {
    for (const el of this.liveKeyMap.values()) {
      el.dataset.next = "false";
      el.dataset.highRisk = "false";
    }
    if (this.inputMode !== "romaji" || !this.currentSet) return;
    const expected = this.automaton.getPrimaryExpectedChar();
    if (!expected) return;

    const isHighRisk =
      this.mlEnabled &&
      this.predictor?.getStatus() === "ready" &&
      this.latestPrediction !== null &&
      classifyRiskLevel(this.latestPrediction.slipProb) === "high" &&
      this.latestPrediction.nextExpectedKey.toLowerCase() === expected.toLowerCase();

    const target = this.liveKeyMap.get(expected.toLowerCase());
    if (target) {
      target.dataset.next = "true";
      if (isHighRisk) target.dataset.highRisk = "true";
    }

    const needsShift = /^[A-Z!?%()_+*<>"#$&~|={}:@^]$/.test(expected);
    if (needsShift) {
      const shiftEl = this.liveKeyMap.get("shift");
      if (shiftEl) {
        shiftEl.dataset.next = "true";
        if (isHighRisk) shiftEl.dataset.highRisk = "true";
      }
    }
  }

  private flashLiveKey(key: string, kind: "pressed" | "missed", shiftKey = false): void {
    const trigger = (lookup: string, state: "pressed" | "missed") => {
      const el = this.liveKeyMap.get(lookup);
      if (!el) return;
      el.dataset.pressed = state === "pressed" ? "true" : "false";
      el.dataset.missed = state === "missed" ? "true" : "false";
      const prevTimer = this.keyFlashTimers.get(lookup);
      if (prevTimer !== undefined) window.clearTimeout(prevTimer);
      const timer = window.setTimeout(() => {
        el.dataset.pressed = "false";
        el.dataset.missed = "false";
      }, 140);
      this.keyFlashTimers.set(lookup, timer);
    };

    trigger(key.toLowerCase(), kind);
    if (shiftKey) {
      trigger("shift", "pressed");
    }
  }

  private pushRhythmBar(ikiMs: number, isCorrect: boolean): HTMLSpanElement {
    let tempo: "fast" | "steady" | "slow" | "miss";
    let heightPx: number;
    if (!isCorrect) {
      tempo = "miss";
      heightPx = 24;
    } else {
      const clamped = Math.max(70, Math.min(900, ikiMs > 0 ? ikiMs : 220));
      const ratio = 1 - (clamped - 70) / (900 - 70);
      heightPx = Math.round(5 + ratio * 21);
      tempo = clamped <= 190 ? "fast" : clamped <= 360 ? "steady" : "slow";
    }

    const bar = document.createElement("span");
    bar.style.height = `${heightPx}px`;
    bar.dataset.tempo = tempo;
    this.liveRhythm.appendChild(bar);
    while (this.liveRhythm.children.length > 44) {
      this.liveRhythm.firstElementChild?.remove();
    }
    return bar;
  }

  private getPanForKey(key: string): number {
    return this.layoutPanMap.get(key.toLowerCase()) ?? 0;
  }

  private focusActiveInput(): void {
    if (this.inputMode === "ime") this.imeInput.focus();
    else this.stage.focus();
  }

  public setProblems(problems: ProblemSet[], defaultId: string): void {
    this.problems = problems;
    this.problemSelect.replaceChildren();

    const groups: Array<{ label: string; match: (p: ProblemSet) => boolean }> = [
      { label: "物語・エッセイ", match: (p) => p.id.startsWith("story-") || p.id.startsWith("essay-") },
      { label: "特訓・英数切替", match: (p) => p.id.startsWith("drill-") || p.id.startsWith("ime-") },
      { label: "英文（和訳付き）", match: (p) => p.id.startsWith("english-") },
      { label: "プログラミング", match: (p) => p.id.startsWith("code-") },
    ];

    const assigned = new Set<string>();
    for (const g of groups) {
      const matched = problems.filter((p) => !assigned.has(p.id) && g.match(p));
      if (matched.length === 0) continue;
      const og = document.createElement("optgroup");
      og.label = g.label;
      for (const p of matched) {
        assigned.add(p.id);
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.title}（${p.sentences.length}文）`;
        og.appendChild(opt);
      }
      this.problemSelect.appendChild(og);
    }

    for (const p of problems) {
      if (assigned.has(p.id)) continue;
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.title}（${p.sentences.length}文）`;
      this.problemSelect.appendChild(opt);
    }

    const target = problems.find((p) => p.id === defaultId) ?? problems[0];
    if (target) {
      this.problemSelect.value = target.id;
      this.loadProblemSet(target);
    }
  }

  public setLayoutId(layoutId: string): void {
    this.layoutId = layoutId;
  }

  private resetSessionState(): void {
    this.stopTimer();
    this.sentenceIndex = 0;
    this.tokenIndex = 0;
    this.started = false;
    this.startedAtIso = "";
    this.startPerfMs = 0;
    this.lastKeyPerfMs = 0;
    this.tokenStartPerfMs = 0;
    this.tokenKeyCount = 0;
    this.tokenMistakeCount = 0;
    this.prevKey = null;
    this.seqNo = 0;
    this.correctCount = 0;
    this.mistakeCount = 0;
    this.compositionCount = 0;
    this.backspaceCount = 0;
    this.isImeComposing = false;
    this.imeCommittedPrefix = "";
    this.imeStrokeStack = [];
    this.streak = 0;
    this.recentIkis = [];
    this.keystrokes = [];
    this.kanaAttempts = [];
    this.biomechanics.reset();
    this.predictor?.resetSession();
    this.resetAmbientMlDisplay();
    this.syncPredictorStatus();

    document.body.dataset.typingFocus = "false";
    this.stage.dataset.state = "idle";
    this.stage.dataset.flow = "steady";
    this.smoothCaret.dataset.breakthrough = "false";
    this.mistakeGhost.dataset.visible = "false";
    this.resultCard.dataset.visible = "false";
    this.resultInferStatus.textContent = "";
    this.resultSparkline.replaceChildren();
    this.resultRiskTimeline.replaceChildren();
    this.resultRiskTimeline.dataset.visible = "false";
    this.resultDragTop3.replaceChildren();
    this.resultDeltaList.replaceChildren();
    this.liveRhythm.replaceChildren();
    this.patternBadge.textContent = "";
  }

  public loadProblemSet(set: ProblemSet): void {
    this.resetSessionState();
    this.currentSet = set;
    this.imeInput.value = "";

    const drillTag = set.weaknessSummary ? `弱点: ${set.weaknessSummary} · ` : "";
    this.statusLine.textContent =
      this.inputMode === "ime" ? `${drillTag}変換入力 · Esc / Ctrl+C` : `${drillTag}Esc / Ctrl+C`;

    this.renderSentence();
    this.updateLiveStats();

    if (this.inputMode === "ime") {
      this.imeInput.focus();
    } else {
      this.stage.focus();
    }
  }

  private updateFlowFeedback(ikiMs: number): void {
    if (ikiMs > 0 && ikiMs < 2500) {
      this.recentIkis.push(ikiMs);
      if (this.recentIkis.length > 5) this.recentIkis.shift();
    }
    if (this.recentIkis.length < 3) {
      this.stage.dataset.flow = "steady";
      return;
    }
    const avg = this.recentIkis.reduce((a, b) => a + b, 0) / this.recentIkis.length;
    const instantKps = 1000 / Math.max(avg, 50);
    if (instantKps >= 6.0) this.stage.dataset.flow = "blaze";
    else if (instantKps >= 4.4) this.stage.dataset.flow = "fast";
    else if (instantKps >= 2.8) this.stage.dataset.flow = "steady";
    else this.stage.dataset.flow = "slow";
  }

  private triggerBreakthrough(): void {
    this.smoothCaret.dataset.breakthrough = "true";
    if (this.breakthroughTimerId !== null) window.clearTimeout(this.breakthroughTimerId);
    this.breakthroughTimerId = window.setTimeout(() => {
      this.smoothCaret.dataset.breakthrough = "false";
    }, 220);
  }

  private showMistakeGhost(expected: string, actual: string): void {
    const fmt = (s: string) => (s === " " ? "␣" : s);
    this.mistakeGhost.textContent = `${fmt(expected)} ≠ ${fmt(actual)}`;
    this.mistakeGhost.style.transform = `translate(${Math.max(0, this.lastCaretX - 6).toFixed(1)}px, ${(this.lastCaretY - 26).toFixed(1)}px)`;
    this.mistakeGhost.dataset.visible = "true";
    if (this.ghostTimerId !== null) window.clearTimeout(this.ghostTimerId);
    this.ghostTimerId = window.setTimeout(() => {
      this.mistakeGhost.dataset.visible = "false";
    }, 460);
  }

  private renderSentence(): void {
    if (!this.currentSet) return;
    const sentence = this.currentSet.sentences[this.sentenceIndex];
    if (!sentence) return;

    const isEnglish =
      sentence.display === sentence.reading && /^[\x20-\x7E]+$/.test(sentence.display);
    this.stage.dataset.english = isEnglish ? "true" : "false";

    this.automaton.loadSentence(sentence.reading);
    this.sentenceDisplay.textContent = sentence.display;
    this.sentenceTranslation.textContent = sentence.translation ?? "";
    this.sentenceReading.textContent = sentence.reading;

    const next = this.currentSet.sentences[this.sentenceIndex + 1];
    this.sentenceNext.textContent = next ? `次 › ${next.display}` : "";

    this.progressBar.max = this.currentSet.sentences.length;
    this.progressBar.value = this.sentenceIndex;
    this.statOutputs.progress.textContent = `${this.sentenceIndex + 1} / ${this.currentSet.sentences.length}`;

    if (this.inputMode === "ime") {
      this.imeCommittedPrefix = "";
      this.imeStrokeStack = [];
      this.imeInput.value = "";
      this.renderImeDiff("", sentence.display);
      this.highlightNextLiveKey();
    } else {
      this.refreshGuide();
    }
  }

  private appendDiffText(
    frag: DocumentFragment,
    text: string,
    state: "match" | "mismatch" | "remaining"
  ): void {
    let run = "";
    const flush = () => {
      if (run.length === 0) return;
      const span = document.createElement("span");
      span.dataset.diffState = state;
      span.textContent = run;
      frag.appendChild(span);
      run = "";
    };
    for (const ch of text) {
      if (ch === " ") {
        flush();
        const spaceSpan = document.createElement("span");
        spaceSpan.dataset.diffState = state;
        spaceSpan.dataset.charKind = "space";
        spaceSpan.textContent = "␣";
        frag.appendChild(spaceSpan);
      } else {
        run += ch;
      }
    }
    flush();
  }

  private renderImeDiff(typed: string, target: string): void {
    const frag = document.createDocumentFragment();
    let matchLen = 0;
    while (matchLen < typed.length && matchLen < target.length && typed[matchLen] === target[matchLen]) {
      matchLen += 1;
    }

    if (matchLen > 0) {
      this.appendDiffText(frag, target.slice(0, matchLen), "match");
    }

    if (typed.length > matchLen) {
      this.appendDiffText(frag, typed.slice(matchLen), "mismatch");
    }

    if (matchLen < target.length) {
      this.appendDiffText(frag, target.slice(matchLen), "remaining");
    }

    this.imeDiff.replaceChildren(frag);
  }

  private evaluateImeInput(): void {
    if (this.inputMode !== "ime" || !this.currentSet) return;
    const sentence = this.currentSet.sentences[this.sentenceIndex];
    if (!sentence) return;

    let val = this.imeInput.value;

    if (!this.isImeComposing) {
      const locked = this.imeCommittedPrefix;
      if (locked.length > 0 && !val.startsWith(locked)) {
        const suffix = val.length > locked.length ? val.slice(locked.length) : "";
        val = locked + suffix;
        this.imeInput.value = val;
        this.imeInput.setSelectionRange(val.length, val.length);
      }

      let matchLen = 0;
      while (
        matchLen < val.length &&
        matchLen < sentence.display.length &&
        val[matchLen] === sentence.display[matchLen]
      ) {
        matchLen += 1;
      }
      if (matchLen > this.imeCommittedPrefix.length) {
        this.imeCommittedPrefix = sentence.display.slice(0, matchLen);
      }
    }

    this.renderImeDiff(val, sentence.display);
    this.patternBadge.textContent = `確定 ${this.imeCommittedPrefix.length} · 変換 ${this.compositionCount} · 修正 ${this.backspaceCount}`;

    if (!this.isImeComposing && val === sentence.display) {
      this.sentenceIndex += 1;
      if (this.sentenceIndex >= this.currentSet.sentences.length) {
        this.audio.playSessionComplete();
        void this.finishImeSession();
        return;
      }
      this.audio.playSentenceComplete();
      this.renderSentence();
    }
  }

  private resolveImeKey(event: KeyboardEvent): string {
    if (event.key !== "Process") return event.key;
    if (event.code.startsWith("Key")) return event.code.slice(3).toLowerCase();
    if (event.code.startsWith("Digit")) return event.code.slice(5);
    const codeMap: Record<string, string> = {
      Space: " ",
      Minus: "-",
      Equal: "=",
      Comma: ",",
      Period: ".",
      Slash: "/",
      Semicolon: ";",
      Quote: "'",
      BracketLeft: "[",
      BracketRight: "]",
      Backslash: "\\",
    };
    return codeMap[event.code] ?? event.code.toLowerCase();
  }

  private handleImeKeyDown(event: KeyboardEvent): void {
    if (this.resultCard.dataset.visible === "true") return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;

    const ignoredKeys = new Set([
      "Shift",
      "CapsLock",
      "Tab",
      "Escape",
      "ArrowLeft",
      "ArrowRight",
      "ArrowUp",
      "ArrowDown",
      "Home",
      "End",
      "PageUp",
      "PageDown",
      "Alphanumeric",
      "Eisu",
      "KanaMode",
      "KanjiMode",
      "Hankaku",
      "Zenkaku",
    ]);
    const ignoredCodes = new Set(["Lang1", "Lang2", "IntlYen"]);
    if (ignoredKeys.has(event.key) || ignoredCodes.has(event.code)) return;

    const isBackspace = event.key === "Backspace" || event.code === "Backspace";
    if (!isBackspace && event.repeat) return;
    if (
      isBackspace &&
      !this.isImeComposing &&
      this.imeCommittedPrefix.length > 0
    ) {
      const selStart = this.imeInput.selectionStart ?? 0;
      const selEnd = this.imeInput.selectionEnd ?? 0;
      if (
        (selStart === selEnd && selStart <= this.imeCommittedPrefix.length) ||
        selStart < this.imeCommittedPrefix.length
      ) {
        event.preventDefault();
        return;
      }
    }

    const now = performance.now();
    if (!this.started) {
      this.started = true;
      this.startedAtIso = new Date().toISOString();
      this.startPerfMs = now;
      this.lastKeyPerfMs = now;
      this.stage.dataset.state = "active";
      this.enterTypingFocus();
      this.startTimer();
    }

    const ikiMs = Math.max(0, now - this.lastKeyPerfMs);

    if (isBackspace) {
      this.backspaceCount += 1;
      this.streak = 0;
      this.lastKeyPerfMs = now;

      const reverted = this.imeStrokeStack.pop();
      if (reverted) {
        reverted.record.isCorrect = false;
        reverted.bar.dataset.tempo = "miss";
        this.correctCount = Math.max(0, this.correctCount - 1);
        this.mistakeCount += 1;
        this.flashLiveKey(reverted.key, "missed");
        this.audio.playMistake(this.getPanForKey(reverted.key));
      } else {
        this.audio.playMistake(0);
      }

      this.updateLiveStats();
      return;
    }

    if (event.key === "Enter" || event.code === "Enter") {
      this.lastKeyPerfMs = now;
      this.audio.playKey(0, { key: "Enter", ikiMs });
      return;
    }

    if (this.isImeComposing && (event.key === " " || event.code === "Space")) {
      this.lastKeyPerfMs = now;
      this.flashLiveKey(" ", "pressed");
      this.audio.playKey(0, { key: " ", ikiMs });
      return;
    }

    this.correctCount += 1;
    this.streak += 1;
    this.updateFlowFeedback(ikiMs);

    const recordedKey = this.resolveImeKey(event);
    this.seqNo += 1;
    const totalSentences = this.currentSet ? this.currentSet.sentences.length : 1;
    const quartile = Math.min(
      4,
      Math.floor((this.sentenceIndex / Math.max(totalSentences, 1)) * 4) + 1
    );

    const record: KeystrokeRecord = {
      sentenceIndex: this.sentenceIndex,
      seqNo: this.seqNo,
      expectedKey: recordedKey,
      actualKey: recordedKey,
      isCorrect: true,
      prevKey: this.prevKey,
      ikiMs,
      keyCategory: "kana",
      quartile,
      kanaContext: "ime",
      physicalCode: event.code,
      shiftKey: event.shiftKey,
    };
    this.keystrokes.push(record);
    this.biomechanics.onKeyDown(record, now, event.code, event.key);

    this.prevKey = recordedKey;
    this.lastKeyPerfMs = now;
    const pan = this.getPanForKey(recordedKey);
    this.flashLiveKey(recordedKey, "pressed", event.shiftKey);
    const bar = this.pushRhythmBar(ikiMs, true);
    this.imeStrokeStack.push({ key: recordedKey, bar, record });
    this.audio.playKey(pan, { key: recordedKey, ikiMs });
    this.updateLiveStats();
  }

  private refreshGuide(): void {
    const parts = this.automaton.getGuideParts();
    const frag = document.createDocumentFragment();

    for (const ch of parts.typed) {
      const span = document.createElement("span");
      span.dataset.charState = "typed";
      if (ch === " ") {
        span.dataset.charKind = "space";
        span.textContent = "␣";
      } else {
        span.textContent = ch;
      }
      frag.appendChild(span);
    }

    const remChars = [...parts.remaining];
    remChars.forEach((ch, idx) => {
      const span = document.createElement("span");
      span.dataset.charState = idx === 0 ? "current" : "upcoming";
      if (ch === " ") {
        span.dataset.charKind = "space";
        span.textContent = "␣";
      } else {
        span.textContent = ch;
      }
      frag.appendChild(span);
    });

    this.romajiChars.replaceChildren(frag);
    this.positionCaret();
    this.highlightNextLiveKey();

    const current = this.automaton.getCurrentToken();
    const expected = this.automaton.getPrimaryExpectedChar();
    const needsShiftHint = /^[A-Z!?%()_+*<>"#$&~|={}]$/.test(expected);
    if (needsShiftHint) {
      this.patternBadge.textContent = `⇧ ${expected}`;
    } else if (current && current.candidates.length >= 2) {
      this.patternBadge.textContent = `${current.kana}: ${current.candidates.slice(0, 4).join(" / ")}`;
    } else {
      this.patternBadge.textContent = "";
    }
  }

  private positionCaret(): void {
    if (this.inputMode !== "romaji") return;
    const curr = this.romajiChars.querySelector('span[data-char-state="current"]') as HTMLElement | null;
    if (!curr) {
      const last = this.romajiChars.lastElementChild as HTMLElement | null;
      if (!last) {
        this.lastCaretX = 0;
        this.lastCaretY = 0;
        this.smoothCaret.style.transform = "translate(0px, 0px)";
        return;
      }
      const trackRect = this.romajiTrack.getBoundingClientRect();
      const lastRect = last.getBoundingClientRect();
      this.lastCaretX = lastRect.right - trackRect.left;
      this.lastCaretY = lastRect.top - trackRect.top;
      this.smoothCaret.style.transform = `translate(${this.lastCaretX.toFixed(1)}px, ${this.lastCaretY.toFixed(1)}px)`;
      return;
    }

    const trackRect = this.romajiTrack.getBoundingClientRect();
    const currRect = curr.getBoundingClientRect();
    this.lastCaretX = Math.max(0, currRect.left - trackRect.left - 1);
    this.lastCaretY = currRect.top - trackRect.top;
    this.smoothCaret.style.transform = `translate(${this.lastCaretX.toFixed(1)}px, ${this.lastCaretY.toFixed(1)}px)`;
  }

  private startTimer(): void {
    this.stopTimer();
    this.timerId = window.setInterval(() => {
      this.updateLiveStats();
    }, 100);
  }

  private stopTimer(): void {
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
  }

  private updateLiveStats(): void {
    const total = this.correctCount + this.mistakeCount;
    const elapsedSec = this.started
      ? Math.max((performance.now() - this.startPerfMs) / 1000, 0.1)
      : 0;
    const kps = this.started ? this.correctCount / elapsedSec : 0;
    const accuracy = total > 0 ? (this.correctCount / total) * 100 : 100;

    this.statOutputs.kps.textContent = `${kps.toFixed(2)} 打/秒`;
    this.statOutputs.accuracy.textContent =
      this.inputMode === "romaji" ? `${accuracy.toFixed(1)}%` : `非修正 ${accuracy.toFixed(1)}%`;
    this.statOutputs.streak.textContent =
      this.inputMode === "romaji" ? `連打 ${this.streak}` : `変換 ${this.compositionCount}回`;
    this.statOutputs.streak.dataset.hot = this.streak >= 20 ? "true" : "false";
    this.statOutputs.elapsed.textContent = `${elapsedSec.toFixed(1)}秒`;
  }

  private flashMistake(): void {
    this.stage.dataset.state = "mistake";
    if (this.mistypeTimerId !== null) {
      window.clearTimeout(this.mistypeTimerId);
    }
    this.mistypeTimerId = window.setTimeout(() => {
      this.stage.dataset.state = this.started ? "active" : "idle";
    }, 170);
  }

  private handleRomajiKeyDown(event: KeyboardEvent): void {
    if (!this.currentSet || this.resultCard.dataset.visible === "true") return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;

    if (event.key.length !== 1) return;
    event.preventDefault();
    if (event.repeat) return;

    const now = performance.now();
    if (!this.started) {
      this.started = true;
      this.startedAtIso = new Date().toISOString();
      this.startPerfMs = now;
      this.lastKeyPerfMs = now;
      this.tokenStartPerfMs = now;
      this.stage.dataset.state = "active";
      this.enterTypingFocus();
      this.statusLine.textContent = this.currentSet.weaknessSummary
        ? `弱点: ${this.currentSet.weaknessSummary} · Esc / Ctrl+C`
        : "Esc / Ctrl+C";
      this.startTimer();
    }

    const ikiMs = Math.max(0, now - this.lastKeyPerfMs);
    const totalSentences = this.currentSet.sentences.length;
    const quartile = Math.min(
      4,
      Math.floor((this.sentenceIndex / Math.max(totalSentences, 1)) * 4) + 1
    );
    const currToken = this.automaton.getCurrentToken();
    if (!currToken) return;

    let result = this.automaton.feedKey(event.key);
    if (!result.accepted) {
      const implicit = this.automaton.tryImplicitN(event.key);
      if (implicit) result = implicit;
    }

    this.seqNo += 1;
    this.tokenKeyCount += 1;

    const record: KeystrokeRecord = {
      sentenceIndex: this.sentenceIndex,
      seqNo: this.seqNo,
      expectedKey: result.accepted ? event.key : result.expectedChar,
      actualKey: event.key,
      isCorrect: result.accepted,
      prevKey: this.prevKey,
      ikiMs,
      keyCategory: currToken.category,
      quartile,
      kanaContext: currToken.kana,
      physicalCode: event.code,
      shiftKey: event.shiftKey,
    };
    this.keystrokes.push(record);
    this.biomechanics.onKeyDown(record, now, event.code, event.key);

    const pan = this.getPanForKey(event.key);

    if (result.accepted) {
      this.correctCount += 1;
      this.streak += 1;
      this.updateFlowFeedback(ikiMs);

      if (this.weakKeySet.has(event.key) && ikiMs < 450) {
        this.triggerBreakthrough();
      }

      const beforeKey = this.prevKey;
      this.prevKey = event.key;
      this.lastKeyPerfMs = now;

      if (result.completedToken) {
        this.kanaAttempts.push({
          sentenceIndex: this.sentenceIndex,
          tokenIndex: this.tokenIndex,
          kana: result.completedToken.kana,
          chosenPattern: result.completedToken.chosenPattern,
          prevKey: beforeKey,
          nextKana: result.completedToken.nextKana,
          totalMs: Math.max(0, now - this.tokenStartPerfMs),
          keyCount: this.tokenKeyCount,
          mistakeCount: this.tokenMistakeCount,
          isClean: this.tokenMistakeCount === 0,
          candidateCount: result.completedToken.candidateCount,
        });
        this.tokenIndex += 1;
        this.tokenStartPerfMs = now;
        this.tokenKeyCount = 0;
        this.tokenMistakeCount = 0;
      }

      if (result.sentenceDone) {
        this.flashLiveKey(event.key, "pressed", event.shiftKey);
        this.pushRhythmBar(ikiMs, true);
        this.sentenceIndex += 1;
        this.tokenIndex = 0;
        if (this.sentenceIndex >= this.currentSet.sentences.length) {
          this.audio.playSessionComplete();
          void this.finishRomajiSession();
          return;
        }
        this.audio.playSentenceComplete();
        this.renderSentence();
      } else {
        this.flashLiveKey(event.key, "pressed", event.shiftKey);
        this.pushRhythmBar(ikiMs, true);
        this.audio.playKey(pan, { key: event.key, ikiMs });
        this.refreshGuide();
        this.triggerMlPrediction(record);
      }
    } else {
      this.mistakeCount += 1;
      this.streak = 0;
      this.tokenMistakeCount += 1;
      this.lastKeyPerfMs = now;
      this.stage.dataset.flow = "slow";
      this.flashLiveKey(event.key, "missed", event.shiftKey);
      this.pushRhythmBar(ikiMs, false);
      this.audio.playMistake(pan);
      this.showMistakeGhost(result.expectedChar, event.key);
      this.flashMistake();
      this.triggerMlPrediction(record);
    }

    this.updateLiveStats();
  }

  private triggerMlPrediction(record: KeystrokeRecord): void {
    if (!this.mlEnabled || this.predictor?.getStatus() !== "ready") return;
    const nextExpected = this.automaton.getPrimaryExpectedChar() || null;
    if (!nextExpected) return;
    void this.predictor.onKeystroke(record, nextExpected).then((pred) => {
      if (pred && this.started && this.resultCard.dataset.visible !== "true") {
        this.applyLiveMlPrediction(pred);
      }
    });
  }

  private renderResultRiskTimeline(): void {
    this.resultRiskTimeline.replaceChildren();
    const predictions = this.predictor?.getHistory() ?? [];
    if (predictions.length < 2) {
      this.resultRiskTimeline.dataset.visible = "false";
      return;
    }

    const summary = buildRiskTimelineModel(this.keystrokes, predictions);
    const points = summary.points;
    if (points.length < 2) {
      this.resultRiskTimeline.dataset.visible = "false";
      return;
    }

    this.resultRiskTimeline.dataset.visible = "true";
    const svgNS = "http://www.w3.org/2000/svg";
    const width = 640;
    const height = 96;
    const padX = 8;
    const padY = 10;
    const usableW = width - padX * 2;
    const usableH = height - padY * 2;
    const xAt = (idx: number) => padX + (idx / Math.max(points.length - 1, 1)) * usableW;
    const yAt = (prob: number) => height - padY - Math.max(0, Math.min(1, prob)) * usableH;

    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "予測ミス予兆と疲労推移");

    const thresholdLine = document.createElementNS(svgNS, "line");
    thresholdLine.setAttribute("x1", String(padX));
    thresholdLine.setAttribute("x2", String(width - padX));
    thresholdLine.setAttribute("y1", yAt(0.5).toFixed(1));
    thresholdLine.setAttribute("y2", yAt(0.5).toFixed(1));
    thresholdLine.setAttribute("stroke", "var(--border)");
    thresholdLine.setAttribute("stroke-dasharray", "4 4");
    svg.appendChild(thresholdLine);

    const riskCoords = points.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.slipProb).toFixed(1)}`);
    const areaPath = document.createElementNS(svgNS, "path");
    areaPath.setAttribute(
      "d",
      `M ${xAt(0).toFixed(1)},${(height - padY).toFixed(1)} L ${riskCoords.join(" L ")} L ${xAt(points.length - 1).toFixed(1)},${(height - padY).toFixed(1)} Z`
    );
    areaPath.setAttribute("fill", "var(--warn-soft)");
    areaPath.setAttribute("opacity", "0.75");
    svg.appendChild(areaPath);

    const fatigueLine = document.createElementNS(svgNS, "polyline");
    fatigueLine.setAttribute("fill", "none");
    fatigueLine.setAttribute("stroke", "var(--accent)");
    fatigueLine.setAttribute("stroke-width", "1.4");
    fatigueLine.setAttribute("stroke-dasharray", "3 3");
    fatigueLine.setAttribute(
      "points",
      points.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.fatigueScore).toFixed(1)}`).join(" ")
    );
    svg.appendChild(fatigueLine);

    const riskLine = document.createElementNS(svgNS, "polyline");
    riskLine.setAttribute("fill", "none");
    riskLine.setAttribute("stroke", "var(--warn)");
    riskLine.setAttribute("stroke-width", "1.8");
    riskLine.setAttribute("points", riskCoords.join(" "));
    svg.appendChild(riskLine);

    points.forEach((p, idx) => {
      if (!p.isMistake) return;
      const circle = document.createElementNS(svgNS, "circle");
      circle.setAttribute("cx", xAt(idx).toFixed(1));
      circle.setAttribute("cy", yAt(p.slipProb).toFixed(1));
      circle.setAttribute("r", "3.6");
      circle.setAttribute("fill", "var(--danger)");
      const title = document.createElementNS(svgNS, "title");
      title.textContent = `ミス #${p.strokeIndex + 1}: ${p.expectedKey} ≠ ${p.actualKey} (予兆 ${Math.round(p.slipProb * 100)}%)`;
      circle.appendChild(title);
      svg.appendChild(circle);
    });

    this.resultRiskTimeline.appendChild(svg);

    const manifest = this.predictor?.getManifest();
    const latency = this.predictor?.getLatencyStats();
    const caption = document.createElement("figcaption");
    const parts: string[] = [
      `ミス前予兆検知: ${summary.flaggedBeforeMistake}/${summary.totalMistakes}件`,
      `最大予兆 ${Math.round(summary.maxSlipProb * 100)}%`,
    ];
    if (manifest) {
      parts.push(`${manifest.model_arch} v${manifest.model_version}`);
    }
    if (latency && latency.count > 0) {
      parts.push(`遅延 p50 ${latency.p50Ms.toFixed(2)}ms / p99 ${latency.p99Ms.toFixed(2)}ms`);
    }
    caption.textContent = parts.join(" · ");
    this.resultRiskTimeline.appendChild(caption);
  }

  private renderResultSparkline(): void {
    this.resultSparkline.replaceChildren();
    const strokes = this.keystrokes.filter((k) => k.ikiMs > 0);
    if (strokes.length < 3) return;

    const svgNS = "http://www.w3.org/2000/svg";
    const width = 640;
    const height = 54;
    const padX = 4;
    const padY = 6;
    const maxIki = Math.min(1800, Math.max(450, ...strokes.map((s) => Math.min(s.ikiMs, 1800))));

    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const points: string[] = [];
    const stepX = (width - padX * 2) / Math.max(strokes.length - 1, 1);

    strokes.forEach((s, idx) => {
      const x = padX + idx * stepX;
      const clamped = Math.min(s.ikiMs, maxIki);
      const y = height - padY - (clamped / maxIki) * (height - padY * 2);
      points.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    });

    const polyline = document.createElementNS(svgNS, "polyline");
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", "var(--accent)");
    polyline.setAttribute("stroke-width", "1.4");
    polyline.setAttribute("points", points.join(" "));
    svg.appendChild(polyline);

    strokes.forEach((s, idx) => {
      if (s.isCorrect && s.ikiMs < 650) return;
      const x = padX + idx * stepX;
      const clamped = Math.min(s.ikiMs, maxIki);
      const y = height - padY - (clamped / maxIki) * (height - padY * 2);
      const circle = document.createElementNS(svgNS, "circle");
      circle.setAttribute("cx", x.toFixed(1));
      circle.setAttribute("cy", y.toFixed(1));
      circle.setAttribute("r", s.isCorrect ? "2.4" : "3.2");
      circle.setAttribute("fill", s.isCorrect ? "var(--warn)" : "var(--danger)");

      const title = document.createElementNS(svgNS, "title");
      const label = s.isCorrect
        ? `${s.prevKey ?? ""}→${s.expectedKey} (${Math.round(s.ikiMs)}ms)`
        : s.expectedKey === s.actualKey
          ? `修正: ${s.expectedKey} (${Math.round(s.ikiMs)}ms)`
          : `ミス: ${s.expectedKey} ≠ ${s.actualKey} (${Math.round(s.ikiMs)}ms)`;
      title.textContent = label;
      circle.appendChild(title);
      svg.appendChild(circle);
    });

    this.resultSparkline.appendChild(svg);
  }

  private renderResultInsights(): void {
    this.resultDragTop3.replaceChildren();
    this.resultDeltaList.replaceChildren();

    // 1. Top 3 drags in this session (mistakes first, then slowest keys/kana)
    const dragItems: Array<{ label: string; score: number; kind: "mistake" | "slow" }> = [];
    const confMap = new Map<string, number>();
    for (const s of this.keystrokes) {
      if (!s.isCorrect) {
        const k =
          s.expectedKey === s.actualKey
            ? `修正 ${s.expectedKey}`
            : `${s.expectedKey} ≠ ${s.actualKey}`;
        confMap.set(k, (confMap.get(k) ?? 0) + 1);
      }
    }
    for (const [pair, cnt] of confMap.entries()) {
      dragItems.push({ label: `${pair} ×${cnt}`, score: cnt * 500, kind: "mistake" });
    }

    const keyIkis = new Map<string, number[]>();
    for (const s of this.keystrokes) {
      if (s.isCorrect && s.ikiMs > 0 && s.ikiMs < 5000 && s.expectedKey !== " ") {
        const arr = keyIkis.get(s.expectedKey) ?? [];
        arr.push(s.ikiMs);
        keyIkis.set(s.expectedKey, arr);
      }
    }
    for (const [k, list] of keyIkis.entries()) {
      if (list.length < 2) continue;
      const med = Math.round(medianOf(list));
      if (med >= 360) {
        dragItems.push({ label: `${k} ${med}ms`, score: med, kind: "slow" });
      }
    }

    const top3 = dragItems.sort((a, b) => b.score - a.score).slice(0, 3);
    for (const item of top3) {
      const li = document.createElement("li");
      li.dataset.kind = item.kind;
      li.textContent = item.label;
      this.resultDragTop3.appendChild(li);
    }

    // 2. Before / After delta for weakness drill targets
    const targets = this.currentSet?.weaknessTargets ?? [];
    for (const t of targets) {
      let currentMs: number | null = null;
      let currentErr: number | null = null;

      if (t.kind === "key") {
        const matched = this.keystrokes.filter((s) => s.expectedKey === t.target && s.ikiMs > 0);
        if (matched.length > 0) {
          currentMs = Math.round(medianOf(matched.map((m) => m.ikiMs)));
          currentErr = matched.filter((m) => !m.isCorrect).length / matched.length;
        }
      } else if (t.kind === "bigram") {
        const prev = t.target[0];
        const next = t.target[1];
        const matched = this.keystrokes.filter(
          (s) => s.prevKey === prev && s.expectedKey === next && s.ikiMs > 0
        );
        if (matched.length > 0) {
          currentMs = Math.round(medianOf(matched.map((m) => m.ikiMs)));
          currentErr = matched.filter((m) => !m.isCorrect).length / matched.length;
        }
      } else if (t.kind === "kana") {
        const matched = this.kanaAttempts.filter((a) => a.kana === t.target);
        if (matched.length > 0) {
          currentMs = Math.round(medianOf(matched.map((m) => m.totalMs)));
          currentErr = matched.filter((m) => !m.isClean).length / matched.length;
        }
      }

      if (currentMs === null || currentErr === null) continue;
      const baseErrPct = Math.round(t.baselineErrorRate * 100);
      const currErrPct = Math.round(currentErr * 100);
      const improved =
        currentMs < t.baselineMedianMs - 25 || currErrPct < baseErrPct - 5;
      const worsened =
        currentMs > t.baselineMedianMs + 40 && currErrPct >= baseErrPct;

      const li = document.createElement("li");
      li.dataset.delta = improved ? "better" : worsened ? "worse" : "flat";
      li.textContent = `${t.label}: ${t.baselineMedianMs}→${currentMs}ms (${baseErrPct}%→${currErrPct}%)`;
      this.resultDeltaList.appendChild(li);
    }
  }

  private async finishRomajiSession(): Promise<void> {
    if (!this.currentSet) return;
    await this.submitSession({
      problemSetId: this.currentSet.id,
      problemTitle: this.currentSet.title,
      sentenceCount: this.currentSet.sentences.length,
      inputMode: "romaji",
      detailNote: "",
    });
  }

  private async finishImeSession(): Promise<void> {
    if (!this.currentSet) return;
    await this.submitSession({
      problemSetId: `${this.currentSet.id}:ime`,
      problemTitle: `${this.currentSet.title}（変換あり）`,
      sentenceCount: this.currentSet.sentences.length,
      inputMode: "ime",
      detailNote: `変換 ${this.compositionCount}回 · 修正 ${this.backspaceCount}回`,
    });
  }

  private async submitSession(meta: {
    problemSetId: string;
    problemTitle: string;
    sentenceCount: number;
    inputMode: InputMode;
    detailNote: string;
  }): Promise<void> {
    this.stopTimer();
    document.body.dataset.typingFocus = "false";

    const endPerf = performance.now();
    const durationMs = Math.max(100, this.started ? endPerf - this.startPerfMs : 100);
    const totalKeys = Math.max(1, this.correctCount + this.mistakeCount);
    const accuracy = this.correctCount / totalKeys;
    const kps = this.correctCount / (durationMs / 1000);

    this.stage.dataset.state = "done";
    this.progressBar.value = this.progressBar.max;
    this.statusLine.textContent = "完了";

    this.resultFields.kps.textContent = `${kps.toFixed(2)} 打/秒`;
    this.resultFields.accuracy.textContent = `${(accuracy * 100).toFixed(1)}%`;
    this.resultFields.duration.textContent = `${(durationMs / 1000).toFixed(1)}秒`;
    this.resultFields.keys.textContent = `${totalKeys}`;
    this.resultFields.mistakes.textContent = `${this.mistakeCount}`;
    this.renderResultSparkline();
    this.renderResultRiskTimeline();
    this.renderResultInsights();
    this.resultCard.dataset.visible = "true";

    const submission: SessionSubmission = {
      problemSetId: meta.problemSetId,
      problemTitle: meta.problemTitle,
      layoutId: this.layoutId,
      startedAt: this.startedAtIso || new Date().toISOString(),
      endedAt: new Date().toISOString(),
      durationMs,
      sentenceCount: meta.sentenceCount,
      keyCount: totalKeys,
      correctCount: this.correctCount,
      mistakeCount: this.mistakeCount,
      accuracy,
      kps,
      inputMode: meta.inputMode,
      compositionCount: this.compositionCount,
      backspaceCount: this.backspaceCount,
      keystrokes: this.keystrokes,
      kanaAttempts: this.kanaAttempts,
    };

    try {
      const saved = await this.callbacks.onSessionCompleted(submission);
      this.resultSaveStatus.textContent = `#${saved.id} 保存済`;
      const extraParts: string[] = [];
      if (meta.detailNote) extraParts.push(meta.detailNote);
      if (saved.inferred && (saved.inferred.added > 0 || saved.inferred.updated > 0)) {
        extraParts.push(
          `配列更新（+${saved.inferred.added} / 更新 ${saved.inferred.updated}）`
        );
      }
      this.resultInferStatus.textContent = extraParts.join(" / ");
    } catch (err) {
      this.resultSaveStatus.textContent = `保存失敗: ${String(err)}`;
    }
  }
}
