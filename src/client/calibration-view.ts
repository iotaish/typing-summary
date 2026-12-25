import type {
  CalibrationConfig,
  CalibrationStep,
  FingerName,
  HandSide,
  KeyboardLayout,
  KeyMappingEntry,
  LayoutInferResponse,
  ObservedKeySample,
} from "../shared/types.ts";

interface BrowserKeyboardLayoutMap {
  entries(): IterableIterator<[string, string]>;
}

interface NavigatorWithKeyboard extends Navigator {
  keyboard?: {
    getLayoutMap?: () => Promise<BrowserKeyboardLayoutMap>;
  };
}

const SWEEP_COL_ASSIGNMENTS: Array<{ hand: HandSide; finger: FingerName }> = [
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
  { hand: "right", finger: "pinky" },
  { hand: "right", finger: "pinky" },
];

export type SweepRowKey = "num" | "top" | "home" | "bottom";

const SWEEP_ROW_ORDER: readonly SweepRowKey[] = ["num", "top", "home", "bottom"];

const DEFAULT_NUM_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"];

export function buildSweepEntriesFromRows(
  rows: Partial<Record<SweepRowKey, string>>
): KeyMappingEntry[] {
  const entries: KeyMappingEntry[] = [];

  for (const row of SWEEP_ROW_ORDER) {
    const text = rows[row] ?? "";
    const chars = [...text];
    chars.forEach((rawChar, idx) => {
      const ch = rawChar.toLowerCase();
      if (ch === " ") return;
      const assign = SWEEP_COL_ASSIGNMENTS[idx] ?? { hand: "right", finger: "pinky" };
      entries.push({
        key: ch,
        hand: assign.hand,
        finger: assign.finger,
        row,
        col: idx + 1,
        layer: "base",
        needsShift: false,
        label: ch,
        source: "calibrated",
      });
    });
  }

  const hasExplicitNumRow = (rows.num ?? "").trim().length > 0;
  if (!hasExplicitNumRow && entries.length > 0) {
    const usedKeys = new Set(entries.map((e) => e.key));
    DEFAULT_NUM_KEYS.forEach((ch, idx) => {
      if (usedKeys.has(ch)) return;
      const assign = SWEEP_COL_ASSIGNMENTS[idx] ?? { hand: "right", finger: "pinky" };
      entries.push({
        key: ch,
        hand: assign.hand,
        finger: assign.finger,
        row: "num",
        col: idx + 1,
        layer: "base",
        needsShift: false,
        label: ch,
        source: "preset",
        physicalCode: `Digit${ch}`,
      });
    });
  }

  return entries;
}

export class LayoutCalibrationController {
  private readonly config: CalibrationConfig;
  private readonly onSaveCalibrated: (entries: KeyMappingEntry[]) => Promise<KeyboardLayout>;
  private readonly onInferSamples: (samples: ObservedKeySample[]) => Promise<LayoutInferResponse>;

  private readonly panel: HTMLElement;
  private readonly stageLabel: HTMLElement;
  private readonly progress: HTMLProgressElement;
  private readonly prompt: HTMLElement;
  private readonly recordedOut: HTMLOutputElement;
  private readonly sweepForm: HTMLFormElement;
  private readonly sweepInputs: Record<SweepRowKey, HTMLInputElement>;
  private readonly sweepPreview: HTMLOutputElement;

  private active = false;
  private mode: "sweep" | "step" = "sweep";
  private flatSteps: Array<{ stageLabel: string; step: CalibrationStep }> = [];
  private currentIdx = 0;
  private recorded: KeyMappingEntry[] = [];

  constructor(
    config: CalibrationConfig,
    onSaveCalibrated: (entries: KeyMappingEntry[]) => Promise<KeyboardLayout>,
    onInferSamples: (samples: ObservedKeySample[]) => Promise<LayoutInferResponse>
  ) {
    this.config = config;
    this.onSaveCalibrated = onSaveCalibrated;
    this.onInferSamples = onInferSamples;

    this.panel = document.querySelector('[data-role="calibration-panel"]')!;
    this.stageLabel = document.querySelector('[data-role="cal-stage-label"]')!;
    this.progress = document.querySelector('[data-role="cal-progress"]')!;
    this.prompt = document.querySelector('[data-role="cal-prompt"]')!;
    this.recordedOut = document.querySelector('[data-role="cal-recorded"]')!;
    this.sweepForm = document.querySelector('[data-role="cal-sweep-form"]')!;
    this.sweepInputs = {
      num: document.querySelector('[data-sweep-row="num"]')!,
      top: document.querySelector('[data-sweep-row="top"]')!,
      home: document.querySelector('[data-sweep-row="home"]')!,
      bottom: document.querySelector('[data-sweep-row="bottom"]')!,
    };
    this.sweepPreview = document.querySelector('[data-role="cal-sweep-preview"]')!;

    this.bindEvents();
  }

  private bindEvents(): void {
    document.querySelectorAll('button[data-cal-mode]').forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = (btn as HTMLButtonElement).dataset.calMode as "sweep" | "step";
        this.setMode(nextMode);
      });
    });

    document
      .querySelector('[data-action="cal-cancel"]')!
      .addEventListener("click", () => this.stop());

    document
      .querySelector('[data-action="cal-skip"]')!
      .addEventListener("click", () => this.skipStep());

    document
      .querySelector('[data-action="cal-finish"]')!
      .addEventListener("click", () => {
        void this.finishAndSave();
      });

    document
      .querySelector('[data-action="cal-sweep-clear"]')!
      .addEventListener("click", () => {
        for (const rowKey of SWEEP_ROW_ORDER) {
          this.sweepInputs[rowKey].value = "";
        }
        this.updateSweepPreview();
        this.sweepInputs.num.focus();
      });

    SWEEP_ROW_ORDER.forEach((rowKey, idx) => {
      const input = this.sweepInputs[rowKey];
      input.addEventListener("input", () => this.updateSweepPreview());
      input.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          this.stop();
          return;
        }
        if (event.key === "Enter" && idx < SWEEP_ROW_ORDER.length - 1) {
          event.preventDefault();
          this.sweepInputs[SWEEP_ROW_ORDER[idx + 1]].focus();
        }
      });
    });

    this.sweepForm.addEventListener("submit", (event) => {
      event.preventDefault();
      void this.saveSweep();
    });

    window.addEventListener("keydown", (event) => {
      if (!this.active || this.mode !== "step") return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.key === "Escape") {
        event.preventDefault();
        this.stop();
        return;
      }
      if (event.key === "Enter") {
        event.preventDefault();
        void this.finishAndSave();
        return;
      }
      if (event.key === " ") {
        event.preventDefault();
        this.skipStep();
        return;
      }
      if (event.key.length !== 1) return;

      event.preventDefault();
      this.captureKey(event.key, event.code, event.shiftKey);
    });
  }

  private setMode(nextMode: "sweep" | "step"): void {
    this.mode = nextMode;
    this.panel.dataset.mode = nextMode;
    document.querySelectorAll('button[data-cal-mode]').forEach((btn) => {
      const el = btn as HTMLButtonElement;
      el.dataset.active = el.dataset.calMode === nextMode ? "true" : "false";
    });
    if (nextMode === "sweep") {
      this.sweepInputs.num.focus();
      this.updateSweepPreview();
    } else {
      this.renderCurrentStep();
    }
  }

  private buildSweepEntries(): KeyMappingEntry[] {
    return buildSweepEntriesFromRows({
      num: this.sweepInputs.num.value,
      top: this.sweepInputs.top.value,
      home: this.sweepInputs.home.value,
      bottom: this.sweepInputs.bottom.value,
    });
  }

  private updateSweepPreview(): void {
    const rows: Array<{ label: string; key: SweepRowKey }> = [
      { label: "数字", key: "num" },
      { label: "上段", key: "top" },
      { label: "ホーム", key: "home" },
      { label: "下段", key: "bottom" },
    ];

    const lines: string[] = [];
    for (const { label, key } of rows) {
      const chars = [...this.sweepInputs[key].value];
      if (chars.length === 0) continue;
      const mapped = chars
        .map((ch, idx) => {
          if (ch === " ") return null;
          const assign = SWEEP_COL_ASSIGNMENTS[idx] ?? { hand: "right", finger: "pinky" };
          const h = assign.hand === "left" ? "L" : "R";
          const f = assign.finger[0].toUpperCase();
          return `${ch.toLowerCase()}(${h}${f})`;
        })
        .filter((x): x is string => x !== null);
      lines.push(`${label} [${mapped.length}]: ${mapped.join(" ")}`);
    }

    this.sweepPreview.textContent = lines.join("\n");
  }

  private async saveSweep(): Promise<void> {
    const entries = this.buildSweepEntries();
    if (entries.length === 0) return;
    // Deduplicate by key (later row overrides earlier if user pressed a duplicate by mistake)
    const map = new Map<string, KeyMappingEntry>();
    for (const e of entries) {
      map.set(e.key, e);
    }
    this.stop();
    await this.onSaveCalibrated([...map.values()]);
  }

  public start(mode: "sweep" | "step" = "sweep"): void {
    this.flatSteps = this.config.stages.flatMap((stage) =>
      stage.steps.map((step) => ({ stageLabel: stage.label, step }))
    );
    this.currentIdx = 0;
    this.recorded = [];
    this.active = true;
    document.body.dataset.calibrating = "true";
    this.panel.dataset.visible = "true";
    this.setMode(mode);
  }

  public stop(): void {
    this.active = false;
    document.body.dataset.calibrating = "false";
    this.panel.dataset.visible = "false";
  }

  private renderCurrentStep(): void {
    const item = this.flatSteps[this.currentIdx];
    if (!item) {
      void this.finishAndSave();
      return;
    }

    this.stageLabel.textContent = `${item.stageLabel}（${this.currentIdx + 1} / ${this.flatSteps.length}）`;
    this.progress.max = this.flatSteps.length;
    this.progress.value = this.currentIdx;
    this.prompt.textContent = `${item.step.prompt} のキーを押してください`;
    this.recordedOut.textContent =
      this.recorded.length > 0
        ? `登録済: ${this.recorded.map((r) => r.key).join(" ")}`
        : "まだキーは押されていません";
  }

  private captureKey(key: string, code: string, shiftKey: boolean): void {
    const item = this.flatSteps[this.currentIdx];
    if (!item) return;

    const normalized = key.toLowerCase();
    const entry: KeyMappingEntry = {
      key: normalized,
      hand: item.step.hand,
      finger: item.step.finger,
      row: item.step.row,
      col: item.step.col,
      layer: shiftKey ? "shift" : "base",
      needsShift: shiftKey,
      label: normalized,
      source: "calibrated",
      physicalCode: code,
    };

    const existingIdx = this.recorded.findIndex((r) => r.key === normalized);
    if (existingIdx >= 0) {
      this.recorded[existingIdx] = entry;
    } else {
      this.recorded.push(entry);
    }

    this.currentIdx += 1;
    this.renderCurrentStep();
  }

  private skipStep(): void {
    this.currentIdx += 1;
    this.renderCurrentStep();
  }

  private async finishAndSave(): Promise<void> {
    const entries = [...this.recorded];
    this.stop();
    if (entries.length > 0) {
      await this.onSaveCalibrated(entries);
    }
  }

  public async probeOsLayout(): Promise<{ supported: boolean; message: string; result?: LayoutInferResponse }> {
    const nav = navigator as NavigatorWithKeyboard;
    if (!nav.keyboard?.getLayoutMap) {
      return {
        supported: false,
        message: "このブラウザは Keyboard.getLayoutMap() に未対応です。「なぞり登録」を使うと3秒で登録できます。",
      };
    }

    try {
      const map = await nav.keyboard.getLayoutMap();
      const samples: ObservedKeySample[] = [];
      for (const [code, key] of map.entries()) {
        if (key && key.length === 1) {
          samples.push({ key, code, shiftKey: false });
        }
      }
      if (samples.length === 0) {
        return {
          supported: false,
          message: "OS配列マップを取得できませんでした。「なぞり登録」で登録してください。",
        };
      }
      const result = await this.onInferSamples(samples);
      const hint = result.firmwareRemapSuspected
        ? "（OS上はQWERTYに見えます。Karabiner・本体側リマップ配列の場合は「なぞり登録」を使ってください）"
        : `（QWERTYと異なる配置を ${result.nonQwertyCount} キー検出しました）`;
      return {
        supported: true,
        message: `OS配列から ${result.totalMapped} キーを取り込みました${hint}`,
        result,
      };
    } catch (err) {
      return {
        supported: false,
        message: `OS配列の取得に失敗しました: ${String(err)}`,
      };
    }
  }
}
