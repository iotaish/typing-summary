import type {
  FingerName,
  HandSide,
  KeyboardLayout,
  KeyMappingEntry,
  KeyMappingSource,
  LayoutPresetDefinition,
  RowName,
} from "../shared/types.ts";

const SOURCE_LABELS: Record<KeyMappingSource, string> = {
  manual: "手動",
  calibrated: "押下登録",
  preset: "プリセット",
  inferred: "自動検出",
};

const FINGER_SHORT: Record<FingerName, string> = {
  pinky: "小",
  ring: "薬",
  middle: "中",
  index: "人",
  thumb: "親",
};

const HAND_SHORT: Record<HandSide, string> = {
  left: "L",
  right: "R",
  thumb: "T",
};

const ROW_ORDER: RowName[] = ["num", "top", "home", "bottom", "thumb", "layer"];

export interface LayoutEditorCallbacks {
  onSave: (layout: KeyboardLayout) => Promise<{ saved: boolean; count: number }>;
  onStartCalibration: () => void;
  onProbeOs: () => Promise<string>;
  onApplyPreset: (presetId: string) => Promise<KeyboardLayout>;
}

export class LayoutEditorView {
  private layout: KeyboardLayout = {
    id: "custom-default",
    name: "カスタム配列",
    description: "",
    keys: [],
  };
  private selectedKeyChar: string | null = null;
  private readonly callbacks: LayoutEditorCallbacks;

  private readonly nameInput: HTMLInputElement;
  private readonly descInput: HTMLInputElement;
  private readonly saveStatus: HTMLOutputElement;
  private readonly boardHost: HTMLElement;
  private readonly keycapTemplate: HTMLTemplateElement;
  private readonly keyList: HTMLTableSectionElement;
  private readonly rowTemplate: HTMLTemplateElement;
  private readonly bulkInput: HTMLTextAreaElement;
  private readonly presetSelect: HTMLSelectElement;

  private readonly editorLegend: HTMLElement;
  private readonly editorSubmitBtn: HTMLButtonElement;
  private readonly editorDeleteBtn: HTMLButtonElement;
  private readonly keyCharInput: HTMLInputElement;
  private readonly keyHandSelect: HTMLSelectElement;
  private readonly keyFingerSelect: HTMLSelectElement;
  private readonly keyRowSelect: HTMLSelectElement;
  private readonly keyColInput: HTMLInputElement;
  private readonly keyLayerInput: HTMLInputElement;
  private readonly keyShiftInput: HTMLInputElement;

  constructor(callbacks: LayoutEditorCallbacks) {
    this.callbacks = callbacks;

    this.nameInput = document.querySelector('[data-input="layout-name"]')!;
    this.descInput = document.querySelector('[data-input="layout-description"]')!;
    this.saveStatus = document.querySelector('[data-role="layout-save-status"]')!;
    this.boardHost = document.querySelector('[data-role="layout-keyboard-board"]')!;
    this.keycapTemplate = document.querySelector('[data-template="editor-keycap"]')!;
    this.keyList = document.querySelector('[data-list="layout-keys"]')!;
    this.rowTemplate = document.querySelector('[data-template="layout-key-row"]')!;
    this.bulkInput = document.querySelector('[data-input="layout-json-bulk"]')!;
    this.presetSelect = document.querySelector('[data-role="layout-preset-select"]')!;

    this.editorLegend = document.querySelector('[data-role="key-editor-legend"]')!;
    this.editorSubmitBtn = document.querySelector('[data-role="key-editor-submit"]')!;
    this.editorDeleteBtn = document.querySelector('[data-action="key-editor-delete"]')!;
    this.keyCharInput = document.querySelector('[data-input="key-char"]')!;
    this.keyHandSelect = document.querySelector('[data-input="key-hand"]')!;
    this.keyFingerSelect = document.querySelector('[data-input="key-finger"]')!;
    this.keyRowSelect = document.querySelector('[data-input="key-row"]')!;
    this.keyColInput = document.querySelector('[data-input="key-col"]')!;
    this.keyLayerInput = document.querySelector('[data-input="key-layer"]')!;
    this.keyShiftInput = document.querySelector('[data-input="key-shift"]')!;

    this.bindEvents();
  }

  private bindEvents(): void {
    document
      .querySelector('[data-action="layout-open-calibration"]')!
      .addEventListener("click", () => {
        this.callbacks.onStartCalibration();
      });

    document
      .querySelector('[data-action="layout-probe-os"]')!
      .addEventListener("click", async () => {
        this.saveStatus.textContent = await this.callbacks.onProbeOs();
      });

    document
      .querySelector('[data-action="apply-layout-preset"]')!
      .addEventListener("click", async () => {
        const presetId = this.presetSelect.value;
        if (!presetId) return;
        const applied = await this.callbacks.onApplyPreset(presetId);
        this.setLayout(applied);
        this.saveStatus.textContent = `プリセット「${applied.name}」（${applied.keys.length}キー）を適用しました`;
      });

    document
      .querySelector('[data-role="layout-meta-form"]')!
      .addEventListener("submit", async (e) => {
        e.preventDefault();
        this.layout.name = this.nameInput.value.trim() || this.layout.name;
        this.layout.description = this.descInput.value.trim();
        const res = await this.callbacks.onSave(this.layout);
        this.saveStatus.textContent = `保存完了（${res.count}キー）`;
      });

    document
      .querySelector('[data-role="add-key-form"]')!
      .addEventListener("submit", async (e) => {
        e.preventDefault();
        const keyChar = this.keyCharInput.value.trim().toLowerCase();
        if (!keyChar) return;

        const hand = this.keyHandSelect.value as HandSide;
        const finger = this.keyFingerSelect.value as FingerName;
        const row = this.keyRowSelect.value as RowName;
        const colRaw = this.keyColInput.value.trim();
        const col = colRaw === "" ? undefined : Number(colRaw);
        const layer = this.keyLayerInput.value.trim() || "base";
        const needsShift = this.keyShiftInput.checked;

        const targetChar = this.selectedKeyChar;
        const existingBySelected =
          targetChar !== null
            ? this.layout.keys.findIndex((k) => k.key === targetChar)
            : -1;
        const existingByNewChar = this.layout.keys.findIndex((k) => k.key === keyChar);

        const baseEntry =
          existingBySelected >= 0
            ? this.layout.keys[existingBySelected]
            : existingByNewChar >= 0
              ? this.layout.keys[existingByNewChar]
              : null;

        const next: KeyMappingEntry = {
          key: keyChar,
          hand,
          finger,
          row,
          col: Number.isFinite(col) ? col : baseEntry?.col,
          layer,
          needsShift,
          source: "manual",
          physicalCode: baseEntry?.physicalCode,
        };

        if (existingBySelected >= 0) {
          this.layout.keys[existingBySelected] = next;
          // Remove duplicate if renamed onto another existing key
          if (existingByNewChar >= 0 && existingByNewChar !== existingBySelected) {
            this.layout.keys.splice(existingByNewChar, 1);
          }
        } else if (existingByNewChar >= 0) {
          this.layout.keys[existingByNewChar] = next;
        } else {
          this.layout.keys.push(next);
        }

        this.selectedKeyChar = keyChar;
        this.renderBoard();
        this.renderKeys();
        const res = await this.callbacks.onSave(this.layout);
        this.saveStatus.textContent = `キー「${keyChar}」を更新して保存しました（計${res.count}キー）`;
      });

    document
      .querySelector('[data-action="key-editor-new"]')!
      .addEventListener("click", () => {
        this.clearSelection();
      });

    this.editorDeleteBtn.addEventListener("click", async () => {
      if (!this.selectedKeyChar) return;
      const removed = this.selectedKeyChar;
      this.layout.keys = this.layout.keys.filter((item) => item.key !== removed);
      this.clearSelection();
      this.renderBoard();
      this.renderKeys();
      const res = await this.callbacks.onSave(this.layout);
      this.saveStatus.textContent = `キー「${removed}」を削除して保存しました（計${res.count}キー）`;
    });

    document
      .querySelector('[data-action="export-layout"]')!
      .addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(this.layout, null, 2)], {
          type: "application/json",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${this.layout.id}.json`;
        a.click();
        URL.revokeObjectURL(url);
      });

    document
      .querySelector('[data-action="import-layout"]')!
      .addEventListener("click", () => {
        try {
          const parsed = JSON.parse(this.bulkInput.value) as KeyboardLayout;
          if (!Array.isArray(parsed.keys)) throw new Error("keys配列が見つかりません");
          this.setLayout({
            id: parsed.id || this.layout.id,
            name: parsed.name || this.layout.name,
            description: parsed.description || "",
            keys: parsed.keys.map((k) => ({ ...k, source: k.source ?? "manual" })),
          });
          this.saveStatus.textContent = `JSON読込完了（${parsed.keys.length}キー・保存ボタンでSQLiteへ反映）`;
        } catch (err) {
          this.saveStatus.textContent = `JSON解析エラー: ${String(err)}`;
        }
      });
  }

  public setPresets(presets: LayoutPresetDefinition[]): void {
    this.presetSelect.replaceChildren();
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      this.presetSelect.appendChild(opt);
    }
  }

  public setLayout(layout: KeyboardLayout): void {
    this.layout = {
      id: layout.id,
      name: layout.name,
      description: layout.description,
      keys: [...layout.keys],
    };
    this.nameInput.value = this.layout.name;
    this.descInput.value = this.layout.description;
    if (
      this.selectedKeyChar &&
      !this.layout.keys.some((k) => k.key === this.selectedKeyChar)
    ) {
      this.clearSelection();
    }
    this.renderBoard();
    this.renderKeys();
  }

  public getLayout(): KeyboardLayout {
    return this.layout;
  }

  public setStatus(message: string): void {
    this.saveStatus.textContent = message;
  }

  private selectKey(entry: KeyMappingEntry): void {
    this.selectedKeyChar = entry.key;
    this.keyCharInput.value = entry.key;
    this.keyHandSelect.value = entry.hand;
    this.keyFingerSelect.value = entry.finger;
    this.keyRowSelect.value = entry.row;
    this.keyColInput.value = entry.col !== undefined ? String(entry.col) : "";
    this.keyLayerInput.value = entry.layer ?? "base";
    this.keyShiftInput.checked = Boolean(entry.needsShift);

    this.editorLegend.textContent = `編集中: 「${entry.key}」（書き換えて反映）`;
    this.editorSubmitBtn.textContent = "変更を反映して保存";
    this.editorDeleteBtn.dataset.visible = "true";
    this.renderBoard();
    this.keyCharInput.focus();
    this.keyCharInput.select();
  }

  private clearSelection(): void {
    this.selectedKeyChar = null;
    this.keyCharInput.value = "";
    this.keyColInput.value = "";
    this.keyLayerInput.value = "base";
    this.keyShiftInput.checked = false;
    this.editorLegend.textContent = "選択キーを編集 / 新規追加";
    this.editorSubmitBtn.textContent = "キーを追加して保存";
    this.editorDeleteBtn.dataset.visible = "false";
    this.renderBoard();
  }

  private renderBoard(): void {
    this.boardHost.replaceChildren();
    if (this.layout.keys.length === 0) {
      const p = document.createElement("p");
      p.textContent = "まだキーが登録されていません。「3行なぞり登録を開始」または下のフォームから追加してください。";
      this.boardHost.appendChild(p);
      return;
    }

    for (const rowName of ROW_ORDER) {
      const rowKeys = this.layout.keys
        .filter((k) => {
          const isShiftOrLayer = Boolean(k.needsShift) || (k.layer ?? "base") !== "base";
          if (rowName === "layer") {
            return k.row === "layer" || isShiftOrLayer;
          }
          return k.row === rowName && !isShiftOrLayer;
        })
        .sort((a, b) => (a.col ?? 99) - (b.col ?? 99));
      if (rowKeys.length === 0) continue;

      const rowEl = document.createElement("section");
      rowEl.dataset.role = "editor-row";
      rowEl.dataset.row = rowName;

      let prevHand: HandSide | null = null;
      for (const k of rowKeys) {
        const frag = this.keycapTemplate.content.cloneNode(true) as DocumentFragment;
        const btn = frag.querySelector('[data-role="editor-keycap"]') as HTMLButtonElement;
        if (prevHand === "left" && k.hand === "right") {
          btn.dataset.split = "right";
        }
        prevHand = k.hand;

        btn.dataset.selected = this.selectedKeyChar === k.key ? "true" : "false";
        frag.querySelector('[data-cell="char"]')!.textContent = k.key;
        frag.querySelector('[data-cell="meta"]')!.textContent = `${HAND_SHORT[k.hand]}·${FINGER_SHORT[k.finger]}`;

        btn.addEventListener("click", () => {
          this.selectKey(k);
        });

        rowEl.appendChild(frag);
      }

      this.boardHost.appendChild(rowEl);
    }
  }

  private renderKeys(): void {
    this.keyList.replaceChildren();
    for (const k of this.layout.keys) {
      const frag = this.rowTemplate.content.cloneNode(true) as DocumentFragment;
      frag.querySelector('[data-cell="key"]')!.textContent = k.key;
      frag.querySelector('[data-cell="hand"]')!.textContent = k.hand;
      frag.querySelector('[data-cell="finger"]')!.textContent = k.finger;
      frag.querySelector('[data-cell="row"]')!.textContent = k.row;
      frag.querySelector('[data-cell="layer"]')!.textContent = k.layer ?? "base";
      frag.querySelector('[data-cell="shift"]')!.textContent = k.needsShift ? "要" : "-";
      const src = k.source ?? "manual";
      frag.querySelector('[data-cell="source"]')!.textContent = SOURCE_LABELS[src] ?? src;
      frag.querySelector('[data-action="remove-key"]')!.addEventListener("click", async () => {
        this.layout.keys = this.layout.keys.filter((item) => item.key !== k.key);
        if (this.selectedKeyChar === k.key) {
          this.clearSelection();
        }
        this.renderBoard();
        this.renderKeys();
        const res = await this.callbacks.onSave(this.layout);
        this.saveStatus.textContent = `キー「${k.key}」を削除して保存しました（計${res.count}キー）`;
      });
      this.keyList.appendChild(frag);
    }
  }
}
