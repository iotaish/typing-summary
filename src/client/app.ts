import type {
  AnalyticsOverview,
  AppConfig,
  CalibrationConfig,
  CustomDrillRequest,
  KeyboardLayout,
  KeyMappingEntry,
  LayoutInferResponse,
  LayoutPresetDefinition,
  MalloyQueryResult,
  MlStatusResponse,
  ObservedKeySample,
  ProblemSet,
  RomajiTable,
  SessionSubmission,
} from "../shared/types.ts";
import { LayoutCalibrationController } from "./calibration-view.ts";
import { DashboardView } from "./dashboard-view.ts";
import { LayoutEditorView } from "./layout-view.ts";
import { TypingRiskPredictor } from "./ml/predictor.ts";
import { TactileAudioEngine } from "./sound.ts";
import { TypingView } from "./typing-view.ts";

interface BootstrapResponse {
  config: AppConfig;
  romaji: RomajiTable;
  problems: ProblemSet[];
  layout: KeyboardLayout | null;
  presets: LayoutPresetDefinition[];
  calibration: CalibrationConfig;
  weaknessKeys?: string[];
}

class TypingApp {
  private layoutId = "custom-default";
  private dashboardView: DashboardView | null = null;
  private layoutView: LayoutEditorView | null = null;
  private typingView: TypingView | null = null;
  private onboardingBanner: HTMLElement | null = null;
  private onboardingStatus: HTMLOutputElement | null = null;

  private switchView(viewId: string): void {
    document.body.dataset.activeView = viewId;
    document.body.dataset.typingFocus = "false";
    document.querySelectorAll("header > nav button[data-nav]").forEach((btn) => {
      const el = btn as HTMLButtonElement;
      el.dataset.active = el.dataset.nav === viewId ? "true" : "false";
    });
    if (viewId === "dashboard" && this.dashboardView) {
      void this.dashboardView.load();
    }
  }

  private initThemeToggle(): void {
    const btn = document.querySelector('[data-action="toggle-theme"]') as HTMLButtonElement | null;
    const apply = (theme: "light" | "dark") => {
      document.body.dataset.theme = theme;
      if (btn) btn.textContent = theme === "dark" ? "明" : "暗";
      try {
        localStorage.setItem("ts_theme", theme);
      } catch {
        // Ignore storage errors
      }
    };

    try {
      const saved = localStorage.getItem("ts_theme");
      if (saved === "dark" || saved === "light") {
        apply(saved);
      }
    } catch {
      // Ignore storage errors
    }

    btn?.addEventListener("click", () => {
      const next = document.body.dataset.theme === "dark" ? "light" : "dark";
      apply(next);
    });
  }

  private syncLayoutConsumers(layout: KeyboardLayout): void {
    this.typingView?.setLayoutId(layout.id);
    this.typingView?.setLayoutKeys(layout.keys);
    this.dashboardView?.setLayoutKeys(layout.keys);
  }

  private async saveLayoutToServer(layout: KeyboardLayout): Promise<{ saved: boolean; count: number }> {
    const saveRes = await fetch("/api/layout", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(layout),
    });
    this.syncLayoutConsumers(layout);
    return (await saveRes.json()) as { saved: boolean; count: number };
  }

  private async inferSamples(samples: ObservedKeySample[]): Promise<LayoutInferResponse> {
    const res = await fetch("/api/layout/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ layoutId: this.layoutId, samples }),
    });
    const data = (await res.json()) as LayoutInferResponse;
    this.layoutView?.setLayout(data.layout);
    this.syncLayoutConsumers(data.layout);
    return data;
  }

  private async applyPreset(presetId: string): Promise<KeyboardLayout> {
    const res = await fetch("/api/layout/preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ presetId, layoutId: this.layoutId }),
    });
    const data = (await res.json()) as { saved: boolean; layout: KeyboardLayout };
    this.layoutView?.setLayout(data.layout);
    this.syncLayoutConsumers(data.layout);
    if (this.onboardingBanner) {
      this.onboardingBanner.dataset.visible = "false";
    }
    return data.layout;
  }

  public async init(): Promise<void> {
    this.initThemeToggle();
    const audio = new TactileAudioEngine();

    const res = await fetch("/api/bootstrap");
    const bootstrap = (await res.json()) as BootstrapResponse;

    this.layoutId = bootstrap.config.defaults.layoutId;
    const titleNode = document.querySelector('[data-slot="app-title"]');
    const subtitleNode = document.querySelector('[data-slot="app-subtitle"]');
    if (titleNode) titleNode.textContent = bootstrap.config.appTitle;
    if (subtitleNode) subtitleNode.textContent = bootstrap.config.appSubtitle;

    this.onboardingBanner = document.querySelector('[data-role="layout-onboarding"]');
    this.onboardingStatus = document.querySelector('[data-role="onboarding-status"]');

    document.querySelectorAll("header > nav button[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const viewId = (btn as HTMLButtonElement).dataset.nav;
        if (viewId) this.switchView(viewId);
      });
    });

    const calibration = new LayoutCalibrationController(
      bootstrap.calibration,
      async (calibratedEntries: KeyMappingEntry[]) => {
        const current = this.layoutView?.getLayout() ?? {
          id: this.layoutId,
          name: "キャリブレーション配列",
          description: "キー押下登録で作成されたカスタム配列",
          keys: [],
        };
        const mergedMap = new Map(current.keys.map((k) => [k.key.toLowerCase(), k]));
        for (const entry of calibratedEntries) {
          mergedMap.set(entry.key.toLowerCase(), entry);
        }
        const updatedLayout: KeyboardLayout = {
          id: this.layoutId,
          name:
            current.name === "未設定（カスタム配列テンプレート）"
              ? "マイ特殊配列（押下登録済）"
              : current.name,
          description: "3行なぞり登録により登録された配列",
          keys: [...mergedMap.values()],
        };
        await this.saveLayoutToServer(updatedLayout);
        this.layoutView?.setLayout(updatedLayout);
        this.layoutView?.setStatus(`登録を保存しました（計 ${updatedLayout.keys.length}キー）`);
        if (this.onboardingBanner) {
          this.onboardingBanner.dataset.visible = "false";
        }
        return updatedLayout;
      },
      (samples) => this.inferSamples(samples)
    );

    const onboardingPresetSelect = document.querySelector(
      '[data-role="onboarding-preset-select"]'
    ) as HTMLSelectElement;
    onboardingPresetSelect.replaceChildren();
    for (const p of bootstrap.presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      onboardingPresetSelect.appendChild(opt);
    }

    document
      .querySelector('[data-action="dismiss-onboarding"]')!
      .addEventListener("click", () => {
        if (this.onboardingBanner) this.onboardingBanner.dataset.visible = "false";
      });

    document
      .querySelector('[data-action="open-calibration"]')!
      .addEventListener("click", () => calibration.start("sweep"));

    document
      .querySelector('[data-action="probe-os-layout"]')!
      .addEventListener("click", async () => {
        const probe = await calibration.probeOsLayout();
        if (this.onboardingStatus) this.onboardingStatus.textContent = probe.message;
        if (
          probe.supported &&
          probe.result &&
          probe.result.totalMapped > 0 &&
          !probe.result.firmwareRemapSuspected
        ) {
          if (this.onboardingBanner) this.onboardingBanner.dataset.visible = "false";
        }
      });

    document
      .querySelector('[data-action="apply-onboarding-preset"]')!
      .addEventListener("click", async () => {
        const presetId = onboardingPresetSelect.value;
        if (!presetId) return;
        const applied = await this.applyPreset(presetId);
        if (this.onboardingStatus) {
          this.onboardingStatus.textContent = `「${applied.name}」を適用しました`;
        }
      });

    this.typingView = new TypingView(bootstrap.romaji, audio, {
      onSessionCompleted: async (submission: SessionSubmission) => {
        const post = await fetch("/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(submission),
        });
        if (!post.ok) throw new Error(await post.text());
        const saved = (await post.json()) as { id: number; inferred?: LayoutInferResponse };
        if (saved.inferred && this.layoutView) {
          this.layoutView.setLayout(saved.inferred.layout);
          this.syncLayoutConsumers(saved.inferred.layout);
          if (saved.inferred.totalMapped > 0 && this.onboardingBanner) {
            this.onboardingBanner.dataset.visible = "false";
          }
        }
        return saved;
      },
      onOpenDashboard: () => this.switchView("dashboard"),
      onRequestDrill: async () => {
        const drillRes = await fetch(
          `/api/drill/weakness?layoutId=${encodeURIComponent(this.layoutId)}`
        );
        return (await drillRes.json()) as ProblemSet;
      },
      onStartCalibration: () => calibration.start("sweep"),
    });
    this.typingView.setLayoutId(this.layoutId);
    this.typingView.setWeakKeys(bootstrap.weaknessKeys ?? []);
    this.typingView.setProblems(bootstrap.problems, bootstrap.config.defaults.problemSetId);

    this.dashboardView = new DashboardView(
      async () => {
        const ovRes = await fetch(
          `/api/analytics/overview?layoutId=${encodeURIComponent(this.layoutId)}`
        );
        return (await ovRes.json()) as AnalyticsOverview;
      },
      async (queryName: string, customQuery?: string) => {
        const qRes = await fetch("/api/analytics/malloy/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ queryName, customQuery }),
        });
        return (await qRes.json()) as MalloyQueryResult;
      },
      async () => {
        const statusRes = await fetch("/api/ml/status");
        return (await statusRes.json()) as MlStatusResponse;
      },
      async (req: CustomDrillRequest) => {
        const drillRes = await fetch("/api/drill/custom", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        const problemSet = (await drillRes.json()) as ProblemSet;
        this.switchView("typing");
        this.typingView?.loadProblemSet(problemSet);
      }
    );
    this.dashboardView.configureAgent(bootstrap.config.agent);

    const predictor = new TypingRiskPredictor();
    this.typingView.setPredictor(predictor);
    this.dashboardView.setPredictor(predictor);
    void predictor.init().then(() => {
      this.typingView?.syncPredictorStatus();
      this.dashboardView?.updateMlLatency();
    });

    const malloyMeta = (await (await fetch("/api/analytics/malloy")).json()) as {
      queries: Array<{ name: string; snippet: string }>;
    };
    this.dashboardView.setMalloyQueries(malloyMeta.queries);

    this.layoutView = new LayoutEditorView({
      onSave: async (layout: KeyboardLayout) => {
        const resSave = await this.saveLayoutToServer(layout);
        this.layoutId = layout.id;
        return resSave;
      },
      onStartCalibration: () => calibration.start("sweep"),
      onProbeOs: async () => {
        const probe = await calibration.probeOsLayout();
        return probe.message;
      },
      onApplyPreset: (presetId) => this.applyPreset(presetId),
    });
    this.layoutView.setPresets(bootstrap.presets);

    if (bootstrap.layout) {
      this.layoutView.setLayout(bootstrap.layout);
      this.syncLayoutConsumers(bootstrap.layout);
      if (bootstrap.layout.keys.length === 0 && this.onboardingBanner) {
        this.onboardingBanner.dataset.visible = "true";
      }
    }
  }
}

const app = new TypingApp();
void app.init();
