export type SoundProfile = "thock" | "tactile" | "clicky" | "typewriter" | "off";

export interface KeySoundMeta {
  key?: string;
  ikiMs?: number;
}

export class TactileAudioEngine {
  private ctx: AudioContext | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private profile: SoundProfile = "thock";
  private volume = 0.85;

  constructor() {
    try {
      const savedProfile = localStorage.getItem("ts_sound_profile") as SoundProfile | null;
      if (savedProfile && ["thock", "tactile", "clicky", "typewriter", "off"].includes(savedProfile)) {
        this.profile = savedProfile;
      }
      const savedVol = Number(localStorage.getItem("ts_sound_volume"));
      if (!Number.isNaN(savedVol) && savedVol >= 0 && savedVol <= 1) {
        this.volume = savedVol;
      }
    } catch {
      // Ignore storage access errors
    }

    const unlock = () => {
      if (this.profile !== "off") {
        void this.ensureContext();
      }
    };
    window.addEventListener("pointerdown", unlock, { passive: true });
    window.addEventListener("keydown", unlock, { passive: true });
  }

  public getProfile(): SoundProfile {
    return this.profile;
  }

  public getVolume(): number {
    return this.volume;
  }

  public setProfile(profile: SoundProfile): void {
    this.profile = profile;
    try {
      localStorage.setItem("ts_sound_profile", profile);
    } catch {
      // Ignore storage errors
    }
    if (profile !== "off") {
      this.playKey(0);
    }
  }

  public setVolume(volume: number): void {
    this.volume = Math.max(0, Math.min(1, volume));
    try {
      localStorage.setItem("ts_sound_volume", String(this.volume));
    } catch {
      // Ignore storage errors
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.profile === "off" || this.volume <= 0) return null;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;
      this.ctx = new AudioCtx();
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -14;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 4;
      this.compressor.attack.value = 0.002;
      this.compressor.release.value = 0.09;
      this.compressor.connect(this.ctx.destination);
      this.buildNoiseBuffer(this.ctx);
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private buildNoiseBuffer(ctx: AudioContext): void {
    const sampleRate = ctx.sampleRate;
    const length = Math.floor(sampleRate * 0.16);
    const buffer = ctx.createBuffer(1, length, sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (sampleRate * 0.045));
    }
    this.noiseBuffer = buffer;
  }

  private createOutputBus(ctx: AudioContext, pan: number, gainValue: number): GainNode {
    const master = ctx.createGain();
    master.gain.value = gainValue;
    const dest = this.compressor ?? ctx.destination;

    if (typeof ctx.createStereoPanner === "function") {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-0.55, Math.min(0.55, pan));
      master.connect(panner);
      panner.connect(dest);
    } else {
      master.connect(dest);
    }
    return master;
  }

  private keyPitchFactor(key?: string): number {
    if (!key) return 1;
    if (key === " ") return 0.72;
    if (key === "Backspace") return 0.84;
    if (key === "Enter") return 0.78;
    const code = key.toLowerCase().charCodeAt(0);
    // Subtle deterministic pitch spread across keycap characters
    return 0.94 + ((code % 11) / 10) * 0.13;
  }

  private scheduleUpstroke(
    ctx: AudioContext,
    master: GainNode,
    now: number,
    jitter: number,
    delaySec: number,
    freq: number,
    level: number
  ): void {
    const t = now + delaySec;
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer!;
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(freq * jitter, t);
    bp.Q.value = 2.6;
    const g = ctx.createGain();
    g.gain.setValueAtTime(level, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.014);
    noise.connect(bp);
    bp.connect(g);
    g.connect(master);
    noise.start(t);
    noise.stop(t + 0.018);
  }

  public playKey(pan = 0, meta: KeySoundMeta = {}): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.noiseBuffer) return;

    const trigger = () => {
      const now = ctx.currentTime;
      const isSpace = meta.key === " ";
      const isBackspace = meta.key === "Backspace";
      const fastBoost =
        meta.ikiMs && meta.ikiMs > 0 && meta.ikiMs < 180 ? 1.0 + (180 - meta.ikiMs) / 900 : 1.0;
      const jitter = this.keyPitchFactor(meta.key) * (0.97 + Math.random() * 0.06);
      const gainJitter = 0.9 + Math.random() * 0.16;
      const master = this.createOutputBus(ctx, pan, this.volume * gainJitter);
      const upDelay = isSpace ? 0.056 : 0.042 / fastBoost;

      switch (this.profile) {
        case "thock": {
          // Lubricated topre/foam-damped thock: woody low body + muted housing knock + soft upstroke
          const bodyFreq = isSpace ? 195 : 285;
          const body = ctx.createOscillator();
          const bodyGain = ctx.createGain();
          body.type = "triangle";
          body.frequency.setValueAtTime(bodyFreq * jitter, now);
          body.frequency.exponentialRampToValueAtTime((isSpace ? 68 : 88) * jitter, now + (isSpace ? 0.075 : 0.056));
          bodyGain.gain.setValueAtTime(isSpace ? 0.88 : 0.72, now);
          bodyGain.gain.exponentialRampToValueAtTime(0.001, now + (isSpace ? 0.095 : 0.068));
          body.connect(bodyGain);
          bodyGain.connect(master);
          body.start(now);
          body.stop(now + 0.1);

          // Stabilizer hollow resonance for spacebar
          const noise = ctx.createBufferSource();
          noise.buffer = this.noiseBuffer!;
          const filter = ctx.createBiquadFilter();
          filter.type = "bandpass";
          filter.frequency.setValueAtTime((isSpace ? 780 : isBackspace ? 980 : 1320 * fastBoost) * jitter, now);
          filter.Q.value = isSpace ? 1.9 : 1.5;
          const nGain = ctx.createGain();
          nGain.gain.setValueAtTime(0.58, now);
          nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.032);
          noise.connect(filter);
          filter.connect(nGain);
          nGain.connect(master);
          noise.start(now);
          noise.stop(now + 0.038);

          this.scheduleUpstroke(ctx, master, now, jitter, upDelay, 1680, 0.18);
          break;
        }

        case "tactile": {
          // Crisp PBT tactile bump: dual transient (bump + bottom-out) + clean return tick
          const bump = ctx.createBufferSource();
          bump.buffer = this.noiseBuffer!;
          const bFilter = ctx.createBiquadFilter();
          bFilter.type = "bandpass";
          bFilter.frequency.setValueAtTime(2450 * fastBoost * jitter, now);
          bFilter.Q.value = 2.4;
          const bGain = ctx.createGain();
          bGain.gain.setValueAtTime(0.64, now);
          bGain.gain.exponentialRampToValueAtTime(0.001, now + 0.015);
          bump.connect(bFilter);
          bFilter.connect(bGain);
          bGain.connect(master);
          bump.start(now);
          bump.stop(now + 0.018);

          const osc = ctx.createOscillator();
          const oscGain = ctx.createGain();
          osc.type = "sine";
          osc.frequency.setValueAtTime((isSpace ? 245 : 375) * jitter, now + 0.005);
          osc.frequency.exponentialRampToValueAtTime((isSpace ? 90 : 130) * jitter, now + 0.044);
          oscGain.gain.setValueAtTime(0.58, now + 0.005);
          oscGain.gain.exponentialRampToValueAtTime(0.001, now + 0.052);
          osc.connect(oscGain);
          oscGain.connect(master);
          osc.start(now + 0.005);
          osc.stop(now + 0.058);

          this.scheduleUpstroke(ctx, master, now, jitter, upDelay, 2200, 0.2);
          break;
        }

        case "clicky": {
          // Sharp click jacket snap + crisp hollow rebound
          const noise = ctx.createBufferSource();
          noise.buffer = this.noiseBuffer!;
          const hp = ctx.createBiquadFilter();
          hp.type = "highpass";
          hp.frequency.setValueAtTime(2700 * fastBoost * jitter, now);
          const nGain = ctx.createGain();
          nGain.gain.setValueAtTime(0.82, now);
          nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.016);
          noise.connect(hp);
          hp.connect(nGain);
          nGain.connect(master);
          noise.start(now);
          noise.stop(now + 0.02);

          const osc = ctx.createOscillator();
          const oGain = ctx.createGain();
          osc.type = "triangle";
          osc.frequency.setValueAtTime((isSpace ? 280 : 490) * jitter, now + 0.004);
          osc.frequency.exponentialRampToValueAtTime(145 * jitter, now + 0.036);
          oGain.gain.setValueAtTime(0.42, now + 0.004);
          oGain.gain.exponentialRampToValueAtTime(0.001, now + 0.04);
          osc.connect(oGain);
          oGain.connect(master);
          osc.start(now + 0.004);
          osc.stop(now + 0.045);

          this.scheduleUpstroke(ctx, master, now, jitter, upDelay, 3100, 0.24);
          break;
        }

        case "typewriter": {
          // Dry mechanical typebar crack + platen slap + linkage recoil
          const crack = ctx.createBufferSource();
          crack.buffer = this.noiseBuffer!;
          const hp = ctx.createBiquadFilter();
          hp.type = "highpass";
          hp.frequency.setValueAtTime(3400 * jitter, now);
          const cGain = ctx.createGain();
          cGain.gain.setValueAtTime(0.95, now);
          cGain.gain.exponentialRampToValueAtTime(0.001, now + 0.013);
          crack.connect(hp);
          hp.connect(cGain);
          cGain.connect(master);
          crack.start(now);
          crack.stop(now + 0.016);

          const slap = ctx.createBufferSource();
          slap.buffer = this.noiseBuffer!;
          const bp = ctx.createBiquadFilter();
          bp.type = "bandpass";
          bp.frequency.setValueAtTime((isSpace ? 920 : 1720) * jitter, now + 0.007);
          bp.Q.value = 1.6;
          const sGain = ctx.createGain();
          sGain.gain.setValueAtTime(0.76, now + 0.007);
          sGain.gain.exponentialRampToValueAtTime(0.001, now + 0.028);
          slap.connect(bp);
          bp.connect(sGain);
          sGain.connect(master);
          slap.start(now + 0.007);
          slap.stop(now + 0.032);

          // Tiny dry metallic spring recoil (filtered noise, never sine raindrop)
          this.scheduleUpstroke(ctx, master, now, jitter, 0.034, 4100, 0.22);
          break;
        }
      }
    };

    if (ctx.state === "suspended") {
      void ctx.resume().then(trigger);
    } else {
      trigger();
    }
  }

  public playMistake(pan = 0): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const trigger = () => {
      const now = ctx.currentTime;
      const master = this.createOutputBus(ctx, pan, this.volume * 0.6);
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(165, now);
      osc.frequency.exponentialRampToValueAtTime(76, now + 0.08);
      g.gain.setValueAtTime(0.62, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      osc.connect(g);
      g.connect(master);
      osc.start(now);
      osc.stop(now + 0.095);
    };

    if (ctx.state === "suspended") {
      void ctx.resume().then(trigger);
    } else {
      trigger();
    }
  }

  public playAbort(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const trigger = () => {
      const now = ctx.currentTime;
      const master = this.createOutputBus(ctx, 0, this.volume * 0.4);
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(320, now);
      osc.frequency.exponentialRampToValueAtTime(175, now + 0.1);
      g.gain.setValueAtTime(0.4, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.11);
      osc.connect(g);
      g.connect(master);
      osc.start(now);
      osc.stop(now + 0.12);
    };

    if (ctx.state === "suspended") {
      void ctx.resume().then(trigger);
    } else {
      trigger();
    }
  }

  public playSentenceComplete(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const trigger = () => {
      const now = ctx.currentTime;
      const master = this.createOutputBus(ctx, 0, this.volume * 0.36);

      if (this.profile === "typewriter") {
        // Subtle carriage-return brass bell
        const bell = ctx.createOscillator();
        const overtone = ctx.createOscillator();
        const g = ctx.createGain();
        bell.type = "sine";
        overtone.type = "sine";
        bell.frequency.setValueAtTime(1318.5, now);
        overtone.frequency.setValueAtTime(2637, now);
        g.gain.setValueAtTime(0.32, now);
        g.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
        bell.connect(g);
        overtone.connect(g);
        g.connect(master);
        bell.start(now);
        overtone.start(now);
        bell.stop(now + 0.4);
        overtone.stop(now + 0.4);
        return;
      }

      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(523.25, now);
      osc.frequency.exponentialRampToValueAtTime(659.25, now + 0.08);
      g.gain.setValueAtTime(0.35, now);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.17);
      osc.connect(g);
      g.connect(master);
      osc.start(now);
      osc.stop(now + 0.18);
    };

    if (ctx.state === "suspended") {
      void ctx.resume().then(trigger);
    } else {
      trigger();
    }
  }

  public playSessionComplete(): void {
    const ctx = this.ensureContext();
    if (!ctx) return;

    const trigger = () => {
      const now = ctx.currentTime;
      const master = this.createOutputBus(ctx, 0, this.volume * 0.3);
      const notes = [523.25, 659.25, 783.99];
      notes.forEach((freq, idx) => {
        const t = now + idx * 0.062;
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, t);
        g.gain.setValueAtTime(0.55, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + 0.34);
        osc.connect(g);
        g.connect(master);
        osc.start(t);
        osc.stop(t + 0.36);
      });
    };

    if (ctx.state === "suspended") {
      void ctx.resume().then(trigger);
    } else {
      trigger();
    }
  }
}
