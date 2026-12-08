// Game state machine (Boot, Title, Run, Finish, Results) with a fixed 120 Hz sim and an
// interpolated render. Render, audio and UI read snapshots and events; they never write sim state.
import { Vector3, Matrix4, Box3 } from 'three/webgpu';
import { DT, PHYS, TITLE_VISTA, DRIFT, GRIND } from '../config/tuning';
import { HUD_COLORS } from '../config/look';
import { EventBus, type GameEvent } from '../core/events';
import { buildDescent } from '../world/course/descent';
import { EndlessGenerator, endlessBaseY } from '../world/course/endless';
import type { Course } from '../world/Course';
import {
  createRiderState, emptyInput, emptySnapshot, snapshot, lerpSnapshot, type RiderState, type RiderSnapshot, type InputFrame,
} from '../sim/RiderState';
import { step, createSimContext, type SimContext, type GameMode } from '../sim/step';
import { GhostTrack } from '../sim/ghost';
import { Input } from '../input/Input';
import { GameView } from '../render/Renderer';
import { loadModels, type Models } from '../render/assets';
import { loadPineImpostor } from '../render/objects/PineForest';
import { AudioEngine } from '../audio/AudioEngine';
import { Hud, fmt, PILL_CALLOUTS, type ModeId, type RideFrame } from '../ui/Hud';
import { load as loadSave, save as writeSave, medalFor, type SaveData, type QualityPreset } from './save';
import { telemetry, recordFrame, resetFrameWindow } from '../debug/telemetry';
import { CITADEL_PLACEMENT } from '../config/look';
import { setupShot } from '../debug/shots';
import type { Perch } from '../render/objects/Birds';

type State = 'boot' | 'title' | 'run' | 'results';

export class Game {
  readonly ev = new EventBus();
  readonly input = new Input();
  readonly audio = new AudioEngine();
  view!: GameView;
  hud: Hud;
  state: State = 'boot';
  mode: GameMode = 'timeAttack';
  descent!: Course;
  course!: Course;
  models: Models = {};
  s!: RiderState;
  ctx!: SimContext;
  private prevSnap: RiderSnapshot = emptySnapshot();
  private curSnap: RiderSnapshot = emptySnapshot();
  private drawSnap: RiderSnapshot = emptySnapshot();
  private inp: InputFrame = emptyInput();
  private acc = 0;
  private last = 0;
  private time = 0;
  private ghostRec = new GhostTrack();
  private ghostPB: GhostTrack | null = null;
  private saveData: SaveData = loadSave();
  private firstRun = true;
  private classic = false;
  private promptT = 0;
  private usedHeavy = false;
  /** The bike only moves when the player pedals: prompt W until they do. */
  private usedPedal = false;
  private prevVy = 0;
  private vAccel = 0;
  private landedPop = 0;
  private shot: string | null = null;
  private frozen = false;
  /** Fractional rooster-tail particles carried between frames. */
  private sprayAcc = 0;
  private anchorV = new Vector3();

  /** Verification stills: posed air around the rider for the cape (see debug/shots). */
  shotAir: readonly [number, number, number] | null = null;
  private capeReset = true;
  private mountainZ = 0;
  private startState!: RiderState;
  /**
   * The Citadel's static sun map as last drawn, and where the Citadel stood then. Endless slides the
   * Citadel along the horizon; its shadow map slides with it (a pure translation of the light
   * camera), so the stone never reads a map drawn for another position. Read against a stale map,
   * every face fell into its own shadow and converged on the sky, leaving only slivers of lit edge.
   */
  private citBake: { pos: Vector3; matrix: Matrix4; camPos: Vector3; center: Vector3 } | null = null;
  private citShift = new Matrix4();
  /** Height of each perch-carrying kit piece's top above its origin (unit scale), from the loaded models. */
  private perchTop: Partial<Record<'gate' | 'turretL' | 'turretLB', number>> = {};
  private perchCache: { src: unknown; n: number; out: Perch[] } = { src: null, n: -1, out: [] };
  /** What the HUD's trick indicator reads each frame (reused, never reallocated). */
  private ride: RideFrame = { mode: 'ground', airT: 0, speed: 0, chain: [], live: -1, manual: false, drift: -1, driftStage: 0, lineOpen: false, mult: 1, grindBal: 0, grindMove: 0, grindLock: 0 };
  /** Reused camera-director input object (zero per-frame GC allocation). */
  private camIn: {
    s: RiderSnapshot; mode: RiderState['mode']; airT: number; pred: RiderState['predLand']; apexIn: number;
    gliding: boolean; finished: boolean; shake: number; tier: number; course: Course; citadel: Vector3;
    classic: boolean; dt: number; time: number;
  } | null = null;
  /** Adaptive 120 FPS resolution governor state (disabled for ?shot= captures). */
  private quality: QualityPreset = 'auto';
  private showFps = false;
  private emaMs = 16.67;
  private fastFrameCount = 0;
  private govUpT = 0;
  private govDownT = 0;
  private govCooldown = 2.0;
  private perfHudT = 0;
  private pausedByTab = false;
  private gpuLost = false;

  constructor(readonly canvas: HTMLCanvasElement, hudRoot: HTMLElement) {
    this.hud = new Hud(hudRoot);
    // Tab or ? brings the quick-controls strip back (or puts it away) at any point in a run; P toggles FPS
    addEventListener('keydown', (e) => {
      if (e.code === 'KeyP' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
        this.toggleFps();
        return;
      }
      if (e.code !== 'Tab' && e.key !== '?') return;
      e.preventDefault();
      if (!e.repeat && this.state === 'run') this.hud.toggleKeys();
    });
    for (const [k, v] of Object.entries({ '--hud-text': HUD_COLORS.text, '--hud-shadow': HUD_COLORS.shadow, '--hud-track': HUD_COLORS.hairlineTrack, '--hud-lilac': HUD_COLORS.accentLilac })) {
      document.documentElement.style.setProperty(k, v);
    }
    this.classic = this.saveData.settings.classicCam;
    this.quality = this.saveData.settings.quality;
    this.showFps = this.saveData.settings.showFps;
    const params = new URLSearchParams(location.search);
    this.shot = params.get('shot');
    this.hud.setPrefs(this.quality, this.showFps && !this.shot);
    this.hud.onQualityCycle = () => this.cycleQuality();
    this.hud.onFpsToggle = () => this.toggleFps();
    this.ev.on((e) => this.onEvent(e));
  }

  async boot() {
    const t0 = performance.now();
    this.hud.setLoading('loading the mountain…');
    const [course, loaded, pines] = await Promise.all([
      new Promise<Course>((res) => setTimeout(() => res(buildDescent()), 0)),
      loadModels((d, n) => this.hud.setLoading(`loading the mountain… ${d}/${n}`)),
      loadPineImpostor(),
    ]);
    this.descent = this.course = course;
    this.models = loaded.models;
    for (const id of ['gate', 'turretL', 'turretLB'] as const) {
      const g = this.models[id];
      if (g) this.perchTop[id] = new Box3().setFromObject(g.scene).max.y;
    }
    telemetry.assetErrors = loaded.errors;
    this.view = new GameView(this.canvas);
    const initOpts = this.shot
      ? { msaa: 4, densityScale: 1 }
      : this.quality === 'ultra'
        ? { preferUltra: true }
        : this.quality === 'performance'
          ? { msaa: 1, densityScale: 0.25 }
          : {};
    await this.view.init(course, this.models, pines, initOpts);
    // Release raw GLTF model handles immediately so V8/Chromium can reclaim boot memory (Helium Memory Saver)
    this.models = {};
    this.applyQualityPreset();
    telemetry.backend = this.view.isWebGPU ? 'webgpu' : 'webgl2-fallback';
    const dev = (this.view.renderer.backend as unknown as { device?: GPUDevice }).device;
    dev?.addEventListener?.('uncapturederror', (e: Event) => {
      telemetry.errors.push('webgpu: ' + ((e as GPUUncapturedErrorEvent).error?.message ?? 'unknown'));
    });
    dev?.lost?.then((info) => {
      if (info.reason === 'destroyed') return;
      this.gpuLost = true;
      this.view.renderer.setAnimationLoop(null);
      this.hud.showNotice('graphics paused by browser', () => location.reload());
    });
    document.addEventListener('visibilitychange', () => this.onVisibilityChange());
    this.newRun('timeAttack', true);
    telemetry.state = 'title';
    console.info(`[citadel] boot ${Math.round(performance.now() - t0)} ms, backend ${telemetry.backend}`);

    this.input.onAction = (a) => this.onAction(a);
    this.hud.onStart = (m) => this.beginRun(m);
    if (this.shot) {
      this.state = 'run';
      this.hud.showTitle(false);
      setupShot(this, this.shot);
    } else {
      this.state = 'title';
      this.hud.showTitle(true);
      // warm up from the start line first: the title card cuts to it, and that cut must not be
      // the first time its view is drawn
      this.view.director.startOpening(course, new Vector3(this.s.x, this.s.y, this.s.z));
    }
    this.last = performance.now();
    await this.warmUp(dev, 1);
    if (!this.shot) {
      this.stageTitle();
      await this.warmUp(dev, 1);
    }
    this.hud.setLoading(null);
    telemetry.ready = true;
    this.last = performance.now();
    this.govCooldown = 2.0;
    if (!document.hidden && !this.gpuLost) this.view.renderer.setAnimationLoop(() => this.frame());
  }

  private cycleQuality() {
    const order: QualityPreset[] = ['auto', 'ultra', 'performance'];
    this.quality = order[(order.indexOf(this.quality) + 1) % order.length];
    this.saveData.settings.quality = this.quality;
    writeSave(this.saveData);
    // Switching between 1x and 4x MSAA requires recreating the WebGPU scene pass cleanly
    const wantMsaa = this.quality === 'performance' ? 1 : (this.view?.isIntegratedGPU ? 1 : 4);
    if (this.view && wantMsaa !== this.view.msaa) {
      location.reload();
      return;
    }
    this.applyQualityPreset();
  }

  private toggleFps() {
    this.showFps = !this.showFps;
    this.saveData.settings.showFps = this.showFps;
    writeSave(this.saveData);
    this.hud.setPrefs(this.quality, this.showFps && !this.shot);
  }

  private applyQualityPreset() {
    this.hud.setPrefs(this.quality, this.showFps && !this.shot);
    telemetry.quality = this.quality;
    if (!this.view) return;
    const dpr = typeof devicePixelRatio === 'number' && devicePixelRatio > 0 ? devicePixelRatio : 1;
    if (this.shot) {
      this.view.setMaxPixels(Infinity);
      this.view.setBaseDpr(1);
      this.view.setDensityScale(1);
      this.view.setRenderScale(1);
    } else if (this.quality === 'ultra') {
      if (this.view.isIntegratedGPU) {
        // Integrated GPU Ultra: crisp QHD+ (<=1.85M px) at 1x MSAA + FXAA 3.11 + FidelityFX CAS + lush 0.65 density (playable ~35-45 FPS instead of 6 FPS GMEM spill)
        this.view.setMaxPixels(1_850_000);
        const intUltraCap = Math.min(1.25, Math.sqrt(1_850_000 / Math.max(1, innerWidth * innerHeight)));
        this.view.setBaseDpr(Math.max(1, Math.min(Math.max(dpr, 1), intUltraCap)));
        this.view.setDensityScale(0.65);
        this.view.setRenderScale(1);
      } else {
        // Flagship 5090 / 8K-class mode: native HiDPI + 1.5x minimum SSAA on 1x displays (up to 2.5x, clamped to maxTexDim)
        this.view.setMaxPixels(Infinity);
        this.view.setBaseDpr(Math.min(Math.max(dpr, 1.5), 2.5));
        this.view.setDensityScale(1);
        this.view.setRenderScale(1);
      }
    } else if (this.quality === 'performance') {
      this.view.setMaxPixels(this.view.isIntegratedGPU ? 1_000_000 : Infinity);
      this.view.setBaseDpr(1);
      this.view.setDensityScale(0.25);
      this.view.setRenderScale(0.75);
    } else if (this.view.isIntegratedGPU) {
      // Mobile/integrated tile GPUs (e.g. Qualcomm Adreno X1-85 in unified RAM with many browser tabs):
      // Exact 1.0x CSS-pixel ratio (clean 2x2 integer scale on 200% DPI panels, <=1.25M px in fullscreen) +
      // FXAA 3.11 + FidelityFX CAS + Bloom -> ~11-15 ms GPU for locked 60 FPS with open tabs.
      this.view.setMaxPixels(1_250_000);
      const intCap = Math.min(1.0, Math.sqrt(1_250_000 / Math.max(1, innerWidth * innerHeight)));
      this.view.setBaseDpr(Math.max(0.85, Math.min(Math.max(dpr, 1), intCap)));
      this.view.setDensityScale(0.42);
      this.view.setRenderScale(1);
    } else {
      // Discrete GPU Auto: native 4K HiDPI (or crisp 1.25x SSAA on 1080p/1440p displays, capped at 2160p height) + 120 FPS governor
      this.view.setMaxPixels(Infinity);
      const cap4k = 2160 / Math.max(1, innerHeight);
      this.view.setBaseDpr(Math.max(1, Math.min(Math.max(dpr, 1.25), 2.0, cap4k)));
      this.view.setDensityScale(1);
      this.view.setRenderScale(1);
    }
    telemetry.renderScale = this.view.renderScale;
    this.govUpT = 0;
    this.govDownT = 0;
    this.govCooldown = 1.5;
  }

  /** Pause rendering & audio cleanly when tab is hidden so Helium Memory Saver never spikes CPU/GPU or dt. */
  private onVisibilityChange() {
    if (!this.view || !telemetry.ready || this.gpuLost) return;
    if (document.hidden) {
      this.pausedByTab = true;
      this.view.renderer.setAnimationLoop(null);
      if (this.audio.ctx && this.audio.ctx.state === 'running') void this.audio.ctx.suspend();
    } else if (this.pausedByTab) {
      this.pausedByTab = false;
      this.last = performance.now();
      this.govCooldown = 2.0;
      this.govUpT = 0;
      this.govDownT = 0;
      if (this.audio.ctx && this.audio.ctx.state === 'suspended') void this.audio.ctx.resume();
      this.view.renderer.setAnimationLoop(() => this.frame());
    }
  }

  /**
   * Gentle adaptive resolution governor with refresh-rate awareness and hysteresis.
   * Targets 60 FPS on 60 Hz panels & integrated tile GPUs (never downscaling a locked 60 FPS image),
   * and 120 FPS on high-refresh discrete setups. Disabled on `?shot=` stills and in `ultra` preset.
   */
  private updateGovernor(rawMs: number, dt: number) {
    if (this.shot || this.quality === 'ultra' || this.state === 'boot' || this.frozen || dt <= 0) return;
    if (rawMs > 1.5 && rawMs < 13.0) this.fastFrameCount = Math.min(30, this.fastFrameCount + 1);
    if (rawMs > 0.5 && rawMs < 120) this.emaMs = this.emaMs * 0.92 + rawMs * 0.08;
    if (this.govCooldown > 0) { this.govCooldown -= dt; return; }
    const isPerf = this.quality === 'performance';
    const isInt = this.view.isIntegratedGPU;
    const highRefresh = this.fastFrameCount >= 12;
    const lo = isPerf ? 0.55 : isInt ? 0.78 : 0.75;
    const hi = 1.0;
    // On integrated GPUs, avoid mid-ride render-target reallocations (which cause ~80 ms D3D12 hitches):
    // only step down after sustained < 42 FPS (24 ms) for 4 s, and hold a generous 5 s cooldown.
    const downMs = isPerf ? (highRefresh ? 9.5 : 18.5) : isInt ? 24.0 : (highRefresh ? 10.2 : 18.8);
    const upMs = isPerf ? (highRefresh ? 7.5 : 16.5) : isInt ? 15.8 : (highRefresh ? 8.6 : 17.1);
    const downHold = isInt ? 4.0 : 1.5;
    const upHold = isInt ? 5.0 : 3.0;
    const cool = isInt ? 5.0 : 1.4;
    if (this.emaMs > downMs && this.view.renderScale > lo + 0.001) {
      this.govDownT += dt;
      this.govUpT = 0;
      if (this.govDownT >= downHold) {
        this.view.setRenderScale(Math.max(lo, this.view.renderScale - 0.05));
        telemetry.renderScale = this.view.renderScale;
        this.govDownT = 0;
        this.govCooldown = cool;
      }
    } else if (this.emaMs < upMs && this.view.renderScale < hi - 0.001) {
      this.govUpT += dt;
      this.govDownT = 0;
      if (this.govUpT >= upHold) {
        this.view.setRenderScale(Math.min(hi, this.view.renderScale + 0.05));
        telemetry.renderScale = this.view.renderScale;
        this.govUpT = 0;
        this.govCooldown = cool;
      }
    } else {
      this.govDownT = Math.max(0, this.govDownT - dt * 2);
      this.govUpT = Math.max(0, this.govUpT - dt * 2);
    }
  }

  /**
   * Warm-up behind the loading line. The first frame makes the GPU process build every pipeline
   * and upload the baked 2K maps; waiting for the queue ensures the title appears without a stall.
   */
  private async warmUp(dev: GPUDevice | undefined, frames = 1) {
    // Warm up one mesh per distinct material (not every spatial chunk) so all pipelines compile up front
    const seenMat = new Set<unknown>();
    const kit: typeof this.view.fortress.group.children = [];
    for (const m of [...this.view.fortress.group.children, ...this.view.fortress.moss.group.children]) {
      const mat = (m as { material?: unknown }).material;
      if (mat && !seenMat.has(mat)) { seenMat.add(mat); kit.push(m); }
    }
    for (const m of kit) m.frustumCulled = false;
    this.view.particles.emit('grass', this.s.x, this.s.y, this.s.z, 1, 0);
    for (let i = 0; i < frames; i++) {
      this.frame();
      if (dev?.queue?.onSubmittedWorkDone) await dev.queue.onSubmittedWorkDone();
      else await new Promise((r) => setTimeout(r, 60));
    }
    for (const m of kit) m.frustumCulled = true;
    this.view.particles.clear();
    resetFrameWindow();
  }

  /** Expose for verification scripts. */
  get debug() { return { s: this.s, input: this.input, view: this.view, course: this.course, game: this }; }

  setFrozen(f: boolean) { this.frozen = f; }

  private onAction(a: string) {
    this.audio.start();
    if (this.state === 'title') {
      if (a === 'up' || a === 'down') { this.hud.moveSelection(a === 'up' ? -1 : 1); this.audio.ui('hover'); }
      if (a === 'confirm' || a === 'light') { this.audio.ui('confirm'); this.beginRun(this.hud.selectedMode); }
      return;
    }
    if (this.state === 'results') {
      if (a === 'confirm' || a === 'restart' || a === 'light') { this.hud.showResults(null); this.beginRun(this.mode); }
      if (a === 'pause') { this.hud.showResults(null); this.toTitle(); }
      return;
    }
    if (this.state === 'run') {
      this.view.director.releaseOpening();
      if (a === 'restart') this.restart();
      if (a === 'camera') { this.classic = !this.classic; this.saveData.settings.classicCam = this.classic; writeSave(this.saveData); }
      if (a === 'hud') this.hud.toggle();
      if (a === 'pause') this.toTitle();
      if (a === 'backToGate') this.backToGate();
    }
  }

  private toTitle() {
    this.state = 'title';
    telemetry.state = 'title';
    this.hud.showTitle(true);
    // the title card is always staged on the Descent
    if (this.course !== this.descent) {
      this.course = this.descent;
      this.view.setCourse(this.course);
      this.rebakeCitadel();
    }
    this.newRun(this.mode, true);
    this.stageTitle();
  }

  /**
   * The title card: the rider waits on the meadow at TITLE_VISTA with the whole Citadel ahead.
   * Nothing is simulated in the title state; beginRun cuts to the start line.
   */
  private stageTitle() {
    const c = this.course, s = this.s;
    s.x = TITLE_VISTA.x; s.z = TITLE_VISTA.z; s.heading = TITLE_VISTA.heading;
    s.y = c.heightAt(s.x, s.z, 1e9);
    const n = c.hf.sample(s.x, s.z, { h: 0, nx: 0, ny: 1, nz: 0 });
    s.nx = n.nx; s.ny = n.ny; s.nz = n.nz;
    snapshot(s, this.prevSnap);
    snapshot(s, this.curSnap);
    this.capeReset = true;
    this.view.director.startOpening(c, new Vector3(s.x, s.y, s.z), 'title');
  }

  beginRun(m: ModeId) {
    this.audio.start();
    // the run-start whoosh (title or results -> the start line); R's restart plays its own
    this.audio.ui('transition');
    // from the title card the run is a cut, not a move: the rider was waiting 2.4 km down the hill
    if (this.state === 'title') this.hud.flashWipe();
    if (m === 'endless' && this.course.kind !== 'endless') {
      const gen = new EndlessGenerator(Date.now() % 100000);
      this.course = gen.course;
      this.view.setCourse(this.course);
      this.rebakeCitadel();
    } else if (m !== 'endless' && this.course.kind === 'endless') {
      this.course = this.descent;
      this.view.setCourse(this.course);
      this.rebakeCitadel();
    }
    this.mode = m;
    this.newRun(m, this.firstRun);
    this.state = 'run';
    telemetry.state = 'run';
    this.hud.showTitle(false);
    this.hud.setClockVisible(true);
    this.hud.showKeys();
    if (this.firstRun) this.view.director.startOpening(this.course, new Vector3(this.s.x, this.s.y, this.s.z));
    else this.view.director.opening = 1;
    this.firstRun = false;
  }

  newRun(m: GameMode, _opening: boolean) {
    const c = this.course;
    const y = c.heightAt(c.start.x, c.start.z, 1e9);
    this.s = createRiderState(c.start.x, y, c.start.z, c.start.heading);
    const sn = c.hf.sample(c.start.x, c.start.z, { h: 0, nx: 0, ny: 1, nz: 0 });
    this.s.nx = sn.nx; this.s.ny = sn.ny; this.s.nz = sn.nz;
    this.s.glideCharge = 1.6;
    this.ctx = createSimContext(c, this.ev, m);
    this.ctx.pure = this.saveData.settings.pure;
    snapshot(this.s, this.prevSnap);
    snapshot(this.s, this.curSnap);
    this.acc = 0;
    this.ghostRec = new GhostTrack();
    this.ghostPB = m === 'endless' ? null : GhostTrack.parse(this.saveData.ghost);
    this.view?.ghost.setTrack(this.ghostPB);
    this.view?.particles.clear();
    this.view?.windfx.reset();
    if (this.view) {
      const b = this.view.birds;
      b.reset();
      b.setGround((x, z) => c.heightAt(x, z, 1e9));
      b.setPerches(() => this.perches(c));
    }
    this.capeReset = true;
    this.usedHeavy = false;
    this.usedPedal = false;
    this.promptT = 0;
    this.hud.resetRide();
    this.startState = this.s;
  }

  /** R: restart within 150 ms (no fade, six-frame white wipe, cached start). */
  restart() {
    const t0 = performance.now();
    this.newRun(this.mode, false);
    this.view.director.opening = 1;
    this.view.director.reset(this.camInput(0));
    this.hud.flashWipe();
    this.ev.emit({ type: 'restart' });
    (telemetry as unknown as { restartMs: number }).restartMs = +(performance.now() - t0).toFixed(2);
  }

  private backToGate() {
    const s = this.s;
    const gates = this.course.gates.filter((g) => g.z > s.z).sort((a, b) => a.z - b.z);
    const g = gates[0];
    if (!g) return;
    s.x = g.x; s.z = g.z - 2; s.y = this.course.heightAt(s.x, s.z, 1e9);
    s.mode = 'ground'; s.heading = 0; s.speed = 10; s.immune = 1;
    this.capeReset = true;
  }

  private onEvent(e: GameEvent) {
    this.audio.onEvent(e);
    this.hud.onEvent(e);
    const v = this.view;
    if (!v) return;
    const s = this.s;
    switch (e.type) {
      case 'land':
        if (e.grade !== 'butter') v.particles.emit('grass', s.x, s.y, s.z, Math.round(6 + e.impact * 2), 0.6, s.vx * 0.2, 0, s.vz * 0.2);
        v.trail.stampLanding(s.x, s.z, Math.min(1, 0.3 + e.impact / 12));
        break;
      // (no petal burst on a hop: thrown straight up from a bike doing 20 m/s, they hung in the air
      // behind it and read as white specks jumping about the frame)
      case 'pop': if (e.crest === 'perfect') v.director.fovKick = 2; break;
      case 'gate': v.director.fovKick = 3; break;
      case 'driftBoost': {
        // the rear wheel bites: a crisp burst off the tyre, thrown back along the line
        v.director.fovKick = e.tier === 'super' ? 3.5 : 2.2;
        const [rx, rz] = this.rearContact(s.x, s.z, s.heading, s.driftAngle);
        const fx = -Math.sin(s.heading), fz = -Math.cos(s.heading);
        const n = e.tier === 'super' ? 36 : 22;
        if (e.stone) {
          v.particles.spray('spark', rx, s.y + 0.05, rz, n, -fx * 6, 2.5, -fz * 6, 3);
          v.particles.spray('dust', rx, s.y + 0.05, rz, Math.round(n / 2), -fx * 3, 1, -fz * 3, 1.5, 0.3);
        } else {
          v.particles.spray('blade', rx, s.y + 0.05, rz, n, -fx * 5, 3.5, -fz * 5, 2.5);
          v.particles.spray('loam', rx, s.y + 0.05, rz, Math.round(n / 2), -fx * 4, 3, -fz * 4, 2);
        }
        break;
      }
      case 'driftHop': v.particles.spray(s.stone ? 'dust' : 'blade', s.x, s.y + 0.05, s.z, 10, 0, 2, 0, 2, 0.3); break;
      case 'latch': {
        // the tyres bite the coping: dust, and a first burst of sparks thrown on down the rail
        v.particles.emit('dust', s.x, s.y, s.z, 8, 0.3);
        v.particles.spray('ember', s.x, s.y + 0.03, s.z, 16, s.vx * 0.5, 2.2, s.vz * 0.5, 2.4, 0.2);
        break;
      }
      case 'unlatch':
        // an End Pop kicks off the last stone
        if (e.endPop) {
          v.director.fovKick = 2.4;
          v.particles.spray('ember', s.x, s.y - 0.05, s.z, 22, s.vx * 0.3, 1.2, s.vz * 0.3, 2.8, 0.2);
          v.particles.spray('dust', s.x, s.y - 0.05, s.z, 6, s.vx * 0.2, 0.6, s.vz * 0.2, 1, 0.2);
        }
        break;
      case 'merlon': v.particles.emit('chip', s.x, s.y, s.z, 2, 0.1); break;
      case 'bell': v.birds.bell(); break;
      case 'ring': {
        const r = this.course.rings.find((q) => q.index === e.index && q.chain === e.chain);
        if (r) v.windfx.markPassed(r);
        break;
      }
      case 'respawn': this.capeReset = true; break;
      case 'finish': this.onFinish(); break;
      case 'callout': {
        // landings, manuals, wall rides and the crown read on the trick indicator instead
        if (PILL_CALLOUTS.has(e.text)) break;
        const p = new Vector3(s.x, s.y + 1.2, s.z).project(v.director.cam);
        this.hud.callout(e.text.toLowerCase(), Math.min(0.85, Math.max(0.15, p.x * 0.5 + 0.5 + 0.08)), 0.5 - p.y * 0.5, e.value);
        break;
      }
    }
  }

  private onFinish() {
    const s = this.s;
    const sd = this.saveData;
    sd.runs++;
    let pb = false;
    if (this.mode === 'timeAttack' && (sd.bestTime === null || s.runTime < sd.bestTime)) {
      sd.bestTime = s.runTime; sd.bestSplits = [...s.splits]; sd.ghost = this.ghostRec.serialize(); pb = true;
    }
    if (this.mode === 'flowScore' && s.score > sd.bestScore) { sd.bestScore = s.score; pb = true; }
    writeSave(sd);
    const medal = medalFor(s.runTime);
    setTimeout(() => {
      this.state = 'results';
      telemetry.state = 'results';
      this.hud.showResults(`<h2>${this.mode === 'flowScore' ? 'FLOW SCORE' : 'GATEHOUSE'}</h2>
        <div class="row">time ${fmt(s.runTime)}${sd.bestTime ? ` · best ${fmt(sd.bestTime)}` : ''}</div>
        <div class="row">score ${s.score}${sd.bestScore ? ` · best ${sd.bestScore}` : ''}</div>
        ${this.mode === 'timeAttack' && medal ? `<div class="row medal">${medal.toLowerCase()} medal</div>` : ''}
        ${pb ? '<div class="row medal">personal best</div>' : ''}
        <div class="row" style="opacity:.7;font-size:13px;margin-top:12px">enter to ride again · esc for modes</div>`);
    }, 2600);
  }

  /** World XZ of the rear tyre's contact patch for a rider at (x, z) yawed by the slip angle. */
  private rearContact(x: number, z: number, heading: number, driftAngle: number): [number, number] {
    const yaw = heading - driftAngle, pf = DRIFT.pivotFwd, back = PHYS.wheelOffset;
    const ox = -pf * Math.sin(heading) + pf * Math.sin(yaw), oz = -pf * Math.cos(heading) + pf * Math.cos(yaw);
    return [x + ox + back * Math.sin(yaw), z + oz + back * Math.cos(yaw)];
  }

  /**
   * Rooster tail while sliding: the rear tyre throws turf (torn blades, dark loam) or stone grit and
   * sparks out of the outside of the turn and back, denser and faster with speed and slip angle.
   */
  private slideSpray(snap: RiderSnapshot, dt: number) {
    const s = this.s;
    const sp = snap.speed;
    if (s.mode === 'ground' && s.braking && sp > 5 && dt > 0) { this.brakeSpray(snap, dt); return; }
    const depth = Math.min(1, Math.abs(snap.driftAngle) / DRIFT.angleMax);
    if (s.mode !== 'ground' || !s.drifting || depth < 0.05 || dt <= 0) { this.sprayAcc = 0; return; }
    this.sprayAcc += dt * (30 + sp * 7) * (0.35 + depth);
    const n = Math.floor(this.sprayAcc);
    if (n <= 0) return;
    this.sprayAcc -= n;
    const [rx, rz] = this.rearContact(snap.x, snap.z, snap.heading, snap.driftAngle);
    // travel forward, and the outside of the turn (the side the rear kicks toward)
    const fx = -Math.sin(snap.heading), fz = -Math.cos(snap.heading);
    const dir = Math.sign(snap.driftAngle) || 1;
    const ox = -dir * -fz, oz = -dir * fx; // right of travel is (-fz, fx)
    const out = 2.5 + sp * 0.22 * depth, back = 1.5 + sp * 0.12, up = 2 + depth * 2.5;
    const vx = ox * out - fx * back, vz = oz * out - fz * back;
    const y = snap.y + 0.04;
    if (s.stone) {
      this.view.particles.spray('dust', rx, y, rz, Math.max(1, Math.round(n * 0.4)), vx * 0.5, up * 0.4, vz * 0.5, 1.2, 0.2);
      if (Math.random() < 0.6) this.view.particles.spray('spark', rx, y, rz, Math.max(1, Math.round(n * 0.5)), vx * 1.3, up * 0.8, vz * 1.3, 2.2, 0.08);
      if (Math.random() < 0.3) this.view.particles.spray('chip', rx, y, rz, 1, vx, up, vz, 1.5);
    } else {
      this.view.particles.spray('blade', rx, y, rz, Math.max(1, Math.round(n * 0.6)), vx, up, vz, 1.6);
      this.view.particles.spray('loam', rx, y, rz, Math.max(1, Math.round(n * 0.4)), vx * 0.8, up * 0.9, vz * 0.8, 1.2);
      if (Math.random() < 0.08) this.view.particles.spray('petal', rx, y, rz, 1, vx * 0.6, up, vz * 0.6, 1);
    }
  }

  /** Straight braking at speed: the rear tyre drags and kicks a low fan of loam / grit straight back. */
  private brakeSpray(snap: RiderSnapshot, dt: number) {
    const sp = snap.speed;
    this.sprayAcc += dt * (sp * 2.2);
    const n = Math.floor(this.sprayAcc);
    if (n <= 0) return;
    this.sprayAcc -= n;
    const [rx, rz] = this.rearContact(snap.x, snap.z, snap.heading, 0);
    const fx = -Math.sin(snap.heading), fz = -Math.cos(snap.heading);
    const vx = fx * sp * 0.25, vz = fz * sp * 0.25, y = snap.y + 0.04;
    if (this.s.stone) this.view.particles.spray('dust', rx, y, rz, n, vx * 0.5, 0.6, vz * 0.5, 0.8, 0.2);
    else this.view.particles.spray('loam', rx, y, rz, n, vx, 1.2, vz, 0.9);
  }

  private camInput(dt: number) {
    const s = this.s;
    const snap = this.drawSnap.x === 0 && this.drawSnap.z === 0 ? this.curSnap : this.drawSnap;
    let c = this.camIn;
    if (!c) {
      c = this.camIn = {
        s: snap, mode: s.mode, airT: s.airT, pred: s.predLand, apexIn: s.apexIn, gliding: s.gliding, finished: s.finished,
        shake: s.shake, tier: s.tier, course: this.course, citadel: this.view.citadel.group.position,
        classic: this.classic, dt, time: this.time,
      };
    } else {
      c.s = snap; c.mode = s.mode; c.airT = s.airT; c.pred = s.predLand; c.apexIn = s.apexIn;
      c.gliding = s.gliding; c.finished = s.finished; c.shake = s.shake; c.tier = s.tier;
      c.course = this.course; c.citadel = this.view.citadel.group.position; c.classic = this.classic;
      c.dt = dt; c.time = this.time;
    }
    return c;
  }

  private frame() {
    const now = performance.now();
    const rawMs = now - this.last;
    let dt = rawMs / 1000;
    this.last = now;
    recordFrame(rawMs);
    dt = Math.min(dt, 0.1);
    if (this.frozen) dt = 0;
    this.time += dt;
    this.updateGovernor(rawMs, dt);
    this.input.pollPad();

    if (this.state === 'run' && !this.frozen) {
      const tStart = performance.now();
      this.acc += dt;
      let ticks = 0;
      while (this.acc >= DT && ticks < 24) {
        this.input.frame(this.inp);
        if (this.inp.heavy > 0.5) this.usedHeavy = true;
        if (this.inp.up > 0.1) this.usedPedal = true;
        if (this.state === 'run' && !this.s.finished) {
          snapshot(this.s, this.prevSnap);
          this.prevVy = this.s.vy;
          step(this.s, this.inp, this.ctx, DT);
          this.vAccel = this.vAccel * 0.8 + ((this.s.vy - this.prevVy) / DT) * 0.2;
          snapshot(this.s, this.curSnap);
          if (this.mode !== 'endless') this.ghostRec.record(this.s.runTime, this.s.x, this.s.y, this.s.z, this.s.heading, DT);
        } else if (this.s.finished) {
          // coast through the Gatehouse
          snapshot(this.s, this.prevSnap);
          this.inp.steer = 0; this.inp.heavy = 0; this.inp.lightPressed = false;
          step(this.s, this.inp, this.ctx, DT);
          snapshot(this.s, this.curSnap);
        }
        this.acc -= DT;
        ticks++;
        telemetry.ticks++;
      }
      telemetry.simTickMs = ticks ? +((performance.now() - tStart) / ticks).toFixed(3) : telemetry.simTickMs;
      this.course.stream?.(this.s.z);
      // endless: the Citadel hangs on the horizon at 0.985x, gently following the curved valley axis
      if (this.course.kind === 'endless') {
        const off = this.s.z * 0.985;
        const xShift = (this.course.wallX(this.s.z) - 30) * 0.45;
        this.view.citadel.group.position.set(CITADEL_PLACEMENT.pos[0] + xShift, CITADEL_PLACEMENT.pos[1] + (endlessBaseY(off) - 300), CITADEL_PLACEMENT.pos[2] + off);
        this.slideCitadelShadow();
        // the range slides with the horizon too (snapped, so its two instance matrices rarely change)
        const mz = Math.round(off / 8) * 8;
        if (mz !== this.mountainZ) { this.mountainZ = mz; this.view.mountains.place(mz, endlessBaseY(mz) - 300); }
        if (this.s.stillness > 3 && this.s.speed < 0.5 && this.state === 'run') { this.s.finished = true; this.onEndlessEnd(); }
      }
      // control prompts: pedal first (nothing moves the bike for you), then Heavy if unused
      this.promptT += dt;
      const pedalHint = !this.usedPedal && this.s.speed < 3 && this.promptT > 1.2;
      const heavyHint = this.usedPedal && !this.usedHeavy && this.promptT > 6 && this.promptT < 16 && this.mode !== 'endless';
      this.hud.setPrompt(pedalHint ? 'hold w to pedal' : heavyHint ? 'hold shift' : null);
    }

    const alpha = this.frozen ? 1 : Math.min(1, this.acc / DT);
    lerpSnapshot(this.prevSnap, this.curSnap, alpha, this.drawSnap);
    const s = this.s;
    const snap = this.drawSnap;
    if (this.isNaN(snap)) telemetry.nanCount++;

    if (this.state !== 'boot') {
      this.view.riderPose(snap, {
        bail: s.mode === 'bail' ? s.bailT : 0,
        glide: s.gliding ? 1 : 0,
        banner: s.trick.arms,
        time: this.time,
        verticalAccel: s.mode === 'ground' ? this.vAccel : 0,
      }, dt);
      const g = this.course.heightAt(snap.x, snap.z, snap.y + 1);
      this.view.stepCape(snap, {
        glide: s.gliding ? 1 : 0, grind: s.mode === 'grind' ? 1 : 0,
        updraft: this.course.updraftAt(s.x, s.y, s.z) ? 1 : 0,
        still: s.stillness > 0 ? 1 : 0,
        chargeLeft: s.glideCharge / Math.max(0.1, PHYS.G ? 1.6 + 0.2 * s.tier : 1),
        groundY: g, shadowed: s.shadowed ? 1 : 0, tier: s.tier, frozen: this.frozen, air: this.shotAir ?? undefined,
      }, this.frozen ? 1 / 120 : dt, this.time, this.capeReset);
      this.capeReset = false;
      if (!this.shot) this.view.director.update(this.camInput(dt));
      if (!this.frozen) this.slideSpray(snap, dt);
      // drift callouts are placed by the HUD itself: keep its anchor on the rider
      const ap = this.anchorV.set(snap.x, snap.y + 1.2, snap.z).project(this.view.director.cam);
      this.hud.anchor.x = Math.min(0.85, Math.max(0.15, ap.x * 0.5 + 0.5 + 0.08));
      this.hud.anchor.y = 0.5 - ap.y * 0.5;
      const grounded = s.mode === 'ground';
      this.view.render({
        snap, time: this.time, dt, tier: s.tier, glide: s.gliding ? 1 : 0, grounded,
        flowGain: 0.7 + s.tier * 0.15, landed: this.landedPop, blurSpeed: s.speed, frozen: this.frozen,
      });
      telemetry.drawCalls = this.view.drawCalls;
      telemetry.drawCallsPeak = Math.max(telemetry.drawCallsPeak, telemetry.drawCalls);
      telemetry.wideRenders = this.view.wideRenders;
      telemetry.triangles = this.view.triangles;
      telemetry.cpuRenderMs = +this.view.frameMs.toFixed(2);
      telemetry.renderScale = this.view.renderScale;
      if (this.showFps && !this.shot) {
        this.perfHudT += dt;
        if (this.perfHudT >= 0.25) {
          this.perfHudT = 0;
          this.hud.setPerf(telemetry.fps, this.view.renderScale, this.quality, this.view.drawW, this.view.drawH);
        }
      }
      this.hud.update(dt, {
        time: s.runTime, flow: s.flow, lineOpen: s.line.open, lineTotal: s.line.total, mult: s.line.mult, score: s.score,
        endless: this.mode === 'endless', distance: s.distance,
      }, this.state === 'run' ? this.rideFrame() : undefined);
      this.hud.inputViz.update(this.input.readPad());
      this.audio.update({
        speed: s.speed, grounded, slide: s.slide, pedaling: s.pedaling, mode: s.mode, flow: s.flow, tier: s.tier,
        capeFlutter: s.speed, shadowed: s.shadowed, boost: s.boostT, gliding: s.gliding, still: s.stillness > 0,
        // the slide's skid layer, and a lighter rear-brake skid while braking hard at speed
        drift: s.drifting ? Math.min(1, Math.abs(s.driftAngle) / DRIFT.angleMax) : s.braking && grounded && s.speed > 4 ? 0.3 * Math.min(1, s.speed / 16) : 0,
        stone: s.stone,
      }, dt);
      const r = telemetry.rider;
      r.x = +s.x.toFixed(2); r.y = +s.y.toFixed(2); r.z = +s.z.toFixed(2); r.speed = +s.speed.toFixed(2);
      r.mode = s.mode; r.flow = +s.flow.toFixed(1); r.tier = s.tier; r.score = s.score + (s.line.open ? s.line.total : 0); r.airT = +s.airT.toFixed(2); r.distance = +s.distance.toFixed(2);
      telemetry.events = this.ev.recent;
    }
  }

  /**
   * The trick indicator's view of the rider, read (never written) from the sim: in the air, the
   * tricks in hand that are finished, the one being thrown, then the spin and flip being flown
   * (whole turns committed so far). Rotations are only banked on touchdown, so they are named here
   * from the turn they are committed to.
   */
  private rideFrame(): RideFrame {
    const s = this.s, k = s.trick, r = this.ride, chain = r.chain;
    r.mode = s.mode; r.airT = s.airT; r.speed = s.speed; r.manual = s.manual;
    r.lineOpen = s.line.open; r.mult = s.line.mult;
    r.drift = s.drifting && s.mode === 'ground' ? Math.min(1, s.driftCharge / DRIFT.chargeCap) : -1;
    r.driftStage = s.driftT >= DRIFT.superT ? 2 : s.driftT >= DRIFT.commitT && s.driftCharge >= DRIFT.commitCharge ? 1 : 0;
    // the rail: where the balance is, what is being held, and whether it has locked in
    r.grindBal = s.grindBalance;
    r.grindMove = s.grindSwitchT > 0 ? 4 : s.grindSmith ? (s.grindSide > 0 ? 1 : 2) : s.tuck > 0.5 ? 3 : 0;
    r.grindLock = s.mode !== 'grind' ? 0 : s.grindSweetT >= GRIND.perfectTime ? 2 : s.grindSweetT >= GRIND.lockTime ? 1 : 0;
    chain.length = 0;
    r.live = -1;
    if (s.mode === 'air') {
      for (const p of k.pending) chain.push(p.name.toUpperCase());
      if (k.name) { r.live = chain.length; chain.push(k.name.toUpperCase()); }
      const TAU = Math.PI * 2;
      const spins = Math.round(Math.abs(k.yawGoal) / TAU);
      if (spins) {
        if (k.yaw !== k.yawGoal) r.live = chain.length;
        chain.push(spins >= 3 ? '1080' : spins === 2 ? '720' : '360');
      }
      const flips = Math.round(k.pitchGoal / TAU);
      if (flips) {
        if (k.pitch !== k.pitchGoal) r.live = chain.length;
        chain.push((Math.abs(flips) >= 2 ? 'DOUBLE ' : '') + (flips > 0 ? 'BACKFLIP' : 'FRONTFLIP'));
      }
    }
    return r;
  }

  /** Draw the Citadel's sun map where the Citadel stands now, and remember it (see `citBake`). */
  private rebakeCitadel() {
    const v = this.view, c = v.cit;
    v.bakeCitadel();
    this.citBake = {
      pos: v.citadel.group.position.clone(), matrix: c.matrix.value.clone(),
      camPos: c.camPos.value.clone(), center: c.center.value.clone(),
    };
  }

  /**
   * Endless: carry the Citadel's sun map along with the Citadel. Only the Citadel is drawn into it,
   * so translating the light camera by the Citadel's offset is mathematically exact; rebake only
   * if not yet baked or after extreme float-precision drift (> 15 km).
   */
  private slideCitadelShadow() {
    const v = this.view, p = v.citadel.group.position;
    if (!this.citBake || Math.abs(p.z - this.citBake.pos.z) > 15000) { this.rebakeCitadel(); return; }
    const b = this.citBake, c = v.cit;
    const dx = p.x - b.pos.x, dy = p.y - b.pos.y, dz = p.z - b.pos.z;
    c.matrix.value.multiplyMatrices(b.matrix, this.citShift.makeTranslation(-dx, -dy, -dz));
    c.camPos.value.set(b.camPos.x + dx, b.camPos.y + dy, b.camPos.z + dz);
    c.center.value.set(b.center.x + dx, b.center.y + dy, b.center.z + dz);
  }

  /** Bird perches on this course: the top of every gate arch and big turret (rebuilt when the kit list changes). */
  private perches(c: Course): readonly Perch[] {
    const pc = this.perchCache, src = c.placements;
    if (pc.src === src && pc.n === src.length) return pc.out;
    const out: Perch[] = [];
    for (const p of src) {
      const top = p.asset === 'gate' || p.asset === 'turretL' || p.asset === 'turretLB' ? this.perchTop[p.asset] : undefined;
      if (top === undefined) continue;
      out.push({ x: p.x, y: p.y + top * p.sy, z: p.z, kind: p.asset === 'gate' ? 'gate' : 'turret' });
    }
    this.perchCache = { src, n: src.length, out };
    return out;
  }

  private onEndlessEnd() {
    const s = this.s;
    const sd = this.saveData;
    const dist = Math.round(s.distance);
    if (dist > sd.bestEndless) sd.bestEndless = dist;
    writeSave(sd);
    this.state = 'results';
    this.hud.showResults(`<h2>THE WIND DIED</h2><div class="row">${dist} m · score ${s.score}</div><div class="row">best ${sd.bestEndless} m</div>
      <div class="row" style="opacity:.7;font-size:13px;margin-top:12px">enter to ride again · esc for modes</div>`);
  }

  private isNaN(s: RiderSnapshot) {
    return !(s.x === s.x && s.y === s.y && s.z === s.z && s.speed === s.speed && s.heading === s.heading);
  }
}
