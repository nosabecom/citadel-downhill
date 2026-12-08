// WebGPURenderer, scene assembly and the per-frame render order:
// sun shadow map -> trail map -> MSAA scene pass (+gbuffer) -> ground blur -> bloom -> display transform.
import {
  WebGPURenderer, Scene, Vector3, Vector2, Matrix4, NoToneMapping, SRGBColorSpace, PerspectiveCamera, type Object3D,
} from 'three/webgpu';
import { positionLocal, uniform, vec3 } from 'three/tsl';
import { POST, SHADOW, CITADEL_PLACEMENT, SUN_DIR } from '../config/look';
import { CAPE_SIM } from '../config/tuning';
import type { Course } from '../world/Course';
import type { RiderSnapshot } from '../sim/RiderState';
import { skyBackground, skyUniforms } from './tsl/skyColor';
import { TerrainGPU } from './tsl/terrainSample';
import { SunMap, makeCasterMaterial, LAYER_CASTER, LAYER_CITADEL, LAYER_KIT } from './tsl/sunVisibility';
import { meadowUniforms } from './tsl/wind';
import { PHYS } from '../config/tuning';
import { aerialUniforms } from './tsl/aerial';
import { Terrain, wallCurveUniforms } from './objects/Terrain';
import { Meadow } from './objects/Meadow';
import { MeadowCache } from './objects/MeadowCache';
import { GrassShells } from './objects/GrassShells';
import { TrailMap } from './objects/TrailMap';
import { Fortress } from './objects/Fortress';
import { Citadel } from './objects/Citadel';
import { Mountains } from './objects/Mountains';
import { PineForest, type PineAssets } from './objects/PineForest';
import { RiderView, type RiderExtras } from './objects/RiderView';
import { riderUniforms } from './materials/RiderMaterial';
import { CapeView } from './objects/CapeView';
import { Birds, ROOST_STEP, type BirdFlock } from './objects/Birds';
import { WALL_X, CLIFF_X, MERLON_H, WALL_THICK } from '../world/types';
import { WindFx } from './objects/WindFx';
import { Particles } from './objects/Particles';
import { Ghost } from './objects/Ghost';
import { Pipeline } from './post/Pipeline';
import { CameraDirector } from './camera/CameraDirector';
import type { Models } from './assets';
import type { CapeDrive } from '../sim/cape/ClothSim';

export class GameView {
  readonly renderer: WebGPURenderer;
  readonly scene = new Scene();
  readonly director: CameraDirector;
  pipeline!: Pipeline;
  dyn!: SunMap;
  cit!: SunMap;
  /**
   * The rampart's own shadow map: a long strip of the wall ahead of the camera, static kit only,
   * redrawn when the camera has travelled `SHADOW.wideStep` (not every frame). It carries turret
   * and merlon shadows on the masonry out to where the eye stops resolving them.
   */
  wide!: SunMap;
  private wideAt = new Vector3(Infinity, 0, 0);
  private wideBuild = -1;
  /** How many times the wide map has been drawn (telemetry: it should tick once per `wideStep` of travel). */
  wideRenders = 0;
  private casterCam = uniform(new Vector3());
  private casterMat;
  terrainGPU!: TerrainGPU;
  trail!: TrailMap;
  terrain!: Terrain;
  meadowCache!: MeadowCache;
  meadow!: Meadow;
  shells!: GrassShells;
  fortress!: Fortress;
  citadel!: Citadel;
  mountains!: Mountains;
  pines!: PineForest;
  private pineAssets: PineAssets | null = null;
  rider!: RiderView;
  cape!: CapeView;
  birds!: Birds;
  windfx!: WindFx;
  particles!: Particles;
  ghost!: Ghost;
  course!: Course;
  private citadelBaked = false;
  private citadelBakeZ = 0;
  private prevWheel = new Vector3();
  private capeAcc = 0;
  private tmpWideCenter = new Vector3();
  private tmpTa = new Vector3();
  private tmpTb = new Vector3();
  private tmpFwd = new Vector3();
  private tmpCenter = new Vector3();
  private tmpWheel = new Vector3();
  private tmpCamFwd = new Vector3();
  private tmpRiderPos = new Vector3();
  private tmpRiderMid = new Vector3();
  private tmpRiderVel = new Vector3();
  private tmpPrevCam = new PerspectiveCamera();
  private tmpRelMat = new Matrix4();
  private tmpRS = new Vector3();
  readonly capeDrive: CapeDrive;
  isWebGPU = false;
  isIntegratedGPU = false;
  highFidelity = true;
  msaa = POST.msaa;
  frameMs = 0;
  baseDpr = 1;
  renderScale = 1;
  drawW = 1920;
  drawH = 1080;
  private maxTexDim = 8192;
  private maxPixels = Infinity;
  private densityScale = 1;
  private dynFrozenKey = '';
  private readonly hfHeight = (x: number, z: number) => this.course.hf.heightAt(x, z);
  private readonly courseHeight = (x: number, z: number) => this.course.heightAt(x, z);

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new WebGPURenderer({ canvas, antialias: false, reversedDepthBuffer: true });
    this.renderer.toneMapping = NoToneMapping;
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.setPixelRatio(1);
    this.renderer.info.autoReset = false;
    this.director = new CameraDirector(innerWidth / innerHeight);
    this.casterMat = makeCasterMaterial(this.casterCam);
    this.capeDrive = {
      al: [0, 0, 0], ac: [0, 0, 0], ar: [0, 0, 0], frameVel: [0, 0, 0], back: [0, 0, 1], up: [0, 1, 0], right: [1, 0, 0], vel: [0, 0, 0], wind: [0, 0, 0],
      torsoA: [0, 0, 0], torsoB: [0, 0, 0], torsoR: 0.16, backs: [], capsules: new Float32Array(7 * 8), capsuleCount: 0,
      ellipsoids: new Float32Array(15 * 2), ellipsoidCount: 0, groundY: 0, speed: 0, glide: 0, tuck: 0, grind: 0, updraft: 0, still: 0, chargeLeft: 1, time: 0,
    };
  }

  async init(course: Course, models: Models, pines: PineAssets | null = null, opts: { msaa?: number; densityScale?: number; preferUltra?: boolean } = {}) {
    await this.renderer.init();
    this.isWebGPU = !!(this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend;
    const dev = (this.renderer.backend as unknown as { device?: GPUDevice & { adapterInfo?: GPUAdapterInfo } }).device;
    this.maxTexDim = dev?.limits?.maxTextureDimension2D ?? 8192;
    let info: GPUAdapterInfo | undefined = dev?.adapterInfo;
    let isFallback = false;
    if (!info && typeof navigator !== 'undefined' && navigator.gpu) {
      try {
        const ad = await navigator.gpu.requestAdapter();
        info = ad?.info;
        isFallback = Boolean((ad as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter);
      } catch { /* ignore */ }
    }
    const gpuStr = `${info?.vendor ?? ''} ${info?.architecture ?? ''} ${info?.description ?? ''}`;
    this.isIntegratedGPU = Boolean(
      isFallback ||
      /qualcomm|adreno|mali|powervr|intel|swiftshader|llvmpipe|basic render/i.test(gpuStr),
    );
    const msaaParam = new URLSearchParams(location.search).get('t.msaa');
    const msaaOverride = msaaParam ? Number(msaaParam) : NaN;
    if (Number.isFinite(msaaOverride) && (msaaOverride === 1 || msaaOverride === 4)) {
      this.msaa = msaaOverride;
    } else if (opts.msaa !== undefined) {
      this.msaa = opts.msaa;
    } else if (opts.preferUltra) {
      // Discrete GPUs get full 4x MSAA 8K-class showcase; integrated tile GPUs stay on 1x MSAA + FXAA/CAS so GMEM never overflows to 6 FPS
      this.msaa = this.isIntegratedGPU ? 1 : 4;
    } else {
      this.msaa = this.isIntegratedGPU ? 1 : POST.msaa;
    }
    this.highFidelity = this.msaa >= 4;
    this.densityScale = opts.densityScale ?? (opts.preferUltra ? (this.isIntegratedGPU ? 0.65 : 1) : (this.isIntegratedGPU ? 0.42 : 1));
    // Keep unified-RAM shadow footprint lean on integrated GPUs (saves ~116 MB VRAM vs 4096 R32F+depth)
    const dynSize = this.highFidelity ? SHADOW.dynamicSize : 1024;
    const citSize = this.highFidelity ? SHADOW.citadelSize : 2048;
    const wideSize = this.highFidelity ? SHADOW.wideSize : 1024;
    this.dyn = new SunMap(dynSize, SHADOW.dynamicWidth, SHADOW.dynamicDepth, LAYER_CASTER);
    // Scale near contact biases with texel density (4096 -> 1.75 cm/texel cuts peter-panning in half)
    const dynScale = SHADOW.dynamicSize / dynSize;
    this.dyn.normalBias.value = SHADOW.normalBias * dynScale;
    this.dyn.depthBias.value = SHADOW.depthBias * dynScale;
    this.cit = new SunMap(citSize, 1, 1, LAYER_CITADEL);
    this.wide = new SunMap(wideSize, SHADOW.wideWidth, SHADOW.wideDepth, LAYER_KIT, SHADOW.wideHeight, SHADOW.wideEdge);
    const wideTexel = SHADOW.wideWidth / wideSize;
    this.wide.normalBias.value = wideTexel * SHADOW.wideNormalBias;
    this.wide.depthBias.value = wideTexel * SHADOW.wideDepthBias;
    this.wide.setPenumbra(SHADOW.widePenumbra);
    this.scene.backgroundNode = skyBackground(positionLocal);
    this.course = course;
    this.syncWallCurve(course);
    this.terrainGPU = new TerrainGPU(course.hf);
    this.trail = new TrailMap(this.highFidelity ? 1024 : 512);
    this.meadowCache = new MeadowCache();
    const sh = { terrain: this.terrainGPU, dyn: this.dyn, trail: this.trail, cache: this.meadowCache };
    this.terrain = new Terrain(sh, this.highFidelity);
    const hasFirstInstance = this.isWebGPU && this.renderer.hasFeature('indirect-first-instance');
    this.meadow = new Meadow(sh, hasFirstInstance, this.densityScale, this.msaa);
    this.shells = new GrassShells(sh, this.msaa);
    this.meadow.group.add(this.shells.group);
    const stoneCtx = { dyn: this.dyn, cit: this.cit, wide: this.wide, highFidelity: this.highFidelity };
    this.fortress = new Fortress(models, stoneCtx);
    this.fortress.moss.windowScale = this.isIntegratedGPU ? 0.45 : (this.msaa < 4 ? 0.6 : 1);
    this.citadel = new Citadel(models.citadel, stoneCtx);
    this.mountains = new Mountains(models.mountains, this.highFidelity);
    this.pineAssets = pines;
    this.pines = new PineForest(pines, this.terrainGPU, this.highFidelity);
    this.rider = new RiderView(models.rider, this.dyn);
    this.cape = new CapeView(this.dyn);
    this.birds = new Birds(300);
    this.windfx = new WindFx();
    this.particles = new Particles(900, this.msaa);
    this.ghost = new Ghost();
    const add = (o: Object3D) => this.scene.add(o);
    [this.terrain.group, this.meadow.group, this.fortress.group, this.citadel.group, this.mountains.group, this.pines.group, this.rider.root, this.cape.mesh,
      this.birds.mesh, this.windfx.rings, this.windfx.lines, this.particles.mesh, this.ghost.group].forEach(add);
    this.fortress.sync(course);
    this.setupBirds();
    this.pipeline = new Pipeline(this.renderer, this.scene, this.director.cam, this.msaa);
    this.resize();
    addEventListener('resize', () => this.resize());
  }

  setCourse(course: Course) {
    this.course = course;
    this.syncWallCurve(course);
    this.scene.remove(this.terrain.group, this.meadow.group);
    this.terrain.dispose();
    this.meadow.dispose();
    this.shells.dispose();
    this.terrainGPU.dispose();
    this.terrainGPU = new TerrainGPU(course.hf);
    const sh = { terrain: this.terrainGPU, dyn: this.dyn, trail: this.trail, cache: this.meadowCache };
    this.terrain = new Terrain(sh, this.highFidelity);
    const hasFirstInstance = this.isWebGPU && this.renderer.hasFeature('indirect-first-instance');
    this.meadow = new Meadow(sh, hasFirstInstance, this.densityScale, this.msaa);
    this.shells = new GrassShells(sh, this.msaa);
    this.meadow.group.add(this.shells.group);
    this.scene.add(this.terrain.group, this.meadow.group);
    this.pines.setTerrain(this.pineAssets, this.terrainGPU);
    this.mountains.place(0, 0);
    // Endless drifts the Citadel along the horizon; every course starts with it back on its base
    this.citadel.group.position.copy(this.citadel.basePos);
    this.fortress.sync(course);
    this.wideAt.x = Infinity;
    this.dynFrozenKey = '';
    this.meadow.setDensityScale(this.densityScale);
    this.setupBirds();
    this.windfx.reset();
  }

  /**
   * Keep the wide fortress map over the stretch of rampart ahead of the camera. It is fitted to a
   * point on the wall line `SHADOW.wideAhead` down-course and drawn once; it is drawn again only when
   * the camera has moved `SHADOW.wideStep` from where it was fitted, when the kit's instances have
   * been rebuilt (course change, Endless streaming), or on the first frame. Receivers fade it out by
   * camera distance well inside its far edge, so a refit never shows.
   */
  private syncWallCurve(course: Course) {
    const t0 = course.wallCurve[0];
    const t1 = course.wallCurve[1];
    wallCurveUniforms.u0.value.set(
      t0 ? t0.amp : 0,
      t0 ? (Math.PI * 2) / t0.wavelength : 0,
      t0 ? t0.phase : 0,
      t1 ? t1.amp : 0,
    );
    wallCurveUniforms.u1.value.set(
      t1 ? (Math.PI * 2) / t1.wavelength : 0,
      t1 ? t1.phase : 0,
      0,
      0,
    );
  }

  private updateWide(cam: Vector3) {
    const dx = cam.x - this.wideAt.x, dz = cam.z - this.wideAt.z;
    const step = this.highFidelity ? SHADOW.wideStep : Math.max(SHADOW.wideStep, 48);
    const moved = !Number.isFinite(this.wideAt.x) || dx * dx + dz * dz >= step * step;
    if (!moved) {
      if (this.wideBuild === this.fortress.builds) return;
      // Only force a wide redraw when streamed/pruned chunks overlap the wide shadow frustum
      const half = Math.max(this.wide.halfWidth, SHADOW.wideHeight) + 80;
      const wMinZ = this.wideAt.z - SHADOW.wideAhead - half;
      const wMaxZ = this.wideAt.z - SHADOW.wideAhead + half;
      const overlaps = this.fortress.changedMaxZ >= wMinZ && this.fortress.changedMinZ <= wMaxZ;
      if (!overlaps) {
        this.wideBuild = this.fortress.builds;
        return;
      }
    }
    const z = cam.z - SHADOW.wideAhead;
    this.tmpWideCenter.set(this.course.wallX(z) + WALL_THICK / 2, this.course.wallBase(z) + MERLON_H * 0.5, z);
    this.wide.fit(this.tmpWideCenter, SHADOW.wideDepth);
    if (!this.highFidelity) this.fortress.setShadowLod(true);
    this.wide.render(this.renderer, this.scene, this.casterMat, this.casterCam);
    if (!this.highFidelity) this.fortress.setShadowLod(false);
    this.wideAt.copy(cam);
    this.wideBuild = this.fortress.builds;
    this.wideRenders++;
  }

  private setupBirds() {
    const c = this.citadel.group.position;
    const s = CITADEL_PLACEMENT.scale;
    const flocks: BirdFlock[] = [
      { x: c.x + 85 * s, y: c.y + 300 * s, z: c.z + 40 * s, r: 70 * s, count: 34, scale: 5.5, dy: 18 },
      { x: c.x + 20 * s, y: c.y + 380 * s, z: c.z + 30 * s, r: 45 * s, count: 18, scale: 5, dy: 14 },
    ];
    for (const u of this.course.updrafts) flocks.push({ x: u.x, y: u.y1 - 20, z: u.z, r: u.r, count: 10, scale: 0.7, dy: 5 });
    // a few wheeling over the embankment along the wall line (frame 06)
    for (let z = -700; z > -2600; z -= 380) flocks.push({ x: this.course.wallX(z) + 20, y: this.course.wallBase(z) + 45, z, r: 14, count: 4, scale: 0.6, dy: 6 });
    this.birds.setFlocks(flocks);
    // roosts wherever the rampart stands: alternately on the merlons and on a ledge of the cliff
    // above the embankment. They flush as the rider comes past (Birds.flush).
    const course = this.course;
    this.birds.setRoosts((k) => {
      const z = -k * ROOST_STEP - 11;
      if (!course.wallAt(z)) return null;
      const h = Math.abs(Math.sin(k * 12.9898) * 43758.5453) % 1;
      const base = course.wallBase(z);
      const wx = course.wallX(z);
      return k % 3 === 2
        ? { x: wx + (CLIFF_X - WALL_X) - 3, y: base + MERLON_H + 14 + h * 16, z, outX: -1, outZ: 0, count: 6 + Math.round(h * 4), scale: 0.62 }
        : { x: wx + 0.4, y: base + MERLON_H + 0.3, z, outX: -1, outZ: 0, count: 7 + Math.round(h * 5), scale: 0.55 };
    });
  }

  resize() {
    const w = Math.max(1, innerWidth), h = Math.max(1, innerHeight);
    const maxPxScale = Number.isFinite(this.maxPixels) ? Math.sqrt(this.maxPixels / Math.max(1, w * h)) : Infinity;
    const maxScale = Math.min(this.maxTexDim / w, this.maxTexDim / h, maxPxScale);
    const eff = Math.max(0.5, Math.min(this.baseDpr * this.renderScale, maxScale));
    this.renderer.setPixelRatio(eff);
    this.renderer.setSize(w, h, false);
    this.drawW = Math.max(1, Math.round(w * eff));
    this.drawH = Math.max(1, Math.round(h * eff));
    this.director.cam.aspect = w / h;
    this.director.cam.updateProjectionMatrix();
    this.pipeline.u.aspect.value = w / h;
  }

  /** Cap total drawing-buffer pixels (e.g. 1.25M px on integrated tile GPUs to keep GMEM fast even in fullscreen). */
  setMaxPixels(px: number) {
    if (this.maxPixels === px) return;
    this.maxPixels = px;
    this.resize();
  }

  /** Set the base HiDPI / supersampling pixel ratio (0.85..2.5); clamped safely to WebGPU maxTextureDimension2D. */
  setBaseDpr(dpr: number) {
    const d = Math.round(Math.max(0.85, Math.min(2.5, dpr)) * 20) / 20;
    if (Math.abs(d - this.baseDpr) < 0.001) return;
    this.baseDpr = d;
    this.resize();
  }

  /** Adjust internal render scale (0.5..1.0) without changing CSS size; skips work if unchanged. */
  setRenderScale(scale: number) {
    const s = Math.round(Math.max(0.5, Math.min(1, scale)) * 20) / 20;
    if (Math.abs(s - this.renderScale) < 0.001) return;
    this.renderScale = s;
    this.resize();
  }

  setDensityScale(scale: number) {
    this.densityScale = Math.max(0.25, Math.min(1, scale));
    this.meadow?.setDensityScale(this.densityScale);
  }

  /** Static Citadel shadow, rendered once (and again only if the Citadel drifts far in Endless). */
  bakeCitadel() {
    const c = this.citadel;
    c.group.updateMatrixWorld(true);
    const corners = c.shadowCorners();
    if (corners) {
      const fit = this.cit.fitPoints(corners, 4, SHADOW.citadelPenumbra);
      // the bias follows the texel: a 4096 map round the stone needs a third of the old offsets
      this.cit.normalBias.value = fit.texel * 1.3;
      this.cit.depthBias.value = fit.texel * 1.6;
    } else {
      const r = c.radius * 1.15;
      this.cit.cam.left = -r; this.cit.cam.right = r; this.cit.cam.top = r; this.cit.cam.bottom = -r;
      this.cit.cam.near = 1; this.cit.cam.far = r * 4;
      (this.cit as { halfWidth: number }).halfWidth = r;
      const center = c.center.clone().add(c.group.position).sub(c.basePos);
      this.cit.fit(center, r * 3.2);
      this.cit.setPenumbra(SHADOW.citadelPenumbra);
      this.cit.normalBias.value = 1.1;
      this.cit.depthBias.value = 1.4;
    }
    this.cit.render(this.renderer, this.scene, this.casterMat, this.casterCam);
    this.citadelBaked = true;
    this.citadelBakeZ = c.group.position.z;
  }

  riderPose(snap: RiderSnapshot, extras: RiderExtras, dt: number) {
    this.rider.pose(snap, extras, dt);
  }

  /** Cape: fixed 120 Hz substeps driven by the posed rider. */
  stepCape(snap: RiderSnapshot, info: {
    glide: number; grind: number; updraft: number; still: number; chargeLeft: number; groundY: number; shadowed: number; tier: number; frozen?: boolean;
    /** Posed stills: the air's velocity relative to the rider (world), replacing breeze minus speed. */
    air?: readonly [number, number, number];
  }, dt: number, time: number, reset = false) {
    const d = this.capeDrive;
    // collar anchors and this frame's body colliders, straight from the posed rig
    this.rider.capeColliders(d);
    const h = snap.heading;
    d.back[0] = Math.sin(h); d.back[1] = 0; d.back[2] = Math.cos(h);
    d.right[0] = Math.cos(h); d.right[1] = 0; d.right[2] = -Math.sin(h);
    d.up[0] = 0; d.up[1] = 1; d.up[2] = 0;
    d.vel[0] = snap.vx; d.vel[1] = snap.vy; d.vel[2] = snap.vz;
    // the oblique alpine breeze: up-slope toward the cliff with a little lift, stronger at speed
    const gust = (1 + 0.22 * Math.sin(time * 0.7) + 0.12 * Math.sin(time * 1.9 + 1.3)) * (info.still > 0 ? CAPE_SIM.breezeStill : 1);
    const B = CAPE_SIM.breeze, K = CAPE_SIM.breezePerSpeed;
    if (info.air) {
      d.wind[0] = snap.vx + info.air[0] * gust;
      d.wind[1] = snap.vy + info.air[1] * gust;
      d.wind[2] = snap.vz + info.air[2] * gust;
    } else {
      d.wind[0] = (B[0] + K[0] * snap.speed) * gust;
      d.wind[1] = (B[1] + K[1] * snap.speed) * gust;
      d.wind[2] = (B[2] + K[2] * snap.speed) * gust;
    }
    const ta = this.tmpTa, tb = this.tmpTb;
    this.rider.torso(ta, tb);
    d.torsoA[0] = ta.x; d.torsoA[1] = ta.y; d.torsoA[2] = ta.z;
    d.torsoB[0] = tb.x; d.torsoB[1] = tb.y; d.torsoB[2] = tb.z;
    d.speed = snap.speed; d.glide = info.glide; d.tuck = snap.tuck; d.grind = info.grind; d.updraft = info.updraft;
    d.still = info.still; d.chargeLeft = info.chargeLeft; d.groundY = info.groundY; d.time = time;
    if (info.frozen) { d.frameVel[0] = snap.vx; d.frameVel[1] = snap.vy; d.frameVel[2] = snap.vz; }
    else { d.frameVel[0] = 0; d.frameVel[1] = 0; d.frameVel[2] = 0; }
    if (reset) { this.cape.reset(d); this.capeAcc = 0; }
    this.capeAcc += Math.min(dt, 0.05);
    const step = 1 / 120;
    while (this.capeAcc >= step) { this.cape.step(d, step); this.capeAcc -= step; }
    this.cape.lane.value += ((info.shadowed ? 1 : 0) - this.cape.lane.value) * Math.min(1, dt * 8);
    riderUniforms.lane.value = this.cape.lane.value;
    this.cape.hemBoost.value = info.tier / 4;
    this.cape.upload(time, snap.speed);
  }

  render(p: {
    snap: RiderSnapshot; time: number; dt: number; tier: number; glide: number; grounded: boolean;
    flowGain: number; landed: number; blurSpeed: number; frozen?: boolean;
  }) {
    const t0 = performance.now();
    const { snap, time, dt } = p;
    const cam = this.director.cam;
    this.renderer.info.reset();
    this.terrainGPU.sync(this.renderer);
    this.fortress.moss.setEye(cam.position);
    this.fortress.sync(this.course);
    cam.getWorldDirection(this.tmpCamFwd);
    if (this.isIntegratedGPU || this.msaa < 4) this.fortress.cullByDistance(cam.position.z, this.tmpCamFwd.z);
    // Citadel shadow map translates exactly in Endless (Game.slideCitadelShadow); only rebake initially or after huge drift
    if (!this.citadelBaked || Math.abs(this.citadel.group.position.z - this.citadelBakeZ) > 20000) this.bakeCitadel();
    this.cit.matrix.value; // keep
    // uniforms
    skyUniforms.time.value = time;
    skyUniforms.camY.value = cam.position.y;
    const cp = this.citadel.group.position;
    skyUniforms.citadelAz.value = Math.atan2(cp.x + 100 - cam.position.x, -(cp.z - cam.position.z));
    aerialUniforms.h0.value = cp.y - 30;
    aerialUniforms.endlessMist.value = this.course.kind === 'endless' ? 1 : 0;
    meadowUniforms.time.value = time;
    meadowUniforms.flowGain.value = p.flowGain;
    meadowUniforms.riderPos.value.set(snap.x, snap.y, snap.z);
    meadowUniforms.riderFwd.value.set(-Math.sin(snap.heading), -Math.cos(snap.heading));
    const lift = snap.y - this.course.heightAt(snap.x, snap.z, snap.y + 1);
    meadowUniforms.riderAir.value = Math.min(1, Math.max(0, (lift - 0.08) / 0.5));
    riderUniforms.pxAngle.value = (2 * Math.tan((cam.fov * Math.PI) / 360)) / this.drawH;
    // dynamic sun map: centred a little ahead of the rider so camera + rider + nearby kit fit
    const fwd = this.tmpFwd.set(-Math.sin(snap.heading), 0, -Math.cos(snap.heading));
    const center = this.tmpCenter.set(snap.x, snap.y, snap.z).addScaledVector(fwd, 14);
    const fKey = p.frozen ? `${snap.x.toFixed(2)},${snap.y.toFixed(2)},${snap.z.toFixed(2)},${snap.heading.toFixed(3)}` : '';
    if (!p.frozen || fKey !== this.dynFrozenKey) {
      this.dyn.fit(center, SHADOW.dynamicDepth);
      if (!this.highFidelity) this.fortress.setShadowLod(true);
      this.dyn.render(this.renderer, this.scene, this.casterMat, this.casterCam);
      if (!this.highFidelity) this.fortress.setShadowLod(false);
      this.dynFrozenKey = fKey;
    }
    this.updateWide(cam.position);
    // trail map: segment between the previous and current rear-wheel contact
    const wheel = this.tmpWheel.set(snap.x, snap.y, snap.z).addScaledVector(fwd, -0.52);
    if (this.prevWheel.distanceTo(wheel) > 5) this.prevWheel.copy(wheel);
    const push = grassPush(snap.speed, snap.lean);
    // a frozen still keeps the furrow it was given (see primeTrail); nothing new is stamped
    this.trail.update(this.renderer, snap.x, snap.z, this.prevWheel.x, this.prevWheel.z, wheel.x, wheel.z, p.grounded && !p.frozen ? push : 0, p.frozen ? 0 : dt);
    this.prevWheel.copy(wheel);
    // meadow + terrain
    this.terrain.update(cam.position, this.hfHeight);
    const camFwd = this.tmpCamFwd;
    cam.getWorldDirection(camFwd);
    const riderPos = this.tmpRiderPos.set(snap.x, snap.y, snap.z);
    this.meadow.update(cam.position, camFwd.x, camFwd.z, riderPos, snap.speed, push, snap.vx, snap.vz, cam.fov, this.drawH, camFwd, cam.aspect, cam, this.hfHeight);
    // Use bare heightfield (not course.heightAt which includes overhead decks) to match the rendered shell surface
    this.shells.update(cam.position, this.hfHeight);
    // update toroidal meadow field cache (incremental strips only) before meadow & shell passes read it
    this.meadowCache.update(this.renderer, cam.position);
    // per-tuft meadow passes + shell lattice vertex compute: after sun & trail maps, before scene pass
    this.meadow.compute(this.renderer, this.shells.computeNode);
    // effects
    this.birds.update(time, p.frozen ? 0 : dt, riderPos, snap.speed);
    this.tmpRiderMid.set(snap.x, snap.y + 0.9, snap.z);
    this.tmpRiderVel.set(snap.vx, snap.vy, snap.vz);
    this.windfx.update(this.course.rings, cam.position, time, this.tmpRiderMid, this.tmpRiderVel, p.tier, p.glide);
    this.particles.update(p.frozen ? 0 : dt);
    this.ghost.update(time, this.courseHeight);
    // ground blur: reproject against a virtual previous camera displaced by velocity * shutter
    const shutter = 1 / 22;
    const prevCam = this.tmpPrevCam.copy(cam);
    prevCam.position.addScaledVector(this.tmpRiderVel, -shutter);
    prevCam.updateMatrixWorld(true);
    const rel = this.tmpRelMat.makeTranslation(cam.position.x, cam.position.y, cam.position.z);
    this.pipeline.u.prevVP.value.multiplyMatrices(prevCam.projectionMatrix, prevCam.matrixWorldInverse).multiply(rel);
    this.pipeline.u.strength.value = smooth(POST.blurSpeedLo, POST.blurSpeedHi, p.blurSpeed);
    const rs = this.tmpRS.copy(this.tmpRiderMid).project(cam);
    this.pipeline.u.riderUV.value.set(rs.x * 0.5 + 0.5, 0.5 - rs.y * 0.5);
    this.pipeline.render();
    this.frameMs = performance.now() - t0;
    void SUN_DIR; void vec3; void Vector2;
  }

  /**
   * Lay the furrow a rider would have left arriving here: `path` is rear-wheel ground contacts,
   * oldest first, as [x, z, seconds before now, lean]. Used by the posed verification stills, which
   * have no past of their own; the live game writes the same map from real riding.
   */
  primeTrail(path: ReadonlyArray<readonly [number, number, number, number]>, speed: number) {
    if (path.length < 2) return;
    const last = path[path.length - 1];
    // Stride by 3 segments (always landing on the final point) for identical furrow at 3x lower boot cost
    const stride = path.length > 24 ? 3 : 1;
    let prev = path[0];
    for (let i = stride; i < path.length; i += stride) {
      const b = path[i];
      this.trail.update(this.renderer, last[0], last[1], prev[0], prev[1], b[0], b[1], grassPush(speed, b[3]), Math.max(0, prev[2] - b[2]));
      prev = b;
    }
    if (prev !== last) {
      this.trail.update(this.renderer, last[0], last[1], prev[0], prev[1], last[0], last[1], grassPush(speed, last[3]), Math.max(0, prev[2] - last[2]));
    }
    this.prevWheel.set(last[0], 0, last[1]);
  }

  /** Includes the meadow's GPU-driven (indirect) draws, which `renderer.info` does not count. */
  get drawCalls() { return this.renderer.info.render.drawCalls + (this.meadow?.indirectDraws ?? 0); }
  get triangles() { return this.renderer.info.render.triangles; }
}

/** How hard the bike works the grass, 0..1.3: speed opens the wake, a committed carve widens it. */
function grassPush(speed: number, lean: number) {
  const s = Math.min(1, Math.max(0, (speed - 1.5) / 14));
  const carve = Math.min(1, Math.abs(lean) / PHYS.leanMaxHigh);
  return s * (0.62 + 0.38 * Math.min(1, speed / 26)) + s * carve * 0.42;
}

function smooth(a: number, b: number, v: number) {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
}
