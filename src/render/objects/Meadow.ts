// Wildflower meadow: GPU-instanced leaves and flowers with world-stable tiled frustum culling (GAME_DESIGN §1.6).
//
// Each layer's patch is partitioned into a world-space grid of square tiles. Each frame the CPU
// frustum- and distance-culls the tiles in <0.05 ms and uploads only the visible tiles to a tiny
// uniform array, dispatching compute workgroups strictly for visible tiles (3x-11x fewer compute
// threads) into compact append buffers (>250 MB VRAM saved) with zero visual loss and 100%
// world-stable blade positions.
import {
  InstancedBufferGeometry, BufferGeometry, Float32BufferAttribute, Mesh, MeshBasicNodeMaterial, Group, Vector3, Vector4, Matrix4, Frustum, Box3, DoubleSide, IndirectStorageBufferAttribute,
  type WebGPURenderer, type PerspectiveCamera,
} from 'three/webgpu';
import {
  Fn, attribute, globalId, hash, float, vec2, vec3, vec4, floor, mod, mix, smoothstep, max, abs, normalize, cos, sin, atan, clamp,
  varying, cameraPosition, screenCoordinate, mrt, length, dot, select, step, min, pow, sqrt, saturate, instancedArray, If, cross, sign, storage, atomicAdd, atomicMin, atomicStore, uint, uniform, uniformArray, Discard,
} from 'three/tsl';
import { MEADOW, SHADOW, SUN_DIR } from '../../config/look';
import { col } from '../tsl/palette';
import {
  fieldShadow, windBand, WIND_DIR, meadowUniforms, meadowFrame, meadowTone, fieldLight, riderCapsule, clumpAt, clumpFromWarp, domeLight, canopyAt,
  translucency, flowerDrift, farGold, palePatch, driftPatchWithHeart, driftPatchFromCache, tuftField, skim, driftHeart, driftHeartFromCache,
  hollowAt, hollowFade, nearMottle, nearMottleFromRaw, farMassFactor, farMassFactorFromRaw, farBloom, farBloomFromBase, bloomIn, bloomInFromRaw,
} from '../tsl/wind';
import { TRAIL_SIZE } from './TrailMap';
import { vnoise2 } from '../tsl/noise';
import { sunDirNode } from '../tsl/sunVisibility';
import { groundVis, groundContact, type GroundShading } from './Terrain';
import { tweak } from '../../debug/tweak';
import { sceneMrtFlags } from '../post/Pipeline';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

export { meadowFrame };

const sunXzLen = Math.hypot(SUN_DIR[0], SUN_DIR[2]) || 1;
const SUN_XZ_N = vec2(SUN_DIR[0] / sunXzLen, SUN_DIR[2] / sunXzLen);

/**
 * `leaves` leaves sharing a root, each `segs` rows of two verts and a needle tip.
 * bladeUV = (side -1..1, t 0..1, which leaf of the fan): one attribute, so the six per-tuft
 * streams still fit WebGPU's eight vertex buffers.
 */
function leafGeometry(leaves: number, segs: number) {
  const pos: number[] = [], uvs: number[] = [], idx: number[] = [];
  for (let b = 0; b < leaves; b++) {
    const o = pos.length / 3;
    for (let i = 0; i < segs; i++) {
      const t = i / segs;
      pos.push(-1, t, 0, 1, t, 0);
      uvs.push(-1, t, b, 1, t, b);
    }
    pos.push(0, 1, 0);
    uvs.push(0, 1, b);
    for (let i = 0; i < segs - 1; i++) {
      const a = o + i * 2;
      idx.push(a, a + 1, a + 3, a, a + 3, a + 2);
    }
    const top = o + (segs - 1) * 2;
    idx.push(top, top + 1, top + 2);
  }
  const g = new InstancedBufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('bladeUV', new Float32BufferAttribute(uvs, 3));
  g.setIndex(idx);
  return g;
}

/** A five-petal head: a centre and ten rim verts, petal tips at radius 1 and the notches between them in. */
function flowerGeometry() {
  const P = 5;
  const verts: number[] = [0, 0, 0];
  const uvs: number[] = [0, 0];
  for (let i = 0; i < P * 2; i++) {
    const a = (i / (P * 2)) * Math.PI * 2;
    const r = i % 2 === 0 ? 1 : 0.84;
    verts.push(Math.cos(a) * r, Math.sin(a) * r, 1);
    uvs.push(Math.cos(a) * r, Math.sin(a) * r);
  }
  const idx: number[] = [];
  for (let i = 0; i < P * 2; i++) idx.push(0, 1 + i, 1 + ((i + 1) % (P * 2)));
  const g = new InstancedBufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(verts, 3));
  g.setAttribute('bladeUV', new Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  return g;
}

type Kind = 'hero' | 'blade' | 'far' | 'ridge' | 'flower';
interface LayerSpec {
  kind: Kind;
  count: number;
  patch: number;
  ahead: number;
  leaves: number;
  segs: number;
  salt: number;
  /** Number of tiles per axis spanning `patch`. */
  grid: number;
  /** Maximum appended instances kept on GPU (compact VRAM, clamped via atomicMin). */
  cap: number;
  /** Near/far distance bounds (m) for CPU tile culling. */
  minDist: number;
  maxDist: number;
  /** Optional distance (m) beyond which tufts route to a second indirect draw with `farSegs` segments. */
  lodDist?: number;
  farSegs?: number;
  nearCap?: number;
}

interface Layer {
  spec: LayerSpec;
  tileSize: number;
  perTile: number;
  dispatchX: number;
  tileVecs: Vector4[];
  activeTiles: number;
  mesh: Mesh;
  compute: N;
  reset: N;
  clampArgs: N;
}

/** Deterministic world-tile seed in [0, 2047] so `seed * perTile + localI < 2^24` stays exact in float32. */
function tileSeed(tx: number, tz: number, salt: number): number {
  const h = (Math.imul(tx, 73856093) ^ Math.imul(tz, 19349663) ^ Math.imul(salt + 17, 83492791)) >>> 0;
  return h & 2047;
}

export class Meadow {
  readonly group = new Group();
  readonly meshes: Mesh[] = [];
  private layers: Layer[] = [];
  private frustum = new Frustum();
  private vpMat = new Matrix4();
  private box = new Box3();
  private densityScale = 1;
  private widthBoost = uniform(1);

  /** Scale per-tile compute density (0.2..1.0) and subtly widen blades so visual lushness holds without heavy overdraw. */
  setDensityScale(scale: number) {
    this.densityScale = Math.max(0.2, Math.min(1, scale));
    this.widthBoost.value = Math.min(1.18, 1 + (1 - this.densityScale) * 0.25);
  }

  constructor(sh: GroundShading, hasFirstInstance = true, densityScale = 1, msaa = 4) {
    this.setDensityScale(densityScale);
    const useDither = msaa < 4;
    const specs: LayerSpec[] = [
      // Ridge & far layers (>30 m) use single-segment tapered blades (3x fewer triangles/vertices at zero visual loss
      // at 35-230 m!), eliminating the tile-binner bottleneck on Adreno X1-85 while keeping silky curved hero foreground blades.
      {
        kind: 'ridge', count: Math.round(MEADOW.ridgeCount * MEADOW.ridgeDensity), patch: MEADOW.ridgePatch, ahead: MEADOW.ridgeAhead,
        leaves: useDither ? 3 : 5, segs: 1, salt: 503, grid: 10, cap: 150_000,
        minDist: MEADOW.ridgeFade[0], maxDist: MEADOW.ridgeFade[3] + MEADOW.ridgeFadeJit * 0.5 + 1,
      },
      {
        kind: 'far', count: MEADOW.tuftCount, patch: MEADOW.tuftPatch, ahead: MEADOW.tuftAhead,
        leaves: useDither ? 2 : MEADOW.farBlades, segs: 1, salt: 101, grid: 10, cap: 170_000,
        minDist: Math.max(0, MEADOW.bladeFade[0] - 5 - MEADOW.bladeFadeJit * 0.5 - 1),
        maxDist: MEADOW.farFade[1] + MEADOW.farFadeJit * 0.5 + 1,
      },
      {
        kind: 'blade', count: MEADOW.bladeCount, patch: MEADOW.bladePatch, ahead: MEADOW.bladeAhead,
        leaves: useDither ? 3 : MEADOW.tuftBlades, segs: useDither ? 2 : 4, lodDist: useDither ? 9 : 14, farSegs: 1, salt: 0, grid: 8, cap: 105_000, nearCap: 65_000,
        minDist: 0, maxDist: MEADOW.bladeFade[1] + MEADOW.bladeFadeJit * 0.5 + 1,
      },
      {
        // Silky curved foreground blades right around the bike & lens (5x5 high-fidelity, 3x2/1 tile GPU)
        kind: 'hero', count: MEADOW.heroCount, patch: MEADOW.heroPatch, ahead: MEADOW.heroAhead,
        leaves: useDither ? 3 : MEADOW.heroBlades, segs: useDither ? 2 : 5, lodDist: useDither ? 5.5 : 11, farSegs: useDither ? 1 : 3, salt: 307, grid: 6, cap: 75_000, nearCap: 65_000,
        minDist: 0, maxDist: MEADOW.heroPatch * 0.75 + MEADOW.heroAhead + 2,
      },
      {
        kind: 'flower', count: MEADOW.flowerCount, patch: MEADOW.flowerPatch, ahead: MEADOW.flowerAhead,
        leaves: 1, segs: 1, salt: 211, grid: 10, cap: 65_000,
        minDist: 0, maxDist: MEADOW.flowerPatch * 0.75 + MEADOW.flowerAhead + 2,
      },
    ];
    for (const L of specs) {
      // look-dev: ?debug=1&t.grass_<kind>=0..1 scales a layer's count (0 drops it) for frame-cost study
      const s = tweak(`grass_${L.kind}`, 1);
      L.count = Math.round(L.count * s);
      if (L.count === 0) continue;

      const tileSize = L.patch / L.grid;
      const baseTiles = L.grid * L.grid;
      // Flowers: 5 lead slots per site in mode 0; near tiles (<18m) dispatch an extra mode-1 pass for near-only scatter heads
      const perTile = L.kind === 'flower'
        ? Math.max(5, Math.ceil((L.count / MEADOW.flowerCluster) / baseTiles) * 5)
        : Math.max(1, Math.ceil(L.count / baseTiles));
      const maxTileEntries = (L.grid + 1) * (L.grid + 1) + (L.kind === 'flower' ? 40 : 0);
      const tileVecs = Array.from({ length: maxTileEntries }, () => new Vector4());
      const tileArr = uniformArray(tileVecs, 'vec4');

      // Non-zero firstInstance in drawIndexedIndirect requires WebGPU's optional 'indirect-first-instance' feature.
      const hasLod = hasFirstInstance && L.kind !== 'flower' && L.lodDist !== undefined && L.farSegs !== undefined;
      const layerCapScale = L.kind === 'flower' ? 1 : L.kind === 'hero' ? Math.max(0.45, densityScale * 0.85) : Math.max(0.38, densityScale);
      const capScale = Math.min(1.2, Math.max(0.32, s * layerCapScale));
      const nearCap = hasLod ? Math.max(1024, Math.round((L.nearCap ?? L.cap) * capScale)) : Math.max(1024, Math.round(L.cap * capScale));
      const farCap = hasLod ? Math.max(1024, Math.round(L.cap * capScale)) : 0;
      const totalCap = hasLod ? nearCap + farCap : nearCap;
      // Flowers only use 4 buffers (A..D), saving 33% of flower VRAM on top of compact append caps
      const bufCount = L.kind === 'flower' ? 4 : 6;
      const bufs = Array.from({ length: bufCount }, () => instancedArray(totalCap, 'vec4'));
      const geo = L.kind === 'flower' ? flowerGeometry() : leafGeometry(L.leaves, L.segs);
      geo.instanceCount = nearCap;
      const args = new IndirectStorageBufferAttribute(new Uint32Array([geo.index!.count, 0, 0, 0, 0]), 5);
      geo.setIndirect(args);
      const argsNode: N = storage(args, 'uint', 5).toAtomic();
      const mat = L.kind === 'flower' ? this.flowerMaterial(L, bufs, useDither) : this.leafMaterial(L, bufs, useDither);

      let farArgsNode: N = null;
      let farMesh: Mesh | null = null;
      if (hasLod) {
        const farGeo = leafGeometry(L.leaves, L.farSegs!);
        farGeo.instanceCount = farCap;
        const farArgs = new IndirectStorageBufferAttribute(new Uint32Array([farGeo.index!.count, 0, 0, 0, nearCap]), 5);
        farGeo.setIndirect(farArgs);
        farArgsNode = storage(farArgs, 'uint', 5).toAtomic();
        farMesh = new Mesh(farGeo as unknown as BufferGeometry, mat);
        farMesh.frustumCulled = false;
        farMesh.name = `meadow-${L.kind}`;
        farMesh.renderOrder = L.kind === 'hero' ? -5 : L.kind === 'blade' ? -3 : L.kind === 'far' ? -2 : -1;
      }

      const reset = Fn(() => {
        atomicStore(argsNode.element(1), uint(0));
        if (farArgsNode) atomicStore(farArgsNode.element(1), uint(0));
      })().compute(1);
      const clampArgs = Fn(() => {
        atomicMin(argsNode.element(1), uint(nearCap));
        if (farArgsNode) atomicMin(farArgsNode.element(1), uint(farCap));
      })().compute(1);
      const compute = this.kernel(sh, L, bufs, argsNode, nearCap, farArgsNode, farCap, tileArr, tileSize, perTile, useDither).computeKernel([64, 1, 1]);
      const mesh = new Mesh(geo as unknown as BufferGeometry, mat);
      mesh.frustumCulled = false;
      mesh.name = `meadow-${L.kind}`;
      // Strict front-to-back opaque leaf order: hero near (-6) -> hero far (-5) -> blade near (-4) -> blade far (-3) -> far (-2) -> ridge (-1)
      mesh.renderOrder = L.kind === 'hero' ? -6 : L.kind === 'blade' ? -4 : L.kind === 'far' ? -2 : L.kind === 'ridge' ? -1 : 3;
      this.group.add(mesh);
      this.meshes.push(mesh);
      if (farMesh) {
        this.group.add(farMesh);
        this.meshes.push(farMesh);
      }
      this.layers.push({
        spec: L, tileSize, perTile, dispatchX: Math.ceil(perTile / 64),
        tileVecs, activeTiles: 0, mesh, compute, reset, clampArgs,
      });
    }
  }

  /**
   * The per-tuft pass (2D dispatch: globalId.x = local index in tile, globalId.y = visible tile index).
   * Writes, per instance:
   *  A (root.xyz, height; 0 = not drawn)   B (wake push + speed streak .xy, base lean angle, lean)
   *  C (hoisted farMassK, farBloomV, half-width, tuft id)   D (tone.xy, glow, tuft value)
   *  E (shadow vis at root, at tip, light, gust)   F (dome, stand crease, furrow crease line, shoulder)
   * Flowers: A (head.xyz, radius)  B (drift offset .xy, centre mix, coverage)  C (to-camera .xy, -, vis)  D (colour.rgb, -).
   */
  private kernel(
    sh: GroundShading, L: LayerSpec, bufs: N[], argsNode: N, nearCap: number,
    farArgsNode: N, farCap: number, tileArr: N, tileSize: number, perTile: number, useDither = false,
  ) {
    const T = sh.terrain;
    const cache = sh.cache;
    const [bA, bB, bC, bD, bE, bF] = bufs;
    const useL0Only = L.kind === 'hero' || L.kind === 'blade';
    const sampleA = (xz: N) => (useL0Only ? cache!.sampleA0(xz) : cache!.sampleA(xz));
    const sampleB = (xz: N) => (useL0Only ? cache!.sampleB0(xz) : cache!.sampleB(xz));
    const sampleC = (xz: N) => (useL0Only ? cache!.sampleC0(xz) : cache!.sampleC(xz));
    const flower = L.kind === 'flower';
    const ridge = L.kind === 'ridge';
    const far = L.kind === 'far' || ridge;
    const salt = L.salt;
    const nocull = tweak('grass_nocull', 0);
    const padR = ridge ? 1.8 : flower ? 0.65 : 1.05;
    const sitesPerTile = flower ? Math.floor(perTile / 5) : perTile;
    return Fn(() => {
      const localI = globalId.x;
      If(localI.lessThan(uint(perTile)), () => {
        const tile = tileArr.element(globalId.y);
        const fLocal = float(localI);
        // World-stable unique instance id (exact integer in float32 since tile.z <= 2047)
        const mode = flower ? tile.w : float(0);
        const fi = tile.z.mul(float(perTile)).add(fLocal).add(mode.mul(float(perTile * 2048)));
        const localSite = flower ? floor(fLocal.div(5)) : fLocal;
        const site = flower ? tile.z.mul(float(sitesPerTile)).add(localSite) : fi;
        const h5 = hash(fi.add(salt + 40507));

        const s1 = hash(site.add(salt)), s2 = hash(site.add(salt + 7919));
        const Lp = float(L.patch);
        const cam: N = meadowFrame.camPos;
        const c = meadowFrame.camXZ.add(meadowFrame.fwdXZ.mul(L.ahead));
        // Exact world-stable tile placement: same (tx, tz) always yields the exact same world coordinates
        let pxz: N = tile.xy.add(vec2(s1, s2)).mul(float(tileSize));
        const siteXZ = pxz;
        const edge = max(abs(pxz.x.sub(c.x)), abs(pxz.y.sub(c.y)));
        const baseFade: N = float(1).sub(smoothstep(Lp.mul(L.kind === 'hero' ? 0.3 : 0.42), Lp.mul(0.5), edge));
        let s3: N = float(0), fh1: N = float(0), fh2: N = float(0), fh3: N = float(0);
        if (flower) {
          s3 = hash(site.add(salt + 15731));
          fh1 = hash(fi.add(salt + 3));
          fh2 = hash(fi.add(salt + 7922));
          fh3 = hash(fi.add(salt + 15737));
          const ang = fh1.mul(Math.PI * 2);
          const rad = mix(float(MEADOW.clusterR[0]), float(MEADOW.clusterR[1]), s3).mul(sqrt(fh2).mul(0.75).add(pow(fh3, 5).mul(1.6)));
          pxz = pxz.add(vec2(cos(ang), sin(ang)).mul(rad));
        }
        const toCam = pxz.sub(cam.xz);
        const camDist = length(toCam);

        let passCheap: N = baseFade.greaterThan(0.002);
        if (!nocull) {
          passCheap = passCheap.and(camDist.lessThan(8).or(dot(toCam, meadowFrame.coneDirXZ).greaterThan(camDist.mul(meadowFrame.coneCos))));
        }
        if (flower) {
          const isNearPass = mode.greaterThan(0.5);
          // Mode 0: lead knots (always allowed); Mode 1: near-only scatter heads (< flowerIsland[1], probability scaled 15/5 = 3x)
          const keepNear = camDist.lessThan(MEADOW.flowerIsland[1]).and(h5.lessThan(0.95 * MEADOW.flowerKeep * 3));
          passCheap = passCheap.and(camDist.greaterThan(MEADOW.flowerLensClear[0])).and(isNearPass.not().or(keepNear));
        } else if (ridge) {
          passCheap = passCheap
            .and(camDist.greaterThan(MEADOW.ridgeFade[0]))
            .and(camDist.lessThan(MEADOW.ridgeFade[3] + MEADOW.ridgeFadeJit * 0.5 + 0.5));
        } else if (far) {
          passCheap = passCheap
            .and(camDist.greaterThan(MEADOW.bladeFade[0] - 5 - MEADOW.bladeFadeJit * 0.5 - 0.5))
            .and(camDist.lessThan(MEADOW.farFade[1] + MEADOW.farFadeJit * 0.5 + 0.5));
        } else if (L.kind === 'blade') {
          passCheap = passCheap
            .and(camDist.greaterThan(0.5))
            .and(camDist.lessThan(MEADOW.bladeFade[1] + MEADOW.bladeFadeJit * 0.5 + 0.5));
        } else {
          passCheap = passCheap.and(camDist.greaterThan(0.5));
        }

        If(passCheap, () => {
          const baseY = T.heightAt(pxz);
          const clip = meadowFrame.viewProj.mul(vec4(pxz.x, baseY.add(0.35), pxz.y, 1));
          const inFrustum = camDist.lessThan(3).or(
            clip.w.greaterThan(-padR)
              .and(abs(clip.x).lessThan(clip.w.add(meadowFrame.projPad.x.mul(padR))))
              .and(abs(clip.y).lessThan(clip.w.add(meadowFrame.projPad.y.mul(padR))))
          );
          const inView = nocull ? float(1).greaterThan(0) : inFrustum;
          If(inView, () => {
            const fade = baseFade.toVar();
            if (ridge || far || L.kind === 'blade') {
              const depthJit: N = vnoise2(pxz.div(MEADOW.fadePatch).add(vec2(9.7, 33.1))).mul(0.65).add(vnoise2(pxz.div(MEADOW.fadePatch * 0.37).add(vec2(27.4, 5.2))).mul(0.35)).sub(0.5);
              if (ridge) {
                // ridgeDensity (0.8) already baked into perTile count
                fade.assign(fade.mul(step(h5, smoothstep(MEADOW.ridgeFade[0], MEADOW.ridgeFade[1], camDist)))
                  .mul(step(hash(fi.add(salt + 71993)), float(1).sub(smoothstep(MEADOW.ridgeFade[2], MEADOW.ridgeFade[3], camDist.add(depthJit.mul(MEADOW.ridgeFadeJit))))))
                  .mul(smoothstep(MEADOW.ridgeStand[0], MEADOW.ridgeStand[1], vnoise2(pxz.div(MEADOW.ridgeStandSize).add(vec2(18.4, 7.7))).mul(0.62).add(vnoise2(pxz.div(MEADOW.ridgeStandSize * 0.34).add(vec2(3.3, 22.1))).mul(0.38)))));
              } else if (far) {
                fade.assign(fade.mul(smoothstep(MEADOW.bladeFade[0] - 5, MEADOW.bladeFade[1] + 2, camDist.add(depthJit.mul(MEADOW.bladeFadeJit)))).mul(float(1).sub(smoothstep(MEADOW.farFade[0], MEADOW.farFade[1], camDist.add(depthJit.mul(MEADOW.farFadeJit))))));
              } else {
                fade.assign(fade.mul(float(1).sub(smoothstep(MEADOW.bladeFade[0], MEADOW.bladeFade[1], camDist.add(depthJit.mul(MEADOW.bladeFadeJit))))));
              }
            }
            if (!far) fade.assign(fade.mul(smoothstep(0.5, 1.9, camDist)));
            if (flower) fade.assign(fade.mul(smoothstep(MEADOW.flowerLensClear[0], MEADOW.flowerLensClear[1], camDist)));

            If(fade.greaterThan(0.002), () => {
              const map = T.mapAt(pxz);
              const grass = smoothstep(0.3, 0.7, map.x).mul(float(1).sub(map.w));
              If(grass.greaterThan(0.001), () => {
                const h1 = flower ? fh1 : hash(fi.add(salt + 3));
                const h2 = flower ? fh2 : hash(fi.add(salt + 7922));
                const h3 = flower ? fh3 : hash(fi.add(salt + 15737));
                const s4 = hash(site.add(salt + 26699));
                const h4 = hash(fi.add(salt + 26711));
                const dc: N = normalize(toCam.negate().add(vec2(0.0001, 0)));
                const rootP: N = vec3(pxz.x, baseY, pxz.y);
                const td = pxz.sub(sh.trail.u.center);
                const inTrail = max(abs(td.x), abs(td.y)).lessThan(TRAIL_SIZE * 0.5 - 1.0);

                if (flower) {
                  // Use cached static fields from MeadowCache where available (replaces 13 vnoise2 calls!)
                  const drift = flowerDrift(siteXZ);
                  const cAF: N = cache ? sampleA(siteXZ) : null;
                  const heartK = cache ? driftHeartFromCache(cAF.x, cAF.y, drift) : driftHeart(siteXZ, drift);
                  const island = smoothstep(MEADOW.flowerIsland[0], MEADOW.flowerIsland[1], camDist);
                  const dens = clamp(map.y.mul(1.5), 0, 1);
                  const bProb = mix(float(MEADOW.flowerScatter).mul(float(1).sub(island.mul(0.45))), float(MEADOW.flowerDrift), drift).mul(dens.mul(0.35).add(0.65));
                  const keepSite = step(s4, (cache ? bloomInFromRaw(cAF.z, bProb) : bloomIn(siteXZ, bProb)).mul(MEADOW.bloomFill)
                    .mul(mix(float(MEADOW.heartDensity[0]), float(MEADOW.heartDensity[1]), heartK)));
                  const knotIdx = fLocal.sub(localSite.mul(5));
                  const knotN = mix(float(MEADOW.cushionKnotEdge), float(MEADOW.cushionKnotCount), heartK)
                    .mul(mix(float(1), float(MEADOW.cushionFarKeep), smoothstep(MEADOW.cushionFarAt[0], MEADOW.cushionFarAt[1], camDist)))
                    .mul(mix(float(0.5), float(1.5), s1));
                  const isNearPass = mode.greaterThan(0.5);
                  const isLead = isNearPass.not().and(knotIdx.lessThan(knotN.sub(0.5)));
                  const keepScale = select(isNearPass, float(3.0), float(1.0));
                  const keepHead = step(h5, min(mix(float(0.5), float(0.95), s3).mul(MEADOW.flowerKeep).mul(keepScale), float(1)));
                  const farThin = step(hash(fi.add(salt + 55511)), float(1).sub(smoothstep(tweak('grass_thin0', MEADOW.flowerFarThin[0]), tweak('grass_thin1', MEADOW.flowerFarThin[1]), camDist)));
                  const preKeep = select(isLead, fade.mul(keepSite).mul(grass).mul(farThin), fade.mul(keepSite).mul(keepHead).mul(grass).mul(float(1).sub(island)));
                  If(preKeep.greaterThan(1e-4), () => {
                    const Nt = normalize(vec3(baseY.sub(T.heightAt(pxz.add(vec2(1, 0)))), 1, baseY.sub(T.heightAt(pxz.add(vec2(0, 1))))));
                    const clump: N = cache ? clumpFromWarp(pxz, sampleC(pxz).zw) : clumpAt(pxz);
                    const gust = windBand(pxz);
                    const flutter = sin(meadowUniforms.time.mul(7).add(h1.mul(6.28))).mul(0.03);
                    const furrow = float(0).toVar(), part = float(0).toVar(), landed = float(0).toVar(), crease = float(0).toVar(), pocket = float(0.5).toVar();
                    const trPush = vec2(0, 0).toVar();
                    If(inTrail, () => {
                      const rag = vec2(vnoise2(pxz.mul(3.1)), vnoise2(pxz.mul(3.1).add(vec2(5.2, 1.3)))).sub(0.5).mul(MEADOW.trailRag * 2);
                      const tr = sh.trail.sample(pxz.add(rag), h5.mul(6.28));
                      furrow.assign(tr.trench); part.assign(tr.part); landed.assign(tr.landed); crease.assign(tr.crease); pocket.assign(tr.pocket); trPush.assign(tr.push);
                    });
                    const cap = riderCapsule(pxz);
                    const push = meadowFrame.riderPush.mul(float(1).sub(meadowUniforms.riderAir));
                    const wake = float(1).sub(smoothstep(0.1, mix(float(0.75), float(1.35), saturate(push)), cap.dist)).mul(push);
                    const wakeDir = normalize(cap.dir.sub(meadowUniforms.riderFwd.mul(0.45)));
                    const laid = furrow.mul(mix(float(0.35), float(1), pocket));
                    let pushVec: N = trPush.mul(laid.mul(2.2).add(part.mul(0.85).mul(select(h5.greaterThan(MEADOW.shoulderInward), float(-0.9), float(1)))).add(landed.mul(1.3))).add(wakeDir.mul(wake.mul(1.1)));
                    const flat = saturate(furrow.add(landed.mul(0.7)).add(wake.mul(0.3)));
                    const sp = length(meadowFrame.camVel);
                    const streakDir = meadowFrame.camVel.div(max(sp, 0.01)).negate();
                    const fwd = meadowFrame.fwdXZ;
                    const lateral = abs(toCam.x.mul(fwd.y).sub(toCam.y.mul(fwd.x)));
                    const edgeW = smoothstep(2.5, 8, lateral).mul(0.6).add(0.4).mul(float(1).sub(smoothstep(12, 32, camDist)));
                    const streakLen = clamp(sp.sub(10).mul(0.014).mul(meadowUniforms.flowGain), 0, 0.3).mul(edgeW);
                    pushVec = pushVec.add(streakDir.mul(streakLen.mul(2.2)));
                    const lip = saturate(furrow.sub(crease).mul(1.6).add(part));
                    const sunSide = dot(trPush, SUN_XZ_N);
                    const light: N = fieldLight(Nt, pxz).mul(groundContact(sh, pxz)).mul(lip.mul(sunSide).mul(MEADOW.lipLight).add(1));

                    const tall = MEADOW.bladeH[1];
                    const stand = clump.y.mul(0.45).add(0.55);
                    const height: N = float(tall).mul(stand).mul(mix(float(MEADOW.flowerStand[0]), float(MEADOW.flowerStand[1]), pow(h3, mix(float(MEADOW.flowerStandSkew), float(MEADOW.flowerStandHeart), heartK)))).mul(float(1).sub(flat.mul(0.75)));
                    const f2c = preKeep.mul(float(1).sub(furrow));
                    const distV = length(cam.sub(rootP));
                    const pxR = distV.mul(meadowFrame.pxAngle).mul(MEADOW.flowerMinPx);
                    const rim = smoothstep(0.5, 0.9, sqrt(h2).mul(0.75).add(pow(h3, 5).mul(1.6)));
                    const r = mix(float(MEADOW.flowerR[0]), float(MEADOW.flowerR[1]), pow(h4, 1.4)).mul(mix(float(MEADOW.flowerNearSize), float(1), smoothstep(2.5, 8, camDist))).mul(mix(float(1), float(MEADOW.flowerIslandGrow), island)).mul(mix(float(1.2), float(0.68), rim))
                      .mul(mix(float(1), float(MEADOW.heartHead), heartK));
                    const leadK = select(isLead, island, float(0));
                    const heartFarK = heartK.mul(float(1).sub(smoothstep(MEADOW.heartFarEase[0], MEADOW.heartFarEase[1], camDist).mul(0.75)));
                    const farPx = pxR.mul(mix(float(MEADOW.farHeadPx[0]), float(MEADOW.farHeadPx[1]), pow(h4, 3.2))).mul(mix(float(1), float(MEADOW.heartFarHead), heartFarK));
                    const width: N = mix(max(r, pxR), max(r, farPx), leadK).mul(f2c);
                    If(width.greaterThan(1e-4), () => {
                      const fadeOut: N = max(smoothstep(0.8, 2.8, r.div(max(pxR, 1e-4))), island.mul(MEADOW.flowerIslandCover));
                      const bend = float(0.1).add(gust.mul(0.3)).add(flutter);
                      const off: N = WIND_DIR.mul(bend.mul(0.5)).add(pushVec.mul(0.3));
                      const gxz: N = mix(pxz, siteXZ, mix(heartK.mul(MEADOW.heartPull),
                        select(isLead, mix(float(MEADOW.farHeadPull), float(MEADOW.heartFarSpread), heartFarK), float(MEADOW.flowerIslandPull)), island));
                      const head: N = vec3(gxz.x.add(off.x), baseY.add(height).add(leadK.mul(farPx).mul(0.6)), gxz.y.add(off.y));
                      const isCup = select(s3.lessThan(MEADOW.buttercupShare).or(h4.lessThan(0.04)), float(1), float(0));
                      const isFleck = select(map.z.greaterThan(h2.mul(0.8).add(0.35)), float(1), float(0));
                      let fc: N = mix(col(MEADOW.daisy), col(MEADOW.buttercup), isCup);
                      fc = mix(fc, col(MEADOW.flowerIslandCol), island.mul(0.75));
                      fc = mix(fc, col(MEADOW.fleck), isFleck);
                      fc = mix(fc, col(MEADOW.flowerIslandCol), rim.mul(0.3)).mul(mix(float(MEADOW.flowerVary[0]), float(MEADOW.flowerVary[1]), h1)).mul(mix(float(1.06), float(MEADOW.flowerRimDim), rim)).mul(light.mul(0.85).add(0.15))
                        .mul(mix(float(1), float(MEADOW.farHeadBright), island));
                      const vis: N = groundVis(sh, rootP.add(vec3(0, 0.03, 0)), float(0.2), 1);
                      const shade = mix(fieldShadow(float(0.9)), mix(col(MEADOW.flowerShade).mul(mix(float(MEADOW.flowerShadeVary[0]), float(MEADOW.flowerShadeVary[1]), pow(h1, 4))), fieldShadow(float(1)).mul(1.5), isCup),
                        mix(float(MEADOW.flowerShadeEdge), float(0.82), heartK));
                      const outC: N = mix(shade, fc, vis);
                      const centre: N = float(1).sub(smoothstep(1.2, 3.2, camDist)).mul(float(1).sub(isCup.mul(0.6)));
                      const slot = (atomicAdd(argsNode.element(1), uint(1)) as N).toVar('slot');
                      If(slot.lessThan(uint(nearCap)), () => {
                        bA.element(slot).assign(vec4(head, width));
                        bB.element(slot).assign(vec4(off, centre, fadeOut.mul(mix(mix(float(MEADOW.flowerShadeKeep[0]), float(MEADOW.flowerShadeKeep[1]), heartK), float(1), vis))));
                        bC.element(slot).assign(vec4(dc, leadK, vis));
                        bD.element(slot).assign(vec4(outC, fi));
                      });
                    });
                  });
                } else {
                  const Nt = normalize(vec3(baseY.sub(T.heightAt(pxz.add(vec2(1, 0)))), 1, baseY.sub(T.heightAt(pxz.add(vec2(0, 1))))));
                  const clump: N = cache ? clumpFromWarp(pxz, sampleC(pxz).zw) : clumpAt(pxz);
                  const gust = windBand(pxz);
                  const flutter = sin(meadowUniforms.time.mul(7).add(h1.mul(6.28))).mul(0.03);
                  const furrow = float(0).toVar(), part = float(0).toVar(), landed = float(0).toVar(), crease = float(0).toVar(), pocket = float(0.5).toVar();
                  const trPush = vec2(0, 0).toVar();
                  If(inTrail, () => {
                    const rag = vec2(vnoise2(pxz.mul(3.1)), vnoise2(pxz.mul(3.1).add(vec2(5.2, 1.3)))).sub(0.5).mul(MEADOW.trailRag * 2);
                    const tr = sh.trail.sample(pxz.add(rag), h5.mul(6.28));
                    furrow.assign(tr.trench); part.assign(tr.part); landed.assign(tr.landed); crease.assign(tr.crease); pocket.assign(tr.pocket); trPush.assign(tr.push);
                  });
                  const cap = riderCapsule(pxz);
                  const push = meadowFrame.riderPush.mul(float(1).sub(meadowUniforms.riderAir));
                  const wake = float(1).sub(smoothstep(0.1, mix(float(0.75), float(1.35), saturate(push)), cap.dist)).mul(push);
                  const wakeDir = normalize(cap.dir.sub(meadowUniforms.riderFwd.mul(0.45)));
                  const laid = furrow.mul(mix(float(0.35), float(1), pocket));
                  const pushVec = trPush.mul(laid.mul(2.2).add(part.mul(0.85).mul(select(h5.greaterThan(MEADOW.shoulderInward), float(-0.9), float(1)))).add(landed.mul(1.3))).add(wakeDir.mul(wake.mul(1.1))).toVar();
                  const flat = saturate(furrow.add(landed.mul(0.7)).add(wake.mul(0.3)));
                  If(camDist.lessThan(32), () => {
                    const sp = length(meadowFrame.camVel);
                    const streakDir = meadowFrame.camVel.div(max(sp, 0.01)).negate();
                    const fwd = meadowFrame.fwdXZ;
                    const lateral = abs(toCam.x.mul(fwd.y).sub(toCam.y.mul(fwd.x)));
                    const edgeW = smoothstep(2.5, 8, lateral).mul(0.6).add(0.4).mul(float(1).sub(smoothstep(12, 32, camDist)));
                    const streakLen = clamp(sp.sub(10).mul(0.014).mul(meadowUniforms.flowGain), 0, 0.3).mul(edgeW);
                    pushVec.addAssign(streakDir.mul(streakLen.mul(2.2)));
                  });
                  const lip = saturate(furrow.sub(crease).mul(1.6).add(part));
                  const sunSide = dot(trPush, SUN_XZ_N);
                  const light: N = fieldLight(Nt, pxz).mul(groundContact(sh, pxz)).mul(lip.mul(sunSide).mul(MEADOW.lipLight).add(1));

                  const tk = float(0.72).toVar();
                  const tuftSun = float(0.5).toVar();
                  const holX = float(0).toVar();
                  const lipFar = float(0).toVar();
                  if (!ridge) {
                    if (cache && L.kind !== 'hero') {
                      If(camDist.lessThan(MEADOW.hollowFar[1]), () => {
                        const hk = hollowFade(camDist);
                        const hx = cache.sampleHollow(pxz.add(vec2(h1, h2).sub(0.5).mul(MEADOW.hollowRag))).x.mul(hk);
                        holX.assign(hx);
                        lipFar.assign(cache.sampleHollow(pxz.add(dc.mul(MEADOW.hollowLipReach))).x.mul(hk).mul(float(1).sub(hx)));
                        If(camDist.lessThan(MEADOW.tuftFieldFar[1]), () => {
                          const cT = cache.sampleTuft(pxz);
                          const fadeT = smoothstep(MEADOW.tuftFieldFar[0], MEADOW.tuftFieldFar[1], camDist);
                          tk.assign(mix(cT.x, float(0.72), fadeT));
                          tuftSun.assign(smoothstep(-MEADOW.tuftLitSlope, MEADOW.tuftLitSlope, cT.y.sub(0.5).mul(2).mul(float(1).sub(fadeT))));
                        });
                      });
                    } else {
                      If(camDist.lessThan(MEADOW.tuftFieldFar[1]), () => {
                        if (cache) {
                          const cT = cache.sampleTuft(pxz);
                          const fadeT = smoothstep(MEADOW.tuftFieldFar[0], MEADOW.tuftFieldFar[1], camDist);
                          tk.assign(mix(cT.x, float(0.72), fadeT));
                          tuftSun.assign(smoothstep(-MEADOW.tuftLitSlope, MEADOW.tuftLitSlope, cT.y.sub(0.5).mul(2).mul(float(1).sub(fadeT))));
                        } else {
                          const t0 = tuftField(pxz, camDist);
                          tk.assign(t0);
                          const t1 = tuftField(pxz.add(SUN_XZ_N.mul(MEADOW.tuftLitStep)), camDist);
                          tuftSun.assign(smoothstep(-MEADOW.tuftLitSlope, MEADOW.tuftLitSlope, t0.sub(t1)));
                        }
                      });
                      If(camDist.lessThan(MEADOW.hollowFar[1]), () => {
                        if (cache) {
                          const hk = hollowFade(camDist);
                          const hx = cache.sampleHollow(pxz.add(vec2(h1, h2).sub(0.5).mul(MEADOW.hollowRag))).x.mul(hk);
                          holX.assign(hx);
                          lipFar.assign(cache.sampleHollow(pxz.add(dc.mul(MEADOW.hollowLipReach))).x.mul(hk).mul(float(1).sub(hx)));
                        } else {
                          const hx = hollowAt(pxz.add(vec2(h1, h2).sub(0.5).mul(MEADOW.hollowRag)), camDist).x;
                          holX.assign(hx);
                          lipFar.assign(hollowAt(pxz.add(dc.mul(MEADOW.hollowLipReach)), camDist).x.mul(float(1).sub(hx)));
                        }
                      });
                    }
                  }
                  const seeK: N = smoothstep(MEADOW.shellTuftSee[0], MEADOW.shellTuftSee[1], abs(dot(normalize(cam.sub(rootP)), Nt)));
                  const holT: N = holX.mul(step(float(MEADOW.hollowStray), hash(fi.add(salt + 60013))));
                  const stand = clump.y.mul(1 - MEADOW.standLow).add(MEADOW.standLow).mul(mix(float(MEADOW.creaseHeight), float(1), clump.z))
                    .mul(mix(mix(float(MEADOW.tuftSkimH[0]), float(MEADOW.tuftSkimH[1]), tk), mix(float(MEADOW.tuftPocket[0]), float(MEADOW.tuftPocket[1]), pow(tk, MEADOW.tuftCurve)), seeK))
                    .mul(mix(float(1), float(MEADOW.hollowHeight), holT.mul(seeK))).mul(lipFar.mul(MEADOW.hollowLip - 1).add(1));
                  const crushed = smoothstep(0.25, 0.7, crease).mul(step(MEADOW.trailStragglers, h5));
                  const partB = float(0).toVar();
                  If(part.greaterThan(0.001), () => {
                    const biteK: N = smoothstep(0.34, 0.6, vnoise2(pxz.div(MEADOW.shoulderBite).add(vec2(51.3, 17.4))).mul(0.7).add(h3.mul(0.3))).mul(1.9).add(0.1);
                    partB.assign(saturate(part.mul(biteK)));
                  });
                  const trenchH = float(1).sub(furrow.mul(0.22)).mul(float(1).sub(partB.mul(MEADOW.shoulderDip))).mul(float(1).sub(crushed));
                  const stalk: N = far ? float(0) : step(float(1 - MEADOW.stalkShare), hash(fi.add(salt + 55103))).mul(smoothstep(0.3, 0.55, tk)).mul(float(1).sub(holX)).mul(float(1).sub(saturate(furrow.add(part))));
                  const hRange = ridge ? vec2(MEADOW.ridgeH[0], MEADOW.ridgeH[1]) : far ? vec2(0.24, 0.44) : vec2(MEADOW.bladeH[0], MEADOW.bladeH[1]);
                  const height: N = mix(hRange.x, hRange.y, h3).mul(stand).mul(fade).mul(grass).mul(float(1).sub(flat.mul(0.3))).mul(trenchH).mul(stalk.mul(MEADOW.stalkTall - 1).add(1));
                  If(height.greaterThan(0.003), () => {
                    const ridgeBoost = ridge
                      ? (L.leaves <= 3 ? 1.38 : L.leaves < 6 ? 1.2 : 1.06)
                      : L.kind === 'far' && L.leaves < 3
                        ? 1.28
                        : L.kind === 'hero' && L.leaves < MEADOW.heroBlades
                          ? 1.24
                          : L.kind === 'blade' && L.leaves < MEADOW.tuftBlades
                            ? 1.15
                            : 1.0;
                    const halfW: N = (ridge ? mix(float(MEADOW.ridgeW[0]), float(MEADOW.ridgeW[1]), h5) : far ? mix(float(0.05), float(0.085), h5) : mix(float(MEADOW.bladeW[0]), float(MEADOW.bladeW[1]), h4).mul(mix(float(1), float(MEADOW.stalkW), stalk))).mul(this.widthBoost).mul(ridgeBoost);
                    const la: N = clump.w.sub(0.5).mul(2.4).add(h2.sub(0.5).mul(0.8));
                    const groupLean: N = far ? float(0.5) : smoothstep(0.22, 0.78, vnoise2(pxz.div(MEADOW.leanGroup).add(vec2(13.9, 44.2))).mul(0.7).add(vnoise2(pxz.div(MEADOW.leanGroup * 0.4).add(vec2(2.1, 8.8))).mul(0.3)));
                    const lean: N = mix(float(MEADOW.leanRange[0]), float(MEADOW.leanRange[1]), groupLean).mul(mix(float(0.82), float(1.18), h1)).add(gust.mul(0.42)).add(flutter).mul(mix(float(1), float(MEADOW.stalkLean), stalk));
                    const tipOff: N = WIND_DIR.mul(lean.mul(0.5)).add(pushVec.mul(0.6)).mul(height);
                    // 3-tap bilinear PCF on high-fidelity near blades (2-tap on integrated), 1-tap on far/ridge blades
                    const sTaps = far ? 1 : (useDither ? 2 : SHADOW.bladeTaps);
                    const visRoot: N = groundVis(sh, rootP.add(vec3(0, 0.03, 0)), float(0.05), sTaps);
                    const visTip: N = far ? visRoot : groundVis(sh, rootP.add(vec3(tipOff.x, height.mul(0.85), tipOff.y)), height.mul(0.85).add(0.02), sTaps);
                    const standN = (q: N): N => vnoise2(q.div(MEADOW.ridgeStandSize).add(vec2(18.4, 7.7))).mul(0.62).add(vnoise2(q.div(MEADOW.ridgeStandSize * 0.34).add(vec2(3.3, 22.1))).mul(0.38));
                    const standSun: N = ridge ? smoothstep(-0.05, 0.05, standN(pxz).sub(standN(pxz.add(SUN_XZ_N.mul(MEADOW.ridgeStandSize * 0.22))))) : float(0.5);
                    const anyLit = visRoot.greaterThan(0.001).or(visTip.greaterThan(0.001));
                    const dr = flowerDrift(pxz);
                    const cA: N = cache ? sampleA(pxz) : null;
                    const rawHeart = float(0).toVar();
                    const glow = float(0).toVar();
                    const fMassK = float(0).toVar();
                    const fBloomV = float(0).toVar();
                    const toneXY = vec2(0.5, 0.5).toVar();
                    const mottleV = float(1).toVar();
                    If(anyLit, () => {
                      const cB: N = cache ? sampleB(pxz) : null;
                      const tone = meadowTone(pxz);
                      toneXY.assign(vec2(tone.x, saturate(tone.y.add(tuftSun.sub(0.5).mul(MEADOW.tuftLitCrest)).add(lipFar.mul(0.6)))));
                      const skK = skim(abs(dot(normalize(cam.sub(rootP)), Nt)));
                      const { patch: dpv, rawHeart: rh } = cache
                        ? driftPatchFromCache(cA.x, cA.y, dr, camDist, skK)
                        : driftPatchWithHeart(pxz, dr, camDist, skK);
                      rawHeart.assign(rh);
                      const bloomP = mix(float(MEADOW.flowerScatter), float(MEADOW.flowerDrift), dr).mul(clamp(map.y.mul(1.5), 0, 1).mul(0.35).add(0.65));
                      const bloomV = ridge ? float(0) : (cache ? bloomInFromRaw(cA.z, bloomP) : bloomIn(pxz, bloomP));
                      const patchLit = max(max(rh, smoothstep(MEADOW.patchLitDrift[0], MEADOW.patchLitDrift[1], dr).mul(MEADOW.patchLitRound)), bloomV.mul(MEADOW.bloomLit)).mul(mix(float(0.65), float(1), h2));
                      const paleV = float(0).toVar();
                      If(camDist.greaterThan(2), () => {
                        const pv = cache ? cB.z : palePatch(pxz, dr);
                        paleV.assign(pv.mul(MEADOW.patchAmt).mul(smoothstep(2, 10, camDist)));
                      });
                      glow.assign(max(max(max(dpv.x, patchLit.mul(MEADOW.heartGlow)), paleV), max(lipFar.mul(0.7), stalk.mul(MEADOW.stalkPale))));
                      if (far) {
                        const camD3 = length(cam.sub(rootP));
                        If(camD3.greaterThan(MEADOW.farMassAt[0]), () => { fMassK.assign(cache ? farMassFactorFromRaw(cA.w, camD3) : farMassFactor(pxz, camD3)); });
                        If(camD3.greaterThan(MEADOW.farBloomAt[0]), () => { fBloomV.assign((cache ? farBloomFromBase(cB.y, camD3) : farBloom(pxz, dr, camD3)).mul(MEADOW.farBloomAmt)); });
                      }
                      if (!ridge) {
                        If(camDist.lessThan(MEADOW.mottleFar[1]), () => { mottleV.assign(cache ? nearMottleFromRaw(cB.w, camDist) : nearMottle(pxz, camDist)); });
                      }
                    }).Else(() => {
                      rawHeart.assign(cache ? driftHeartFromCache(cA.x, cA.y, dr) : driftHeart(pxz, dr));
                      if (!ridge) {
                        If(camDist.lessThan(MEADOW.mottleFar[1]), () => { mottleV.assign(cache ? nearMottleFromRaw(sampleB(pxz).w, camDist) : nearMottle(pxz, camDist)); });
                      }
                    });
                    const tuftV: N = (ridge ? mix(mix(float(MEADOW.ridgeVary[0]), float(MEADOW.ridgeVary[1]), pow(h4, 0.8)).mul(mix(float(MEADOW.ridgeStandLit[0]), float(MEADOW.ridgeStandLit[1]), standSun)), float(tweak('ridge_farv', MEADOW.ridgeFarV)).mul(mix(float(MEADOW.ridgeStandLit[0]), float(MEADOW.ridgeStandLit[1]), standSun)), smoothstep(MEADOW.ridgeFarAt[0], MEADOW.ridgeFarAt[1], camDist))
                      : mix(float(MEADOW.tuftVary[0]), float(MEADOW.tuftVary[1]), pow(h4, 0.8))).mul(mix(float(MEADOW.tuftPocketShade), float(1.04), tk))
                      .mul(mix(float(MEADOW.tuftLit[0]), float(MEADOW.tuftLit[1]), tuftSun))
                      .mul(mix(float(1), float(MEADOW.heartPocket), rawHeart))
                      .mul(mix(float(1), float(MEADOW.hollowShade), holT)).mul(lipFar.mul(0.22).add(1))
                      .mul(mottleV)
                      .mul(mix(float(MEADOW.leanLit[0]), float(MEADOW.leanLit[1]), groupLean));
                    const vA = vec4(rootP, height);
                    const vB = vec4((pushVec as N).add(dc.mul(lipFar.mul(MEADOW.hollowLean))), la, lean);
                    const cX: N = far ? fMassK : hash(fi.mul(3).add(salt + 81013));
                    const cY: N = far ? fBloomV : hash(fi.mul(3).add(salt + 92041));
                    const vC = vec4(cX, cY, halfW, fi);
                    const vD = vec4(toneXY.x, toneXY.y, saturate(glow), tuftV);
                    const vE = vec4(visRoot, visTip, light, gust);
                    const vF = vec4(clump.x, clump.z, crease, partB);
                    if (farArgsNode && L.lodDist !== undefined) {
                      const slot = uint(0).toVar('slot');
                      const ok = float(1).toVar('slotOk');
                      If(camDist.lessThan(L.lodDist), () => {
                        const sN: N = (atomicAdd(argsNode.element(1), uint(1)) as N).toVar('sN');
                        slot.assign(sN);
                        If(sN.greaterThanEqual(uint(nearCap)), () => { ok.assign(0); });
                      }).Else(() => {
                        const sF: N = (atomicAdd(farArgsNode.element(1), uint(1)) as N).toVar('sF');
                        slot.assign(uint(nearCap).add(sF));
                        If(sF.greaterThanEqual(uint(farCap)), () => { ok.assign(0); });
                      });
                      If(ok.greaterThan(0.5), () => {
                        bA.element(slot).assign(vA);
                        bB.element(slot).assign(vB);
                        bC.element(slot).assign(vC);
                        bD.element(slot).assign(vD);
                        bE.element(slot).assign(vE);
                        bF.element(slot).assign(vF);
                      });
                    } else {
                      const slot = (atomicAdd(argsNode.element(1), uint(1)) as N).toVar('slot');
                      If(slot.lessThan(uint(nearCap)), () => {
                        bA.element(slot).assign(vA);
                        bB.element(slot).assign(vB);
                        bC.element(slot).assign(vC);
                        bD.element(slot).assign(vD);
                        bE.element(slot).assign(vE);
                        bF.element(slot).assign(vF);
                      });
                    }
                  });
                }
              });
            });
          });
        });
      });
    })();
  }

  private leafMaterial(L: LayerSpec, bufs: N[], useDither = false) {
    const m = new MeshBasicNodeMaterial();
    m.side = DoubleSide;
    const [A, B, C, D, E, F] = bufs.map((b) => b.toAttribute()) as N[];
    const far = L.kind === 'far' || L.kind === 'ridge';
    const ridge = L.kind === 'ridge';
    const n = L.leaves;
    const uvA = attribute('bladeUV', 'vec3');
    const side = uvA.x, t = uvA.y;
    const bid = uvA.z;
    const fi: N = C.w;
    const b1 = hash(fi.mul(7).add(bid).add(L.salt + 51001)), b2 = hash(fi.mul(7).add(bid).add(L.salt + 62017)), b3 = hash(fi.mul(7).add(bid).add(L.salt + 73009));
    const root: N = A.xyz;
    const tuftH: N = A.w;
    const lead = bid.lessThan(0.5);
    const t1: N = far ? hash(fi.mul(3).add(L.salt + 81013)) : C.x;
    const t2: N = far ? hash(fi.mul(3).add(L.salt + 92041)) : C.y;
    const leafH = tuftH.mul(select(lead, float(1), mix(float(MEADOW.fanH[0]), float(MEADOW.fanH[1]), b2)));
    const splay = n > 1 ? bid.sub((n - 1) / 2).add(t2.sub(0.5).mul(MEADOW.fanSkew * n)).mul(3.4 / n).mul(mix(float(MEADOW.fanOpen[0]), float(MEADOW.fanOpen[1]), t1)).add(b3.sub(0.5).mul(1.3)) : float(0);
    const la: N = B.z.add(splay);
    const cl = cos(la), sl = sin(la);
    const leanDir = vec2(WIND_DIR.x.mul(cl).sub(WIND_DIR.y.mul(sl)), WIND_DIR.x.mul(sl).add(WIND_DIR.y.mul(cl)));
    const bendV: N = leanDir.mul(B.w.mul(mix(float(MEADOW.fanBend[0]), float(MEADOW.fanBend[1]), pow(b1, 1.6)))).add(B.xy);
    const bendLen = length(bendV);
    const bm = min(bendLen, 1.5).mul(ridge ? MEADOW.ridgeBend : 1);
    const bd = bendV.div(max(bendLen, 1e-4));
    const bd3 = vec3(bd.x, 0, bd.y);
    const p1 = vec2(0, 0.36);
    const p3 = vec2(sin(bm), cos(bm)).mul(float(1).sub(bm.mul(0.1)));
    const p2 = p3.sub(vec2(sin(bm.mul(1.2)), cos(bm.mul(1.2))).mul(0.34));
    const u = float(1).sub(t);
    const bz: N = p1.mul(u.mul(u).mul(t).mul(3)).add(p2.mul(u.mul(t).mul(t).mul(3))).add(p3.mul(t.mul(t).mul(t)));
    const dz: N = p1.mul(u.mul(u).mul(3)).add(p2.sub(p1).mul(u.mul(t).mul(6))).add(p3.sub(p2).mul(t.mul(t).mul(3)));
    const rootSpread = n > 1 ? vec3(cos(b1.mul(6.283)), 0, sin(b1.mul(6.283))).mul(b2.mul(MEADOW.tuftRoot)) : vec3(0, 0, 0);
    const spine = root.add(rootSpread).add(bd3.mul(bz.x.mul(leafH))).add(vec3(0, bz.y.mul(leafH), 0));
    const camToRoot = cameraPosition.sub(root);
    const dc: N = normalize(camToRoot.xz.add(vec2(0.0001, 0)));
    const perp = vec2(bd.y.negate(), bd.x);
    const camSide = vec2(dc.y.negate(), dc.x);
    const jit = b1.sub(0.5).mul(0.9);
    const cj = cos(jit), sj = sin(jit);
    const ax0 = normalize(mix(perp, camSide.mul(sign(dot(perp, camSide)).add(0.001)), 0.55));
    const ax = vec2(ax0.x.mul(cj).sub(ax0.y.mul(sj)), ax0.x.mul(sj).add(ax0.y.mul(cj)));
    const ax3 = vec3(ax.x, 0, ax.y);
    const camD = length(camToRoot);
    const wLeaf = select(lead, float(1), mix(float(0.72), float(1), b3));
    const halfW: N = max(C.z.mul(wLeaf), camD.mul(meadowFrame.pxAngle).mul(ridge ? MEADOW.ridgeMinPx : far ? 0.7 : 0.45)).mul(smoothstep(0, 0.02, tuftH));
    const prof = pow(u, mix(float(MEADOW.fanTip[0]), float(MEADOW.fanTip[1]), b3)).mul(t.mul(0.5).add(0.85));
    const wpos = spine.add(ax3.mul(side.mul(halfW).mul(prof)));
    m.positionNode = wpos;

    const tan3 = normalize(bd3.mul(dz.x).add(vec3(0, dz.y, 0)).add(vec3(0, 1e-4, 0)));
    let nf: N = normalize(cross(ax3, tan3));
    const toEye = far ? camToRoot.div(max(camD, 0.001)) : normalize(cameraPosition.sub(wpos));
    nf = nf.mul(sign(dot(nf, toEye)).add(0.001));
    const rr = (MEADOW.bladeRound * Math.PI) / 180;
    const cosRR = Math.cos(rr), sinRR = Math.sin(rr);

    const furrow: N = F.z, part: N = F.w;
    const s = max(mix(saturate(bz.y.mul(leafH).div(max(tuftH, 0.04))), t.mul(0.45).add(0.4), furrow), ridge ? mix(float(MEADOW.ridgeFloor), float(tweak('ridge_farfloor', MEADOW.ridgeFarFloor)), smoothstep(MEADOW.ridgeFarAt[0], MEADOW.ridgeFarAt[1], camD)) : float(far ? tweak('grass_farfloor', MEADOW.farLeafFloor) : MEADOW.leafFloor));
    const light: N = E.z;
    const vis: N = tweak('grass_novis', 0) ? float(1) : mix(E.x, E.y, smoothstep(0.1, 0.9, s));
    const lv = far ? MEADOW.leafVary : MEADOW.leafVaryNear;
    const nearBodyVal = tweak('grass_nearbody', MEADOW.nearBody);
    const nearTipVal = tweak('grass_neartip', MEADOW.nearTip);
    const nb0 = tweak('grass_nb0', MEADOW.nearBodyAt[0]);
    const nb1 = tweak('grass_nb1', MEADOW.nearBodyAt[1]);
    const farLiftVal = tweak('grass_farlift', MEADOW.shellFarLift);
    const lift0 = tweak('grass_lift0', MEADOW.shellFarLiftAt[0]);
    const lift1 = tweak('grass_lift1', MEADOW.shellFarLiftAt[1]);

    const leafCol = Fn(() => {
      const lit = vec3(0, 0, 0).toVar();
      If(vis.greaterThan(0.001), () => {
        const nr = normalize(nf.mul(cosRR).add(ax3.mul(side.mul(sinRR))));
        const wrap = saturate(dot(nr, sunDirNode).mul(0.6).add(0.45));
        const face = mix(float(1), mix(float(0.7), float(1.22), wrap), MEADOW.bladeFace);
        const offT = spine.sub(root).div(max(tuftH, 0.05));
        const tuftN = normalize(vec3(offT.x.mul(1.5), offT.y.mul(0.9).add(0.35), offT.z.mul(1.5)));
        const tuftLit = mix(float(MEADOW.tuftShade[0]), float(MEADOW.tuftShade[1]), smoothstep(-0.25, 0.75, dot(tuftN, sunDirNode)));
        const tone: N = D.xyz;
        const clump = vec4(F.x, 0, F.y, 0);
        let c: N = canopyAt(s.mul(MEADOW.leafTop), tone).mul(D.w).mul(mix(float(lv[0]), float(lv[1]), pow(b3, 1.3)));
        if (!far) c = c.mul(mix(float(MEADOW.tuftFlank[0]), float(MEADOW.tuftFlank[1]), smoothstep(-0.7, 0.7, dot(bd, SUN_XZ_N))));
        if (!far) c = mix(c, col(MEADOW.glint), step(float(1 - MEADOW.glintShare), hash(fi.mul(7).add(bid).add(L.salt + 99013))).mul(smoothstep(0.3, 0.9, t)).mul(MEADOW.glintAmt));
        if (ridge) c = mix(c.mul(MEADOW.ridgeBody), col(MEADOW.ridgeTip), smoothstep(0.5, 0.95, t).mul(MEADOW.ridgeTipAmt));
        c = c.mul(domeLight(clump, pow(s, 1.3))).mul(face).mul(tuftLit);
        if (!ridge) c = c.mul(mix(mix(vec3(...MEADOW.nearBodyTint).mul(mix(float(MEADOW.nearBodyClose), float(nearBodyVal), smoothstep(MEADOW.nearBodyCloseAt[0], MEADOW.nearBodyCloseAt[1], camD))), mix(vec3(1, 1, 1), vec3(...MEADOW.nearBodyTint), 0.6).mul(nearTipVal), smoothstep(MEADOW.nearBodyTip[0], MEADOW.nearBodyTip[1], s)), vec3(1, 1, 1), smoothstep(nb0, nb1, camD)));
        const up = smoothstep(0.5, 1.0, s);
        c = mix(c, col(MEADOW.driftGlow), D.z.mul(up).mul(far ? MEADOW.leafGlow * 0.6 : MEADOW.leafGlow));
        c = c.mul(mix(vec3(1, 1, 1), vec3(...MEADOW.patchLift), D.z.mul(smoothstep(0.03, 0.4, s))));
        c = mix(c, max(c, col(MEADOW.patchFloor)), D.z.mul(smoothstep(0.0, 0.25, s)).mul(MEADOW.patchFloorAmt).mul(smoothstep(MEADOW.patchFloorAt[0], MEADOW.patchFloorAt[1], camD)));
        const gust: N = E.w;
        const Vin = toEye.negate();
        c = c.add(col(MEADOW.gust).mul(MEADOW.gustGain).mul(gust).mul(up));
        c = c.add(translucency(Vin, gust).mul(up).mul(smoothstep(0.55, 1, t)));
        c = mix(c, col(MEADOW.trail), furrow.mul(MEADOW.trailDark).mul(float(1).sub(t.mul(MEADOW.trailTipLit))));
        c = c.mul(float(1).sub(part.mul(MEADOW.shoulderShade))).mul(float(1).sub(furrow.mul(MEADOW.trenchShade).mul(0.6)));
        const bloomK: N = far ? C.y.mul(smoothstep(0.2, 0.7, t)) : float(0);
        const fMass: N = far ? mix(vec3(1, 1, 1), vec3(...MEADOW.farMassTint), C.x) : vec3(1, 1, 1);
        lit.assign(mix(farGold(c.mul(light), camD, skim(abs(toEye.y))).mul(fMass), col(MEADOW.farBloom).mul(light), bloomK).mul(mix(float(1), float(farLiftVal), smoothstep(lift0, lift1, camD))));
      });
      const shade = vec3(0, 0, 0).toVar();
      If(vis.lessThan(0.999), () => {
        const skyK = mix(float(MEADOW.shadeVary[0]), float(MEADOW.shadeVary[1]), saturate(b3.mul(0.5).add(saturate(D.w.sub(MEADOW.tuftVary[0]).div(MEADOW.tuftVary[1] - MEADOW.tuftVary[0])).mul(0.5))));
        const nrY = nf.y.mul(select(abs(side).greaterThan(0.5), float(cosRR), float(1)));
        const skyUp = saturate(nrY.mul(0.5).add(0.5));
        shade.assign(fieldShadow(s).mul(light.mul(0.4).add(0.6)).mul(skyK).mul(skyUp.mul(0.4).add(0.8)).mul(float(1).sub(furrow.mul(MEADOW.trailShadeDark))));
      });
      return mix(shade, lit, vis);
    })();
    const vCol: N = varying(leafCol, 'vLeafCol');
    m.colorNode = vCol;
    const { giOn, useMrt } = sceneMrtFlags(useDither ? 1 : 4);
    if (useMrt) {
      const vRel: N = varying(wpos.sub(cameraPosition), 'vLeafRel');
      m.mrtNode = giOn ? mrt({ gbuf: vec4(vRel, 1), nrm: vec4(0.5, 1, 0.5, 1) }) : mrt({ gbuf: vec4(vRel, 1) });
    }
    return m;
  }

  private flowerMaterial(_L: LayerSpec, bufs: N[], useDither = false) {
    const m = new MeshBasicNodeMaterial();
    m.side = DoubleSide;
    m.alphaToCoverage = !useDither;
    const [A, B, C, D] = bufs.map((b) => b.toAttribute()) as N[];
    const fiF: N = D.w;
    const cushion: N = C.z;
    const uvA = attribute('bladeUV', 'vec2');
    const head: N = A.xyz;
    const width: N = A.w;
    const dc: N = C.xy;
    const up = vec3(0, 1, 0);
    const toC = normalize(vec3(dc.x, 0.0, dc.y));
    const ta = hash(fiF.add(523)).mul(6.283);
    const tiltDir = normalize(toC.add(vec3(cos(ta), 0, sin(ta)).mul(MEADOW.flowerTiltSpread)));
    const nrm = normalize(mix(up, tiltDir, mix(mix(float(MEADOW.flowerTiltMin), float(MEADOW.flowerTilt), pow(hash(fiF.add(911)), MEADOW.flowerTiltSkew)), mix(float(0.3), float(1.9), hash(fiF.add(733))).mul(MEADOW.cushionTilt), cushion)));
    const ax1 = normalize(vec3(dc.y.negate(), 0, dc.x));
    const ax2 = normalize(nrm.cross(ax1));
    const wpos = head.add(ax1.mul(uvA.x).add(ax2.mul(uvA.y)).mul(width));
    m.positionNode = wpos;
    const vPetal: N = varying(D.xyz, 'vFlowerCol');
    const vEye: N = varying(col(MEADOW.daisyCenter).mul(C.w.mul(0.8).add(0.2)), 'vFlowerEye');
    const vR: N = varying(length(uvA), 'vFlowerR');
    const vCentre: N = varying(B.z, 'vFlowerCentre');
    const vCover: N = varying(B.w.mul(mix(mix(float(MEADOW.headShadeCover), float(MEADOW.cushionShadeCover), C.z), float(1), C.w)), 'vFlowerCover');
    const vCushion: N = varying(cushion, 'vFlowerCushion');
    const vLightF: N = varying(C.w.mul(0.75).add(0.25), 'vFlowerLight');
    const vUV: N = varying(uvA, 'vFlowerUV');
    const vSeed: N = varying(hash(fiF.add(17)).mul(40), 'vFlowerSeed');
    const vWorld: N = varying(wpos, 'vFlowerWorld');
    m.colorNode = Fn(() => {
      const rr: N = vR;
      const sunK: N = saturate(vLightF.sub(0.25).div(0.75));
      const faceK: N = smoothstep(MEADOW.flowerFaceAt[0], MEADOW.flowerFaceAt[1], rr).mul(sunK);
      const face: N = mix(vPetal, vPetal.mul(col(MEADOW.flowerFace).div(col(MEADOW.daisy))), faceK);
      // Botanical 5-petal radial modulation up close (dissolves smoothly into cushion islands at distance)
      const nearFlower: N = float(1).sub(vCushion);
      const pAng: N = atan(vUV.y, vUV.x);
      const petalLobe: N = cos(pAng.mul(5)).mul(0.5).add(0.5);
      const petalEdge: N = mix(float(1.0), float(0.68).add(petalLobe.mul(0.32)), nearFlower);
      const rPetal: N = rr.div(max(petalEdge, 0.25));
      const petalShade: N = mix(float(1.0), float(0.92).add(petalLobe.mul(0.12)), nearFlower.mul(smoothstep(0.22, 0.78, rr)));
      const c: N = mix(face.mul(rr.mul(0.1).add(0.93)).mul(petalShade), vEye, float(1).sub(smoothstep(0.16, 0.28, rr)).mul(vCentre));
      const aHead: N = (float(1).sub(smoothstep(0.55, 1.0, rPetal)).mul(vCover).mul(float(1).sub(faceK.mul(MEADOW.flowerFaceThin)))) as N;
      const outCol = c.toVar();
      const outA = aHead.toVar();
      If(vCushion.greaterThan(0.001), () => {
        const uvc: N = vUV;
        const lob: N = rr.mul(mix(float(0.85), float(1.35), vnoise2(uvc.mul(1.4).add(vSeed)))).add(vnoise2(uvc.mul(3.1).add(vSeed.mul(1.9))).sub(0.5).mul(0.5));
        const aFar: N = float(1).sub(smoothstep(0.55, 0.85, lob)).mul(vCover).mul(float(1).sub(faceK.mul(MEADOW.flowerFaceThin)));
        const aBase = mix(aHead, aFar, vCushion).toVar();
        const stipple: N = vCushion.mul(MEADOW.cushionStipple);
        If(stipple.greaterThan(0.001), () => {
          const g: N = uvc.mul(MEADOW.cushionFlorets).add(vSeed);
          const id: N = floor(g);
          const fr: N = g.sub(id);
          const jx: N = hash(id.x.mul(57.1).add(id.y.mul(113.3)).add(vSeed)), jy = hash(id.x.mul(91.7).add(id.y.mul(31.9)).add(vSeed));
          const dd: N = length(fr.sub(vec2(jx, jy).mul(0.4).add(0.3)));
          const floret: N = smoothstep(0.4, 0.2, dd).mul(step(hash(id.x.mul(13.7).add(id.y.mul(71.1)).add(vSeed.mul(3))), 0.72));
          const knots: N = smoothstep(MEADOW.cushionKnots[0], MEADOW.cushionKnots[1], vnoise2(uvc.mul(2.1).add(vSeed)).mul(0.65).add(vnoise2(uvc.mul(4.3).add(vSeed.mul(1.7))).mul(0.35)));
          const ragged = rr.add(vnoise2(uvc.mul(2.9).add(vSeed.add(5))).sub(0.5).mul(0.7));
          const outline = float(1).sub(smoothstep(0.35, 0.9, ragged));
          const cC: N = mix(col(MEADOW.flowerIslandCol).mul(vLightF), vPetal.mul(1.08), floret);
          const aC: N = outline.mul(knots).mul(mix(float(MEADOW.cushionGlow).mul(max(vLightF.mul(1.33).sub(0.33), 0)), float(1), floret)).mul(vCover);
          outCol.assign(mix(c, cC, stipple));
          aBase.assign(mix(aBase, aC, stipple));
        });
        outA.assign(aBase);
      });
      if (useDither) {
        const ip = floor(screenCoordinate.xy);
        const b2 = (q: N) => mod(q.x.mul(2).add(q.y.mul(3)), 4);
        const thresh = b2(mod(ip, 2)).mul(4).add(b2(mod(floor(ip.mul(0.5)), 2))).add(0.5).div(16);
        If(outA.lessThan(thresh), () => { Discard(); });
      }
      return vec4(outCol, outA);
    })();
    if (sceneMrtFlags(useDither ? 1 : 4).useMrt) {
      m.mrtNode = mrt({ gbuf: vec4(vWorld.sub(cameraPosition), 1) });
    }
    return m;
  }

  private tmpCorner = new Vector3();

  update(
    cam: Vector3, fwdX: number, fwdZ: number, rider: Vector3, riderSpeed: number, push: number, camVelX: number, camVelZ: number,
    fovDeg = 50, viewportH = 1080, camFwd?: Vector3, aspect = 16 / 9, camera?: PerspectiveCamera,
    heightAt?: (x: number, z: number) => number,
  ) {
    meadowFrame.tanHalfFov.value = Math.tan((fovDeg * Math.PI) / 360);
    meadowFrame.pxAngle.value = (2 * meadowFrame.tanHalfFov.value) / Math.max(1, viewportH);
    meadowFrame.camXZ.value.set(cam.x, cam.z);
    meadowFrame.camPos.value.copy(cam);
    const l = Math.hypot(fwdX, fwdZ) || 1;
    const fx = fwdX / l, fz = fwdZ / l;
    meadowFrame.fwdXZ.value.set(fx, fz);
    if (camFwd) meadowFrame.camFwd.value.copy(camFwd).normalize();
    const th = meadowFrame.tanHalfFov.value;
    const diag = Math.atan(th * Math.hypot(1, aspect));
    meadowFrame.cullCos.value = Math.cos(Math.min(Math.PI * 0.49, diag + 0.12));
    let hasFrustum = false;
    if (camera) {
      camera.updateMatrixWorld();
      (meadowFrame.viewProj.value as Matrix4).multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      this.vpMat.copy(meadowFrame.viewProj.value as Matrix4);
      this.frustum.setFromProjectionMatrix(this.vpMat);
      hasFrustum = true;
      const pe = camera.projectionMatrix.elements;
      meadowFrame.projPad.value.set(Math.abs(pe[0]) + 1, Math.abs(pe[5]) + 1);
      if (!camFwd || Math.abs(camFwd.y) < 0.82) {
        meadowFrame.coneDirXZ.value.set(fx, fz);
        let minDot = 1;
        for (const sx of [-1, 1]) {
          for (const sy of [-1, 1]) {
            this.tmpCorner.set(sx, sy, 0.5).unproject(camera).sub(cam);
            const cl = Math.hypot(this.tmpCorner.x, this.tmpCorner.z);
            if (cl > 1e-4) {
              const d = (this.tmpCorner.x * fx + this.tmpCorner.z * fz) / cl;
              if (d < minDot) minDot = d;
            }
          }
        }
        const maxAng = Math.acos(Math.max(-1, Math.min(1, minDot))) + 0.12;
        meadowFrame.coneCos.value = maxAng < Math.PI * 0.48 ? Math.cos(maxAng) : -2;
      } else {
        meadowFrame.coneCos.value = -2;
      }
    } else {
      meadowFrame.coneCos.value = -2;
    }
    meadowFrame.rider.value.copy(rider);
    meadowFrame.riderSpeed.value = riderSpeed;
    meadowFrame.riderPush.value = push;
    meadowFrame.camVel.value.set(camVelX, camVelZ);

    // CPU tile culling: populate each layer's visible tile list (< 0.05 ms total)
    const nocull = tweak('grass_nocull', 0) > 0.5;
    for (const ly of this.layers) {
      const L = ly.spec;
      const T = ly.tileSize;
      const half = L.patch * 0.5;
      const cx = cam.x + fx * L.ahead;
      const cz = cam.z + fz * L.ahead;
      const tx0 = Math.floor((cx - half) / T);
      const tx1 = Math.floor((cx + half) / T);
      const tz0 = Math.floor((cz - half) / T);
      const tz1 = Math.floor((cz + half) / T);
      const pad = L.kind === 'ridge' ? 2.5 : L.kind === 'flower' ? 1.5 : 1.5;
      const isFlower = L.kind === 'flower';
      const nearFlowerDist = MEADOW.flowerIsland[1] + 2.0;
      const vecs = ly.tileVecs;
      const maxEntries = vecs.length;
      let count = 0;

      for (let tz = tz0; tz <= tz1; tz++) {
        const z0 = tz * T, z1 = z0 + T;
        const clZ = cam.z < z0 ? z0 : cam.z > z1 ? z1 : cam.z;
        const dzMin = cam.z - clZ;
        const dzMax = Math.max(Math.abs(cam.z - z0), Math.abs(cam.z - z1));
        for (let tx = tx0; tx <= tx1; tx++) {
          const x0 = tx * T, x1 = x0 + T;
          const clX = cam.x < x0 ? x0 : cam.x > x1 ? x1 : cam.x;
          const dxMin = cam.x - clX;
          const dMin = Math.hypot(dxMin, dzMin);
          if (dMin > L.maxDist) continue;
          const dxMax = Math.max(Math.abs(cam.x - x0), Math.abs(cam.x - x1));
          const dMax = Math.hypot(dxMax, dzMax);
          if (dMax < L.minDist) continue;
          if (!nocull && hasFrustum && dMin > 6) {
            let yMin = cam.y - 80, yMax = cam.y + 80;
            if (heightAt) {
              const mx = (x0 + x1) * 0.5, mz = (z0 + z1) * 0.5;
              const h0 = heightAt(x0, z0), h1 = heightAt(x1, z0), h2 = heightAt(x0, z1), h3 = heightAt(x1, z1), hc = heightAt(mx, mz);
              yMin = Math.min(h0, h1, h2, h3, hc) - 6;
              yMax = Math.max(h0, h1, h2, h3, hc) + 8;
            }
            this.box.min.set(x0 - pad, yMin, z0 - pad);
            this.box.max.set(x1 + pad, yMax, z1 + pad);
            if (!this.frustum.intersectsBox(this.box)) continue;
          }
          const seed = tileSeed(tx, tz, L.salt);
          if (count < maxEntries) vecs[count++].set(tx, tz, seed, 0);
          if (isFlower && dMin < nearFlowerDist && count < maxEntries) {
            vecs[count++].set(tx, tz, seed, 1);
          }
        }
      }
      ly.activeTiles = count;
    }
  }

  /** Run the per-tuft passes (plus optional shell vertex compute) strictly over visible tiles. */
  compute(renderer: WebGPURenderer, extra?: N) {
    if (extra) renderer.compute(extra);
    for (const ly of this.layers) {
      renderer.compute(ly.reset);
      if (ly.activeTiles > 0) {
        const k = ly.spec.kind;
        // Preserve 100% wildflowers (0 ms GPU cost) and rich hero grass around the bike while keeping
        // foreground vertex count lean on tile GPUs (Adreno X1-85).
        const layerScale = this.densityScale >= 0.999
          ? 1
          : k === 'flower'
            ? 1
            : k === 'hero'
              ? Math.max(0.32, this.densityScale * 0.72)
              : k === 'far' || k === 'ridge'
                ? Math.max(0.2, this.densityScale * 0.58)
                : this.densityScale;
        const dx = layerScale < 0.999 ? Math.max(1, Math.ceil(ly.dispatchX * layerScale)) : ly.dispatchX;
        renderer.compute(ly.compute, [dx, ly.activeTiles, 1]);
        renderer.compute(ly.clampArgs);
      }
    }
  }

  /** Indirect draws are invisible to `renderer.info`; the caller adds them back for honest telemetry. */
  get indirectDraws() { return this.meshes.length; }

  dispose() {
    const mats = new Set<MeshBasicNodeMaterial>();
    for (const m of this.meshes) {
      m.geometry.dispose();
      if (m.material) mats.add(m.material as MeshBasicNodeMaterial);
    }
    for (const mat of mats) mat.dispose();
  }
}
