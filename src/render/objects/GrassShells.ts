// The shell canopy: the sward as a volume (GAME_DESIGN §1.6).
//
// `MEADOW.shellLayers` copies of the terrain's own near lattice (1 m out to ~106 m, then the 4 m
// ring out past 200 m), stacked from the undergrowth floor to the top of the stand. Every unique
// lattice vertex is evaluated ONCE per frame in a frustum-culled compute pass (instead of 8x in
// the vertex shader), and the lattice is partitioned into frustum-culled spatial tiles sharing the
// same vertex buffers and pipeline.
import {
  BufferGeometry, Float32BufferAttribute, Uint32BufferAttribute, InstancedBufferGeometry, StorageBufferAttribute,
  Mesh, MeshBasicNodeMaterial, Group, Sphere, Vector3, type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn, uniform, instanceIndex, cameraPosition, screenCoordinate, vec2, vec3, vec4, float, varying, mix, max, abs, smoothstep, select, length,
  floor, fract, mod, saturate, pow, mrt, normalize, Discard, If, dot, clamp, floatBitsToUint, uint, storage,
} from 'three/tsl';
import { MEADOW } from '../../config/look';
import { col } from '../tsl/palette';
import {
  WIND_DIR, windBand, meadowTone, meadowFrame, canopyAt, clumpAt, clumpFromWarp, domeLight, fieldLight, fieldShadow, translucency, flowerDrift, shellCover,
  tipGlow, grazeOf, farGold, palePatch, driftPatchWithHeart, driftPatchFromCache, tuftField, tuftFieldFromRaw, driftColor, skim, farStroke, swardGrain, swardGrainFromParts,
  hollowAt, hollowFade, nearMottle, nearMottleFromRaw, farMass, farMassFactorFromRaw, farBloom, farBloomFromBase, bloomIn, bloomInFromRaw,
} from '../tsl/wind';
import { TRAIL_SIZE } from './TrailMap';
import { hash21, vnoise2 } from '../tsl/noise';
import { sunDirNode } from '../tsl/sunVisibility';
import { farMeadowColor } from '../tsl/skyColor';
import { hazeTransmit } from '../tsl/aerial';
import { WALL_X } from '../../world/types';
import { groundVis, groundContact, type GroundShading } from './Terrain';
import { tweak } from '../../debug/tweak';
import { sceneMrtFlags } from '../post/Pipeline';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

/** True where a float is NaN or +-Inf (all exponent bits set); a bit test no compiler folds away. */
const nonFinite = (x: N): N => (floatBitsToUint(x) as N).bitAnd(uint(0x7f800000)).equal(uint(0x7f800000));

/** 4x4 ordered Bayer threshold in (0, 1) for crisp MSAA-free alpha stipple on 1x tile GPUs. */
const bayer16 = (p: N): N => {
  const ip = floor(p);
  const b2 = (q: N) => mod(q.x.mul(2).add(q.y.mul(3)), 4);
  const lo = mod(ip, 2);
  const hi = mod(floor(ip.mul(0.5)), 2);
  return b2(lo).mul(4).add(b2(hi)).add(0.5).div(16);
};

/** Half-width (m) of the 1 m lattice the shells take from; beyond it the 4 m ring carries them. */
const SPLIT = 106;
const C0 = 212, S0 = 1;
const C1 = 112, S1 = 4;
const TILES_INNER = 4;
const TILES_OUTER = 2;

interface TileSpec {
  indices: Uint32Array;
  lod: 0 | 1;
  lcx: number;
  lcz: number;
  halfW: number;
}

interface BuiltLattice {
  vertCount: number;
  /** Compact per-vertex input (localX, localZ, lod, 0) for the vertex-precompute kernel. */
  vertIn: Float32Array;
  /** Dummy position attribute matching vertCount for Three.js draw validation. */
  pos: Float32Array;
  tiles: TileSpec[];
}

function buildLattice(): BuiltLattice {
  const vertIn: number[] = [];
  const pos: number[] = [];
  const tiles: TileSpec[] = [];

  const addGrid = (cells: number, spacing: number, lod: 0 | 1, tilesPerAxis: number, keep: (cx: number, cz: number) => boolean) => {
    const n = cells + 1;
    const remap = new Int32Array(n * n).fill(-1);
    const getVert = (i: number, j: number) => {
      const k = j * n + i;
      let id = remap[k];
      if (id < 0) {
        id = pos.length / 3;
        remap[k] = id;
        const x = (i - cells / 2) * spacing;
        const z = (cells / 2 - j) * spacing;
        pos.push(x, 0, z);
        vertIn.push(x, z, lod, 0);
      }
      return id;
    };
    const perTile = cells / tilesPerAxis;
    for (let tj = 0; tj < tilesPerAxis; tj++) {
      for (let ti = 0; ti < tilesPerAxis; ti++) {
        const i0 = ti * perTile, i1 = i0 + perTile;
        const j0 = tj * perTile, j1 = j0 + perTile;
        const idx: number[] = [];
        let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
        for (let j = j0; j < j1; j++) {
          for (let i = i0; i < i1; i++) {
            const cx = (i + 0.5 - cells / 2) * spacing;
            const cz = (cells / 2 - j - 0.5) * spacing;
            if (!keep(cx, cz)) continue;
            const a = getVert(i, j), b = getVert(i + 1, j), c = getVert(i, j + 1), d = getVert(i + 1, j + 1);
            // the terrain's own split (c,r)->(c+1,r+1), so every shell is the ground lifted exactly
            idx.push(a, b, d, a, d, c);
            const xL = (i - cells / 2) * spacing, xR = xL + spacing;
            const zT = (cells / 2 - j) * spacing, zB = zT - spacing;
            if (xL < minX) minX = xL; if (xR > maxX) maxX = xR;
            if (zB < minZ) minZ = zB; if (zT > maxZ) maxZ = zT;
          }
        }
        if (idx.length > 0) {
          const lcx = (minX + maxX) * 0.5, lcz = (minZ + maxZ) * 0.5;
          const halfW = Math.max(maxX - lcx, maxZ - lcz);
          tiles.push({ indices: new Uint32Array(idx), lod, lcx, lcz, halfW });
        }
      }
    }
  };

  addGrid(C0, S0, 0, TILES_INNER, () => true);
  // the 4 m ring: everything the 1 m lattice cannot reach (trimmed to the shellFade[1] circle + snap slack)
  addGrid(C1, S1, 1, TILES_OUTER, (cx, cz) => Math.max(Math.abs(cx), Math.abs(cz)) > SPLIT - 12 && Math.hypot(cx, cz) < MEADOW.shellFade[1] + 14);
  return {
    vertCount: pos.length / 3,
    vertIn: new Float32Array(vertIn),
    pos: new Float32Array(pos),
    tiles,
  };
}

interface ShellTile {
  mesh: Mesh;
  geo: InstancedBufferGeometry;
  lod: 0 | 1;
  lcx: number;
  lcz: number;
  halfW: number;
}

export class GrassShells {
  readonly group = new Group();
  readonly computeNode: N;
  private tiles: ShellTile[] = [];
  private mats: MeshBasicNodeMaterial[] = [];
  private off0 = uniform(new Vector3());
  private off1 = uniform(new Vector3());

  constructor(sh: GroundShading, msaa = 4) {
    this.group.name = 'meadow-shells';
    const built = buildLattice();
    const Nv = built.vertCount;
    const inAttr = new StorageBufferAttribute(built.vertIn, 4);
    const s0Attr = new StorageBufferAttribute(Nv, 4);
    const s1Attr = new StorageBufferAttribute(Nv, 4);
    const s2Attr = new StorageBufferAttribute(Nv, 4);
    const s3Attr = new StorageBufferAttribute(Nv, 4);

    const bIn = storage(inAttr, 'vec4', Nv).toReadOnly();
    const b0 = storage(s0Attr, 'vec4', Nv);
    const b1 = storage(s1Attr, 'vec4', Nv);
    const b2 = storage(s2Attr, 'vec4', Nv);
    const b3 = storage(s3Attr, 'vec4', Nv);

    this.computeNode = this.vertexKernel(sh, bIn, b0, b1, b2, b3).compute(Nv);
    // Full volumetric 8/6/4 shell stacks at 4x MSAA (zero strata stepping at grazing angles);
    // fast 2/2/2 matched-optical-depth stacks at 1x MSAA (Beer-Lambert extinct scales automatically).
    const useDither = msaa < 4;
    const nearLayers = useDither ? 2 : MEADOW.shellLayers;
    const midLayers = useDither ? 2 : Math.max(4, Math.round(MEADOW.shellLayers * 0.75));
    const farLayers = useDither ? 2 : Math.max(3, Math.round(MEADOW.shellLayers * 0.5));
    const matInner = this.material(sh, b0, b1, b2, b3, nearLayers, 0, false, useDither);
    // Outer ring of the 4x4 inner tiles (min dist >= 52 m) and the 4 m outer ring (>= 106 m) are
    // strictly beyond fibreFar (40m), tuftFieldFar (26m), bedGapFar (36m), hollowFar (44m), and trail window -> zero near-detail code!
    const matInnerFar = this.material(sh, b0, b1, b2, b3, midLayers, 0, true, useDither);
    const matOuter = this.material(sh, b0, b1, b2, b3, farLayers, 1, true, useDither);
    this.mats = [matInner, matInnerFar, matOuter];
    const sharedPos = new Float32BufferAttribute(built.pos, 3);
    const shellScale = tweak('grass_shells', 1);

    for (let i = 0; i < built.tiles.length; i++) {
      const t = built.tiles[i];
      const isFarInner = t.lod === 0 && Math.max(Math.abs(t.lcx), Math.abs(t.lcz)) > 53;
      const geo = new InstancedBufferGeometry();
      geo.setAttribute('position', sharedPos);
      geo.setIndex(new Uint32BufferAttribute(t.indices, 1));
      const layers = t.lod === 1 ? farLayers : isFarInner ? midLayers : nearLayers;
      geo.instanceCount = layers * shellScale;
      geo.boundingSphere = new Sphere(new Vector3(t.lcx, 0, t.lcz), t.halfW * 1.5 + 100);
      const mat = t.lod === 1 ? matOuter : isFarInner ? matInnerFar : matInner;
      const mesh = new Mesh(geo as unknown as BufferGeometry, mat);
      mesh.frustumCulled = true;
      mesh.name = `meadow-shells-t${i}`;
      // after opaque blades, fortress, terrain and moss so hardware Early-Z rejects occluded shells
      mesh.renderOrder = 2;
      this.group.add(mesh);
      this.tiles.push({ mesh, geo, lod: t.lod, lcx: t.lcx, lcz: t.lcz, halfW: t.halfW });
    }
  }

  /**
   * Compute pass: evaluates terrain height/normal/map/contact + meadowTone + windBand + flowerDrift
   * ONCE per unique lattice vertex (instead of 8x in the instanced vertex shader) and skips
   * out-of-frustum vertices entirely.
   */
  private vertexKernel(sh: GroundShading, bIn: N, b0: N, b1: N, b2: N, b3: N) {
    const T = sh.terrain;
    const off0 = this.off0;
    const off1 = this.off1;
    return Fn(() => {
      const i = instanceIndex;
      const v = bIn.element(i);
      const isFar = v.z.greaterThan(0.5);
      const off: N = select(isFar, off1, off0);
      const wx = v.x.add(off.x).toVar();
      const wz = v.y.add(off.z);
      // the 4 m ring meets the retaining wall's 12.7 m step the way the terrain's coarse grids do
      If(isFar.and(abs(wx.sub(WALL_X + 1)).lessThan(S1 * 0.5 + 0.01)), () => {
        const lift = T.heightAt(vec2(WALL_X + 1.6, wz)).sub(T.heightAt(vec2(WALL_X - 0.5, wz)));
        If(lift.greaterThan(6), () => { wx.assign(float(WALL_X - 0.02)); });
      });
      const wxz = vec2(wx, wz);
      const h = T.heightAt(wxz);
      const camD = length(wxz.sub(meadowFrame.camPos.xz));
      const padR = select(isFar, float(14.0), float(4.0));
      const clip = meadowFrame.viewProj.mul(vec4(wx, h.add(0.25), wz, 1));
      const inView = camD.lessThan(8).or(
        clip.w.greaterThan(padR.negate())
          .and(abs(clip.x).lessThan(clip.w.add(meadowFrame.projPad.x.mul(padR))))
          .and(abs(clip.y).lessThan(clip.w.add(meadowFrame.projPad.y.mul(padR))))
      );
      If(inView, () => {
        const Nt = T.normalAt(wxz);
        const map = T.mapAt(wxz);
        const grassV = smoothstep(0.3, 0.7, map.x).mul(float(1).sub(map.w));
        const tone = meadowTone(wxz);
        const gust = windBand(wxz);
        const light = fieldLight(Nt, wxz).mul(groundContact(sh, wxz));
        const drift = flowerDrift(wxz);
        const cov = shellCover(camD);
        const giveJit = float(0).toVar();
        If(camD.greaterThan(MEADOW.shellGiveOut[0] - MEADOW.shellGiveOutJit * 0.5 - 5), () => {
          giveJit.assign(vnoise2(wxz.div(MEADOW.fadePatch).add(vec2(9.7, 33.1))).mul(0.65)
            .add(vnoise2(wxz.div(MEADOW.fadePatch * 0.37).add(vec2(27.4, 5.2))).mul(0.35)).sub(0.5).mul(MEADOW.shellGiveOutJit));
        });
        b0.element(i).assign(vec4(wx, h, wz, grassV));
        b1.element(i).assign(vec4(Nt, light));
        b2.element(i).assign(vec4(tone, gust));
        b3.element(i).assign(vec4(drift, cov, v.z, giveJit));
      }).Else(() => {
        b0.element(i).assign(vec4(wx, h, wz, 0));
        b1.element(i).assign(vec4(0, 1, 0, 1));
        b2.element(i).assign(vec4(0.5, 0.5, 0.5, 0));
        b3.element(i).assign(vec4(0, 0, v.z, 0));
      });
    })();
  }

  private material(sh: GroundShading, b0: N, b1: N, b2: N, b3: N, layerCount: number, lod: 0 | 1, farOnly: boolean, useDither: boolean) {
    const m = new MeshBasicNodeMaterial();
    m.alphaToCoverage = !useDither;
    const L = layerCount;
    const S0A: N = b0.toAttribute();
    const S1A: N = b1.toAttribute();
    const S2A: N = b2.toAttribute();
    const S3A: N = b3.toAttribute();

    // layer 0 is the top of the stand (drawn first, so the layers under it are depth-rejected where it covers)
    const k = float(instanceIndex);
    const s = float(1).sub(k.div(L - 1));
    const hk = mix(float(MEADOW.shellH[0]), float(MEADOW.shellH[1]), s);
    const wpos = vec3(S0A.x, S0A.y.add(hk.mul(S3A.y)), S0A.z);
    m.positionNode = wpos;

    const vTone: N = varying(S2A.xyz, 'vShellTone');
    const vGust: N = varying(S2A.w, 'vShellGust');
    const vLight: N = varying(S1A.w, 'vShellLight');
    const vN: N = varying(S1A.xyz, 'vShellN');
    const vS: N = varying(s, 'vShellS');
    const vH: N = varying(hk, 'vShellH');
    const vLod: N = varying(S3A.z, 'vShellLod');
    const vDrift: N = varying(S3A.x, 'vShellDrift');
    const vGiveJit: N = varying(S3A.w, 'vShellGiveJit');
    const vWorld: N = varying(wpos, 'vShellWorld');
    const vRel: N = varying(wpos.sub(cameraPosition), 'vShellRel');
    const grassV: N = varying(S0A.w, 'vShellGrass');

    const off0 = this.off0;
    const cache = sh.cache;
    const shellTopTweak = tweak('grass_shelltop', MEADOW.shellNearTop);
    const give0 = tweak('grass_give0', MEADOW.shellGiveOut[0]);
    const give1 = tweak('grass_give1', MEADOW.shellGiveOut[1]);
    const lift0 = tweak('grass_lift0', MEADOW.shellFarLiftAt[0]);
    const lift1 = tweak('grass_lift1', MEADOW.shellFarLiftAt[1]);
    const farLiftVal = tweak('grass_farlift', MEADOW.shellFarLift);
    const farVisVal = tweak('grass_farvis', MEADOW.shellFarVis);
    const nearBodyVal = tweak('grass_nearbody', MEADOW.nearBody);
    const nb0 = tweak('grass_nb0', MEADOW.nearBodyAt[0]);
    const nb1 = tweak('grass_nb1', MEADOW.nearBodyAt[1]);
    m.colorNode = Fn(() => {
      const p: N = vWorld;
      const sL: N = vS;
      // the two lattices partition the ground exactly: outer ring discards inside SPLIT of off0
      if (lod === 1) {
        const d0 = p.xz.sub(off0.xz);
        If(max(abs(d0.x), abs(d0.y)).lessThan(SPLIT), () => { Discard(); });
      }
      const toCam = cameraPosition.sub(p);
      const dist = length(toCam);
      If(dist.greaterThan(MEADOW.shellFade[1]).or(grassV.lessThan(0.02)), () => { Discard(); });

      // giveOut jitter precomputed per lattice vertex (fadePatch = 28m wavelength -> zero fragment vnoise2!)
      const giveFade: N = float(1).sub(smoothstep(give0, give1, dist.add(vGiveJit)));
      const isFloor = sL.lessThan(0.001);
      If(isFloor.not().and(giveFade.lessThan(0.01)), () => { Discard(); });

      // Check trail window first: outside 31 m of rider, trail is identically zero (farOnly tiles >= 52 m skip entirely)
      const nearFade: N = farOnly ? float(1) : smoothstep(MEADOW.shellNear[0], MEADOW.shellNear[1], dist.add(float(1).sub(sL).mul(4)).sub(sL.mul(shellTopTweak)));
      let inTrail: N = float(0).greaterThan(1);
      if (!farOnly) {
        const td = p.xz.sub(sh.trail.u.center);
        inTrail = max(abs(td.x), abs(td.y)).lessThan(TRAIL_SIZE * 0.5 - 1.0);
        // Upper layers near the camera outside the trail window are completely transparent: drop before heavy noise
        If(isFloor.not().and(inTrail.not()).and(nearFade.lessThan(0.01)), () => { Discard(); });
      }

      const V = toCam.div(max(dist, 0.001));
      const nrm = normalize(vN);
      const mu = abs(dot(V, nrm));
      const cacheC: N = cache ? cache.sampleC(p.xz) : null;
      // Materialize clump in outer uniform flow via .toVar() so clumpTex's implicit-LOD textureSample never sinks into If(inTrail).
      const clump: N = (cache ? clumpFromWarp(p.xz, cacheC.zw) : clumpAt(p.xz)).toVar();
      const tone: N = vTone;
      const gust: N = vGust;

      // ---- the tyre's trench: only sampled inside the 64 m trail window (compiled out on farOnly tiles)
      const trench = float(0).toVar();
      const part = float(0).toVar();
      const crease = float(0).toVar();
      const trPush = vec2(0, 0).toVar();
      let nearMask: N = nearFade;
      let hasTrail: N = float(0).greaterThan(1);
      if (!farOnly) {
        If(inTrail, () => {
          const rag = clump.xz.sub(0.5).mul(MEADOW.trailRag * 2.6).add(vec2(vnoise2(p.xz.div(0.23).add(vec2(6.1, 2.7))), vnoise2(p.xz.div(0.23).add(vec2(31.4, 17.9)))).sub(0.5).mul(MEADOW.trailBite));
          const tr = sh.trail.sample(p.xz.add(rag), hash21(floor(p.xz.mul(9))).mul(6.28));
          trench.assign(tr.trench);
          part.assign(tr.part);
          crease.assign(tr.crease);
          trPush.assign(tr.push);
        });
        hasTrail = trench.add(part).greaterThan(0.001);
        nearMask = mix(nearFade, smoothstep(3, 9, dist.add(float(1).sub(sL).mul(4))), saturate(trench.add(part).mul(3)));
        If(isFloor.not().and(nearMask.mul(giveFade).mul(grassV).lessThan(0.01)), () => { Discard(); });
      }

      // ---- tuft-scale relief & hollows: compiled out on farOnly tiles (dist >= 52 m > hollowFar=44 m, tuftFieldFar=32 m)
      const tuftSee = smoothstep(MEADOW.shellTuftSee[0], MEADOW.shellTuftSee[1], mu);
      const gapK: N = farOnly ? float(0) : float(1).sub(smoothstep(MEADOW.bedGapFar[0], MEADOW.bedGapFar[1], dist));
      const tk = (farOnly ? float(0.72) : mix(float(0.72), float(MEADOW.bedGap[0]), gapK)).toVar();
      const tuftSun = float(0.5).toVar();
      const holX = float(0).toVar();
      if (!farOnly) {
        if (cache) {
          If(dist.lessThan(MEADOW.hollowFar[1]), () => {
            holX.assign(cache.sampleHollow(p.xz).y.mul(hollowFade(dist)));
            If(dist.lessThan(MEADOW.tuftFieldFar[1]), () => {
              const cT = cache.sampleTuft(p.xz);
              const fadeT = smoothstep(MEADOW.tuftFieldFar[0], MEADOW.tuftFieldFar[1], dist);
              const tf0 = mix(cT.x, float(0.72), fadeT);
              const tfDiff = cT.y.sub(0.5).mul(2).mul(float(1).sub(fadeT));
              tk.assign(mix(tk, tf0, tuftSee));
              tuftSun.assign(mix(mix(float(0.5), float(MEADOW.bedGap[1]), gapK), smoothstep(-MEADOW.tuftLitSlope, MEADOW.tuftLitSlope, tfDiff), tuftSee));
            }).Else(() => {
              tk.assign(mix(tk, float(0.72), tuftSee));
            });
          }).Else(() => {
            tk.assign(mix(tk, float(0.72), tuftSee));
          });
        } else {
          If(dist.lessThan(MEADOW.tuftFieldFar[1]), () => {
            const tf0 = tuftField(p.xz, dist);
            tk.assign(mix(tk, tf0, tuftSee));
            const tfSun = tuftField(p.xz.add(normalize(sunDirNode.xz).mul(MEADOW.tuftLitStep)), dist);
            tuftSun.assign(mix(mix(float(0.5), float(MEADOW.bedGap[1]), gapK), smoothstep(-MEADOW.tuftLitSlope, MEADOW.tuftLitSlope, tf0.sub(tfSun)), tuftSee));
          }).Else(() => {
            tk.assign(mix(tk, float(0.72), tuftSee));
          });
          If(dist.lessThan(MEADOW.hollowFar[1]), () => {
            holX.assign(hollowAt(p.xz.add(vec2(vnoise2(p.xz.div(0.11)), vnoise2(p.xz.div(0.11).add(vec2(9.3, 4.7)))).sub(0.5).mul(MEADOW.hollowRag)), dist).x);
          });
        }
      }
      const stand = clump.y.mul(0.75).add(0.25).mul(mix(float(MEADOW.shellTuft[0]), float(MEADOW.shellTuft[1]), tk)).mul(farOnly ? float(1) : mix(float(1), float(MEADOW.hollowBed), holX.mul(tuftSee)));
      const press: N = farOnly ? float(1) : float(1).sub(trench.mul(MEADOW.shellPress)).mul(part.mul(0.12).add(1));
      const standPress = stand.mul(press);
      // Bit-exact early discard: when shellJitter == 0 and sL >= stand*press, both strand (topH <= stand*press) and thick (frac == 0) are 0!
      if (MEADOW.shellJitter === 0) {
        If(isFloor.not().and(sL.greaterThanEqual(standPress)), () => { Discard(); });
      }

      // ---- expected coverage + discrete strands (compiled out on farOnly tiles where farK === 1 and !hasTrail)
      const graze = float(1).sub(smoothstep(0.22, 0.55, mu));
      const farK: N = farOnly ? float(1) : max(smoothstep(MEADOW.fibreFar[0], MEADOW.fibreFar[1], dist), graze);
      const strand = float(0).toVar();
      const rel = sL.toVar();
      const r2 = float(0.5).toVar();
      if (!farOnly) {
        If(farK.lessThan(0.999).or(hasTrail), () => {
          const sh2 = sL.mul(sL);
          const lean = float(0.1).add(gust.mul(0.34));
          const shear: N = WIND_DIR.mul(lean.mul(sh2).mul(vH).mul(1.6))
            .add(trPush.mul(trench.mul(0.9).add(part.mul(0.35)).mul(sL).mul(0.55)));
          const q: N = p.xz.sub(shear);
          const along: N = trPush;
          const stretch: N = trench.mul(2.5).add(1);
          const foot = dist.mul(meadowFrame.pxAngle);
          const latticeSample = (pitch: number, ang: number, salt: number) => {
            const ca = Math.cos(ang), sa = Math.sin(ang);
            const g: N = vec2(q.x.mul(ca).sub(q.y.mul(sa)), q.x.mul(sa).add(q.y.mul(ca))).div(pitch);
            const id: N = floor(g);
            const f: N = fract(g);
            const r1 = hash21(id.add(salt)), r2v = hash21(id.add(vec2(17.1, 3.7 + salt))), r3 = hash21(id.add(vec2(5.3 + salt, 29.9)));
            const ctr = vec2(r1, r2v).mul(0.36).add(0.32);
            const topH = standPress.mul(mix(float(0.4), float(1.0), r3));
            const relv: N = sL.div(max(topH, 0.001));
            const a = float(0).toVar();
            If(relv.lessThan(1), () => {
              const dq: N = f.sub(ctr);
              const alc = vec2(along.x.mul(ca).sub(along.y.mul(sa)), along.x.mul(sa).add(along.y.mul(ca)));
              const da: N = dot(dq, alc), dcr: N = dq.x.mul(alc.y).sub(dq.y.mul(alc.x));
              const dd = length(vec2(da.div(stretch), dcr));
              const radius = float(0.3).mul(float(1).sub(pow(saturate(relv), 1.6))).mul(float(0.8).add(r1.mul(0.4)));
              const aa = clamp(foot.div(pitch), 0.03, 0.4);
              a.assign(smoothstep(radius.add(aa), radius.sub(aa), dd));
            });
            return { a, rel: relv, r2: r2v };
          };
          const A1 = latticeSample(MEADOW.shellFiber, 0.52, 0);
          const A2 = latticeSample(MEADOW.shellFiber * 1.37, 1.93, 41.3);
          const pickB = A2.a.greaterThan(A1.a);
          strand.assign(max(A1.a, A2.a));
          rel.assign(select(pickB, A2.rel, A1.rel));
          r2.assign(select(pickB, A2.r2, A1.r2));
        });
      }

      // the floor layer is solid undergrowth; skip shell extinction pow() on isFloor
      // Scale optical depth by (shellLayers - 1) / (L - 1) so fewer-layer far stacks integrate to the exact same Beer-Lambert coverage!
      const extinct = MEADOW.shellExtinct * ((MEADOW.shellLayers - 1) / (L - 1));
      const alpha = float(1).toVar();
      If(isFloor.not(), () => {
        const sLj: N = MEADOW.shellJitter > 0
          ? max(sL.add(hash21(floor(p.xz.mul(MEADOW.shellJitterCells))).sub(0.5).mul(MEADOW.shellJitter / (MEADOW.shellLayers - 1))), 0)
          : sL;
        const frac = saturate(float(1).sub(sLj.div(max(standPress, 0.001))).mul(1.15));
        const one = frac.mul(frac).mul(0.5);
        const expect = float(1).sub(float(1).sub(one).mul(float(1).sub(one)));
        const thick = saturate(float(1).sub(pow(float(1).sub(saturate(expect)), float(1).div(max(mu, 0.06)).mul(extinct))));
        alpha.assign((farOnly ? thick : mix(strand, thick, farK).mul(nearMask)).mul(giveFade).mul(grassV));
      });
      If(alpha.lessThan(0.01), () => { Discard(); });
      if (useDither) {
        // 16-level ordered Bayer stipple replaces 4-level MSAA alphaToCoverage on 1x tile GPUs
        If(isFloor.not().and(alpha.lessThan(bayer16(screenCoordinate.xy))), () => { Discard(); });
      }

      // ---- sun visibility FIRST so sunlit fragments skip shade and shadowed fragments skip the entire lit tree
      const shellTaps = !farOnly && !useDither ? 2 : 1;
      const vis = float(1).toVar();
      If(p.x.greaterThan(WALL_X + 8), () => {
        vis.assign(groundVis(sh, p, vH.add(0.02), shellTaps));
      }).Else(() => {
        const ceil = sh.terrain.ceilingAt(p.xz);
        const ceilVis = smoothstep(ceil.sub(0.09), ceil.add(0.09), vH.add(0.02).add(smoothstep(lift0, lift1, dist).mul(farVisVal)));
        const d = p.xz.sub(sh.dyn.center.xz);
        const farD = smoothstep(sh.dyn.halfWidth * 0.62, sh.dyn.halfWidth * 0.74, max(abs(d.x), abs(d.y)));
        vis.assign(ceilVis);
        If(farD.lessThan(0.999).and(ceilVis.greaterThan(0.001)), () => {
          vis.assign(mix(sh.dyn.visibilitySmooth(p, shellTaps).mul(ceilVis), ceilVis, farD));
        });
      });

      const sc0 = mix(sL, sL.mul(0.6).add(rel.mul(0.4)), float(1).sub(farK));
      const sc = max(mix(sc0, max(sc0, float(MEADOW.shellFarS)), smoothstep(lift0, lift1, dist)),
        float(MEADOW.shellNearFloorS).mul(float(1).sub(smoothstep(MEADOW.shellNear[0], MEADOW.shellNear[1], dist))));
      const Vin = V.negate();

      // ---- lit canopy (only evaluated where vis > 0)
      const litOut = vec3(0, 0, 0).toVar();
      If(vis.greaterThan(0.001), () => {
        const c = canopyAt(sc, tone).toVar();
        c.assign(c.mul(mix(float(MEADOW.tuftVary[0]), float(MEADOW.tuftVary[1]), clump.w)).mul(mix(float(0.9), float(1.08), r2.mul(float(1).sub(farK)))).mul(mix(float(MEADOW.tuftPocketShade), float(1.04), tk))
          .mul(mix(float(MEADOW.tuftLit[0]), mix(float(1), float(MEADOW.tuftLit[1]), 0.4), tuftSun))
          .mul(mix(float(1), float(MEADOW.hollowShade), holX.mul(mix(float(0.45), float(1), tuftSee)))));
        c.assign(c.mul(domeLight(clump, pow(sL, 1.3))));
        const up = smoothstep(0.45, 1.0, sc);
        c.assign(c.add(col(MEADOW.gust).mul(MEADOW.gustGain).mul(gust).mul(up)));
        c.assign(c.add(translucency(Vin, gust).mul(up).mul(c.g.mul(1.6).add(0.2))));
        c.assign(c.add(tipGlow(V, nrm).mul(up).mul(grazeOf(V, nrm)).mul(0.4)));
        const farD = smoothstep(MEADOW.driftPatchAt[0], MEADOW.driftPatchAt[1], dist);
        const sk = skim(mu);
        const cacheA: N = cache ? cache.sampleA(p.xz) : null;
        const { patch: dpv, rawHeart } = cache
          ? driftPatchFromCache(cacheA.x, cacheA.y, vDrift, dist, sk)
          : driftPatchWithHeart(p.xz, vDrift, dist, sk);
        const dp: N = dpv.x.mul(mix(up, smoothstep(0.12, 0.45, sc), farD.mul(sk)));
        const bloomVal: N = cache
          ? bloomInFromRaw(cacheA.z, mix(float(MEADOW.flowerScatter), float(MEADOW.flowerDrift), vDrift).mul(0.86))
          : bloomIn(p.xz, mix(float(MEADOW.flowerScatter), float(MEADOW.flowerDrift), vDrift).mul(0.86));
        const patchK: N = max(max(rawHeart, smoothstep(MEADOW.patchLitDrift[0], MEADOW.patchLitDrift[1], vDrift).mul(MEADOW.patchLitRound)), bloomVal.mul(MEADOW.bloomLit)).mul(MEADOW.heartGlow).mul(smoothstep(0.1, 0.5, sc)).mul(0.85);
        c.assign(c.mul(mix(vec3(1, 1, 1), vec3(...MEADOW.patchLift), patchK)));
        c.assign(mix(c, max(c, col(MEADOW.patchFloor)), patchK.mul(MEADOW.patchFloorAmt).mul(smoothstep(MEADOW.patchFloorAt[0], MEADOW.patchFloorAt[1], dist))));
        c.assign(mix(c, driftColor(dist, sk, dpv.y), dp));

        if (!farOnly) {
          If(hasTrail, () => {
            const pressedLit = canopyAt(float(0.58).add(rel.mul(0.2)), tone).mul(mix(float(0.62), float(0.82), r2));
            const bite = smoothstep(0.42, 0.7, vnoise2(p.xz.div(0.33).add(vec2(15.2, 4.1))).mul(0.65).add(vnoise2(p.xz.div(0.12).add(vec2(2.8, 11.6))).mul(0.35)));
            const laidK = smoothstep(0.04, 0.35, trench.add(part.mul(MEADOW.shoulderLaid).mul(bite)));
            c.assign(mix(c, mix(pressedLit.mul(mix(float(0.85), float(1), smoothstep(0.0, 0.3, sL))), col(MEADOW.trail), crease.mul(MEADOW.trailDark)), laidK));
            const streak = smoothstep(0.35, 0.75, vnoise2(vec2(dot(p.xz, trPush).mul(1.7), (p.x.mul(trPush.y).sub(p.z.mul(trPush.x))).mul(4.5))));
            const floorK = float(1).sub(smoothstep(0.0, 0.3, sL));
            c.assign(c.mul(float(1).sub(streak.mul(0.12).mul(laidK).mul(floorK))));
            c.assign(c.mul(float(1).sub(crease.mul(MEADOW.trenchShade).mul(smoothstep(0.0, 0.3, sL)))));
            const lip = saturate(trench.sub(crease).mul(1.6).add(part));
            const sunSide = dot(trPush, normalize(sunDirNode.xz));
            c.assign(c.mul(lip.mul(sunSide).mul(MEADOW.lipLight).add(1)));
            c.assign(c.mul(float(1).sub(part.mul(MEADOW.shoulderShade))));
          });
        }

        c.assign(farGold(c.mul(vLight), dist, sk));
        if (cache) {
          If(dist.greaterThan(MEADOW.grainFrom[0]), () => {
            const grain = swardGrainFromParts(cacheC.x, cacheC.y, dist.mul(meadowFrame.pxAngle)).mul(smoothstep(MEADOW.grainFrom[0], MEADOW.grainFrom[1], dist));
            c.assign(c.mul(float(1).add(grain.mul(MEADOW.grainAmt))));
          });
          If(dist.greaterThan(MEADOW.farMassAt[0]), () => {
            c.assign(c.mul(mix(vec3(1, 1, 1), vec3(...MEADOW.farMassTint), farMassFactorFromRaw(cacheA.w, dist))));
          });
          const cacheB = cache.sampleB(p.xz);
          const farK2 = smoothstep(MEADOW.patchNear[0], MEADOW.patchNear[1], dist);
          c.assign(mix(c, col(MEADOW.farStroke).mul(vLight), cacheB.x.mul(farK2).mul(MEADOW.farStrokeAmt)));
          c.assign(mix(c, col(MEADOW.farBloom).mul(vLight), farBloomFromBase(cacheB.y, dist).mul(MEADOW.farBloomAmt)));
          const pp = cacheB.z.mul(farK2);
          c.assign(mix(c, col(MEADOW.patch).mul(vLight), pow(pp, 1.5).mul(MEADOW.patchAmt)));
          const farLift = mix(float(1), float(farLiftVal), smoothstep(lift0, lift1, dist));
          const nearBodyBase = mix(vec3(...MEADOW.nearBodyTint).mul(mix(float(MEADOW.nearBodyClose), float(nearBodyVal), smoothstep(MEADOW.nearBodyCloseAt[0], MEADOW.nearBodyCloseAt[1], dist))), vec3(1, 1, 1), smoothstep(nb0, nb1, dist))
            .mul(nearMottleFromRaw(cacheB.w, dist));
          litOut.assign(c.mul(farLift).mul(nearBodyBase));
        } else {
          If(dist.greaterThan(MEADOW.grainFrom[0]), () => {
            const grain = swardGrain(p.xz, dist.mul(meadowFrame.pxAngle)).mul(smoothstep(MEADOW.grainFrom[0], MEADOW.grainFrom[1], dist));
            c.assign(c.mul(float(1).add(grain.mul(MEADOW.grainAmt))));
          });
          If(dist.greaterThan(MEADOW.farMassAt[0]), () => {
            c.assign(c.mul(farMass(p.xz, dist)));
          });
          If(dist.greaterThan(MEADOW.patchNear[0]), () => {
            const farK2 = smoothstep(MEADOW.patchNear[0], MEADOW.patchNear[1], dist);
            c.assign(mix(c, col(MEADOW.farStroke).mul(vLight), farStroke(p.xz).mul(farK2).mul(MEADOW.farStrokeAmt)));
          });
          If(dist.greaterThan(MEADOW.farBloomAt[0]), () => {
            c.assign(mix(c, col(MEADOW.farBloom).mul(vLight), farBloom(p.xz, vDrift, dist).mul(MEADOW.farBloomAmt)));
          });
          If(dist.greaterThan(MEADOW.patchNear[0]), () => {
            const farK2 = smoothstep(MEADOW.patchNear[0], MEADOW.patchNear[1], dist);
            const pp = palePatch(p.xz, vDrift).mul(farK2);
            c.assign(mix(c, col(MEADOW.patch).mul(vLight), pow(pp, 1.5).mul(MEADOW.patchAmt)));
          });
          const farLift = mix(float(1), float(farLiftVal), smoothstep(lift0, lift1, dist));
          const nearBodyBase = mix(vec3(...MEADOW.nearBodyTint).mul(mix(float(MEADOW.nearBodyClose), float(nearBodyVal), smoothstep(MEADOW.nearBodyCloseAt[0], MEADOW.nearBodyCloseAt[1], dist))), vec3(1, 1, 1), smoothstep(nb0, nb1, dist)).toVar();
          If(dist.lessThan(MEADOW.mottleFar[1]), () => {
            nearBodyBase.assign(nearBodyBase.mul(nearMottle(p.xz, dist)));
          });
          litOut.assign(c.mul(farLift).mul(nearBodyBase));
        }
      });

      // ---- shaded canopy (only evaluated where vis < 1)
      const shadeOut = vec3(0, 0, 0).toVar();
      If(vis.lessThan(0.999), () => {
        const skyK = mix(float(MEADOW.shadeVary[0]), float(MEADOW.shadeVary[1]), clump.w.mul(0.4).add(r2.mul(0.35)).add(clump.z.mul(0.25)));
        const shC = fieldShadow(sL).mul(vLight.mul(0.4).add(0.6)).mul(skyK).mul(sL.mul(0.35).add(0.85)).mul(farOnly ? float(1) : float(1).sub(crease.mul(MEADOW.trailShadeDark))).toVar();
        if (!farOnly) {
          If(dist.lessThan(34).and(tuftSee.greaterThan(0.001)).and(vDrift.greaterThan(0.001)), () => {
            shC.assign(mix(shC, col(MEADOW.flowerShade), vDrift.mul(smoothstep(0.12, 0.45, sc)).mul(smoothstep(MEADOW.flowerShadePool[0], MEADOW.flowerShadePool[1], vnoise2(p.xz.div(0.8).add(vec2(7.1, 2.9))).mul(0.7).add(vnoise2(p.xz.div(0.27).add(vec2(3.3, 9.6))).mul(0.3)))).mul(MEADOW.flowerShadePatch).mul(tuftSee).mul(float(1).sub(smoothstep(14, 34, dist)))
              .mul(float(1).sub(saturate(trench.add(part).mul(4))))));
          });
        }
        shadeOut.assign(shC);
      });

      let out: N = mix(shadeOut, litOut, vis);
      out = mix(farMeadowColor(Vin), out, hazeTransmit(p));
      If(nonFinite(out.x).or(nonFinite(out.y)).or(nonFinite(out.z)).or(nonFinite(alpha)), () => { Discard(); });
      return vec4(out, alpha);
    })();
    const { giOn, useMrt } = sceneMrtFlags(useDither ? 1 : 4);
    if (useMrt) {
      m.mrtNode = giOn
        ? mrt({ gbuf: vec4(vRel, 1), nrm: vec4((normalize(vN) as N).mul(0.5).add(0.5), 1) })
        : mrt({ gbuf: vec4(vRel, 1) });
    }
    return m;
  }

  update(cam: Vector3, heightAt?: (x: number, z: number) => number) {
    const o0 = this.off0.value as Vector3;
    const o1 = this.off1.value as Vector3;
    o0.set(Math.round(cam.x / (2 * S0)) * 2 * S0, 0, Math.round(cam.z / (2 * S0)) * 2 * S0);
    o1.set(Math.round(cam.x / (2 * S1)) * 2 * S1, 0, Math.round(cam.z / (2 * S1)) * 2 * S1);
    const maxR = MEADOW.shellFade[1] + 6;
    for (const t of this.tiles) {
      const off = t.lod === 0 ? o0 : o1;
      const wx = off.x + t.lcx;
      const wz = off.z + t.lcz;
      const hw = t.halfW;
      const dMin = Math.hypot(wx - cam.x, wz - cam.z) - hw * Math.SQRT2;
      t.mesh.visible = dMin <= maxR;
      if (!t.mesh.visible) continue;
      const bs = t.geo.boundingSphere!;
      if (heightAt) {
        // 3x3 heightfield sample grid prevents false frustum culling on ridges/valleys inside a tile
        let yMin = Infinity, yMax = -Infinity;
        for (let sj = -1; sj <= 1; sj++) {
          for (let si = -1; si <= 1; si++) {
            const y = heightAt(wx + si * hw, wz + sj * hw);
            if (y < yMin) yMin = y;
            if (y > yMax) yMax = y;
          }
        }
        const cy = (yMin + yMax) * 0.5;
        const hy = (yMax - yMin) * 0.5 + 18;
        bs.center.set(wx, cy, wz);
        bs.radius = Math.hypot(hw + 2, hy, hw + 2);
      } else {
        bs.center.set(wx, cam.y, wz);
        bs.radius = Math.hypot(hw + 2, 300, hw + 2);
      }
    }
  }

  compute(renderer: WebGPURenderer) {
    renderer.compute(this.computeNode);
  }

  dispose() {
    for (let i = 0; i < this.tiles.length; i++) {
      const g = this.tiles[i].geo;
      // Shared position attribute disposed once on tile 0
      if (i > 0) g.deleteAttribute('position');
      g.dispose();
    }
    for (const m of this.mats) m.dispose();
  }
}
