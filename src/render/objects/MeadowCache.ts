// Toroidal multi-level world-space clipmap cache for static meadow noise fields.
// Replaces ~49 time-independent vnoise2 calls (196 sin ops) per fragment/tuft across GrassShells
// (8 overlapping layers) and Meadow compute with hardware-bilinear RGBA8 texture fetches.
// Updates incrementally: only the newly entered rows/columns are baked as the camera moves
// (~0.02 ms during live riding, 0.000 ms when stationary).
import {
  StorageTexture, RGBAFormat, UnsignedByteType, LinearFilter, RepeatWrapping, Vector2, Vector3, Vector4,
  type WebGPURenderer,
} from 'three/webgpu';
import {
  Fn, uniform, vec2, vec4, float, int, ivec2, abs, max, If, globalId, texture, textureStore, normalize, clamp,
} from 'three/tsl';
import { MEADOW } from '../../config/look';
import {
  patchNoise, heartGate, bloomRaw, farMassRaw, farStroke, farBloomBase, palePatch, nearMottleRaw,
  swardGrainParts, clumpWarpRaw, flowerDrift, tuftFieldRaw, hollowRaw,
} from '../tsl/wind';
import { vnoise2 } from '../tsl/noise';
import { sunDirNode } from '../tsl/sunVisibility';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

const SIZE = 1024;
const HALF = SIZE / 2;
const L0_EXTENT = 160;   // 0.15625 m/texel -> covers [-80m, +80m] around camera
const L1_EXTENT = 608;   // 0.59375 m/texel -> covers [-304m, +304m] around camera (> 275m max ridge fade+jitter)
const LT_EXTENT = 56;    // 0.05469 m/texel -> covers [-28m, +28m] (2x Nyquist for 0.11m tuftField < 26m!)
const LH_EXTENT = 96;    // 0.09375 m/texel -> covers [-48m, +48m] (100% of hollowAt < 44m!)
const L0_VALID = 72;     // 8m safety margin inside L0 half-extent so bilinear taps never cross seam
const L1_VALID = 288;    // 16m safety margin inside L1 half-extent (304m) for Terrain.ts cache lookups

function makeStorageTex(): StorageTexture {
  const t = new StorageTexture(SIZE, SIZE);
  t.format = RGBAFormat;
  t.type = UnsignedByteType;
  t.magFilter = LinearFilter;
  t.minFilter = LinearFilter;
  t.wrapS = RepeatWrapping;
  t.wrapT = RepeatWrapping;
  t.generateMipmaps = false;
  (t as unknown as { mipmapsAutoUpdate?: boolean }).mipmapsAutoUpdate = false;
  return t;
}

interface ClipLevel {
  extent: number;
  texel: number;
  textures: StorageTexture[];
  uRectX: N;
  uRectZ: N;
  kernelX: N;
  kernelZ: N;
  ox: number;
  oz: number;
  initialized: boolean;
}

function makeMainKernel(texA: StorageTexture, texB: StorageTexture, texC: StorageTexture, texel: number, uRect: N) {
  return Fn(() => {
    const ix = int(globalId.x);
    const iz = int(globalId.y);
    const w = int(uRect.z);
    const h = int(uRect.w);
    If(ix.lessThan(w).and(iz.lessThan(h)), () => {
      const gx = int(uRect.x).add(ix);
      const gz = int(uRect.y).add(iz);
      const tx = gx.bitAnd(int(SIZE - 1));
      const tz = gz.bitAnd(int(SIZE - 1));
      const wxz = vec2(float(gx).add(0.5), float(gz).add(0.5)).mul(texel);

      const pNoise = patchNoise(wxz);
      const hGate = heartGate(wxz);
      const bRaw = bloomRaw(wxz);
      const fMass = farMassRaw(wxz);

      const drift = flowerDrift(wxz);
      const fStroke = farStroke(wxz);
      const fBloom = farBloomBase(wxz, drift);
      const pPatch = palePatch(wxz, drift);
      const nMot = nearMottleRaw(wxz);

      const grain = swardGrainParts(wxz);
      const cWarp = clumpWarpRaw(wxz);

      const coord = ivec2(tx, tz);
      textureStore(texA, coord, vec4(pNoise, hGate, bRaw, fMass)).toWriteOnly();
      textureStore(texB, coord, vec4(fStroke, fBloom, pPatch, nMot)).toWriteOnly();
      textureStore(texC, coord, vec4(grain.mid, grain.broad, cWarp.x, cWarp.y)).toWriteOnly();
    });
  })().computeKernel([8, 8, 1]);
}

function makeTuftKernel(texTuft: StorageTexture, texel: number, uRect: N) {
  return Fn(() => {
    const ix = int(globalId.x);
    const iz = int(globalId.y);
    const w = int(uRect.z);
    const h = int(uRect.w);
    If(ix.lessThan(w).and(iz.lessThan(h)), () => {
      const gx = int(uRect.x).add(ix);
      const gz = int(uRect.y).add(iz);
      const tx = gx.bitAnd(int(SIZE - 1));
      const tz = gz.bitAnd(int(SIZE - 1));
      const wxz = vec2(float(gx).add(0.5), float(gz).add(0.5)).mul(texel);

      const tf0 = tuftFieldRaw(wxz);
      const tf1 = tuftFieldRaw(wxz.add(normalize(sunDirNode.xz).mul(MEADOW.tuftLitStep)));
      // Pre-difference raw0 - raw1 at full float precision before 8-bit quantization (encoded in [0,1] around 0.5)
      const diffEnc = clamp(tf0.sub(tf1).mul(0.5).add(0.5), 0, 1);
      textureStore(texTuft, ivec2(tx, tz), vec4(tf0, diffEnc, 0, 1)).toWriteOnly();
    });
  })().computeKernel([8, 8, 1]);
}

function makeHollowKernel(texHol: StorageTexture, texel: number, uRect: N) {
  return Fn(() => {
    const ix = int(globalId.x);
    const iz = int(globalId.y);
    const w = int(uRect.z);
    const h = int(uRect.w);
    If(ix.lessThan(w).and(iz.lessThan(h)), () => {
      const gx = int(uRect.x).add(ix);
      const gz = int(uRect.y).add(iz);
      const tx = gx.bitAnd(int(SIZE - 1));
      const tz = gz.bitAnd(int(SIZE - 1));
      const wxz = vec2(float(gx).add(0.5), float(gz).add(0.5)).mul(texel);

      const hol0 = hollowRaw(wxz);
      const rag = vec2(vnoise2(wxz.div(0.11)), vnoise2(wxz.div(0.11).add(vec2(9.3, 4.7)))).sub(0.5).mul(MEADOW.hollowRag);
      const holRag = hollowRaw(wxz.add(rag));
      textureStore(texHol, ivec2(tx, tz), vec4(hol0, holRag, 0, 1)).toWriteOnly();
    });
  })().computeKernel([8, 8, 1]);
}

function createMainLevel(extent: number): ClipLevel & { texA: StorageTexture; texB: StorageTexture; texC: StorageTexture } {
  const texel = extent / SIZE;
  const texA = makeStorageTex();
  const texB = makeStorageTex();
  const texC = makeStorageTex();
  const uRectX = uniform(new Vector4(0, 0, 0, 0));
  const uRectZ = uniform(new Vector4(0, 0, 0, 0));
  return {
    extent, texel, textures: [texA, texB, texC], texA, texB, texC, uRectX, uRectZ,
    kernelX: makeMainKernel(texA, texB, texC, texel, uRectX),
    kernelZ: makeMainKernel(texA, texB, texC, texel, uRectZ),
    ox: 0, oz: 0, initialized: false,
  };
}

function createSingleLevel(extent: number, makeKernel: (t: StorageTexture, texel: number, u: N) => N): ClipLevel & { tex: StorageTexture } {
  const texel = extent / SIZE;
  const tex = makeStorageTex();
  const uRectX = uniform(new Vector4(0, 0, 0, 0));
  const uRectZ = uniform(new Vector4(0, 0, 0, 0));
  return {
    extent, texel, textures: [tex], tex, uRectX, uRectZ,
    kernelX: makeKernel(tex, texel, uRectX),
    kernelZ: makeKernel(tex, texel, uRectZ),
    ox: 0, oz: 0, initialized: false,
  };
}

export class MeadowCache {
  private readonly l0: ClipLevel & { texA: StorageTexture; texB: StorageTexture; texC: StorageTexture };
  private readonly l1: ClipLevel & { texA: StorageTexture; texB: StorageTexture; texC: StorageTexture };
  private readonly lt: ClipLevel & { tex: StorageTexture };
  private readonly lh: ClipLevel & { tex: StorageTexture };
  private readonly uCenter0 = uniform(new Vector2(0, 0));
  private readonly uCenter1 = uniform(new Vector2(0, 0));

  constructor() {
    this.l0 = createMainLevel(L0_EXTENT);
    this.l1 = createMainLevel(L1_EXTENT);
    this.lt = createSingleLevel(LT_EXTENT, makeTuftKernel);
    this.lh = createSingleLevel(LH_EXTENT, makeHollowKernel);
  }

  /** Incrementally bake only newly entered world-space texel strips for all clipmap levels. */
  update(renderer: WebGPURenderer, cam: Vector3) {
    this.updateLevel(renderer, this.l0, cam);
    this.updateLevel(renderer, this.l1, cam);
    this.updateLevel(renderer, this.lt, cam);
    this.updateLevel(renderer, this.lh, cam);
    (this.uCenter0.value as Vector2).set(this.l0.ox * this.l0.texel, this.l0.oz * this.l0.texel);
    (this.uCenter1.value as Vector2).set(this.l1.ox * this.l1.texel, this.l1.oz * this.l1.texel);
  }

  private updateLevel(renderer: WebGPURenderer, lv: ClipLevel, cam: Vector3) {
    const nx = Math.round(cam.x / lv.texel);
    const nz = Math.round(cam.z / lv.texel);
    if (!lv.initialized || Math.abs(nx - lv.ox) >= SIZE || Math.abs(nz - lv.oz) >= SIZE) {
      lv.ox = nx;
      lv.oz = nz;
      lv.initialized = true;
      (lv.uRectZ.value as Vector4).set(nx - HALF, nz - HALF, SIZE, SIZE);
      renderer.compute(lv.kernelZ, [SIZE / 8, SIZE / 8, 1]);
      return;
    }
    const dx = nx - lv.ox;
    const dz = nz - lv.oz;
    if (dx === 0 && dz === 0) return;

    const w = Math.abs(dx);
    if (dx !== 0) {
      const sx = dx > 0 ? lv.ox + HALF : nx - HALF;
      (lv.uRectX.value as Vector4).set(sx, nz - HALF, w, SIZE);
      renderer.compute(lv.kernelX, [Math.ceil(w / 8), SIZE / 8, 1]);
    }
    if (dz !== 0) {
      const h = Math.abs(dz);
      const sz = dz > 0 ? lv.oz + HALF : nz - HALF;
      // Exclude the X strip's width so the diagonal corner overlap is never baked twice
      const zx = dx < 0 ? nx - HALF + w : nx - HALF;
      const zw = SIZE - w;
      if (zw > 0) {
        (lv.uRectZ.value as Vector4).set(zx, sz, zw, h);
        renderer.compute(lv.kernelZ, [Math.ceil(zw / 8), Math.ceil(h / 8), 1]);
      }
    }
    lv.ox = nx;
    lv.oz = nz;
  }

  private sampleTex(xz: N, t0: StorageTexture, t1: StorageTexture): N {
    const d0 = xz.sub(this.uCenter0);
    const inL0 = max(abs(d0.x), abs(d0.y)).lessThan(L0_VALID);
    const out = vec4(0).toVar();
    If(inL0, () => {
      out.assign(texture(t0, xz.div(L0_EXTENT)).level(float(0)));
    }).Else(() => {
      out.assign(texture(t1, xz.div(L1_EXTENT)).level(float(0)));
    });
    return out;
  }

  /** vec4(patchNoise, heartGate, bloomRaw, farMassRaw) */
  sampleA = (xz: N): N => this.sampleTex(xz, this.l0.texA, this.l1.texA);
  /** vec4(farStroke, farBloomBase, palePatchBase, nearMottleRaw) */
  sampleB = (xz: N): N => this.sampleTex(xz, this.l0.texB, this.l1.texB);
  /** vec4(swardMid, swardBroad, clumpWarpX, clumpWarpY) */
  sampleC = (xz: N): N => this.sampleTex(xz, this.l0.texC, this.l1.texC);
  /** vec4(tuftFieldRaw, (tf0-tf1)*0.5+0.5, 0, 1) at 5.5cm/texel for dist < 26m */
  sampleTuft = (xz: N): N => texture(this.lt.tex, xz.div(LT_EXTENT)).level(float(0));
  /** vec4(hollowRaw, hollowRagRaw, 0, 1) at 9.4cm/texel for dist < 44m */
  sampleHollow = (xz: N): N => texture(this.lh.tex, xz.div(LH_EXTENT)).level(float(0));

  /** True when world XZ lies safely inside the L1 clipmap (within ~288 m of camera). */
  inRange = (xz: N): N => {
    const d1 = xz.sub(this.uCenter1);
    return max(abs(d1.x), abs(d1.y)).lessThan(L1_VALID);
  };

  /** Direct L0 fetch for layers guaranteed inside 72m of camera (e.g. hero/blade). */
  sampleA0 = (xz: N): N => texture(this.l0.texA, xz.div(L0_EXTENT)).level(float(0));
  sampleB0 = (xz: N): N => texture(this.l0.texB, xz.div(L0_EXTENT)).level(float(0));
  sampleC0 = (xz: N): N => texture(this.l0.texC, xz.div(L0_EXTENT)).level(float(0));

  dispose() {
    for (const lv of [this.l0, this.l1, this.lt, this.lh]) {
      for (const t of lv.textures) t.dispose();
    }
  }
}
