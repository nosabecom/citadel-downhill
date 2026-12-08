// Spruce forest along the western meadow rim and out across the valley floor: ~600 four-tree copses
// (2,400 trees) in ONE instanced draw call, each an octahedral depth-parallax impostor.
//
// The atlas (blender/mountains/bake_tree_impostors.py) holds an 8 x 8 upper-hemisphere octahedral
// grid of orthographic captures of one copse: albedo + coverage, and world normal + axial depth.
// Per instance the vertex stage finds the three captures surrounding the view direction and their
// barycentric weights; per fragment each capture is re-projected through its own depth (two
// parallax steps, exactly the baker's verified far pass) and the three are blended. The card is cut
// into the baker's eight horizontal strips, each only as wide as the copse ever is in that band, so
// most of the empty quad is never rasterised.
//
// Copses are world-fixed and wrap toroidally along the valley, so the same draw serves the Descent
// and Endless; they stand on the real terrain height sampled on the GPU.
import {
  InstancedBufferGeometry, InstancedBufferAttribute, Float32BufferAttribute, Mesh, MeshBasicNodeMaterial, DoubleSide, Group, TextureLoader,
  SRGBColorSpace, NoColorSpace, LinearFilter, LinearMipmapLinearFilter, ClampToEdgeWrapping, type BufferGeometry, type Texture,
} from 'three/webgpu';
import {
  Fn, attribute, cameraPosition, normalize, saturate, mix, float, vec2, vec3, vec4, dot, max, min, abs, floor, cross, cos, sin, length, clamp,
  smoothstep, texture, textureLoad, ivec2, varying, select, log2, screenSize, positionWorld, fwidth, fract, exp2, If,
} from 'three/tsl';
import { SUN_COLOR } from '../../config/look';
import { PINES } from '../../config/horizonLook';
import { col } from '../tsl/palette';
import { sunDirNode } from '../tsl/sunVisibility';
import { hazeTransmit, hazeColor, endlessVeil } from '../tsl/aerial';
import { vnoise2 } from '../tsl/noise';
import { farMeadowColor, skyColor } from '../tsl/skyColor';
import type { TerrainGPU } from '../tsl/terrainSample';
import { meadowFrame } from './Meadow';
import { mulberry32, fbm, vnoise } from '../../core/rng';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

interface ImpostorView { strip_intervals: ([number, number] | null)[] }
export interface ImpostorData {
  center: [number, number, number];
  radius: number;
  width: number;
  grid: [number, number];
  cell_px: number;
  atlas_px: [number, number];
  views: ImpostorView[];
}

export interface PineAssets { albedo: Texture; geometry: Texture; data: ImpostorData }

const DIR = 'assets/impostors/';

/** Fetch the atlas pair and its metadata; null when the bake is not on disk (the forest is skipped). */
export async function loadPineImpostor(): Promise<PineAssets | null> {
  const base = (import.meta.env.BASE_URL || '/') + DIR;
  try {
    const res = await fetch(base + 'pine_impostor_data.json');
    if (!res.ok) return null;
    const data = (await res.json()) as ImpostorData;
    if (!data?.views || data.views.length !== data.grid[0] * data.grid[1]) return null;
    const loader = new TextureLoader();
    const [albedo, geometry] = await Promise.all([
      loader.loadAsync(base + 'pine_impostor_albedo_alpha.png'),
      loader.loadAsync(base + 'pine_impostor_normal_depth.png'),
    ]);
    // straight (non-premultiplied) sRGB colour with linear coverage; normals and depth are data
    albedo.colorSpace = SRGBColorSpace;
    geometry.colorSpace = NoColorSpace;
    for (const t of [albedo, geometry]) {
      t.flipY = false;
      t.premultiplyAlpha = false;
      t.wrapS = t.wrapT = ClampToEdgeWrapping;
      t.magFilter = LinearFilter;
      t.minFilter = LinearMipmapLinearFilter;
      t.generateMipmaps = true;
      t.anisotropy = 16;
      t.needsUpdate = true;
    }
    return { albedo, geometry, data };
  } catch {
    return null;
  }
}

/** Eight top-down strips; `card` = (u, v) in the capture cell. Strips empty in every capture are dropped. */
function stripGeometry(data: ImpostorData) {
  const bands = data.views[0].strip_intervals.length;
  const pad = 10 / data.cell_px; // parallax + mip support (the baker pads by 8 texels)
  const card: number[] = [], idx: number[] = [];
  for (let b = 0; b < bands; b++) {
    let lo = 1, hi = 0;
    for (const v of data.views) { const s = v.strip_intervals[b]; if (s) { lo = Math.min(lo, s[0]); hi = Math.max(hi, s[1]); } }
    if (hi <= lo) continue;
    lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
    const o = card.length / 2;
    card.push(lo, b / bands, hi, b / bands, lo, (b + 1) / bands, hi, (b + 1) / bands);
    idx.push(o, o + 2, o + 1, o + 1, o + 2, o + 3);
  }
  const g = new InstancedBufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(new Float32Array((card.length / 2) * 3), 3));
  g.setAttribute('card', new Float32BufferAttribute(card, 2));
  g.setIndex(idx);
  return g;
}

/**
 * Where the copses stand: gathered into stands with clearings between, thickest along the meadow
 * rim where they read as individual spruces (frame 11), thinning into scattered groups on the far
 * valley floor. Deterministic. Returns (x, z in the tile, yaw, scale) per copse.
 */
const ss = (v: number, a: number, b: number) => {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function scatter(count: number): Float32Array {
  const rnd = mulberry32(90417);
  const out = new Float32Array(count * 4);
  const span = PINES.xNear - PINES.xFar;
  // the clearing noise, sampled once round the tile: its `clearing` quantile is the level below which the rim stands open
  const cl = (PINES.tileZ / (Math.PI * 2)) / PINES.clearingLen;
  const gapAt = (a: number) => vnoise(Math.cos(a) * cl + 31.7, Math.sin(a) * cl + 5.3, 47) * 0.7 + vnoise(Math.cos(a) * cl * 2.7, Math.sin(a) * cl * 2.7 + 11.1, 53) * 0.3;
  const levels = Array.from({ length: 720 }, (_, i) => gapAt((i / 720) * Math.PI * 2)).sort((p, q) => p - q);
  const gapLevel = levels[Math.floor(levels.length * PINES.clearing)];
  let n = 0, guard = 0;
  while (n < count && guard++ < count * 400) {
    // bias toward the rim: two thirds of the candidates fall in the nearest third of the span
    const u = rnd();
    const x = PINES.xNear - span * Math.pow(u, 1.9);
    const z = rnd() * PINES.tileZ;
    // tile-periodic stand mask (so the wrap never cuts a stand in half)
    const a = (z / PINES.tileZ) * Math.PI * 2;
    const px = x / 260, pz1 = Math.cos(a) * (PINES.tileZ / (Math.PI * 2)) / 260, pz2 = Math.sin(a) * (PINES.tileZ / (Math.PI * 2)) / 260;
    const stand = fbm(px + pz1 * 0.7, pz2 + px * 0.3, 3, 11) * 0.7 + vnoise(px * 3.1 + pz1 * 2.3, pz2 * 3.1, 29) * 0.3;
    // the rim belt carries the forest; out on the valley floor only the strongest stands survive,
    // so the plain stays open meadow with a few dark groves on it rather than an even sprinkle
    const afield = Math.min(1, (PINES.xNear - x) / 620);
    // Along the meadow's western rim the spruce closes into a dark treeline, but not an unbroken
    // one: clearings open in it (tile-periodic, like the stands), so the horizon is forest, gap,
    // forest, with the range showing through.
    const open = 1 - ss(gapAt(a), gapLevel - 0.035, gapLevel + 0.035);
    // small glades inside the stands: hillside shows between the trunks, not only between stands
    const gl = (PINES.tileZ / (Math.PI * 2)) / PINES.gladeLen;
    const glade = vnoise(Math.cos(a) * gl + x / PINES.gladeLen, Math.sin(a) * gl + 3.7, 71);
    if (glade < PINES.glade) continue;
    const rim = Math.exp(-(((PINES.xNear - x) / 210) ** 2));
    const keep = ((stand - (0.45 + afield * 0.17)) * (6 + afield * 6) + (1 - afield) * 0.3 + rim * PINES.rimDensity) * (1 - open * rim);
    if (rnd() > keep) continue;
    // height runs in stands: an old stand towers, the young growth beside a clearing is half its
    // height, and within a stand each copse still differs a little
    const age = fbm(px * 4.3 + pz1 * 3.1 + 7.9, pz2 * 4.3 + 2.2, 2, 61);
    const stood = ss(age, 0.3, 0.7) * (1 - open * 0.6);
    const big = PINES.standShare * stood + (1 - PINES.standShare) * rnd();
    out.set([x, z, rnd() * Math.PI * 2, PINES.scale[0] + (PINES.scale[1] - PINES.scale[0]) * big * big], n * 4);
    n++;
  }
  return out.subarray(0, n * 4);
}

export class PineForest {
  readonly group = new Group();
  readonly mesh: Mesh | null = null;
  readonly copses: number = 0;
  private highFidelity = true;

  constructor(assets: PineAssets | null, terrain: TerrainGPU, highFidelity = true) {
    this.group.name = 'PineForest';
    this.highFidelity = highFidelity;
    if (!assets) return;
    if (!highFidelity) {
      // Every PineForest atlas read uses explicit .level(lod) where 16x aniso adds sampler overhead with zero benefit
      assets.albedo.anisotropy = 1;
      assets.geometry.anisotropy = 1;
      assets.albedo.needsUpdate = true;
      assets.geometry.needsUpdate = true;
    }
    const { data } = assets;
    const inst = scatter(highFidelity ? PINES.count : Math.round(PINES.count * 0.55));
    this.copses = inst.length / 4;
    const geo = stripGeometry(data);
    geo.setAttribute('copse', new InstancedBufferAttribute(inst, 4));
    geo.instanceCount = this.copses;
    const mesh = new Mesh(geo as unknown as BufferGeometry, this.material(assets, terrain, highFidelity));
    mesh.frustumCulled = false;
    mesh.renderOrder = 3;
    mesh.name = 'pine-forest';
    this.mesh = mesh;
    this.group.add(mesh);
  }

  /** The forest stands on whichever terrain is current (Descent or the Endless window). */
  setTerrain(assets: PineAssets | null, terrain: TerrainGPU) {
    if (this.mesh && assets) this.mesh.material = this.material(assets, terrain, this.highFidelity);
  }

  private material(assets: PineAssets, T: TerrainGPU, highFidelity = true) {
    const { albedo, geometry, data } = assets;
    const GRID = data.grid[0], CELL = data.cell_px, ATLAS = data.atlas_px[0];
    const WIDTH = data.width, RADIUS = data.radius;
    const C = data.center;
    const m = new MeshBasicNodeMaterial();
    m.name = 'Alpine_Pine';
    m.side = DoubleSide;
    m.alphaToCoverage = true;
    m.alphaTest = 0.34;

    // ---------------- vertex: place the copse, pick the three captures, build the card ----------------
    const copse = attribute('copse', 'vec4');
    const card = attribute('card', 'vec2');
    const L = float(PINES.tileZ);
    // toroidal wrap along the valley, centred a little ahead of the camera
    const zc = cameraPosition.z.sub(PINES.tileZ * 0.22);
    const dz0 = copse.y.sub(zc).add(L.mul(0.5));
    const dz = dz0.sub(L.mul(floor(dz0.div(L)))).sub(L.mul(0.5));
    const wz = zc.add(dz);
    const s = copse.w.mul(float(1).sub(smoothstep(PINES.tileZ * 0.5 - 220, PINES.tileZ * 0.5 - 40, abs(dz))));
    const ground = T.heightAt(vec2(copse.x, wz)).sub(s.mul(0.5));
    const cy = cos(copse.z), sy = sin(copse.z);
    /** Copse-local -> world (rotation about Y by the instance yaw). */
    const toWorld = (v: N): N => vec3(v.x.mul(cy).add(v.z.mul(sy)), v.y, v.z.mul(cy).sub(v.x.mul(sy)));
    const toLocal = (v: N): N => vec3(v.x.mul(cy).sub(v.z.mul(sy)), v.y, v.z.mul(cy).add(v.x.mul(sy)));
    const centerW = vec3(copse.x, ground, wz).add(toWorld(vec3(C[0], C[1], C[2])).mul(s));
    const toCam = toLocal(cameraPosition.sub(centerW)).div(max(s, 0.001)); // copse units
    const dist = length(toCam);
    const dir0 = toCam.div(max(dist, 0.001));
    // the atlas covers the upper hemisphere: views from below reuse the horizon ring
    const out: N = normalize(vec3(dir0.x, max(dir0.y, 0.02), dir0.z));
    const right: N = normalize(vec3(out.z, 0, out.x.negate()));
    const up: N = cross(out, right);
    // crown width varies copse to copse (the image is stretched, the parallax stays in copse units)
    const aspect = fract(copse.z.mul(3.71).add(copse.w.mul(1.3))).mul(PINES.widthVary * 2).add(1 - PINES.widthVary);
    const plane: N = right.mul(card.x.sub(0.5).mul(aspect)).add(up.mul(float(0.5).sub(card.y))).mul(WIDTH);
    m.positionNode = centerW.add(toWorld(plane).mul(s));

    // octahedral encode -> grid coordinates of the three nearest captures and their weights
    const Lsum = abs(out.x).add(out.y).add(abs(out.z));
    const g: N = vec2(out.x.add(out.z), out.x.sub(out.z)).div(Lsum).mul(0.5).add(0.5).mul(GRID - 1);
    const ij: N = min(floor(g), float(GRID - 2));
    const stw: N = g.sub(ij);
    const lower = stw.x.add(stw.y).lessThanEqual(1);
    const w0Raw = select(lower, float(1).sub(stw.x).sub(stw.y), stw.x.add(stw.y).sub(1));
    const w1Raw = select(lower, stw.x, float(1).sub(stw.x));
    const w2Raw = select(lower, stw.y, float(1).sub(stw.y));
    const t0Raw: N = select(lower, ij, ij.add(1));
    const t1Raw: N = select(lower, ij.add(vec2(1, 0)), ij.add(vec2(0, 1)));
    const t2Raw: N = select(lower, ij.add(vec2(0, 1)), ij.add(vec2(1, 0)));
    // Sort so slot 0 always carries the dominant octahedral view (and slot 1 the runner-up)
    const swap01 = w1Raw.greaterThan(w0Raw);
    const w0a = select(swap01, w1Raw, w0Raw), t0a: N = select(swap01, t1Raw, t0Raw);
    const w1a = select(swap01, w0Raw, w1Raw), t1a: N = select(swap01, t0Raw, t1Raw);
    const swap02 = w2Raw.greaterThan(w0a);
    const w0 = select(swap02, w2Raw, w0a), t0: N = select(swap02, t2Raw, t0a);
    const w2a = select(swap02, w0a, w2Raw), t2a: N = select(swap02, t0a, t2Raw);
    const swap12 = w2a.greaterThan(w1a);
    const w1 = select(swap12, w2a, w1a), t1: N = select(swap12, t2a, t1a);
    const w2 = select(swap12, w1a, w2a), t2: N = select(swap12, t1a, t2a);

    const vOut: N = varying(vec4(out, dist), 'vPineOut');
    const vW: N = varying(vec3(w0, w1, w2), 'vPineW');
    const vT01: N = varying(vec4(t0, t1), 'vPineT01');
    const vT2: N = varying(vec4(t2, s, copse.z), 'vPineT2');
    const vCard: N = varying(card, 'vPineCard');
    const vHeight: N = varying(float(0.5).sub(card.y).mul(up.y).mul(WIDTH).add(C[1]).div(C[1] * 2), 'vPineH');

    /** Per-copse seed (the yaw is uniform random): value and hue spread between stands. */
    const vSeed: N = varying(fract(copse.z.mul(7.13).add(copse.x.mul(0.0137))), 'vPineSeed');

    // ---------------- fragment: depth-parallax re-projection of three captures ----------------
    const shaded = Fn(() => {
      const o: N = normalize(vOut.xyz);
      const d: N = vOut.w;
      const r: N = normalize(vec3(o.z, 0, o.x.negate()));
      const u: N = cross(o, r);
      const pl: N = r.mul(vCard.x.sub(0.5)).add(u.mul(float(0.5).sub(vCard.y))).mul(WIDTH);
      const ray: N = pl.div(max(d, 1)).sub(o);
      // colour LOD from the card's size on screen, biased sharp: at 0 bias a 350 m copse fell to a
      // 32 px mip and its branch tiers and crown shading averaged away. The gutter is safe to level 3.
      const cardPx = float(WIDTH).mul(vT2.z).div(max(d.mul(vT2.z), 1)).mul(screenSize.y).div(meadowFrame.tanHalfFov.mul(2));
      const lod = clamp(log2(float(CELL).div(max(cardPx, 1))).add(PINES.lodBias), 0, 3);
      // the crown is read from a blurrier mip of the coverage: its gradient points into each tree,
      // so its negative is the crown's outward lean, valid at every distance
      const lodC = clamp(lod.add(2.2), 0, 3.6);
      const step: N = exp2(lodC).mul(1.25).div(ATLAS);
      const yaw: N = vT2.w;
      const cyf = cos(yaw), syf = sin(yaw);
      const acc: N = vec4(0, 0, 0, 0).toVar();
      const nrm: N = vec3(0, 0, 0).toVar();
      const crown: N = vec3(0, 0, 0).toVar();
      const dense: N = float(0).toVar();
      const tiles: N[] = [vT01.xy, vT01.zw, vT2.xy];
      const weights: N[] = [vW.x, vW.y, vW.z];
      const parallaxSteps = highFidelity ? 2 : 1;
      const sampleCapture = (k: number, doCrown: boolean, wk: N) => {
        const tile: N = floor(tiles[k].add(0.5));
        // capture basis, decoded from its grid node (matches the baked table to 1e-15)
        const a = tile.x.mul(2 / (GRID - 1)).sub(1), b = tile.y.mul(2 / (GRID - 1)).sub(1);
        const vo: N = normalize(vec3(a.add(b).mul(0.5), float(1).sub(max(abs(a), abs(b))), a.sub(b).mul(0.5)));
        const vr: N = normalize(vec3(vo.z, 0, vo.x.negate()));
        const vu: N = cross(vo, vr);
        const proj = (p: N): N => vec2(dot(p, vr), dot(p, vu).negate()).div(WIDTH);
        const base: N = proj(pl).add(0.5);
        const slope: N = proj(ray).div(dot(ray, vo));
        const centerDepth = dot(pl, vo);
        const origin: N = tile.mul(CELL);
        let st: N = base;
        for (let i = 0; i < parallaxSteps; i++) {
          const texel: N = clamp(floor(st.mul(CELL)), 0, CELL - 1).add(origin);
          const depth = textureLoad(geometry, ivec2(texel.x as N, texel.y as N)).a;
          st = base.add(slope.mul(float(1).sub(depth.mul(2)).mul(RADIUS).sub(centerDepth)));
        }
        const inside = select(max(abs(st.x.sub(0.5)), abs(st.y.sub(0.5))).lessThan(0.5), float(1), float(0));
        const p: N = origin.add(clamp(st.mul(CELL), 0.5, CELL - 0.5)).div(ATLAS);
        const c: N = (texture(albedo, p) as N).level(lod);
        const n: N = (texture(geometry, p) as N).level(lod).xyz.mul(2).sub(1);
        const w: N = wk.mul(c.a).mul(inside);
        acc.addAssign(vec4(c.rgb.mul(w), w));
        nrm.addAssign(n.mul(w));
        if (doCrown) {
          // coverage gradient (cell x right, cell y down) -> outward crown lean in copse space
          const a0: N = (texture(albedo, p) as N).level(lodC).a;
          const gx: N = (texture(albedo, p.add(vec2(step, 0))) as N).level(lodC).a.sub(a0);
          const gy: N = (texture(albedo, p.add(vec2(0, step))) as N).level(lodC).a.sub(a0);
          const cw: N = highFidelity ? wk : float(1);
          dense.addAssign(a0.mul(cw));
          crown.addAssign(vo.mul(0.28).add(vr.mul(gx.negate().mul(5.5))).add(vu.mul(gy.mul(4.0))).add(vec3(0, 0.22, 0)).mul(cw));
        }
      };
      if (highFidelity) {
        for (let k = 0; k < 3; k++) sampleCapture(k, true, weights[k]);
      } else {
        // Tile GPUs: always sample dominant view (with crown gradient once); blend runner-up only when near & significant
        const useSecond: N = weights[1].greaterThan(0.16).and(cardPx.greaterThan(26));
        const w0Norm: N = select(useSecond, weights[0].div(max(weights[0].add(weights[1]), 1e-4)), float(1));
        const w1Norm: N = select(useSecond, weights[1].div(max(weights[0].add(weights[1]), 1e-4)), float(0));
        sampleCapture(0, true, w0Norm);
        If(useSecond, () => { sampleCapture(1, false, w1Norm); });
      }
      const alb: N = acc.rgb.div(max(acc.a, 1e-4));
      const nBake: N = normalize(nrm.add(vec3(0, 1e-4, 0)));
      // far away the crown carries the light (the baked needles average to nothing); near, the
      // needles break it up
      const farK: N = smoothstep(260, 40, cardPx);
      const crownW: N = mix(float(0.55), float(0.85), farK);
      const nl: N = normalize((nBake as N).mul(0.6).mul(float(1).sub(crownW)).add(normalize(crown).mul(crownW)));
      const nw: N = vec3(nl.x.mul(cyf).add(nl.z.mul(syf)), nl.y, nl.z.mul(cyf).sub(nl.x.mul(syf)));
      const ndl = dot(nw, sunDirNode);
      const D = smoothstep(0.0, 0.55, ndl);
      const lum = dot(alb, vec3(0.2126, 0.7152, 0.0722));
      const bark = saturate(alb.x.sub(alb.y).mul(9));
      const tone = saturate(lum.div(0.11));
      // bough clusters: short uneven patches of light and shade, different on every copse (never a
      // level shelf), faded once a cluster spans under ~3 px
      const clusterPx = cardPx.div(PINES.clusters);
      const clusterK = saturate(clusterPx.div(3).sub(1));
      const shelf: N = float(1).toVar();
      If(clusterK.greaterThan(0.01), () => {
        const bough = vnoise2(vCard.mul(vec2(PINES.clusters * 0.8, PINES.clusters * 1.3)).add(vSeed.mul(53.1)))
          .mul(0.65).add(vnoise2(vCard.mul(vec2(PINES.clusters * 1.9, PINES.clusters * 2.6)).add(vSeed.mul(17.7).add(4.1))).mul(0.35));
        const depthK = mix(float(1.4), float(0.8), smoothstep(0.2, 0.7, vHeight));
        shelf.assign(mix(float(1), mix(float(1).sub(depthK.mul(PINES.clusterDepth)), float(1 + PINES.clusterDepth * 0.5), smoothstep(0.3, 0.7, bough)), clusterK));
      });
      // per copse: older stands darker and bluer, young growth yellower
      const v = vSeed.sub(0.5).mul(PINES.vary * 2);
      const tint = vec3(float(1).add(v.mul(0.6)), float(1).add(v.mul(0.25)), float(1).sub(v.mul(0.5)));
      const upper = smoothstep(0.35, 0.85, vHeight);
      const litBase: N = mix(col(PINES.lit), col(PINES.rim), smoothstep(0.55, 0.95, ndl).mul(upper));
      const lit: N = mix(litBase.mul(mix(float(0.62), float(1.18), tone)), alb.mul(2.6), bark.mul(0.6)).mul(tint);
      const shade: N = mix(col(PINES.shade), col(PINES.skyFill), saturate(nw.y.mul(0.5).add(0.25)).mul(0.25)).mul(mix(float(0.75), float(1.15), tone)).mul(tint);
      const skirt = mix(float(0.8), float(1), smoothstep(0.02, 0.3, vHeight));
      // deep inside a dense mass the boughs shade each other: the forest's interior goes pine-black
      const ao = mix(float(1), float(0.7), smoothstep(0.6, 0.98, dense).mul(float(1).sub(upper.mul(0.5))));
      const c: N = mix(shade, lit.mul(col(SUN_COLOR)), D.mul(shelf).min(1)).mul(skirt).mul(ao).mul(mix(float(0.8), float(1), shelf));
      // distance: like the meadow, a copse pales into the far-meadow air, never into grey haze;
      // a little more at its foot, so a far belt stands in the valley's mist
      const dir = normalize(positionWorld.sub(cameraPosition));
      const far = mix(farMeadowColor(dir), skyColor(dir), 0.3);
      const air = float(1).sub(hazeTransmit(positionWorld)).mul(PINES.air).mul(mix(float(1.35), float(1), smoothstep(0.0, 0.5, vHeight)));
      // coverage: re-sharpened to a pixel-wide edge so a far silhouette keeps its stepped tiers
      const cov: N = acc.a;
      const covS = saturate(cov.sub(0.42).div(max(fwidth(cov), 1e-4)).add(0.5));
      const outCol = mix(mix(c, far, saturate(air)), hazeColor(dir), endlessVeil(positionWorld));
      return vec4(outCol, covS);
    })();
    m.colorNode = shaded; // alpha is coverage: alpha-to-coverage under the scene pass's 4x MSAA
    return m;
  }
}
