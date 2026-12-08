// Meadow wind and the shared canopy model (GAME_DESIGN §1.6).
//
// The meadow is one volume drawn three ways: curved hero blades near the lens, a stack of
// alpha-to-coverage shells (objects/GrassShells) filling the sward out to ~200 m, and the terrain
// painting the same canopy beyond. All three read colour from the same function of *height inside
// the canopy* (`canopyAt`: near-black undergrowth at the roots, a shaded green body, sunlit
// chartreuse-gold tips), lit by the same baked clump field (`clumpAt`: every 1.5-4.5 m stand of
// grass is a soft dome whose sun-facing flank glows and whose far flank sinks into emerald), the
// same travelling wind swells and the same flower drifts, so a blade, the shell under it and the
// painted slope behind it can never disagree.
import { Matrix4, Vector2, Vector3, DataTexture, RGBAFormat, UnsignedByteType, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three/webgpu';
import {
  Fn, uniform, vec2, vec3, vec4, float, smoothstep, mix, pow, saturate, dot, clamp, max, min, abs, sqrt, length, cameraPosition, texture,
} from 'three/tsl';
import { MEADOW, SUN_DIR, EMBANK } from '../../config/look';
import { WALL_X } from '../../world/types';
import { tweak } from '../../debug/tweak';
import { col } from './palette';
import { vnoise2, fbm2lo } from './noise';
import { sunDirNode } from './sunVisibility';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

const wl = Math.hypot(MEADOW.windDir[0], MEADOW.windDir[1]);
export const WIND_DIR = vec2(MEADOW.windDir[0] / wl, MEADOW.windDir[1] / wl);
const WIND_ACROSS = vec2(-MEADOW.windDir[1] / wl, MEADOW.windDir[0] / wl);

export const meadowUniforms = {
  time: uniform(0),
  /** Speed-driven streak gain (0..1+). */
  flowGain: uniform(1),
  /** Rear-wheel-to-front-wheel ground contact: bike position, unit heading (xz), 0 grounded .. 1 airborne. */
  riderPos: uniform(new Vector3()),
  riderFwd: uniform(new Vector2(0, -1)),
  riderAir: uniform(0),
};

/** Per-frame camera and rider state the instanced layers place themselves by. */
export const meadowFrame = {
  camXZ: uniform(new Vector2()),
  /** The camera itself, for the compute passes (which have no camera of their own). */
  camPos: uniform(new Vector3()),
  fwdXZ: uniform(new Vector2(0, -1)),
  /** Camera view axis (unit, world) and the cosine of the cone the compute passes cull outside of. */
  camFwd: uniform(new Vector3(0, 0, -1)),
  cullCos: uniform(0.5),
  /** Camera view-projection matrix and clip-space sphere-padding scales (P[0][0]+1, P[1][1]+1) for exact frustum culling. */
  viewProj: uniform(new Matrix4()),
  projPad: uniform(new Vector2(2, 2)),
  /** Conservative 2D XZ bounding cone of the view frustum for cheap pre-heightAt culling (coneCos = -2 disables). */
  coneDirXZ: uniform(new Vector2(0, -1)),
  coneCos: uniform(-2),
  rider: uniform(new Vector3()),
  riderSpeed: uniform(0),
  /** 0..1.3: how hard the bike is working the grass (speed, carve lean). */
  riderPush: uniform(0),
  /** Camera-relative ground motion (world xz, m/s). */
  camVel: uniform(new Vector2()),
  /** tan(vfov / 2): lets screen-size limits follow the lens. */
  tanHalfFov: uniform(0.47),
  /** World metres one pixel covers per metre of distance. */
  pxAngle: uniform(0.001),
};

// ---------------------------------------------------------------------------------------------
// The clump field, baked once on the CPU into a tiling, mipmapped texture.
// R: dome sun term (0.5 = a level patch; the sun-facing flank of a stand rises toward 1, the far
//    flank sinks toward 0). G: stand height (1 at the crown of a tall stand). B: crease (0 in the
//    dark low ground between stands, 1 on the open crown). A: stand id.
// The stands are the crests of a smooth height field (three octaves of tiling value noise, 3.6 m,
// 1.7 m and 0.8 m features), lit from its slope. It was a Worley cell field once: every cell lit
// as a dome drew its own outline, and the outlines lined up into a honeycomb across the slope.
// A noise field has crowns and hollows of every size and shape and no edges to follow.
// ---------------------------------------------------------------------------------------------
export const CLUMP_PERIOD = 96;
const CLUMP_ROT = 0.41;
let clumpTex: DataTexture | null = null;

function ihash(x: number, z: number, s: number) {
  let h = Math.imul(x, 374761393) + Math.imul(z, 668265263) + Math.imul(s, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

/** Tiling value noise: `G` lattice cells across the unit square, quintic-smoothed. */
function tnoise(u: number, v: number, G: number, seed: number) {
  const x = u * G, z = v * G;
  const ix = Math.floor(x), iz = Math.floor(z);
  const fx = x - ix, fz = z - iz;
  const sx = fx * fx * fx * (fx * (fx * 6 - 15) + 10), sz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const w = (a: number) => ((a % G) + G) % G;
  const h = (a: number, b: number) => ihash(w(a), w(b), seed);
  const a = h(ix, iz), b = h(ix + 1, iz), c = h(ix, iz + 1), d = h(ix + 1, iz + 1);
  return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sz;
}

export function clumpTexture(): DataTexture {
  if (clumpTex) return clumpTex;
  const S = 1024;
  const P = CLUMP_PERIOD;
  // octave lattices: whole numbers of cells across the tile, so it wraps seamlessly
  const oct = [{ G: Math.round(P / 3.6), a: 0.55, s: 11 }, { G: Math.round(P / 1.7), a: 0.3, s: 37 }, { G: Math.round(P / 0.8), a: 0.15, s: 71 }];
  const H = new Float32Array(S * S);
  for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
    const u = i / S, v = j / S;
    let h = 0;
    for (const o of oct) h += tnoise(u, v, o.G, o.s) * o.a;
    H[j * S + i] = h;
  }
  const at = (i: number, j: number) => H[(((j % S) + S) % S) * S + (((i % S) + S) % S)];
  const [sx, sy, sz] = SUN_DIR;
  const texel = P / S;
  // relief: a tussock rises ~0.35 m over a metre or so; it is the slope that lights it
  const relief = 0.7;
  const data = new Uint8Array(S * S * 4);
  for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
    const h = at(i, j);
    const dx = (at(i + 1, j) - at(i - 1, j)) * relief / (2 * texel);
    const dz = (at(i, j + 1) - at(i, j - 1)) * relief / (2 * texel);
    const nl = Math.hypot(dx, 1, dz);
    const ndl = (-dx * sx + sy - dz * sz) / nl;
    // a hollow is shorter grass, never bare: stand height spans 0.5..1 (mean ~0.75), and only the
    // lowest ground reads as a crease
    const tall = 0.5 + 0.5 * Math.min(1, Math.max(0, (h - 0.25) / 0.5));
    const crease = Math.min(1, Math.max(0, (h - 0.2) / 0.2));
    const id = tnoise(i / S, j / S, Math.round(P / 2.5), 97);
    const k = (j * S + i) * 4;
    data[k] = Math.round(Math.max(0, Math.min(1, (ndl / sy) * 0.5)) * 255);
    data[k + 1] = Math.round(tall * 255);
    data[k + 2] = Math.round(crease * 255);
    data[k + 3] = Math.round(id * 255);
  }
  const t = new DataTexture(data, S, S, RGBAFormat, UnsignedByteType);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.magFilter = LinearFilter;
  t.minFilter = LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = 16;
  t.needsUpdate = true;
  clumpTex = t;
  return t;
}

const clumpUV = (xz: N) => {
  const c = Math.cos(CLUMP_ROT), s = Math.sin(CLUMP_ROT);
  return vec2(xz.x.mul(c).sub(xz.y.mul(s)), xz.x.mul(s).add(xz.y.mul(c))).div(CLUMP_PERIOD);
};

/** vec4(dome sun term, stand height, crease, stand id) at a point of the field. */
// look-dev: ?debug=1&t.grass_clump=0 flattens the stand field, to see what it contributes
const CLUMP_ON = tweak('grass_clump', 1);
const PATCH_ON = tweak('grass_patch', 1);
export const clumpFromWarp = (xz: N, rawWarp: N): N => {
  if (!CLUMP_ON) return vec4(0.5, 0.75, 1, 0.5);
  const w = rawWarp.sub(0.5).mul(MEADOW.clumpWarp);
  return texture(clumpTexture(), clumpUV(xz.add(w)));
};

export const clumpWarpRaw = (xz: N): N => vec2(vnoise2(xz.div(7.3).add(vec2(1.3, 9.1))), vnoise2(xz.div(7.3).add(vec2(6.7, 2.9))));

export const clumpAt = (xz: N): N => clumpFromWarp(xz, clumpWarpRaw(xz));

/**
 * Light multiplier of a stand's dome: the sun-facing flank lifts, the far flank and the crease
 * between stands sink. `k` (0..1) is how much of the dome a surface sees: the top of the canopy
 * takes all of it, the undergrowth almost none (it lives in the stand's own shade).
 */
export const domeLight = (clump: N, k: N): N => {
  const d = mix(float(MEADOW.dome[0]), float(MEADOW.dome[1]), smoothstep(0.18, 0.82, clump.x));
  const crease = mix(float(MEADOW.crease), float(1), clump.z);
  return mix(float(1), d.mul(crease), k);
};

// ---------------------------------------------------------------------------------------------

/**
 * 1 where the shell canopy stands, 0 beyond it: the terrain under it is the undergrowth floor,
 * past it the terrain paints the canopy itself. Shells and terrain share this number.
 */
export const shellCover = (dist: N): N => float(1).sub(smoothstep(MEADOW.shellFade[0], MEADOW.shellFade[1], dist));

/** Back-compat: the near blade ring's hand-off (the shells now carry the canopy, so this is the shell cover). */
export const bladeCover = (xz: N): N => shellCover(length(xz.sub(cameraPosition.xz)));

/** Distance from the bike's wheelbase segment, and the unit direction away from it (xz). */
export const riderCapsule = (xz: N) => {
  const d = xz.sub(meadowUniforms.riderPos.xz);
  const f = meadowUniforms.riderFwd;
  const along = clamp(dot(d, f), -0.52, 0.52);
  const off = d.sub(f.mul(along));
  const dist = length(off);
  return { dist, dir: off.div(max(dist, 0.001)), along: dot(d, f) };
};

/**
 * Analytic contact shade under the bike: a soft ellipse the length of the wheelbase, gone as soon
 * as the wheels leave the ground. The cast shadow from the sun map falls to one side; this is the
 * dark seam directly under the tyres that seats the bike in the grass.
 */
export const riderContact = (xz: N): N => {
  const d = xz.sub(meadowUniforms.riderPos.xz);
  const f = meadowUniforms.riderFwd;
  const along = dot(d, f), across = d.x.mul(f.y).sub(d.y.mul(f.x));
  const e = sqrt(along.mul(along).div(0.9 * 0.9).add(across.mul(across).div(0.34 * 0.34)));
  return float(1).sub(smoothstep(0.2, 1.0, e)).mul(float(1).sub(meadowUniforms.riderAir)).mul(MEADOW.contactRider);
};

/**
 * 0..1 travelling gust swell: long rollers 14-36 m apart sweeping down-valley at the wind's speed,
 * their crests broken along their length so they arrive as luminous waves, not stripes.
 */
export const windBand = Fn(([xz]: [N]) => {
  const t = meadowUniforms.time.mul(MEADOW.windSpeed);
  const along = dot(xz, WIND_DIR).sub(t), across = dot(xz, WIND_ACROSS);
  const roll = vnoise2(vec2(along.div(MEADOW.swell[0]), across.div(MEADOW.swell[1])));
  const ripple = vnoise2(vec2(along.div(MEADOW.swell[0] * 0.42), across.div(MEADOW.swell[1] * 0.5)).add(vec2(9.1, 3.3)));
  // look-dev: ?debug=1&t.grass_gust=0 stills the gust swells
  return smoothstep(0.5, 0.88, roll.mul(0.7).add(ripple.mul(0.3))).mul(tweak('grass_gust', 1));
});

/**
 * The painted light on the hillside: vec3(trough->lawn, lawn->sun crest, fine mottle).
 * Swells are 20-45 m across, stretched along the slope, broken by 12-17 m stands and a little fine
 * mottle, so any one view holds deep emerald, open lawn and chartreuse together. A second, faster
 * layer carries the cloud-edge sun dapples; both drift down-valley with the wind.
 */
export const meadowTone = Fn(([xz]: [N]) => {
  const t = meadowUniforms.time;
  const q = xz.sub(WIND_DIR.mul(t.mul(MEADOW.dappleDrift[0])));
  const big = fbm2lo(vec2(q.x.div(29), q.y.div(47)).add(vec2(5.3, 1.9)));
  const mid = vnoise2(xz.div(14).add(vec2(13.1, 7.7)));
  const fine = vnoise2(xz.div(5.5).add(vec2(3.7, 9.1)));
  const v = big.mul(0.46).add(mid.mul(0.34)).add(fine.mul(0.2));
  const q2 = xz.sub(WIND_DIR.mul(t.mul(MEADOW.dappleDrift[1])));
  const sun = fbm2lo(vec2(q2.x.div(23), q2.y.div(39)).add(vec2(21.7, 8.3)));
  const crest = smoothstep(0.44, 0.64, v.mul(0.5).add(sun.mul(0.5)));
  // trough -> lawn is a long ramp, not a switch: half the field sits somewhere between the two
  // look-dev: ?debug=1&t.grass_tone=0..1 pins the trough->lawn tone and drops the crest
  if (tweak('grass_tone', -1) >= 0) return vec3(tweak('grass_tone', -1), tweak('grass_crest', 0), 0.5);
  return vec3(smoothstep(0.18, 0.42, v), crest, fine);
});

/**
 * Wildflower drifts: 0..1, long winding swathes laid down-valley by the wind, covering about a
 * third of the slope with wide open runs of pure grass between them.
 */
/**
 * Pale patches: 0..1, the sparse, irregular light the reference's meadow is made of at every
 * distance: a knot of flowers, a sunlit tuft crown, a tussock gone to seed. Each is a warped blob
 * 0.5-2 m across, pointing any way; about a sixth of the open field, a third inside a flower
 * drift. Every surface reads the same field at the same world point, so the clump beside the
 * wheel and the clump halfway up the slope are the same kind of thing.
 */
export const palePatch = Fn(([xz, drift]: [N, N]) => {
  const w = vec2(vnoise2(xz.div(4.7).add(vec2(3.3, 8.1))), vnoise2(xz.div(4.7).add(vec2(9.4, 1.7)))).sub(0.5).mul(2.4);
  const q = xz.add(w);
  const n = vnoise2(q.div(1.35).add(vec2(11.3, 4.2))).mul(0.62).add(vnoise2(q.div(0.52).add(vec2(2.1, 17.9))).mul(0.38));
  const th = mix(float(MEADOW.patchCut[0]), float(MEADOW.patchCut[1]), drift);
  // only here and there does a stretch of the slope catch the light: a broad field gathers the
  // patches into a few irregular groups and leaves plain grass between (even all over, the
  // hillside was flecked with pale dashes of one size and spacing)
  const group = smoothstep(MEADOW.patchGroup[0], MEADOW.patchGroup[1], vnoise2(xz.div(MEADOW.patchGroupScale).add(vec2(41.3, 17.7))));
  return smoothstep(th, th.add(0.1), n).mul(group).mul(PATCH_ON);
});

/**
 * The far sward's own variation: broad, low-contrast yellow-green strokes everywhere the grass
 * is too far to resolve, so the slope between the pale groups is not a smooth sheet. 0..1.
 */
/**
 * The grain of grass too far to draw: -1..1, wind-combed streaks of lit tips (+) and the shade
 * between stands (-), a metre or two long and a few tens of centimetres across, at two scales.
 * `px` is the world size of a pixel there: each scale fades out before it would drop under two
 * pixels, so the far slope reads as sward (never as flat paint) and never shimmers.
 */
export const swardGrainParts = (xz: N) => {
  const along = dot(xz, WIND_DIR), across = dot(xz, WIND_ACROSS);
  const w = vnoise2(xz.div(5.3).add(vec2(8.8, 1.4))).sub(0.5).mul(2.2);
  const mid = vnoise2(vec2(across.add(w).div(1.4), along.div(4.6)).add(vec2(21.4, 6.3)));
  const broad = vnoise2(vec2(across.add(w.mul(2)).div(3.8), along.div(11)).add(vec2(2.2, 31.9)));
  return { mid, broad };
};

export const swardGrainFromParts = (mid01: N, broad01: N, px: N): N => {
  const km = float(1).sub(smoothstep(0.2, 0.4, px)), kb = float(1).sub(smoothstep(0.55, 1.1, px));
  return mid01.sub(0.5).mul(km).mul(0.55).add(broad01.sub(0.5).mul(kb).mul(1.0));
};

export const swardGrain = (xz: N, px: N): N => {
  const { mid, broad } = swardGrainParts(xz);
  return swardGrainFromParts(mid, broad, px);
};

/**
 * Hollows: vec2(hollow, lip). Sparse, distinct pockets about a metre across where the sward is
 * short and shaded, each ringed by a lip of taller grass. They are what gives the near meadow
 * visible height through motion blur: a group of lit tips ends together over a dark pocket.
 * (The tuft field alone is even and soft, and blurs into long streaks.) Gone by `hollowFar`.
 */
/**
 * Patch-scale value of the near sward (a multiplier): metre-wide stretches a little in the light and
 * a little out of it, shared by leaves and shell bed. Blade- and tuft-scale contrast averages away
 * along a motion-blur streak; this is the scale that survives it (the reference's near grass spans
 * about 1.4x between its darker and lighter quarters, ours spanned 1.17x). Gone by `mottleFar`.
 */
export const nearMottleRaw = (xz: N): N => {
  const a = vnoise2(xz.div(MEADOW.mottleScale).add(vec2(41.3, 8.9)));
  const b = vnoise2(xz.div(MEADOW.mottleScale * 0.42).add(vec2(3.7, 27.1)));
  return smoothstep(0.25, 0.75, a.mul(0.62).add(b.mul(0.38)));
};

export const nearMottleFromRaw = (raw: N, dist: N): N => {
  const v = mix(float(MEADOW.mottle[0]), float(MEADOW.mottle[1]), raw);
  return mix(v, float(1), smoothstep(tweak('grass_mot0', MEADOW.mottleFar[0]), tweak('grass_mot1', MEADOW.mottleFar[1]), dist));
};

export const nearMottle = (xz: N, dist: N): N => nearMottleFromRaw(nearMottleRaw(xz), dist);

export const farMassRaw = (xz: N): N => {
  const w = vec2(vnoise2(xz.div(17).add(vec2(3.9, 41.2))), vnoise2(xz.div(17).add(vec2(28.6, 7.3)))).sub(0.5).mul(9);
  const q: N = xz.add(w);
  const n = vnoise2(q.div(MEADOW.farMassScale).add(vec2(61.7, 12.4))).mul(0.6).add(vnoise2(q.div(MEADOW.farMassScale * 0.38).add(vec2(8.2, 53.9))).mul(0.4));
  return smoothstep(MEADOW.farMassCut[0], MEADOW.farMassCut[1], n);
};

export const farMassFactorFromRaw = (raw: N, dist: N): N =>
  raw.mul(smoothstep(tweak('grass_mass0', MEADOW.farMassAt[0]), MEADOW.farMassAt[1], dist)).mul(tweak('grass_mass', 1));

export const farMassFactor = (xz: N, dist: N): N => farMassFactorFromRaw(farMassRaw(xz), dist);

export const farMass = (xz: N, dist: N): N => mix(vec3(1, 1, 1), vec3(...MEADOW.farMassTint), farMassFactor(xz, dist));

export const farBloomBase = (xz: N, drift: N): N => {
  const w = vec2(vnoise2(xz.div(7.3).add(vec2(13.1, 2.4))), vnoise2(xz.div(7.3).add(vec2(5.6, 29.8)))).sub(0.5).mul(5);
  const q: N = xz.add(w);
  const n = vnoise2(q.div(MEADOW.farBloomScale).add(vec2(31.9, 6.2))).mul(0.6).add(vnoise2(q.div(MEADOW.farBloomScale * 0.36).add(vec2(4.4, 47.1))).mul(0.4));
  const th = mix(float(MEADOW.farBloomCut[0]), float(MEADOW.farBloomCut[1]), drift);
  const piece = smoothstep(MEADOW.farBloomBreak[0], MEADOW.farBloomBreak[1], vnoise2(xz.add(w.mul(0.35)).div(MEADOW.farBloomPiece).add(vec2(17.7, 39.2))).mul(0.7).add(vnoise2(xz.div(MEADOW.farBloomPiece * 0.4).add(vec2(52.1, 3.8))).mul(0.3)));
  return smoothstep(th, th.add(0.12), n).mul(piece);
};

export const farBloomFromBase = (base: N, dist: N): N =>
  base.mul(smoothstep(tweak('grass_bloom0', MEADOW.farBloomAt[0]), tweak('grass_bloom1', MEADOW.farBloomAt[1]), dist))
    .mul(float(1).sub(smoothstep(MEADOW.farBloomEase[0], MEADOW.farBloomEase[1], dist).mul(0.75))).mul(tweak('grass_bloom', 1));

export const farBloom = (xz: N, drift: N, dist: N): N => farBloomFromBase(farBloomBase(xz, drift), dist);

export const bloomRaw = (xz: N): N => {
  const w = vec2(vnoise2(xz.div(3.1).add(vec2(7.9, 21.3))), vnoise2(xz.div(3.1).add(vec2(33.2, 4.6)))).sub(0.5).mul(1.8);
  const q: N = xz.add(w);
  return vnoise2(q.div(MEADOW.bloomScale).add(vec2(14.6, 2.9))).mul(0.62).add(vnoise2(q.div(MEADOW.bloomScale * 0.37).add(vec2(5.3, 61.7))).mul(0.38));
};

export const bloomInFromRaw = (raw: N, p: N): N => {
  const t = float(0.5).add(float(0.5).sub(p).mul(MEADOW.bloomSpread));
  return smoothstep(t.sub(0.07), t.add(0.05), raw);
};

export const bloomIn = (xz: N, p: N): N => bloomInFromRaw(bloomRaw(xz), p);

export const hollowRaw = (xz: N): N => {
  const w = vec2(vnoise2(xz.div(3.7).add(vec2(12.1, 4.4))), vnoise2(xz.div(3.7).add(vec2(1.6, 19.3)))).sub(0.5).mul(1.6);
  const q: N = xz.add(w);
  const n: N = vnoise2(vec2(q.x.mul(0.94).sub(q.y.mul(0.34)), q.x.mul(0.34).add(q.y.mul(0.94))).div(MEADOW.hollowScale).add(vec2(27.3, 9.1))).mul(0.66)
    .add(vnoise2(q.div(MEADOW.hollowScale * 0.38).add(vec2(5.7, 33.2))).mul(0.34));
  return smoothstep(MEADOW.hollowCut, MEADOW.hollowCut + 0.12, n);
};

export const hollowFade = (dist: N): N => float(1).sub(smoothstep(MEADOW.hollowFar[0], MEADOW.hollowFar[1], dist));

export const hollowAt = (xz: N, dist: N): N => {
  const w = vec2(vnoise2(xz.div(3.7).add(vec2(12.1, 4.4))), vnoise2(xz.div(3.7).add(vec2(1.6, 19.3)))).sub(0.5).mul(1.6);
  const q: N = xz.add(w);
  const n = vnoise2(vec2(q.x.mul(0.94).sub(q.y.mul(0.34)), q.x.mul(0.34).add(q.y.mul(0.94))).div(MEADOW.hollowScale).add(vec2(27.3, 9.1))).mul(0.66)
    .add(vnoise2(q.div(MEADOW.hollowScale * 0.38).add(vec2(5.7, 33.2))).mul(0.34));
  const k = hollowFade(dist);
  const cut = MEADOW.hollowCut;
  const hollow: N = smoothstep(cut, cut + 0.12, n);
  const lip: N = smoothstep(cut - 0.1, cut - 0.02, n).mul(float(1).sub(hollow));
  return vec2(hollow.mul(k), lip.mul(k));
};

export const farStroke = (xz: N): N => {
  const along = dot(xz, WIND_DIR), across = dot(xz, WIND_ACROSS);
  const w = vnoise2(xz.div(6.1).add(vec2(2.7, 9.9))).sub(0.5).mul(3);
  return smoothstep(0.42, 0.72, vnoise2(vec2(across.add(w).div(1.1), along.div(2.6)).add(vec2(14.2, 3.8))).mul(0.6).add(vnoise2(vec2(across.div(0.45), along.div(1.2)).add(vec2(6.6, 21.3))).mul(0.4)));
};

/**
 * How much a flower drift warms the grass at this distance: little beside the lens, where every
 * head is drawn, rising to full as the heads shrink toward a pixel, so a drift reads as one
 * cream-yellow patch before its heads resolve. Inside it, denser and sparser pockets.
 */
// Patches a few metres across with hearts about a metre: few enough that open green lies between them
// (at a third of this scale the slope was flecked with dashes everywhere).
export const patchNoise = (xz: N): N => vnoise2(xz.div(3.0).add(vec2(5.5, 12.3))).mul(0.55).add(vnoise2(xz.div(1.15).add(vec2(8.1, 3.3))).mul(0.3))
  .add(vnoise2(xz.div(0.42).add(vec2(1.9, 7.4))).mul(0.15));
const patchCut = (drift: N): N => mix(float(MEADOW.driftPocketCut[0]), float(MEADOW.driftPocketCut[1]), drift);

export const heartGate = (xz: N): N => smoothstep(MEADOW.heartGate[0], MEADOW.heartGate[1], vnoise2(xz.div(MEADOW.heartGateScale).add(vec2(31.7, 12.9))));
export const driftHeartFromCache = (n: N, gate: N, drift: N): N =>
  smoothstep(MEADOW.heartCut[0], MEADOW.heartCut[1], n.sub(patchCut(drift))).mul(gate);
export const driftHeart = (xz: N, drift: N): N => driftHeartFromCache(patchNoise(xz), heartGate(xz), drift);

export const driftPatchFromCache = (n: N, gate: N, drift: N, dist: N, sk: N) => {
  const far = smoothstep(MEADOW.driftPatchAt[0], MEADOW.driftPatchAt[1], dist).mul(sk);
  const cut = patchCut(drift);
  const pocket = smoothstep(mix(float(0.3), cut.sub(0.06), far), mix(float(0.7), cut.add(0.06), far), n);
  const heads = mix(mix(float(MEADOW.flowerScatter), float(1), far), float(1), drift);
  const broad = float(1).sub(pocket).mul(0.35).mul(MEADOW.driftPatch[0]).mul(float(1).sub(far));
  const thin = float(1).sub(smoothstep(MEADOW.driftPatchThin[0], MEADOW.driftPatchThin[1], dist));
  const halo: N = heads.mul(pocket.mul(mix(float(MEADOW.driftPatch[0]), float(MEADOW.driftPatch[1]), far)).mul(thin).add(broad));
  const rawHeart: N = smoothstep(MEADOW.heartCut[0], MEADOW.heartCut[1], n.sub(cut)).mul(gate);
  const heart: N = rawHeart.mul(smoothstep(MEADOW.driftHeartAt[0], MEADOW.driftHeartAt[1], dist))
    .mul(MEADOW.driftHeart).mul(mix(float(MEADOW.driftHeartFar), float(1), thin));
  const amt: N = max(halo, heart);
  return { patch: vec2(amt, saturate(heart.div(max(amt, 1e-3)))) as N, rawHeart };
};

/** vec2(how far the canopy takes the patch colour, how much of that is the patch's cream heart) + raw driftHeart, computed from one patchNoise/heartGate pass. */
export const driftPatchWithHeart = (xz: N, drift: N, dist: N, sk: N) => driftPatchFromCache(patchNoise(xz), heartGate(xz), drift, dist, sk);

/** vec2(how far the canopy takes the patch colour, how much of that is the patch's cream heart). */
export const driftPatch = (xz: N, drift: N, dist: N, sk: N): N => driftPatchWithHeart(xz, drift, dist, sk).patch;

/**
 * Tuft-scale relief, 0..1: 0 in the low dark pockets between tufts, 1 on a tuft's crown; features
 * about 0.3 m across (several flower heads wide). It gives the close canopy its depth: short
 * shaded grass between tall lit tufts. Melts to its mean with distance, before it would alias.
 */
export const tuftFieldRaw = (xz: N): N => {
  const w = vec2(vnoise2(xz.div(0.9).add(vec2(4.1, 6.6))), vnoise2(xz.div(0.9).add(vec2(9.3, 0.7)))).sub(0.5).mul(0.3);
  const q: N = xz.add(w);
  const r1 = vec2(q.x.mul(0.819).sub(q.y.mul(0.574)), q.x.mul(0.574).add(q.y.mul(0.819)));
  const r2 = vec2(q.x.mul(-0.342).sub(q.y.mul(0.94)), q.x.mul(0.94).add(q.y.mul(-0.342)));
  const r3 = vec2(q.x.mul(0.5).add(q.y.mul(0.866)), q.x.mul(-0.866).add(q.y.mul(0.5)));
  return smoothstep(0.2, 0.8, vnoise2(r3.div(0.85).add(vec2(5.1, 3.3))).mul(0.5).add(vnoise2(r1.div(0.32).add(vec2(7.7, 1.9))).mul(0.32)).add(vnoise2(r2.div(0.11).add(vec2(2.3, 9.4))).mul(0.18)));
};

export const tuftFieldFromRaw = (raw: N, dist: N): N =>
  mix(raw, float(0.72), smoothstep(MEADOW.tuftFieldFar[0], MEADOW.tuftFieldFar[1], dist));

export const tuftField = (xz: N, dist: N): N => tuftFieldFromRaw(tuftFieldRaw(xz), dist);

/** The colour a drift lends the canopy: warm yellow-green light beside the lens, the heads' own cream once they merge. */
export const driftColor = (dist: N, sk: N, heart: N): N =>
  mix(mix(col(MEADOW.driftGlow), col(MEADOW.daisy).mul(0.9), smoothstep(MEADOW.driftPatchAt[0], MEADOW.driftPatchAt[1], dist).mul(sk).mul(MEADOW.driftFarCream)), mix(col(MEADOW.daisy).mul(0.95), col(MEADOW.driftGlow), smoothstep(MEADOW.driftPatchThin[0], MEADOW.driftPatchThin[1], dist)), heart);

export const flowerDrift = Fn(([xz]: [N]) => {
  const along = dot(xz, WIND_DIR), across = dot(xz, WIND_ACROSS);
  const warp = vnoise2(xz.div(31).add(vec2(4.2, 8.8))).sub(0.5).mul(22);
  const d = fbm2lo(vec2(across.add(warp).div(17), along.div(43)).add(vec2(17.3, 4.9)));
  const knot = vnoise2(xz.div(3.7).add(vec2(1.7, 6.1)));
  return smoothstep(MEADOW.driftCut[0], MEADOW.driftCut[1], d.add(knot.sub(0.5).mul(0.12)));
});

/** Under the canopy: the ground the blades grow from and the dark between tufts. */
export const groundDiffuse = Fn(([tone]: [N]) => {
  let c: N = mix(col(MEADOW.ground[0]), col(MEADOW.ground[1]), tone.x);
  c = mix(c, col(MEADOW.ground[2]), tone.y);
  return c.mul(tone.z.mul(0.16).add(0.92));
});

/** Blade mid-body: rich shaded meadow green, lifted a little on the sunlit crests. */
export const bodyDiffuse = Fn(([tone]: [N]) => {
  const c = mix(col(MEADOW.body[0]), col(MEADOW.body[1]), tone.x);
  return mix(c, col(MEADOW.bodyCrest), tone.y.mul(0.85));
});

/** Sunlit blade tips: restrained in the troughs, chartreuse-gold only on the travelling crests. */
export const tipDiffuse = Fn(([tone]: [N]) => {
  const c = mix(col(MEADOW.tip[0]), col(MEADOW.tip[1]), tone.x);
  return mix(c, col(MEADOW.tip[2]), tone.y);
});

/**
 * Colour at height `s` inside the canopy (0 the roots, 1 the top of the stand): five stops
 * (`MEADOW.depthAt`) from forest-black undergrowth up through the shaded body to the sunlit tip.
 * Light dies exponentially into the sward, but only the lowest quarter is truly buried: above it
 * a sunlit leaf is lit along its length, as the reference paints it. Tone lifts the
 * whole column on the sunlit crests and sinks it in the troughs.
 */
export const canopyAt = Fn(([s, tone]: [N, N]) => {
  const D = MEADOW.depth, P = MEADOW.depthAt;
  const x = clamp(s, 0, 1);
  const seg = (i: number) => smoothstep(P[i], P[i + 1], x);
  let c: N = mix(col(D[0]), col(D[1]), seg(0));
  c = mix(c, col(D[2]), seg(1));
  c = mix(c, bodyDiffuse(tone), seg(2));
  c = mix(c, tipDiffuse(tone), seg(3));
  return c.mul(mix(float(MEADOW.depthTone[0]), float(MEADOW.depthTone[1]), tone.x));
});

/** Field faces turned from the sun (the back of a swell, the lee of a roller) sit deeper. */
export const slopeLight = (Nt: N): N => mix(float(tweak('grass_slope', MEADOW.slopeShade)), float(1), smoothstep(SUN_DIR[1] - 0.3, SUN_DIR[1] - 0.1, dot(Nt, sunDirNode)));

/**
 * `slopeLight` for a point of the field. Uphill of the wall line the ground is the embankment: it
 * faces away from the sun all the way up, and the reference paints it as the most vivid grass in
 * the frame, so there the slope shade gives way to a small lift (the cliff's shade is laid over it
 * separately, objects/Terrain `spurShade`).
 */
export const fieldLight = (Nt: N, xz: N): N => mix(slopeLight(Nt), float(EMBANK.glow), smoothstep(WALL_X + 2, WALL_X + 7, xz.x));

/** 0..1: how much the view rakes across the field (0 looking down into it, 1 skimming the tips). */
export const grazeOf = (V: N, Nt: N): N => {
  const g = float(1).sub(saturate(dot(V, Nt)));
  return g.mul(g);
};

/**
 * Light the tips catch beyond their diffuse colour: a gold sheen where the eye skims the field,
 * and the glow of a blade with the sun behind it (thin leaves let about half the light through).
 */
export const tipGlow = (V: N, Nt: N): N => {
  const graze = grazeOf(V, Nt);
  const b = saturate(dot(V, sunDirNode).negate().mul(0.5).add(0.5));
  const back = b.mul(b).mul(b);
  return col(MEADOW.sheen).mul(pow(graze, 2.2).mul(MEADOW.sheenMix).add(back.mul(MEADOW.backlit).mul(0.35)));
};

/**
 * Dual-lobe transmission through a thin sunlit leaf: a tight forward lobe when the eye looks
 * toward the sun through the blade, and a broad lobe that keeps a little glow at side angles.
 * `V` points from the eye into the scene. Gusts bend more leaf toward the light and glow brighter.
 */
export const translucency = (V: N, gust: N): N => {
  const c = dot(V, sunDirNode);
  const s1 = saturate(c);
  const s2 = s1.mul(s1);
  const tight = s2.mul(s2).mul(s1);
  const b1 = saturate(c.mul(0.5).add(0.5));
  const broad = b1.mul(b1).mul(0.32);
  return col(MEADOW.translucent).mul(tight.add(broad).mul(MEADOW.translucentGain).mul(gust.mul(0.9).add(0.55)));
};

/**
 * The canopy as paint, for wherever no blade or shell is drawn: seen from above you look into the
 * body and the dark between stands, skimming it you see only sunlit tips. `far` (0..1) keeps a
 * distant face from reading as bare ground: beyond the eye's power to resolve blades, a slope is
 * tips and body.
 */
export const canopyColor = Fn(([tone, V, Nt, far]: [N, N, N, N]) => {
  const graze = max(grazeOf(V, Nt), far.mul(0.55));
  const s = mix(float(MEADOW.paintDepth[0]), float(MEADOW.paintDepth[1]), graze);
  return canopyAt(s, tone).add(tipGlow(V, Nt).mul(graze).mul(0.5));
});

/**
 * Sunlit grass across the middle distance goes luminous yellow-green (the eye sees only tips
 * there, and the reference paints them gold): the lift rises from `farGoldAt[0]` m to full by
 * `farGoldAt[1]`. Applied to lit colour only, before the cast-shadow mix.
 */
// a gain (the gold over the lawn it replaces), never a flat target: every stand, swell and crease keeps its contrast
// ...and it eases back off past `farGoldAt[2..3]`, where the painted far slopes are already gold
/**
 * 0..1: how much the eye skims the meadow at this point (`mu` = |cos| between the view and the
 * field normal). Skimming, the lit tips and the flower heads stack up in front of one another
 * and are all you see; looking down from the air you see into the green between them. The gold
 * lift and the far flower patches both follow this, not distance alone.
 */
export const skim = (mu: N): N => float(1).sub(smoothstep(MEADOW.skimAt[0], MEADOW.skimAt[1], mu));

export const farGold = (c: N, dist: N, sk: N): N => {
  const k = smoothstep(MEADOW.farGoldAt[0], MEADOW.farGoldAt[1], dist).mul(float(1).sub(smoothstep(MEADOW.farGoldAt[2], MEADOW.farGoldAt[3], dist))).mul(mix(float(MEADOW.farGoldDown), float(1), sk));
  return c.mul(mix(vec3(1, 1, 1), col(MEADOW.farGold).div(col(MEADOW.farGoldFrom)), k.mul(tweak('grass_gold', MEADOW.farGoldAmt))));
};

/** Velvety forest-green-black cast shadow at height t: almost one value, root to tip. */
export const fieldShadow = Fn(([t]: [N]) => mix(col(MEADOW.shadow[0]), col(MEADOW.shadow[1]), clamp(t, 0, 1)));

export { vec3, vec4, max, abs };
