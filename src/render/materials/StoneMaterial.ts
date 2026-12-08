// PainterlyStone: one material family, one variant per SPEC material name (GAME_DESIGN §1.5).
// Auto-bound to GLB primitives by material name; unknown names fall back to Fortress_Stone shading.
//
// Lighting is continuous stylised PBR, not a banded ramp: a wrapped sun term, a sky-hemisphere fill
// that reads how much open valley sky each face sees, baked AO rolling into green-black crevices,
// and a rough dielectric sheen. The palette is unchanged; only the steps between its colours are
// gone, so drums, bevels and fracture planes turn in the light the way the Cycles reviews do.
// Every embedded 2K albedo and tangent-normal map is sampled: albedo as a true tint, normal as relief.
import { MeshBasicNodeMaterial, DoubleSide, FrontSide, type Texture } from 'three/webgpu';
import {
  Fn, attribute, normalWorld, positionWorld, positionGeometry, cameraPosition, normalize, saturate, mix, vec3, vec2, float, dot,
  abs, max, min, faceDirection, smoothstep, pow, exp, floor, fract, sin, texture, uv, dFdx, dFdy, cross, inverseSqrt, varying,
  instanceIndex, clamp, length, positionLocal, select, normalLocal, step, reflect, sqrt, If,
} from 'three/tsl';
import { CITADEL, SKY_KEY, SUN_COLOR, AERIAL, SHADOW, SUN_DIR, CITADEL_PLACEMENT } from '../../config/look';
import {
  FORTRESS_SUN, FORTRESS_LIT, FORTRESS_SHADE, FORTRESS_GEOM, FORTRESS_MOSS, MOSS_PROVINCE, WALL_MOSS, WALL_MOSS_LOOK, WALL_TURF,
  FORTRESS_FAR, CITADEL_KIT, CLIFF_LOOK,
} from '../../config/fortressLook';
import { col } from '../tsl/palette';
import { skyColorClamped } from '../tsl/skyColor';
import { applyAerial, applyWorldAerial, aerialUniforms } from '../tsl/aerial';
import { sunDirNode, type SunMap } from '../tsl/sunVisibility';
import { vnoise2, fbm2, fbm2lo, cell2, hash11 } from '../tsl/noise';
import {
  meadowUniforms, WIND_DIR,
} from '../tsl/wind';
import { tweak } from '../../debug/tweak';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

export interface StoneCtx {
  dyn: SunMap;
  cit: SunMap;
  /** The rampart's own long map (static kit only), under the dynamic one. */
  wide: SunMap;
  /** False on integrated/tile GPUs: keeps 4K visuals with leaner shadow taps & micro-detail range. */
  highFidelity?: boolean;
}

/** Textures carried over from the GLB material(s) a primitive was authored with. */
export interface StoneTex {
  map?: Texture | null;
  normalMap?: Texture | null;
  normalScale?: number;
  /** Second set for primitives merged from two materials (stone + trim), selected by `kitMat`. */
  mapB?: Texture | null;
  normalMapB?: Texture | null;
  normalScaleB?: number;
}

export interface StoneOpts {
  /** The piece stands on the meadow with its origin at the ground (wall bays, turrets, gates, ramps). */
  foot?: boolean;
  /** Wall bays and turrets: which piece of the rampart (keys its far-field wall shadow and moss). */
  rampart?: 'wall' | 'turretL' | 'turretS';
  /** Course props (gates, aqueduct spans, ramps): lit as the Citadel, wherever on the course they stand. */
  citadel?: boolean;
  /** The piece's UVs index the props' palette-swatch map (stone, dome cream, bell brass). */
  swatch?: boolean;
  /** Cliff pieces: height of the piece's crest in its own frame (m), where the sun reaches it. */
  crown?: number;
}

const skyKey = vec3(SKY_KEY[0], SKY_KEY[1], SKY_KEY[2]);
const LUMA = vec3(0.2126, 0.7152, 0.0722);
const lum = (c: N): N => dot(c, LUMA);
const sunCol = col(SUN_COLOR);

function commonInputs(double: boolean) {
  const N = double ? normalize(normalWorld.mul(faceDirection)) : normalize(normalWorld);
  const color = attribute('color', 'vec4');
  const ao = color.x;
  const viewDir = normalize(positionWorld.sub(cameraPosition));
  return { N, ao, color, viewDir, V: viewDir.negate() };
}

/** Tangent-space normal using precomputed screen derivatives (safe inside non-uniform branches). */
const bumpNormalGrad = (Ng: N, sample: N, scale: N, dpx: N, dpy: N, dux: N, duy: N): N => {
  const n = sample.xyz.mul(2).sub(1);
  const dp2perp = cross(dpy, Ng), dp1perp = cross(Ng, dpx);
  const T = dp2perp.mul(dux.x).add(dp1perp.mul(duy.x));
  const B = dp2perp.mul(dux.y).add(dp1perp.mul(duy.y));
  const inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), float(1e-12)));
  return normalize(T.mul(n.x.mul(scale).mul(inv)).add(B.mul(n.y.mul(scale).mul(inv))).add(Ng.mul(max(n.z, 0.2))));
};

/** Tangent-space normal applied through a screen-derivative frame (no tangent attribute needed). */
const bumpNormal = (Ng: N, sample: N, scale: N): N => {
  const st = uv();
  return bumpNormalGrad(Ng, sample, scale, dFdx(positionWorld), dFdy(positionWorld), dFdx(st), dFdy(st));
};

/** Albedo luminance relative to the map's own average: grain as a multiplier around 1. */
const grainOf = (map: Texture): N => {
  const st = uv();
  return lum(texture(map, st).rgb).div(max(lum(texture(map, st).level(float(12)).rgb), 0.02));
};

/** Albedo relative to its own average luminance: the map's hue and value as a tint around white. */
const tintOfGrad = (map: Texture, st: N, dux: N, duy: N): N =>
  texture(map, st).grad(dux, duy).rgb.div(max(lum(texture(map, vec2(0.5, 0.5)).level(float(12)).rgb), 0.02));

/** A colour ramp through [position, hex] stops, smooth between every pair. */
const rampOf = (t: N, stops: ReadonlyArray<readonly [number, number]>): N => {
  let c: N = col(stops[0][1]);
  for (let i = 1; i < stops.length; i++) c = mix(c, col(stops[i][1]), smoothstep(stops[i - 1][0], stops[i][0], t));
  return c;
};

/**
 * The sun on a face, 0..1 and continuous: a wrapped (half-Lambert family) lobe on the relief normal,
 * gated by the true face so cast and self shadow fade in together at the terminator.
 */
const sunTerm = (Nn: N, Ng: N, vis: N, wrap = 0.3, power = 1.45): N => {
  const w = saturate(dot(Nn, sunDirNode).add(wrap).div(1 + wrap));
  const gate = smoothstep(-0.2, 0.1, dot(Ng, sunDirNode));
  return pow(w, power).mul(gate).mul(vis);
};

/** How much open sky a face sees, 0..1: the valley hemisphere it turns toward plus the zenith dome. */
const skyTerm = (Nn: N, key: N = skyKey): N => {
  const valley = dot(Nn, key).mul(0.5).add(0.5);
  const dome = Nn.y.mul(0.5).add(0.5);
  return saturate(valley.mul(valley).mul(0.68).add(dome.mul(0.32)));
};

/** Rough dielectric (F0 0.04): GGX sun lobe scaled by the sun term, and a grazing sky rim. */
const sheen = (Nn: N, V: N, rough: N, D: N) => {
  const H = normalize(sunDirNode.add(V));
  const a = rough.mul(rough);
  const a2 = a.mul(a);
  const ndh = saturate(dot(Nn, H)), vdh = saturate(dot(V, H));
  const dd = ndh.mul(ndh).mul(a2.sub(1)).add(1);
  const ggx = a2.div(dd.mul(dd).mul(Math.PI));
  const omv = float(1).sub(vdh);
  const omv2 = omv.mul(omv);
  const fres = omv2.mul(omv2).mul(omv).mul(0.96).add(0.04);
  const spec = ggx.mul(fres).mul(0.25).div(max(vdh.mul(vdh), 0.12)).mul(D);
  const omnv = float(1).sub(saturate(dot(Nn, V)));
  const omnv2 = omnv.mul(omnv);
  const rim = omnv2.mul(omnv2).mul(float(1).sub(rough.mul(0.75)));
  return { spec, rim };
};

/** Antialias-width soft bands for the Citadel: lit / half / shade weights that still read as graphic. */
const softBands = (k: N, w = 0.07) => {
  const a = smoothstep(0.3 - w, 0.3 + w, k);
  const b = max(smoothstep(0.02 - w, 0.02 + w, k).sub(a), 0);
  return { a, b };
};

const citadelVis = (ctx: StoneCtx, n: N) => ctx.cit.visibility(positionWorld, n);

/** Citadel vertices, flagging the inner spire's column and sliding it `CITADEL.spire.shift` across the arch (0: where the asset has it). */
const citadelSpire = () => {
  const S = CITADEL.spire;
  const p = positionLocal;
  const inColumn = abs(p.x.sub(S.x)).lessThan(S.half).and(abs(p.z.sub(S.z)).lessThan(S.half)).and(p.y.greaterThan(S.from));
  const flag: N = select(inColumn, float(1), float(0));
  return { position: vec3(p.x.add(flag.mul(S.shift)), p.y, p.z) as N, flag };
};
/**
 * Sun visibility on kit masonry, as a cascade. Round the rider the dynamic map (fine, and it holds
 * the rider's own shadow); it hands off across its last few metres to the wide fortress map, which
 * carries the wall's, turrets' and merlons' shadows on down the rampart; that lets go by camera
 * distance (`SHADOW.wideFade`), beyond which a far bay is lit by its form alone.
 */
/**
 * Light bounced across the Mega-Arch's throat (CITADEL.portal), 0..1, for a fragment's shade: how
 * squarely the face looks across at the opposite jamb, and how fully that jamb stands in the sun.
 * Model space throughout; the sun is turned into it by the Citadel's yaw.
 */
const portalBounce = (): N => {
  const P = CITADEL.portal;
  const yaw = (tweak('citYaw', (CITADEL_PLACEMENT.rotY * 180) / Math.PI) * Math.PI) / 180;
  // the sun's direction in the model's frame, across the arch (x) and up it (y)
  const sunX = SUN_DIR[0] * Math.cos(yaw) - SUN_DIR[2] * Math.sin(yaw), sunY = SUN_DIR[1];
  const p = positionGeometry;
  const r2: N = vec2(p.x.sub(P.x), max(p.y.sub(P.spring), 0));
  const r = length(r2);
  /** From the face toward the arch's centre line: straight across between the jambs, down from the crown. */
  const inward: N = r2.div(max(r, 1)).negate();
  const inThroat = smoothstep(P.z[0] - 1, P.z[0] + 1, p.z).mul(smoothstep(P.z[1] + 1, P.z[1] - 1, p.z))
    .mul(smoothstep(P.inner - 2, P.inner, r)).mul(smoothstep(P.outer + 2, P.outer, r)).mul(smoothstep(P.base - 1, P.base + 2, p.y));
  const across = saturate(dot(normalLocal.xy, inward));
  // the jamb this face looks at is the one whose own inward faces see the sun
  const source = smoothstep(-0.15, 0.45, dot(inward, vec2(sunX, sunY)).negate());
  return inThroat.mul(pow(across, 0.7)).mul(source).mul(tweak('portalBounce', P.bounce));
};

const kitVis = (ctx: StoneCtx, n?: N) => {
  const p = positionWorld;
  const near = ctx.dyn.coverage(p);
  const nearTaps = ctx.highFidelity === false ? 6 : SHADOW.taps;
  const wideTaps = ctx.highFidelity === false ? 4 : SHADOW.wideTaps;
  const vis = float(1).toVar();
  If(near.greaterThanEqual(0.999), () => {
    vis.assign(ctx.dyn.visibility(p, n, nearTaps));
  }).Else(() => {
    const far = smoothstep(SHADOW.wideFade[0], SHADOW.wideFade[1], length(p.sub(cameraPosition)));
    const wide = float(1).toVar();
    If(far.lessThan(0.999), () => {
      wide.assign(mix(ctx.wide.visibility(p, n, wideTaps), float(1), far));
    });
    If(near.greaterThan(0.001), () => {
      vis.assign(mix(wide, ctx.dyn.visibility(p, n, nearTaps), near));
    }).Else(() => {
      vis.assign(wide);
    });
  });
  return vis;
};

/**
 * Noise-free sun visibility for the Citadel-lit props. `kitVis` rotates its kernel per pixel, which
 * rough masonry hides; on alabaster against cobalt the same penumbra shows as a spray of white
 * speckle. Here every tap is a fixed-disk bilinear one (SunMap.visibilitySmooth), with the receiver
 * moved off the face and toward the sun by the same slope-scaled room the rotated kernel takes.
 */
const kitVisSmooth = (ctx: StoneCtx, n: N) => {
  const p = positionWorld;
  const ndl = dot(n, sunDirNode);
  const tilt = min(sqrt(saturate(float(1).sub(ndl.mul(ndl)))).div(max(ndl, 0.22)), 3.2);
  const at = (m: SunMap): N => p.add(n.mul(m.normalBias.mul(1.5))).add(sunDirNode.mul(tilt.mul(m.penumbra).mul(0.85)));
  const near = ctx.dyn.coverage(p);
  const vis = float(1).toVar();
  If(near.greaterThanEqual(0.999), () => {
    vis.assign(ctx.dyn.visibilitySmooth(at(ctx.dyn), 7));
  }).Else(() => {
    const far = smoothstep(SHADOW.wideFade[0], SHADOW.wideFade[1], length(p.sub(cameraPosition)));
    const wide = float(1).toVar();
    If(far.lessThan(0.999), () => {
      wide.assign(mix(ctx.wide.visibilitySmooth(at(ctx.wide), SHADOW.wideTaps), float(1), far));
    });
    If(near.greaterThan(0.001), () => {
      vis.assign(mix(wide, ctx.dyn.visibilitySmooth(at(ctx.dyn), 7), near));
    }).Else(() => {
      vis.assign(wide);
    });
  });
  return vis;
};

function citadelFill(N: N, ao: N, viewDir: N, extraLight = 0) {
  const sky = skyColorClamped(viewDir, 2, 35);
  let fill = mix(col(CITADEL.shadowCore), sky, CITADEL.shadowSkyMix);
  fill = mix(fill, col(CITADEL.shadowUp), saturate(N.y).mul(CITADEL.shadowUpMix));
  fill = mix(fill, col(CITADEL.recess), float(1).sub(ao).mul(CITADEL.aoDeepen));
  if (extraLight) fill = mix(fill, vec3(1, 1, 1), extraLight);
  return fill;
}

/**
 * Citadel limestone and dome cream. Still the graphic three-value read (blazing alabaster, a lilac
 * half-tone, sky-matched cobalt shadow), but the bands are taken on the form and the cast shadow
 * is multiplied in afterwards, so the 4096 map's penumbra stays a penumbra. The Pass 5 ashlar and
 * ribbed-dome maps ride underneath as a few percent of grain and relief.
 */
export function makeLimestone(ctx: StoneCtx, opts: { dome?: boolean; alabasterKit?: boolean } = {}, tex: StoneTex = {}) {
  const m = new MeshBasicNodeMaterial();
  m.name = opts.dome ? 'Citadel_DomeCream' : 'Citadel_Limestone';
  m.side = opts.alabasterKit ? DoubleSide : FrontSide;
  /** 1 on the inner spire: it stands in open sun behind the arch, wherever the static shadow bake had it. */
  let vSpire: N = float(0);
  if (!opts.alabasterKit) {
    const sp = citadelSpire();
    m.positionNode = sp.position;
    vSpire = varying(sp.flag, 'vCitSpire');
  }
  m.colorNode = Fn(() => {
    const { N: Ng, ao, viewDir } = commonInputs(!!opts.alabasterKit);
    let Nn: N = Ng;
    let grain: N = float(1);
    if (!opts.alabasterKit) {
      if (tex.normalMap) Nn = bumpNormal(Ng, texture(tex.normalMap, uv()), float((tex.normalScale ?? 1) * CITADEL.mapRelief));
      if (tex.map) grain = clamp(mix(float(1), grainOf(tex.map), CITADEL.mapGrain), 0.86, 1.1);
    }
    // Evaluate sun bands FIRST: skip the 9-tap 4096x4096 shadow lookup on back-facing Citadel pixels (>55%) and the sunlit spire
    const b = softBands(dot(Nn, sunDirNode).sub(0.1));
    const vis = float(0).toVar();
    if (opts.alabasterKit) {
      If(b.a.add(b.b).greaterThan(0.001), () => { vis.assign(kitVis(ctx, Ng)); });
    } else {
      If(vSpire.greaterThan(0.999), () => {
        vis.assign(float(1));
      }).ElseIf(b.a.add(b.b).greaterThan(0.001), () => {
        vis.assign(max(citadelVis(ctx, Ng), vSpire));
      });
    }
    const wA = b.a.mul(vis), wB = b.b.mul(vis);
    const wC = float(1).sub(wA).sub(wB);
    const litAo = mix(float(1), ao, CITADEL.litAoStrength);
    const B = opts.dome ? col(CITADEL.domeHalf) : col(CITADEL.limestoneHalf);
    // relief: only real creases (the stepped archivolts, flutes, window reveals) take it. Their
    // sunlit stone leans to the lilac half-tone and their shadow deepens a step; open faces, whose
    // baked AO sits above the threshold, stay the pure alabaster they were.
    const crease = opts.alabasterKit || opts.dome ? float(0) : smoothstep(CITADEL.creaseAo[0], CITADEL.creaseAo[1], ao);
    const A = mix(opts.dome ? col(CITADEL.domeLit, CITADEL.domeLitGain) : col(CITADEL.limestoneLit, CITADEL.limestoneLitGain), B, crease.mul(CITADEL.creaseLit));
    // the spire is seen against the sky through the arch: its shade is a step paler than that sky
    // Skip citadelFill (sky LUT fetch) and portalBounce (5 smoothsteps + pow) on sunlit alabaster faces (wC == 0)
    const C = vec3(0, 0, 0).toVar();
    const bounce = float(0).toVar();
    If(wC.greaterThan(0.001), () => {
      let fill: N = mix(citadelFill(Nn, ao, viewDir, opts.dome ? 0.08 : 0).mul(float(1).sub(crease.mul(CITADEL.creaseShade))), B, vSpire.mul(0.42));
      if (!opts.alabasterKit && !opts.dome) {
        const bnc: N = portalBounce();
        bounce.assign(bnc);
        fill = mix(fill, B, bnc);
      }
      C.assign(fill);
    });
    const c = A.mul(litAo).mul(grain).mul(wA).add(B.mul(mix(float(1), ao, 0.5)).mul(grain).mul(wB)).add(C.mul(mix(float(1), grain, 0.5)).mul(wC));
    // (bounced stone is lit stone: it keeps its value with distance instead of converging on the sky)
    const out: N = applyAerial(c, positionWorld, wC.mul(float(1).sub(bounce.mul(0.85))).add(wB.mul(0.3)).add(wA.mul(0.02)));
    if (opts.alabasterKit) return out;
    // valley mist pooled at the Citadel's foot: the foothill town dissolves into lilac air over the
    // meadow's far crest rather than standing on a hard green line
    const foot = aerialUniforms.h0.sub(AERIAL.hazeH0Offset);
    const mist = exp(max(positionWorld.y.sub(foot), 0).negate().div(CITADEL.mistH))
      .mul(smoothstep(CITADEL.mistDist[0], CITADEL.mistDist[1], length(positionWorld.sub(cameraPosition)))).mul(CITADEL.mistMax);
    return mix(out, col(CITADEL.mist), mist);
  })();
  return m;
}

/**
 * Course props lit as the Citadel (CITADEL_KIT): gates, aqueduct spans and launch ramps, on the
 * Descent and in Endless alike. The same graphic three-value read as `makeLimestone` (alabaster,
 * lilac half-tone, sky cobalt), taken on the form with the traced cast shadow multiplied in, and
 * the Citadel's own colours. What differs is distance: these are ridden through, so near the eye
 * the shade is saturated cobalt and closes on the Citadel's air-paled value only far down the
 * course. Baked AO (COLOR_0.r) deepens recesses to a deeper cobalt and leans sunlit creases to the
 * lilac half-tone; nothing here can go grey or black.
 *
 * The props share one palette-swatch map: `uv.x` says which stone a face is. The bell and finial
 * (the brass swatch) stay metal: gilt in the sun, bronze in shade, mirroring sky and meadow.
 */
export function makeCitadelKit(ctx: StoneCtx, tex: StoneTex = {}, opts: StoneOpts = {}) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Citadel_Kit';
  m.side = DoubleSide;
  const K = CITADEL_KIT;
  const foot = opts.foot ? 1 : 0;
  const vH: N = varying(positionGeometry.y, 'vCitKitY');
  m.colorNode = Fn(() => {
    const { N: Ng, ao, viewDir, V } = commonInputs(true);
    const p = positionWorld;
    const st = uv();
    const dist = length(p.sub(cameraPosition));
    const swatch = !!(opts.swatch && tex.map);
    const gold: N = swatch ? step(K.goldU, st.x) : float(0);
    const dome: N = swatch ? step(K.domeU[0], st.x).mul(step(st.x, K.domeU[1])) : float(0);
    // the swatch map's own figure (veining, grain): a few percent of value, as on the Citadel
    const grain: N = swatch ? clamp(mix(float(1), grainOf(tex.map as Texture), CITADEL.mapGrain), 0.9, 1.08) : float(1);

    const vis = kitVisSmooth(ctx, Ng);
    const b = softBands(dot(Ng, sunDirNode).sub(0.1));
    const wA = b.a.mul(vis), wB = b.b.mul(vis);
    const wC = float(1).sub(wA).sub(wB);
    const aoK = smoothstep(K.ao[0], K.ao[1], ao);
    const crease = float(1).sub(aoK);

    // --- sunlit stone and its half-tone: the Citadel's own
    const half = mix(col(CITADEL.limestoneHalf), col(CITADEL.domeHalf), dome);
    const A = mix(mix(col(CITADEL.limestoneLit, CITADEL.limestoneLitGain), col(CITADEL.domeLit, CITADEL.domeLitGain), dome), half, crease.mul(K.creaseLit));

    // --- shade: cobalt, a share of the sky behind it, lilac on faces that look up; AO deepens it
    const far = smoothstep(K.far[0], K.far[1], dist);
    const sky = skyColorClamped(viewDir, 2, 35);
    let C: N = mix(mix(col(K.shadeDeep), col(K.shade), skyTerm(Ng)), col(CITADEL.shadowCore), far);
    C = mix(C, sky, mix(float(K.skyMix), float(CITADEL.shadowSkyMix), far));
    C = mix(C, col(CITADEL.shadowUp), saturate(Ng.y).mul(CITADEL.shadowUpMix));
    const deep = mix(col(K.cavity), col(K.recess), smoothstep(0.0, 0.45, aoK));
    C = mix(C, mix(deep, col(CITADEL.recess), far), crease.mul(CITADEL.aoDeepen));
    // light handed round by the sunlit stone beside it; a trace of the meadow's green under arches and decks
    C = mix(C, half, float(K.bounce).mul(aoK).mul(float(1).sub(abs(Ng.y).mul(0.6))));
    C = mix(C, col(K.meadowBounce), smoothstep(0.25, 0.9, Ng.y.negate()).mul(aoK).mul(K.meadowMix));

    let c: N = A.mul(grain).mul(wA).add(half.mul(mix(float(1), aoK, 0.35)).mul(grain).mul(wB)).add(C.mul(mix(float(1), grain, 0.5)).mul(wC));
    // polished limestone: a soft glint where the sun rakes it
    const sh = sheen(Ng, V, float(K.roughness), wA);
    c = c.add(sunCol.mul(sh.spec).mul(K.spec).mul(aoK));
    // the plinth stands in the grass: its foot sinks into the sward's shade
    if (foot) c = c.mul(float(1).sub(exp(max(vH, 0).negate().div(K.contactH)).mul(K.contact)));

    if (swatch) {
      // --- bell bronze: a metal. Gilt where the sun finds it, deep bronze in shade, and over both
      // the world it mirrors (cobalt sky above, sunlit meadow below), tinted by the alloy
      const D = sunTerm(Ng, Ng, vis, 0.2, 1.15);
      const R = reflect(viewDir, Ng);
      // what it mirrors: meadow below, cobalt above, and one pale band where the reflection runs level
      // (it hangs in a white stone belfry: level and a little above, that pale stone is what it sees)
      const band = exp(R.y.mul(R.y).mul(-K.goldBand));
      const above = mix(col(K.goldGlow).mul(0.5), skyColorClamped(R, 1, 75), smoothstep(0.2, 0.95, R.y).mul(K.goldSky));
      const env = mix(col(K.goldGround), above, smoothstep(-0.1, 0.06, R.y)).add(col(K.goldGlow).mul(band).mul(0.6));
      const gs = sheen(Ng, V, float(K.goldRoughness), mix(float(K.goldShadeGlint), float(1), D));
      const f0 = col(K.goldF0);
      const fres = pow(float(1).sub(saturate(dot(Ng, V))), 3).mul(0.5).add(0.5);
      const open = mix(float(0.4), float(1), aoK);
      let g: N = mix(col(K.goldShade), col(K.gold).mul(sunCol), D).mul(K.goldBody).mul(open);
      g = g.add(f0.mul(env).mul(fres).mul(K.goldEnv).mul(open));
      g = g.add(f0.mul(sunCol).mul(gs.spec).mul(K.goldSpec));
      c = mix(c, g, gold);
    }
    // shade converges on the sky with distance exactly as the Citadel's does; lit stone holds its value
    const aerialK = mix(wC.add(wB.mul(0.3)).add(wA.mul(0.02)), float(0.08), gold);
    return applyAerial(c, positionWorld, aerialK);
  })();
  return m;
}

export function makeRecess(ctx: StoneCtx) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Citadel_DarkRecess';
  void ctx;
  m.positionNode = citadelSpire().position;
  m.colorNode = Fn(() => {
    const { viewDir } = commonInputs(false);
    const sky = skyColorClamped(viewDir, 2, 35);
    const c = mix(col(CITADEL.recess), sky, 0.25);
    return applyAerial(c, positionWorld, float(1));
  })();
  return m;
}

/**
 * Fortress masonry (Fortress_Stone + Fortress_TrimLight, merged per kit piece; `kitMat` 0 / 1).
 *
 * COLOR_0 = (64-ray AO, block-vs-mortar, baked biological damp). `blockId` is a per-block random the
 * loader derives from mesh connectivity; hashed with the instance index it leans every block of
 * every bay a little warm or cool, so no two bays read as the same stamp. Over that sits the
 * VISUAL_BIBLE §7 growth field M(p, N), evaluated in world space so it never repeats either.
 *
 * Light is physical in its structure: a face is sunlit only when its own normal turns to the sun
 * and the shadow cascade lets the sun reach it, so a merlon's top and up-course side blaze while its
 * meadow face and the notch beside it fall to cobalt, and a great turret's shoulder takes the sun
 * above the diagonal shadow of the wall it stands on. Everything else is lit by the sky it sees.
 */
export function makeFortressStone(ctx: StoneCtx, tex: StoneTex = {}, opts: StoneOpts = {}) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Fortress_Stone';
  m.side = DoubleSide;
  const vInst: N = varying(attribute('kitInstId', 'float'), 'vKitInst');
  /** Height in the piece's own frame (the instance shear and offset never touch it). */
  const vH: N = varying(positionGeometry.y, 'vKitY');
  const foot = opts.foot ? 1 : 0;
  const S = FORTRESS_SUN, L = FORTRESS_LIT, Sh = FORTRESS_SHADE, G = FORTRESS_GEOM, MO = FORTRESS_MOSS;
  m.colorNode = Fn(() => {
    const { N: Ng, ao, color, V } = commonInputs(true);
    const kit = attribute('kitMat', 'float');
    const bid = attribute('blockId', 'float');
    const face = smoothstep(0.3, 0.7, color.y);
    const damp = color.z;
    const p = positionWorld;
    const h: N = foot ? vH : float(G.walkwayH * 0.55);
    const st = uv();
    // Materialize derivatives in outer uniform control flow via .toVar() so TSL emits dpdx/dpdy BEFORE divergent detail/kit branches (WGSL uniformity).
    const dpx: N = dFdx(p).toVar(), dpy: N = dFdy(p).toVar();
    const dux: N = dFdx(st).toVar(), duy: N = dFdy(st).toVar();
    const dist = length(p.sub(cameraPosition));
    // far off, relief and the stone-by-stone spread are under a pixel: they fade before they can shimmer
    const calm: N = opts.rampart ? smoothstep(FORTRESS_FAR.calm[0], FORTRESS_FAR.calm[1], dist) : float(0);
    const detail: N = float(1).sub(calm);

    // --- embedded maps: branch on kit so 93% stone pixels never fetch TrimLight's 2K maps, and skip bump entirely past calm[1]
    const Nn: N = Ng.toVar();
    if (tex.normalMap) {
      const fortRelief = tweak('fortRelief', 1);
      If(detail.greaterThan(0.001), () => {
        if (tex.normalMapB && tex.normalMapB !== tex.normalMap) {
          If(kit.greaterThan(0.5), () => {
            Nn.assign(bumpNormalGrad(Ng, texture(tex.normalMapB!, st).grad(dux, duy), float((tex.normalScaleB ?? 0.55) * fortRelief).mul(detail), dpx, dpy, dux, duy));
          }).Else(() => {
            Nn.assign(bumpNormalGrad(Ng, texture(tex.normalMap!, st).grad(dux, duy), float((tex.normalScale ?? 0.7) * fortRelief).mul(detail), dpx, dpy, dux, duy));
          });
        } else {
          const sc: N = tex.normalMapB ? mix(float(tex.normalScale ?? 0.7), float(tex.normalScaleB ?? 0.55), kit) : float(tex.normalScale ?? 0.7);
          Nn.assign(bumpNormalGrad(Ng, texture(tex.normalMap!, st).grad(dux, duy), sc.mul(fortRelief).mul(detail), dpx, dpy, dux, duy));
        }
      });
    }
    const tint: N = vec3(1, 1, 1).toVar();
    if (tex.map) {
      if (tex.mapB && tex.mapB !== tex.map) {
        If(kit.greaterThan(0.5), () => {
          tint.assign(tintOfGrad(tex.mapB!, st, dux, duy));
        }).Else(() => {
          tint.assign(tintOfGrad(tex.map!, st, dux, duy));
        });
      } else {
        tint.assign(tintOfGrad(tex.map, st, dux, duy));
      }
      tint.assign(mix(vec3(1, 1, 1), clamp(tint, 0.5, 1.3), detail.mul(0.7).add(0.3)));
    }
    // Close-up chiseled limestone micro-relief & mineral grain (analytic world-space finite difference, zero cost far off)
    const microFar = ctx.highFidelity === false ? 26 : 38;
    const microGrain = float(1).toVar();
    If(dist.lessThan(microFar).and(face.greaterThan(0.1)), () => {
      const mFade = float(1).sub(smoothstep(12, microFar, dist)).mul(face);
      const mp = vec2(p.z.add(p.x.mul(0.41)), p.y.add(p.x.mul(0.73)));
      const eps = 0.016;
      const mAt = (q: N) => vnoise2(q.mul(13.5)).mul(0.58).add(vnoise2(q.mul(37.0).add(vec2(7.3, 19.1))).mul(0.42));
      const m0 = mAt(mp);
      const mx = mAt(mp.add(vec2(eps, 0))).sub(m0);
      const my = mAt(mp.add(vec2(0, eps))).sub(m0);
      const tanH = normalize(cross(vec3(0, 1, 0), Ng).add(vec3(0, 0, 1e-4)));
      const tanV = cross(Ng, tanH);
      Nn.assign(normalize(Nn.sub(tanH.mul(mx.mul(0.55).mul(mFade))).sub(tanV.mul(my.mul(0.55).mul(mFade)))));
      microGrain.assign(mix(float(1), float(0.95).add(m0.mul(0.1)), mFade));
    });
    const grain = clamp(lum(tint).mul(microGrain), 0.6, 1.3);

    // --- direct sun: the face's own normal, the real sun, the dual shadow cascade. Nothing else.
    const sunDot = dot(Ng, sunDirNode);
    const lobe = saturate(sunDot.add(S.wrap).div(1 + S.wrap));
    const vis = float(0).toVar();
    // Faces turned past the wrap terminator (sunDot <= -0.20) have D=0 and exposure=0 regardless of shadow maps.
    If(lobe.greaterThan(S.roll[0]), () => {
      vis.assign(kitVis(ctx, Ng));
    });
    if (opts.rampart && S.farWallShadowH[opts.rampart] > 0) {
      // past the wide map a far drum has no traced shadow: stand the wall's own shadow back in below its walk
      const far = smoothstep(SHADOW.wideFade[0], SHADOW.wideFade[1], dist);
      const H = S.farWallShadowH[opts.rampart];
      vis.assign(vis.mul(float(1).sub(far.mul(float(1).sub(smoothstep(H - 0.6, H + 0.4, h))))));
    }
    const D: N = smoothstep(S.roll[0], S.roll[1], lobe).mul(vis);

    const sky = skyTerm(Nn);
    // baked 64-ray AO: joints, embrasures and machicolation arches go black; open faces keep their light
    const aoS = smoothstep(Sh.aoBlack, Sh.aoOpen, ao);

    // --- block identity and world-space ageing
    const r1 = hash11(bid.mul(917.3).add(vInst.mul(13.37)).add(1.7));
    const along = p.z.add(p.x.mul(0.37));
    const big = fbm2lo(vec2(along, p.y.mul(1.5)).div(19));

    // ================= VISUAL_BIBLE §7: M(p, N) =================
    // (4) solar desiccation vs sky-dew survival
    const exposure = smoothstep(MO.sunDamp, MO.sunDry, sunDot).mul(vis);
    const survival = mix(float(MO.survival), float(0.37), exposure);
    const crevice = float(1).sub(ao);
    const patch = fbm2lo(vec2(along, p.y).mul(0.3).add(vec2(3.3, 1.7)));
    // (2) capillary wick out of the meadow, climbing the vertical mortar channels
    const wick = float(0).toVar();
    if (foot) {
      If(h.lessThan(MO.wickTop + 1.6), () => {
        const channel = vnoise2(vec2(along.mul(1.7), 0.3)).mul(0.5).add(0.75);
        wick.assign(exp(max(h, 0).negate().div(MO.wickH)).mul(channel).mul(float(1).sub(smoothstep(MO.wickTop, MO.wickTop + 1.6, h))));
      });
    }
    // (3) drip lines: runoff through the merlon gaps, broad under the lip, thinning into rivulets
    const drip = float(0).toVar();
    if (foot) {
      const dTop = float(G.walkwayH - 0.35).sub(h);
      const cellZ = along.div(G.merlonPitch);
      const active = smoothstep(0.42, 0.5, hash11(floor(cellZ).add(17.3)));
      const below = smoothstep(-0.1, 0.5, dTop).mul(float(1).sub(kit));
      const dripGate = below.mul(active);
      If(dripGate.greaterThan(0.001), () => {
        const fall = saturate(dTop.div(7.5));
        const across = abs(fract(cellZ).sub(0.5)).mul(2);
        const plume = float(1).sub(smoothstep(mix(float(0.75), float(0.14), fall), mix(float(1.0), float(0.3), fall), across));
        const rivulet = smoothstep(0.6, 0.86, vnoise2(vec2(along.mul(6.5), p.y.mul(0.32))));
        drip.assign(dripGate.mul(plume.mul(exp(dTop.max(0).negate().div(3.2))).add(rivulet.mul(plume.add(0.25)).mul(exp(dTop.max(0).negate().div(7))).mul(0.6))));
      });
    }
    // Exact upper bound on M before cell2 (creep in [0,1]): skips 9-tap Worley cell2 (27 sin ops) on ~75% of dry masonry!
    const moisture = float(opts.rampart ? 0.14 : 0.07).add(wick.mul(0.5)).add(drip.mul(0.55)).add(crevice.mul(0.2)).add(patch.sub(0.5).mul(opts.rampart ? 0.46 : 0.34)).add(damp.mul(0.3));
    const saturation = moisture.mul(survival);
    const film = max(saturation.sub(0.7), 0).mul(1.38);
    const dampTerm = damp.mul(mix(float(0.35), float(1.05), patch)).mul(mix(float(1), float(0.4), exposure));
    const rimMax = max(float(1).sub(face), float(0.3)).mul(float(0.4).add(crevice.mul(0.3))).mul(saturation);
    const mMax = max(dampTerm, film.add(rimMax));
    const moss = float(0).toVar();
    const ceX = float(0.5).toVar();
    If(mMax.greaterThan(MO.onset[0]), () => {
      const ce = cell2(vec2(along, p.y).mul(1.25));
      ceX.assign(ce.x);
      const creep = float(1).sub(smoothstep(0.0, 0.2, ce.y));
      const seed = max(float(1).sub(face), creep.mul(0.3));
      const rim = seed.mul(float(0.2).add(creep.mul(0.2)).add(crevice.mul(0.3))).mul(saturation);
      const M = saturate(max(dampTerm, film.add(rim)));
      moss.assign(smoothstep(MO.onset[0], MO.onset[1], M));
    });
    const stain = saturate(drip.mul(1.25)).mul(float(1).sub(exposure.mul(0.7)));

    // damp contact bed under the volumetric cover: only evaluate mossProvince (8 sines) inside the two bands
    const bedFoot = foot ? exp(max(h, 0).negate().div(WALL_MOSS.wickH * 1.3)).mul(float(1).sub(smoothstep(WALL_MOSS.wickTop - 0.6, WALL_MOSS.wickTop + 0.8, h))) : float(0);
    const bedTop = opts.rampart === 'wall' ? smoothstep(WALL_MOSS.corniceBand[0] - 1.2, WALL_MOSS.corniceBand[0] + 1, h).mul(float(1).sub(smoothstep(12.35, 12.7, h))).mul(0.7) : float(0);
    const bedBand = max(bedFoot, bedTop);
    const bed = float(0).toVar();
    If(bedBand.greaterThan(0.001), () => {
      bed.assign(saturate(bedBand.mul(mossProvince(p)).mul(mix(float(0.55), float(1), crevice)).mul(float(1).sub(kit.mul(0.6)))));
    });
    const contact = foot ? float(1).sub(smoothstep(0, Sh.contactH, max(h, 0))) : float(0);
    const rough = mix(float(Sh.roughness), float(Sh.trimRoughness), kit).add(moss.mul(0.12));

    // --- shade path (skipped on fully sunlit fragments)
    const shade = vec3(0, 0, 0).toVar();
    const rimOut = float(0).toVar();
    If(D.lessThan(0.999), () => {
      const spall = vnoise2(vec2(along, p.y).mul(0.95).add(vec2(3.1, 8.7)));
      const hN = saturate(h.div(G.walkwayH));
      const tiltUp = Nn.y.sub(Ng.y);
      const E = saturate(sky.sub(Sh.skyAt[0]).div(Sh.skyAt[1] - Sh.skyAt[0]).add(tiltUp.mul(Sh.relief))
        .add(r1.sub(0.5).mul(Sh.block).mul(detail.mul(0.6).add(0.4))).add(grain.sub(1).mul(Sh.albedo)).add(big.sub(0.5).mul(Sh.province))
        .add(hN.sub(0.5).mul(Sh.height)).add(spall.sub(0.5).mul(0.08)).add(kit.mul(Sh.trim))).mul(1.08);
      const open = rampOf(E, Sh.ramp).mul(mix(vec3(1, 1, 1), tint, Sh.tint)).mul(mix(float(0.45), float(1), aoS));
      const crev = mix(col(Sh.crevice[0]), col(Sh.crevice[1]), saturate(sky.mul(1.2)));
      const sC = mix(crev, open, face.mul(smoothstep(0.0, 0.35, aoS))).toVar();
      sC.assign(mix(sC, col(Sh.drip), stain.mul(Sh.dripMix)));
      If(moss.greaterThan(0.001), () => {
        const pillow = float(1).sub(smoothstep(0.05, 0.48, ceX));
        const core = mix(col(MO.core[0]), col(MO.core[1]), patch);
        const mossShade = mix(core, col(MO.rim[0]), pillow.mul(0.3).mul(saturate(Nn.y.add(0.4))).add(sky.mul(0.12))).mul(mix(float(0.3), float(1), aoS));
        sC.assign(mix(sC, mossShade, moss.mul(MO.film)));
      });
      sC.assign(mix(sC, col(WALL_MOSS_LOOK.bed), bed.mul(WALL_MOSS_LOOK.bedShade)));
      sC.assign(sC.mul(mix(float(1), float(Sh.underside), smoothstep(0.12, 0.55, Ng.y.negate()))));
      if (foot) sC.assign(mix(sC, col(Sh.contact), contact.mul(contact).mul(Sh.contactMix)));
      shade.assign(sC);
      const omnv = float(1).sub(saturate(dot(Nn, V)));
      const omnv2 = omnv.mul(omnv);
      rimOut.assign(omnv2.mul(omnv2).mul(float(1).sub(rough.mul(0.75))));
    });

    // --- sun path (skipped on the ~85% shaded fortress wall where D == 0)
    const lit = vec3(0, 0, 0).toVar();
    const specOut = float(0).toVar();
    If(D.greaterThan(0.001), () => {
      const r2 = hash11(bid.mul(311.9).add(vInst.mul(7.13)).add(9.2));
      const relief = mix(float(S.reliefFloor), float(1), saturate(dot(Nn, sunDirNode).sub(sunDot).mul(S.reliefGain).add(0.85)));
      const litStone = mix(col(L.stone[0]), col(L.stone[1]), r2).mul(r1.mul(0.08).add(0.92));
      let A: N = mix(litStone, col(L.trim), kit);
      A = mix(A, col(L.stain), smoothstep(0.6, 0.76, big).mul(0.25).mul(float(1).sub(kit)));
      A = A.mul(mix(vec3(1, 1, 1), tint, L.tint));
      const lC = mix(col(L.mortar), A, face).mul(mix(float(0.22), float(1), smoothstep(0.05, 0.3, ao))).mul(relief).toVar();
      lC.assign(mix(lC, lC.mul(vec3(0.6, 0.63, 0.55)), stain.mul(0.4)));
      If(moss.greaterThan(0.001), () => {
        const pillow = float(1).sub(smoothstep(0.05, 0.48, ceX));
        const mossLit = mix(col(MO.rim[1]), col(MO.tip[1]), pillow);
        lC.assign(mix(lC, mossLit, moss.mul(mix(float(0.7), float(0.3), exposure)).mul(MO.film)));
      });
      lC.assign(lC.mul(float(1).sub(bed.mul(WALL_MOSS_LOOK.bedLit))));
      if (foot) lC.assign(lC.mul(float(1).sub(contact.mul(0.3))));
      lit.assign(lC);
      const H = normalize(sunDirNode.add(V));
      const a = rough.mul(rough);
      const a2 = a.mul(a);
      const ndh = saturate(dot(Nn, H)), vdh = saturate(dot(V, H));
      const dd = ndh.mul(ndh).mul(a2.sub(1)).add(1);
      const ggx = a2.div(dd.mul(dd).mul(Math.PI));
      const omv = float(1).sub(vdh);
      const omv2 = omv.mul(omv);
      const fres = omv2.mul(omv2).mul(omv).mul(0.96).add(0.04);
      specOut.assign(ggx.mul(fres).mul(0.25).div(max(vdh.mul(vdh), 0.12)).mul(D));
    });

    // --- compose: shade rolls into sunlit stone at the real terminator and shadow edge; sheen on top
    let c: N = mix(shade, lit.mul(sunCol), D);
    c = c.add(sunCol.mul(specOut).mul(float(1).sub(moss.mul(0.8))).mul(face).mul(L.spec));
    c = c.add(col(Sh.ramp[Sh.ramp.length - 2][1]).mul(rimOut).mul(aoS).mul(face).mul(float(1).sub(D)).mul(Sh.rim));
    return applyWorldAerial(c, positionWorld, mix(float(tweak('skyConverge', Sh.skyConverge)), float(0.08), D));
  })();
  return m;
}

/**
 * Living cover (Fortress_Moss): cushion moss, sedge and ledge grass on the kit and the cliff.
 * The embedded 2K bryophyte albedo decides where a cushion is frond and where it is humus; COLOR_0.r
 * is baked AO. Velvety green-black cores, a wrapped sun, a pine-olive graze where sun or sky rakes
 * the cushion's edge, and a world-space drift between wet and dry cover so no two bays match. Tufts
 * sway with the meadow wind through the asset's `_wind` tip-leverage attribute.
 */
export function makeMoss(ctx: StoneCtx, tex: StoneTex = {}) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Fortress_Moss';
  m.side = DoubleSide;
  const MO = FORTRESS_MOSS;
  const w = attribute('_wind', 'float');
  const t = meadowUniforms.time;
  const phase = float(instanceIndex).mul(1.618).add(positionGeometry.z.mul(0.21)).add(positionGeometry.x.mul(0.13));
  const gust = sin(t.mul(0.9).add(phase)).mul(0.5).add(0.5);
  const sway = float(0.05).add(gust.mul(0.2)).add(sin(t.mul(6.3).add(phase.mul(7))).mul(0.025));
  // (positionLocal, not positionGeometry: the node runs after the instance transform, and reading
  // the raw attribute here threw every kit piece's cover back to the piece's own origin)
  m.positionNode = positionLocal.add(vec3(WIND_DIR.x, 0, WIND_DIR.y).mul(sway.mul(w)));
  const vTip: N = varying(w, 'vMossTip');
  m.colorNode = Fn(() => {
    const { N: Ng, ao, V } = commonInputs(true);
    const st = uv();
    const p = positionWorld;
    let Nn: N = Ng;
    if (tex.normalMap) Nn = bumpNormal(Ng, texture(tex.normalMap, st), float(tex.normalScale ?? 0.76));
    // frond vs humus from the albedo's own value; its green-to-yellow lean as a small hue shift
    let frond: N = float(0.6);
    let warm: N = float(0);
    if (tex.map) {
      const a = texture(tex.map, st).rgb;
      frond = smoothstep(0.02, 0.2, lum(a));
      warm = saturate(a.x.div(max(a.y, 0.01)).sub(0.45).mul(1.6));
    }
    const tip = saturate(vTip.mul(2.2));
    const aoS = smoothstep(0.04, 0.7, ao);
    // world-space, multi-scale: bay-sized wet and dry provinces, metre-sized colonies, hand-sized mottle
    const province = fbm2(vec2(p.z.add(p.x.mul(0.4)), p.y.mul(1.3)).div(23).add(vec2(11.3, 4.1)));
    const colony = vnoise2(vec2(p.z.add(p.x), p.y).div(2.7).add(vec2(5.9, 2.2)));
    const mottle = vnoise2(vec2(p.z.sub(p.x), p.y).mul(2.3));
    const drift = province.mul(0.6).add(colony.mul(0.3)).add(mottle.mul(0.1));
    const dry = smoothstep(0.55, 0.78, drift), wet = smoothstep(0.45, 0.22, drift);

    const vis = kitVis(ctx, Ng);
    const D = sunTerm(Nn, Ng, vis, 0.45, 1.25);
    const sky = skyTerm(Nn);
    const velvet = pow(float(1).sub(abs(dot(Nn, V))), 2.4);

    // sunlit cover is the mid pine-olive; only the tips of tufts and fronds reach the brighter olive
    let lit: N = mix(col(MO.rim[0]), mix(col(MO.rim[1]), col(MO.tip[1]), saturate(tip.mul(0.85).add(frond.mul(0.25)))), frond);
    lit = mix(lit, col(MO.dry), dry.mul(0.42).add(warm.mul(0.12)));
    lit = mix(lit, col(MO.wet), wet.mul(0.4));
    lit = lit.mul(mix(float(0.86), float(1.1), mottle)).mul(mix(float(0.62), float(1), aoS));

    const core = mix(col(MO.core[0]), col(MO.core[1]), saturate(frond.mul(0.7).add(colony.mul(0.3))));
    let shade: N = mix(core, col(MO.rim[0]), saturate(sky.mul(0.9).mul(frond).add(tip.mul(0.25))).mul(0.8));
    shade = mix(shade, col(MO.wet), wet.mul(0.22).mul(frond));
    shade = mix(col(MO.core[0]), shade, mix(float(0.25), float(1), aoS));

    let c: N = mix(shade, lit.mul(sunCol), D);
    // the cushion's edge: olive where the sun grazes it, a quieter sky-lit olive in shade
    c = mix(c, col(MO.graze), velvet.mul(aoS).mul(mix(float(0.18), float(0.55), D)).mul(mix(float(0.5), float(1), frond)));
    return applyWorldAerial(c, positionWorld, mix(float(0.12), float(0.06), D));
  })();
  return m;
}

/** World-space moisture provinces (MOSS_PROVINCE), the same sum of sines WallMoss places its cover by. */
const mossProvince = (p: N): N => {
  const along = p.z.add(p.x.mul(0.37));
  let v: N = float(0.5);
  for (const [a, ka, ky, ph] of MOSS_PROVINCE.terms) v = v.add(sin(along.mul(ka).add(p.y.mul(ky)).add(ph)).mul(a));
  return smoothstep(MOSS_PROVINCE.contrast[0], MOSS_PROVINCE.contrast[1], v);
};

/**
 * Bryophyte micro-relief: a few thousand leaflets per square metre read as a fine, soft, clumped
 * nap. A world-space height field of two value-noise octaves, bumped through screen derivatives
 * (no tangents needed), faded out with distance before it can shimmer.
 */
const bryoBump = (Ng: N, p: N, strength: N): N => {
  const q = vec2(p.x.add(p.z.mul(0.83)), p.y);
  const h = vnoise2(q.mul(31)).mul(0.62).add(vnoise2(vec2(p.z.sub(p.x.mul(0.6)), p.y.add(p.x.mul(0.4))).mul(83).add(7.7)).mul(0.38));
  const dpx: N = dFdx(p), dpy: N = dFdy(p);
  const dhx: N = dFdx(h), dhy: N = dFdy(h);
  const r1: N = cross(dpy, Ng), r2: N = cross(Ng, dpx);
  const det: N = dot(dpx, r1);
  const grad = r1.mul(dhx).add(r2.mul(dhy)).mul(select(det.lessThan(0), float(-1), float(1)));
  return normalize(Ng.mul(abs(det)).sub(grad.mul(strength).mul(0.02)).add(Ng.mul(1e-9)));
};

/**
 * A height field `h` (m) standing on a surface, as a normal: the true surface gradient through
 * screen derivatives (no tangents), scaled by `k`. Edges of the field turn toward and away from the
 * light, which is what gives a painted-on cover its thickness.
 */
const heightBump = (Ng: N, p: N, h: N, k: N): N => {
  const dpx: N = dFdx(p), dpy: N = dFdy(p);
  const dhx: N = dFdx(h), dhy: N = dFdy(h);
  const r1: N = cross(dpy, Ng), r2: N = cross(Ng, dpx);
  const det: N = dot(dpx, r1);
  const grad = r1.mul(dhx).add(r2.mul(dhy)).mul(select(det.lessThan(0), float(-1), float(1)));
  return normalize(Ng.mul(abs(det)).sub(grad.mul(k)).add(Ng.mul(1e-9)));
};

/**
 * Volumetric wall moss (WallMoss): instanced cushions, hanging curtains and ledge sedge.
 *
 * COLOR_0 = (baked crevice AO, reach / tip height, layer, 1); `mossInst` per instance = (seed,
 * province wetness, size m, zone). Light is the kit's: the real sun through the dual shadow
 * cascade, wrapped deep because moss scatters rather than shades; the sky it sees for the rest.
 * Over that the bryophyte's own look: pitch humus in the creases, a brooding pine body, velvety
 * olive-emerald nap where light grazes the pillows, warm dry olive only on sunlit upper tips, and
 * an olive glow through thin curtains and blades when the sun is behind them.
 */
export function makeWallMoss(ctx: StoneCtx, form: 'cushion' | 'drape' | 'tuft' | 'sprig', tier: 'near' | 'noBump' | 'far' = 'near') {
  const noBump = tier !== 'near';
  const farLod = tier === 'far';
  const m = new MeshBasicNodeMaterial();
  m.name = `WallMoss_${form}${tier === 'near' ? '' : '_' + tier}`;
  // Cushions are closed outward-wound domes tucked into masonry; FrontSide cuts 50% of cushion rasterization.
  m.side = form === 'cushion' ? FrontSide : DoubleSide;
  const Lk = WALL_MOSS_LOOK, Wm = WALL_MOSS;
  const inst = attribute('mossInst', 'vec4');
  if (form !== 'cushion') {
    // curtains and sedge sway from the anchor: tip leverage `_wind`, in metres of reach
    const w = attribute('_wind', 'float');
    const t = meadowUniforms.time;
    const phase = inst.x.mul(43.7).add(positionLocal.y.mul(0.9));
    const gust = sin(t.mul(0.85).add(phase)).mul(0.5).add(0.5);
    const flutter = sin(t.mul(4.7).add(phase.mul(3.1))).mul(0.18);
    // 'sprig' carries curtains and sedge in one draw: `mossInst.w` >= 10 marks a tuft instance, and
    // each vertex's `sprigKind` says which of the two shapes it belongs to; the other collapses away
    const isTuft: N = form === 'tuft' ? float(1) : form === 'drape' ? float(0) : step(9.5, inst.w);
    const reach: N = mix(w.mul(inst.z.min(2.4)).mul(w), w.mul(inst.z), isTuft);
    const amp: N = mix(float(Wm.sway.drape), float(Wm.sway.tuft), isTuft);
    const lift: N = reach.mul(gust).mul(amp).mul(0.25).negate().mul(isTuft);
    let pos: N = positionLocal.add(vec3(WIND_DIR.x, 0, WIND_DIR.y).mul(reach.mul(gust.mul(0.8).add(0.2).add(flutter)).mul(amp))).add(vec3(float(0), lift, float(0)) as N);
    if (form === 'sprig') pos = select(abs(attribute('sprigKind', 'float').sub(isTuft)).greaterThan(0.5), vec3(0, 0, 0), pos);
    m.positionNode = pos;
  }
  if (form === 'cushion') {
    // a lobe holds its share of the wall's coverage with distance: once it nears a pixel its
    // footprint widens around its root, so a far colony stays a colony instead of dissolving
    const at = attribute('mossAt', 'vec3');
    const dAt = length(at.sub(cameraPosition));
    // past the near ring the colony hearts lose their clump lobes: the main lobes widen to cover for them
    const grow = float(1).add(smoothstep(Wm.holdFrom[0], Wm.holdFrom[1], dAt).mul(Wm.hold)).add(smoothstep(Wm.nearLod - 12, Wm.nearLod + 4, dAt).mul(Wm.holdFar));
    m.positionNode = at.add(positionLocal.sub(at).mul(grow));
  }
  const vInst: N = varying(inst, 'vMossInst');
  m.colorNode = Fn(() => {
    const { N: Ng, ao: aoV, color, viewDir, V } = commonInputs(form !== 'cushion');
    const p = positionWorld;
    const tip = saturate(color.y.mul(form === 'cushion' ? 1.1 : 1.6));
    const seed = vInst.x, wet = vInst.y;
    const dist = length(p.sub(cameraPosition));
    const ao = saturate(aoV);

    // nap: the fine micro-relief (strictly 0 beyond bumpFade[1] = 48m, omitted on noBump/far materials) and leaflet speckle (< 70m)
    const Nn: N = noBump ? Ng : bryoBump(Ng, p, float(Lk.bump).mul(float(1).sub(smoothstep(Lk.bumpFade[0], Lk.bumpFade[1], dist))));
    const frond = float(0.55).toVar();
    if (!farLod) {
      If(dist.lessThan(80), () => {
        const speck = vnoise2(vec2(p.x.add(p.z), p.y).mul(61).add(seed.mul(31))).mul(0.55).add(vnoise2(vec2(p.z.sub(p.x), p.y).mul(23)).mul(0.45));
        const nearFade = float(1).sub(smoothstep(24, 80, dist));
        frond.assign(mix(float(0.55), smoothstep(0.3, 0.72, speck), nearFade));
      });
    }
    const grass: N = form === 'tuft' ? smoothstep(3.5, 4.5, vInst.w) : form === 'sprig' ? smoothstep(13.5, 14.5, vInst.w) : float(0);

    // light: wrapped sun through the dual cascade; in shade, the form itself: the sky dome lights a
    // pillow's crown, its flanks see the open valley, its underside and roots see only stone
    const gate = smoothstep(-0.45, 0.05, dot(Ng, sunDirNode));
    const sunDot = dot(Nn, sunDirNode);
    const lobe = saturate(sunDot.add(Lk.wrap).div(1 + Lk.wrap));
    const vis = float(0).toVar();
    if (form === 'cushion') {
      If(gate.greaterThan(0.001).and(lobe.greaterThan(0.05)), () => { vis.assign(kitVis(ctx, Ng)); });
    } else {
      vis.assign(kitVis(ctx, Ng));
    }
    const D: N = smoothstep(0.05, 0.75, lobe).mul(gate).mul(vis);
    const sky = skyTerm(Nn);
    const crownSky = saturate(Nn.y.mul(0.62).add(sky.mul(0.55)).sub(0.05));
    const occl = smoothstep(0.03, 0.62, ao);

    // shade path (skipped on fully sunlit moss)
    const shade = vec3(0, 0, 0).toVar();
    If(D.lessThan(0.999), () => {
      const humus = mix(col(Lk.humus[0]), col(Lk.humus[1]), seed);
      const core = mix(col(Lk.core[0]), col(Lk.core[1]), saturate(seed.mul(0.5).add(frond.mul(0.5))));
      let body: N = mix(humus, core, occl);
      body = mix(body, col(Lk.wet), wet.mul(0.35).mul(float(1).sub(tip)));
      let sC: N = mix(body, col(Lk.rim[0]), pow(crownSky, 2.4).mul(mix(float(0.1), float(0.45), frond)).mul(mix(float(0.6), float(1), tip)));
      sC = sC.mul(mix(float(0.42), float(1.1), pow(crownSky, 1.15))).mul(mix(float(0.55), float(1.08), frond)).mul(mix(float(0.25), float(1), occl));
      if (form === 'tuft' || form === 'sprig') {
        const gShade = mix(col(WALL_TURF.shade[1]), col(WALL_TURF.shade[3]), tip).mul(mix(float(0.55), float(1.1), crownSky));
        sC = mix(sC, gShade, grass);
      }
      shade.assign(sC);
    });

    // sun path (skipped on the ~90% shaded meadow face where D == 0)
    const lit = vec3(0, 0, 0).toVar();
    If(D.greaterThan(0.001), () => {
      const crown = saturate(Nn.y.mul(0.7).add(0.3)).mul(tip);
      let lC: N = mix(col(Lk.core[1]), mix(col(Lk.rim[0]), col(Lk.rim[1]), frond), occl.mul(0.55).add(tip.mul(0.45)));
      lC = mix(lC, col(Lk.dry), crown.mul(frond).mul(float(1).sub(wet.mul(0.7))).mul(0.6));
      lC = lC.mul(mix(float(0.4), float(1), occl)).mul(mix(float(0.7), float(1.05), frond));
      if (form === 'tuft' || form === 'sprig') {
        lC = mix(lC, mix(col(WALL_TURF.lit[0]), col(WALL_TURF.lit[2]), tip), grass);
      }
      lit.assign(lC);
    });

    let c: N = mix(shade, lit.mul(sunCol), D);
    // velvet: the nap scatters back at grazing view, from its sky-lit crown and where the sun is
    const velvet = pow(float(1).sub(abs(dot(Nn, V))), 2.4).mul(occl).mul(mix(crownSky.mul(0.35), float(1), D));
    c = c.add(col(Lk.velvet).mul(velvet).mul(Lk.velvetGain).mul(frond).mul(float(1).sub(grass)));
    if (form !== 'cushion') {
      // thin curtains and blades: olive glow when the sun shines through them toward the eye
      const dvs = saturate(dot(viewDir, sunDirNode));
      const through = dvs.mul(dvs).mul(dvs).mul(vis).mul(float(1).sub(abs(dot(Ng, V)).mul(0.5)));
      c = c.add(col(Lk.translucency).mul(through).mul(Lk.translucencyGain).mul(tip.mul(0.6).add(0.4)));
    }
    return applyWorldAerial(c, positionWorld, mix(float(Lk.skyConverge[0]), float(Lk.skyConverge[1]), D));
  })();
  return m;
}

/**
 * Cliff_Basalt: the escarpment (CLIFF_LOOK). COLOR_0 = (AO, signed bend, upward shelf).
 *
 * The cliff stands in its own shadow, so the sun never models it; a painter would block it in by
 * where each fracture plane faces. That is what this does: the baked fracture normal gives every
 * plane a tilt, its exposure to a key set up and out over the valley sorts it into one of three
 * values (deep indigo, ultramarine-cobalt mass, slate-cerulean lit plane) with a narrow turn
 * between them, and inside each value the plane still rolls a little so it never poster-flattens.
 * Baked AO draws navy joints between the columns; convex bevels and fracture edges turned to the
 * key take a pale catch-light; the crest, which is the only rock the sun reaches, takes the sun.
 * Moss is pine-emerald and lives only where water does: caps on upward ledges, and thin streaks
 * running down the joints. Lilac-blue air thickens with distance and up the face.
 * The Pass 5 monoliths bring a unique 2K pigment map and fracture normal; the old tiling slab gets
 * the same read from world-space cleavage instead.
 */
export function makeCliff(ctx: StoneCtx, tex: StoneTex = {}, opts: StoneOpts = {}) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Cliff_Basalt';
  const hf = ctx.highFidelity !== false;
  const C = CLIFF_LOOK;
  const img = tex.map?.image as { width?: number } | undefined;
  const baked = !!(tex.map && img && (img.width ?? 0) >= 1024);
  m.side = DoubleSide;
  const top = opts.crown ?? 260;
  /** Height above the piece's own foot: where rock meets the terrace the sky is cut off. */
  const vH: N = varying(positionGeometry.y, 'vCliffY');
  const kl = 1 / Math.hypot(C.key[0], C.key[1], C.key[2]);
  const key = vec3(C.key[0] * kl, C.key[1] * kl, C.key[2] * kl);
  m.colorNode = Fn(() => {
    const { N: Ng, ao, color, viewDir } = commonInputs(true);
    const p = positionWorld;
    const st = uv();
    const dist = length(p.sub(cameraPosition));
    const Nn: N = tex.normalMap ? bumpNormal(Ng, texture(tex.normalMap, st), float((tex.normalScale ?? 1) * tweak('cliffRelief', C.relief))) : Ng;

    // world-space fields, triplanar on the two walls: skip minor axis below 14% weight (cuts ~45% of cliff noise ops seamlessly)
    const wxRaw = abs(Ng.x), wzRaw = abs(Ng.z);
    const wTot = wxRaw.add(wzRaw).add(0.001);
    const wx = smoothstep(0.14, 0.34, wxRaw.div(wTot));
    const wz = smoothstep(0.14, 0.34, wzRaw.div(wTot));
    const invW = float(1).div(wx.add(wz).add(0.0001));
    const tri = (f: (u: N, v: N) => N): N => {
      const acc = float(0).toVar();
      If(wx.greaterThan(0.001), () => { acc.addAssign(f(p.z, p.y).mul(wx)); });
      If(wz.greaterThan(0.001), () => { acc.addAssign(f(p.x.add(41.7), p.y).mul(wz)); });
      return acc.mul(invW);
    };
    // bay-sized provinces: whole stretches of the face a value lighter or deeper
    const province = hf
      ? tri((u, v) => fbm2lo(vec2(u.mul(0.019), v.mul(0.013)).add(vec2(9.1, 2.7))))
      : tri((u, v) => vnoise2(vec2(u.mul(0.019), v.mul(0.013)).add(vec2(9.1, 2.7))));
    // palette-knife strokes: a metre or two wide, tens of metres tall, wandering a little off vertical
    const stroke = (hf
      ? tri((u, v) => vnoise2(vec2(u.mul(0.62).add(v.mul(0.035)), v.mul(0.028))).mul(0.6)
          .add(vnoise2(vec2(u.mul(1.7).sub(v.mul(0.05)), v.mul(0.07)).add(5.5)).mul(0.4)))
      : tri((u, v) => vnoise2(vec2(u.mul(0.62).add(v.mul(0.035)), v.mul(0.028))))).sub(0.5);

    // baked pigment: which planes the bake found sky-lit, and the crack lines drawn through them
    let broad: N, crack: N;
    if (baked) {
      const pig = texture(tex.map as Texture, st).rgb;
      const cover = smoothstep(0.015, 0.06, lum(pig));
      // (a ratio, so it holds through the mips; the black gutters between UV islands read as neither)
      broad = mix(float(0.5), smoothstep(0.34, 0.56, pig.z.div(pig.z.add(pig.y.mul(1.3)).add(0.004))), cover);
      const isle = mix(float(0.125), float(0.36), broad);
      crack = smoothstep(0.3, 0.8, lum(pig).div(isle));
    } else {
      const s = tri((u, v) => vnoise2(vec2(u.mul(0.105), v.mul(0.013))).mul(0.5)
        .add(vnoise2(vec2(u.mul(0.29).add(7.1), v.mul(0.043).add(3.3))).mul(0.32))
        .add(vnoise2(vec2(u.mul(0.83).add(v.mul(0.21)), v.mul(0.115)).add(19.4)).mul(0.18)));
      const g: N = tex.map ? grainOf(tex.map) : float(1);
      broad = smoothstep(0.34, 0.7, s.add(g.sub(1).mul(0.3)));
      crack = smoothstep(0.55, 0.95, g);
    }
    const convex = baked ? smoothstep(0.74, 0.95, color.y) : float(0.3);
    const bend = baked ? color.y.sub(0.55) : float(0);

    // --- exposure: how squarely the plane faces the key, nudged by what the bake and the mesh know
    const kd = dot(Nn, key);
    const E = kd.add(broad.sub(0.5).mul(C.pigment)).add(bend.mul(C.bend)).add(province.sub(0.5).mul(C.province)).add(stroke.mul(C.stroke))
      .add(tweak('cliffGain', 0));
    const w = C.edge;
    const wLit = smoothstep(C.litAt - w, C.litAt + w, E);
    const wDeep = float(1).sub(smoothstep(C.deepAt - w, C.deepAt + w, E));
    // inside each value the plane keeps turning
    const deepC = mix(col(C.deep[0]), col(C.deep[1]), smoothstep(-0.35, C.deepAt, E));
    const massC = mix(col(C.mass[0]), col(C.mass[1]), smoothstep(C.deepAt, C.litAt, E));
    const litC = mix(col(C.lit[0]), col(C.lit[1]), smoothstep(C.litAt, C.litAt + 0.38, E));
    let c: N = mix(mix(massC, deepC, wDeep), litC, wLit);

    // --- bevels: convex bends and fracture edges that turn toward the key catch the sky
    const facing = smoothstep(0.1, 0.55, kd);
    const edgeTurn = smoothstep(0.08, 0.26, dot(Nn.sub(Ng), key));
    const catchK = saturate(convex.mul(0.6).add(edgeTurn.mul(0.5))).mul(facing);
    c = mix(c, col(C.bevel), catchK.mul(tweak('cliffBevel', C.bevelMix)));
    // --- and the planes the low sun really reaches: turned hard up-course, standing open to the sky
    const sunK = smoothstep(C.sunAt[0], C.sunAt[1], dot(Nn, sunDirNode)).mul(smoothstep(-0.2, 0.05, dot(Ng, sunDirNode)))
      .mul(smoothstep(C.sunAo[0], C.sunAo[1], ao));
    c = mix(c, col(C.sun).mul(sunCol), sunK.mul(tweak('cliffSun', C.sunMix)));

    // --- occlusion: soft on open rock, a crisp navy joint between the columns; crack lines drawn in
    const aoS = smoothstep(C.ao[0], C.ao[1], ao);
    c = c.mul(mix(float(C.aoSoft), float(1), smoothstep(C.ao[1] - 0.1, 0.98, ao))).mul(mix(float(C.crack), float(1), crack));
    const joint = mix(col(C.crevice[0]), col(C.crevice[1]), saturate(kd.add(0.3)));
    c = mix(joint, c, aoS);

    // --- the crest: the only rock the sun reaches, where a face turns to it
    const hT = vH.div(top);
    const crest = smoothstep(C.crest[0], C.crest[1], hT.add(stroke.mul(0.08))).mul(smoothstep(0.02, 0.36, dot(Nn, sunDirNode)))
      .mul(smoothstep(-0.1, 0.15, dot(Ng, sunDirNode))).mul(aoS);
    c = mix(c, col(C.crestLit).mul(sunCol).mul(mix(float(0.86), float(1.04), crack)), crest.mul(C.crestMix));

    // --- moss: a growth on the rock. It starts where water sits (ledge tops, the joints between
    // columns), spreads in colonies over the damp bays and hangs below ledges in short torn tongues.
    const up = max(smoothstep(0.45, 0.88, color.z), smoothstep(0.5, 0.82, Ng.y));
    const seam = float(1).sub(smoothstep(C.jointAo[0], C.jointAo[1], ao));
    const qCliff: N = vec2(select(wx.greaterThan(wz), p.z, p.x.add(41.7)), p.y);
    const damp = hf
      ? tri((u, v) => fbm2lo(vec2(u, v).div(C.dampLen).add(vec2(31.7, 6.3))))
      : vnoise2(qCliff.div(C.dampLen).add(vec2(31.7, 6.3)));
    const wet = smoothstep(C.dampAt[0], C.dampAt[1], damp);
    const colony = hf
      ? tri((u, v) => vnoise2(vec2(u, v).div(C.colonyLen[0]).add(vec2(7.7, 3.1))).mul(0.58)
          .add(vnoise2(vec2(u, v).div(C.colonyLen[1]).add(11.3)).mul(0.42)))
      : vnoise2(qCliff.div(C.colonyLen[0]).add(vec2(7.7, 3.1)));
    const tongue = hf
      ? tri((u, v) => vnoise2(vec2(u.div(C.tongue[0]), v.div(C.tongue[1])).add(61.3)).mul(0.6)
          .add(vnoise2(vec2(u.div(C.tongue[0] * 0.36).add(3.9), v.div(C.tongue[1] * 0.3))).mul(0.4)))
      : vnoise2(vec2(qCliff.x.div(C.tongue[0]), qCliff.y.div(C.tongue[1])).add(61.3));
    const Gw = C.grow;
    const growthBase = up.mul(Gw.ledge)
      .add(seam.mul(Gw.joint).mul(wet.mul(0.75).add(0.25)))
      .add(wet.mul(colony.sub(0.42)).mul(Gw.colony))
      .add(tongue.sub(0.5).mul(Gw.tongue).mul(wet.mul(0.8).add(0.2)))
      .sub(catchK.mul(0.45)).sub(sunK.mul(0.6)).sub(wLit.mul(0.1)).sub(crest);
    const at = tweak('cliffMossAt', C.mossAt);
    const mossScale = tweak('cliffMoss', 1);
    const napFade = float(1).sub(smoothstep(50, 200, dist));
    const cover = float(0).toVar();
    const pillow = float(0).toVar();
    const halo = float(0).toVar();
    const nap = float(0.5).toVar();
    // Skip expensive cell2 (36 sin ops) + warp + lump + nap on dry rock where neither cover nor halo can exceed 0
    If(growthBase.greaterThan(at - Math.max(0.2, C.mossEdge) - 0.065), () => {
      const q: N = vec2(select(wx.greaterThan(wz), p.z, p.x.add(41.7)), p.y);
      const warp: N = vec2(vnoise2(q.mul(0.31).add(2.3)), vnoise2(q.mul(0.29).add(vec2(9.1, 4.7)))).sub(0.5).mul(2.4);
      const ce: N = cell2(q.add(warp).div(C.cushion));
      const lump = vnoise2(q.div(3.1).add(vec2(1.7, 8.3))).mul(0.6).add(vnoise2(q.div(1.3).add(5.9)).mul(0.4));
      const pil = saturate(float(1).sub(smoothstep(0.1, 0.7, ce.x)).mul(0.5).add(smoothstep(0.3, 0.72, lump).mul(0.6)));
      const growth = growthBase.add(ce.z.sub(0.5).mul(0.05)).add(pil.sub(0.5).mul(0.07));
      const cov: N = smoothstep(at - C.mossEdge, at + C.mossEdge, growth);
      cover.assign(cov);
      pillow.assign(pil);
      halo.assign(smoothstep(at - 0.2, at - C.mossEdge, growth).mul(float(1).sub(cov)));
      If(cov.greaterThan(0.001).and(dist.lessThan(200)), () => {
        nap.assign(vnoise2(q.add(warp).mul(3.1)).mul(0.6).add(vnoise2(q.mul(8.7).add(5.1)).mul(0.4)));
      });
    });
    const mossW = cover.mul(mossScale);
    const hM: N = cover.mul(float(0.3).add(pillow.mul(0.7))).mul(C.thick).add(cover.mul(nap.sub(0.5)).mul(C.thick * C.nap).mul(napFade));
    // Materialize heightBump in outer uniform control flow via .toVar() so its dFdx/dFdy never sink into If(mossW > 0.001).
    const Nm: N = heightBump(Ng, p, hM, float(tweak('cliffMossRelief', 1))).toVar();
    const cOut = c.mul(float(1).sub(halo.mul(C.mossContact))).toVar();
    If(mossW.greaterThan(0.001), () => {
      const mk = dot(Nm, key);
      const body = mix(col(C.moss[0]), col(C.moss[1]), smoothstep(-0.05, 0.75, mk));
      const crownM = smoothstep(0.2, 0.75, Nm.y).mul(smoothstep(0.2, 0.7, mk));
      let mossC: N = mix(body, col(C.mossTop), crownM.mul(0.6));
      mossC = mix(col(C.mossFold), mossC, mix(float(0.55), float(1), pillow).mul(mix(float(0.45), float(1), aoS)));
      mossC = mossC.mul(mix(float(1), mix(float(0.82), float(1.14), nap), napFade));
      const sunM = smoothstep(0.02, 0.22, dot(Nm, sunDirNode)).mul(smoothstep(-0.2, 0.05, dot(Ng, sunDirNode))).mul(smoothstep(C.sunAo[0], C.sunAo[1], ao));
      mossC = mix(mossC, col(C.mossSun).mul(sunCol), sunM.mul(0.7));
      cOut.assign(mix(cOut, mossC, mossW));
    });
    c = cOut;

    // where the rock meets the terrace the sky is cut off
    c = c.mul(float(1).sub(exp(max(vH, 0).negate().div(C.footH)).mul(C.foot)));

    // --- air: the face pales to lilac-blue with distance and as it climbs away above the eye
    const lit: N = applyWorldAerial(c, positionWorld, float(C.skyConverge));
    const rise = saturate(p.y.sub(cameraPosition.y).div(C.airRise));
    const air = saturate(float(1).sub(exp(dist.negate().div(C.airDist))).mul(C.airMax).add(rise.mul(C.airHigh).mul(smoothstep(40, 260, dist))))
      .mul(float(1).sub(crest.mul(0.6))).mul(float(1).sub(mossW.mul(1 - C.mossAir))).mul(tweak('cliffAir', 1));
    return mix(lit, mix(col(C.air), skyColorClamped(viewDir, 6, 40), 0.3), air);
  })();
  return m;
}

/** Procedural parapet / generic fallback stone. */
export function makeFallbackStone(ctx: StoneCtx) {
  return makeFortressStone(ctx);
}

export function stoneMaterialFor(name: string, ctx: StoneCtx, alabaster = false, tex: StoneTex = {}, opts: StoneOpts = {}) {
  if (opts.citadel && name !== 'Fortress_Moss' && name !== 'Cliff_Basalt') return makeCitadelKit(ctx, tex, opts);
  if (alabaster && name !== 'Fortress_Moss' && name !== 'Cliff_Basalt') return makeLimestone(ctx, { alabasterKit: true });
  switch (name) {
    case 'Citadel_Limestone': return makeLimestone(ctx, {}, tex);
    case 'Citadel_DomeCream': return makeLimestone(ctx, { dome: true }, tex);
    case 'Citadel_DarkRecess': return makeRecess(ctx);
    case 'Fortress_Stone': return makeFortressStone(ctx, tex, opts);
    case 'Fortress_TrimLight': return makeFortressStone(ctx, tex, opts);
    case 'Fortress_Moss': return makeMoss(ctx, tex);
    case 'Cliff_Basalt': return makeCliff(ctx, tex, opts);
    default: return makeFortressStone(ctx, tex, opts);
  }
}

export { min };
