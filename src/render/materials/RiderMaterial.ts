// Rider and bike (GAME_DESIGN §1.9), lit continuously like the stone: a wrapped sun term rolling
// each material's shade colour into its lit colour, the GLB's own weave / leather / canvas / tread
// maps as relief and grain, baked vertex AO in the folds, and a little dielectric sheen.
// The white kit takes a luminous cobalt-periwinkle shadow side like the Citadel; skin, hair and
// boots keep warm shadow pairs.
//
// Rider_Hair is 5,800 tapered 3D strands (ribbons; COLOR_0 = AO, root-to-tip t, per-strand melanin
// id; tangent = strand direction). They are shaded with a Marschner fibre model in Karis's
// real-time form: the R cuticle highlight shifted toward the root, the TRT glint shifted toward the
// tip and coloured by two passes through the fibre, the TT forward-scatter halo when the sun is
// behind the head, and a Kajiya-style multiple-scatter term for the body of the hair.
import { MeshBasicNodeMaterial, DoubleSide, type Texture } from 'three/webgpu';
import {
  Fn, normalWorld, positionWorld, positionLocal, positionGeometry, normalLocal, tangentLocal, cameraPosition, normalize, mix, dot, abs, pow,
  float, vec3, faceDirection, smoothstep, attribute, uniform, texture, uv, dFdx, dFdy, cross, inverseSqrt, max, min, sqrt, saturate, sin,
  clamp, tangentWorld, exp, modelWorldMatrix, vec4, length, asin, cos, reflect,
} from 'three/tsl';
import { RIDER, SKY, SUN_COLOR, SUN_DIR } from '../../config/look';
import { col } from '../tsl/palette';
import { skyColorClamped } from '../tsl/skyColor';
import { sunDirNode, type SunMap } from '../tsl/sunVisibility';
import { meadowUniforms } from '../tsl/wind';
import { tweak } from '../../debug/tweak';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

export const riderUniforms = {
  /** 1 = wheel spokes visible, fades to a 20% disc above 12 m/s. */
  spokeAlpha: uniform(1),
  /** Rider speed (m/s): hair-tip flutter. */
  speed: uniform(0),
  /** World metres one pixel covers per metre of distance (2 tan(fov/2) / viewport height). */
  pxAngle: uniform(0.001),
  /** 0 in open sun .. 1 in a wall's shadow lane (smoothed; the same value the cape dims by). */
  lane: uniform(0),
};

export interface RiderTex {
  map?: Texture | null;
  normalMap?: Texture | null;
  normalScale?: number;
  /** Hair strands: carry a tangent, a root-to-tip gradient in COLOR_0.g and a strand id in COLOR_0.b. */
  strands?: boolean;
}

interface Pair {
  lit: number; shade: number;
  /** Sky tint in the shade colour (white kit, bare alloy). */
  sky?: number;
  /** Cloth: wide soft terminator, AO folds pulled toward the fold colour. */
  cloth?: boolean;
  /** Map luminance as tonal grain, and the tangent-normal map's relief scale. */
  grain?: number; bump?: number;
  /** Terminator softness (wrap) and falloff power of the sun term. */
  wrap?: number; power?: number;
  /** Dielectric / metallic sheen: roughness and gain of the sun lobe, clearcoat/metal env reflection, and a pale edge rim. */
  rough?: number; spec?: number; env?: number; edge?: boolean;
  /** Warm light bleeding through the terminator (skin). */
  sss?: number;
}

/** Warm chestnut for the scalp cap: RIDER.hairRoot as the strands show it at the root, sunlit and shaded. */
const HAIR_CAP = { lit: 0x6e4a24, shade: 0x2f1d0d };

const PAIRS: Record<string, Pair> = {
  Rider_SuitWhite: { lit: RIDER.suitLit, shade: RIDER.suitShade, sky: RIDER.suitShadeSkyMix, cloth: true, grain: 0.5, bump: 1.85, wrap: 0.02, power: 2.2, rough: 0.78, spec: 0.5 },
  Rider_Skin: { lit: RIDER.skinLit, shade: RIDER.skinShade, wrap: 0.42, power: 1.5, rough: 0.56, spec: 0.8, sss: 0.1 },
  Rider_Hair: { lit: RIDER.hairLit, shade: RIDER.hairShade, wrap: 0.5, power: 1.3 },
  // The scalp cap under the strands: the strands' own root chestnut, lit and in shade (see
  // hairMaterial: root colour under the scatter term, and its ambient where AO buries a strand),
  // so a parting or a wind-lifted lock shows more hair, never a dark skullcap.
  Rider_HairCap: { lit: HAIR_CAP.lit, shade: HAIR_CAP.shade, wrap: 0.55, power: 1.25, rough: 0.62, spec: 0.3 },
  Rider_Boots: { lit: RIDER.bootLit, shade: RIDER.bootShade, grain: 0.8, bump: 1.35, wrap: 0.3, power: 1.5, rough: 0.46, spec: 1.9 },
  Bike_FrameCobalt: { lit: RIDER.frame, shade: RIDER.frameShade, wrap: 0.25, power: 1.4, rough: 0.26, spec: 2.8, env: 0.24, edge: true },
  Bike_TireGum: { lit: RIDER.tireGumLit, shade: RIDER.tireGumShade, grain: 0.7, bump: 1.15, wrap: 0.3, power: 1.4, rough: 0.68, spec: 0.6 },
  Bike_TireTread: { lit: RIDER.tread, shade: RIDER.trimShade, grain: 0.8, bump: 1.15, wrap: 0.3, power: 1.4, rough: 0.82, spec: 0.4 },
  Bike_MetalAlloy: { lit: RIDER.metalLit, shade: RIDER.metalShade, sky: 0.25, wrap: 0.2, power: 1.3, rough: 0.22, spec: 3.6, env: 0.52, edge: true },
  Bike_DarkTrim: { lit: RIDER.trim, shade: RIDER.trimShade, wrap: 0.3, power: 1.4, rough: 0.41, spec: 1.2 },
};

const LUMA = vec3(0.2126, 0.7152, 0.0722);
const sunCol = col(SUN_COLOR);

/** The white kit's key light: the sun turned about the vertical toward the rider's right-front (`RIDER.suitKeyTurn`). */
const suitKey = (() => {
  const a = (tweak('suitKeyTurn', RIDER.suitKeyTurn) * Math.PI) / 180;
  const c = Math.cos(a), s = Math.sin(a);
  // +X is the rider's right and -Z is ahead: the azimuth turns from +Z toward -Z
  return vec3(SUN_DIR[0] * c + SUN_DIR[2] * s, SUN_DIR[1], SUN_DIR[2] * c - SUN_DIR[0] * s);
})();

/** Tangent-space normal through a screen-derivative frame. */
const bump = (Ng: N, sample: N, scale: number): N => {
  const n = sample.xyz.mul(2).sub(1);
  const dpx = dFdx(positionWorld), dpy = dFdy(positionWorld);
  const st = uv();
  const dux = dFdx(st), duy = dFdy(st);
  const dp2perp = cross(dpy, Ng), dp1perp = cross(Ng, dpx);
  const T = dp2perp.mul(dux.x).add(dp1perp.mul(duy.x));
  const B = dp2perp.mul(dux.y).add(dp1perp.mul(duy.y));
  const inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), float(1e-14)));
  return normalize(T.mul(n.x.mul(scale).mul(inv)).add(B.mul(n.y.mul(scale).mul(inv))).add(Ng.mul(max(n.z, 0.2))));
};

/** GGX sun lobe (Kelemen visibility), unitless: multiply by the sun term and a gain. */
const ggx = (Nn: N, V: N, rough: number, f0: number): N => {
  const H = normalize(sunDirNode.add(V));
  const a2 = rough ** 4;
  const ndh = saturate(dot(Nn, H)), vdh = saturate(dot(V, H));
  const dd = ndh.mul(ndh).mul(a2 - 1).add(1);
  const fres = pow(float(1).sub(vdh), 5).mul(1 - f0).add(f0);
  return float(a2).div(dd.mul(dd).mul(Math.PI)).mul(fres).mul(0.25).div(max(vdh.mul(vdh), 0.1));
};

export function riderMaterialFor(name: string, dyn: SunMap, ghost = false, tex: RiderTex = {}) {
  if (name === 'Rider_Hair' && !ghost && tex.strands) return hairMaterial(dyn);
  const pair = PAIRS[name] ?? PAIRS.Bike_DarkTrim;
  const m = new MeshBasicNodeMaterial();
  m.name = name;
  m.side = DoubleSide;
  m.colorNode = Fn(() => {
    const Ng = normalize(normalWorld.mul(faceDirection));
    const V = normalize(cameraPosition.sub(positionWorld));
    const st = uv();
    const Nn: N = tex.normalMap && pair.bump ? bump(Ng, texture(tex.normalMap, st), (tex.normalScale ?? 0.5) * pair.bump) : Ng;
    // grain: the map's luminance around its own mean
    let grain: N = float(1);
    if (tex.map && pair.grain) {
      const g = dot(texture(tex.map, st).rgb, LUMA).div(max(dot(texture(tex.map, st).level(float(12)).rgb, LUMA), 0.02));
      grain = clamp(mix(float(1), g, pair.grain), 0.7, 1.3);
    }
    let vis: N = dyn.visibility(positionWorld, Ng);
    // out in the sun the only shadows on the kit are the rider's own and the cape's, and the cape is
    // one layer of silk: the cloth under it keeps `suitUnderCape` of the light. In a wall's or
    // turret's shadow (the sim's shadow lane) that floor is gone and the kit takes the full shade.
    if (pair.cloth) vis = max(vis, float(tweak('suitUnderCape', RIDER.suitUnderCape)).mul(float(1).sub(riderUniforms.lane)));
    const wrap = pair.wrap ?? 0.3;
    const key: N = pair.cloth ? suitKey : sunDirNode;
    const ndl = dot(Nn, key);
    const gate = smoothstep(-0.25, 0.08, dot(Ng, key));
    const ao = attribute('color', 'vec4').x;
    const ndv = saturate(dot(Nn, V));
    let shade: N = col(pair.shade);
    if (pair.sky) shade = mix(shade, skyColorClamped(V.negate(), 2, 35), pair.sky);
    let lit: N = col(pair.lit);
    let D: N = pow(saturate(ndl.add(wrap).div(1 + wrap)), pair.power ?? 1.4).mul(gate).mul(vis);
    if (pair.cloth) {
      // cloth: every simulated fold is baked into vertex AO. A fold loses sun first (the lit colour
      // gives way to the periwinkle shade) and, deeper in, the shade itself drops to the fold blue;
      // faces turned up to the sky hold a paler, more luminous shadow than faces turned down.
      const foldK = smoothstep(RIDER.suitFoldAo[0], RIDER.suitFoldAo[1], ao);
      D = D.mul(float(1).sub(foldK.mul(RIDER.suitFoldDepth)));
      shade = mix(shade, col(RIDER.suitFold), saturate(foldK.mul(0.75).add(saturate(Nn.y.negate()).mul(0.3))));
      shade = mix(shade, col(RIDER.suitHalf), saturate(Nn.y).mul(0.3).mul(float(1).sub(foldK)));
      shade = shade.mul(mix(float(1), grain, 0.6));
      lit = lit.mul(mix(float(1), grain, 0.55));
    } else {
      shade = shade.mul(mix(float(0.72), float(1), ao)).mul(mix(float(1), grain, 0.7));
      lit = lit.mul(grain).mul(mix(float(0.86), float(1), ao));
    }
    let c: N = mix(shade, lit.mul(sunCol), D);
    if (pair.cloth) {
      // painted in three values, not two: cobalt shade, a broad lilac half-tone where the cloth
      // turns from the sun or sinks into a fold, and white only where it faces the light
      const B = RIDER.suitHalfBand;
      const half = col(RIDER.suitHalf).mul(mix(float(1), grain, 0.55));
      c = mix(shade, mix(half, lit.mul(sunCol), smoothstep(B[1], B[2], D)), smoothstep(B[0], B[1], D));
    }
    if (pair.sss) c = c.add(vec3(0.9, 0.28, 0.14).mul(D.mul(float(1).sub(D)).mul(4).mul(pair.sss)));
    if (pair.rough && pair.spec) c = c.add(sunCol.mul(ggx(Nn, V, pair.rough, 0.04)).mul(D).mul(pair.spec));
    if (pair.env) {
      // Crisp Fresnel sky + meadow reflection on painted enamel cobalt frame & machined alloy parts
      const R = reflect(V.negate(), Nn);
      const envSky = skyColorClamped(R, 1, 75);
      const envCol = mix(col(SKY.valleyFloor), envSky, smoothstep(-0.12, 0.08, R.y));
      const fres = pow(float(1).sub(ndv), 3.5).mul(0.82).add(0.18);
      c = c.add(envCol.mul(fres).mul(pair.env).mul(mix(float(0.45), float(1), ao)).mul(mix(float(0.55), float(1), vis)));
    }
    if (pair.cloth) {
      // cotton fuzz: the cloth's silhouette catches a soft pale edge from the sky
      c = mix(c, col(RIDER.suitHalf), pow(float(1).sub(ndv), 3.2).mul(0.35).mul(float(1).sub(D)));
    }
    if (pair.edge) {
      const rim = pow(float(1).sub(abs(dot(Ng, V))), 5).mul(smoothstep(0.1, 0.3, dot(Ng, sunDirNode))).mul(vis);
      c = mix(c, col(RIDER.frameEdge), smoothstep(0.3, 0.6, rim));
    }
    return c;
  })();
  if (ghost) {
    m.transparent = true;
    m.opacity = 0.35;
    m.depthWrite = false;
  }
  return m;
}

/** Normalised Gaussian in the longitudinal angle (Karis's Hair_g). */
const hairG = (b: N, theta: N): N => exp(theta.mul(theta).mul(-0.5).div(b.mul(b))).div(b.mul(2.5066283));
const schlick = (f0: number, c: N): N => pow(float(1).sub(c), 5).mul(1 - f0).add(f0);

/**
 * Rider_Hair strands. Vertex stage: every ribbon is held to a little over a pixel wide (they are
 * 2.4 mm at the root; without this they alias away at chase distance) and its outer length
 * flutters with speed, by t squared so roots never move. Fragment stage: Marschner R / TT / TRT
 * (Karis 2016) plus multiple scattering, over a chestnut-root to honey-tip melanin gradient.
 */
function hairMaterial(dyn: SunMap) {
  const m = new MeshBasicNodeMaterial();
  m.name = 'Rider_Hair';
  m.side = DoubleSide;
  const color = attribute('color', 'vec4');
  const t = color.y;
  const id = color.z;

  // ---- vertex: minimum on-screen width, then wind
  const sideSign = uv().x.mul(2).sub(1);
  const sideDir = normalize(cross(normalLocal, tangentLocal.xyz));
  const worldP = modelWorldMatrix.mul(vec4(positionGeometry, 1)).xyz;
  const camD = length(cameraPosition.sub(worldP));
  const authored = float(0.000125).add(pow(float(1).sub(t), 1.9).mul(0.001075));
  const wanted = min(camD.mul(riderUniforms.pxAngle).mul(RIDER.hairMinPx * 0.5), 0.0045).mul(mix(float(1), float(0.3), t.mul(t)));
  const widen = sideDir.mul(sideSign).mul(max(wanted.sub(authored), 0));
  const sp = clamp(riderUniforms.speed.div(26), 0, 1);
  const time = meadowUniforms.time;
  const ph = id.mul(41.3).add(positionLocal.x.mul(17)).add(positionLocal.z.mul(13));
  const tipW = t.mul(t);
  const amp = tipW.mul(sp.mul(0.016).add(0.0025));
  // a slow lock-sized wave and a fast strand-sized shiver, streaming back along -Z of the head
  const wave = sin(time.mul(7.3).add(ph.mul(0.12)).sub(t.mul(4)));
  const shiver = sin(time.mul(19).add(ph));
  const flutter = sideDir.mul(wave.mul(0.7).add(shiver.mul(0.3)))
    .add(normalLocal.mul(sin(time.mul(11.3).add(ph.mul(0.7))).mul(0.5).add(sp.mul(0.35))))
    .add(vec3(0, 0, 1).mul(sp.mul(1.2)))
    .mul(amp);
  m.positionNode = positionLocal.add(widen).add(flutter);

  m.colorNode = Fn(() => {
    const T: N = normalize(tangentWorld.xyz);
    const Nn: N = normalize(normalWorld); // scalp-outward; never flipped, strands are lit as fibres
    const V: N = normalize(cameraPosition.sub(positionWorld));
    const L = sunDirNode;
    const vis = dyn.visibility(positionWorld, Nn);
    const aoS = smoothstep(0.12, 0.85, color.x);

    // melanin: deep chestnut at the root to warm honey-gold at the tip, +/-8% per strand
    const grad = smoothstep(0.02, 0.96, t);
    const base: N = mix(col(RIDER.hairRoot), col(RIDER.hairTip), pow(grad, 0.85)).mul(id.sub(0.5).mul(0.16).add(1));

    const sinTL = clamp(dot(T, L), -1, 1), sinTV = clamp(dot(T, V), -1, 1);
    const Lp: N = L.sub(T.mul(sinTL)), Vp: N = V.sub(T.mul(sinTV));
    const cosPhi = dot(Lp, Vp).mul(inverseSqrt(dot(Lp, Lp).mul(dot(Vp, Vp)).add(1e-4)));
    const cosHalfPhi = sqrt(saturate(cosPhi.mul(0.5).add(0.5)));
    const cosThetaD = max(cos(asin(sinTV).sub(asin(sinTL)).mul(0.5).abs()), 0.05);
    const sum = sinTL.add(sinTV);
    const VoL = dot(V, L);

    const r2 = RIDER.hairRoughness * RIDER.hairRoughness;
    const shift = RIDER.hairShift;
    // R: the cuticle highlight, white, shifted toward the root
    const mR = hairG(float(r2 * 1.41421356).mul(max(cosHalfPhi, 0.25)), sum.add(2 * shift));
    const R = mR.mul(cosHalfPhi.mul(0.25)).mul(schlick(0.0465, sqrt(saturate(VoL.mul(0.5).add(0.5)))));
    // TT: straight through the fibre, the halo against the sun
    const a = 1 / 1.55;
    const h = cosHalfPhi.mul(float(1).add(float(a).mul(float(0.6).sub(cosPhi.mul(0.8)))));
    const fTT = schlick(0.0465, cosThetaD.mul(sqrt(saturate(float(1).sub(h.mul(h))))));
    const tTT: N = pow(base, sqrt(saturate(float(1).sub(h.mul(a).mul(h.mul(a))))).mul(0.5).div(cosThetaD));
    const TT: N = tTT.mul(hairG(float(r2 * 0.5), sum.sub(shift)).mul(exp(cosPhi.mul(-3.65).sub(3.98))).mul(float(1).sub(fTT).mul(float(1).sub(fTT))));
    // TRT: in, off the far wall, out again: the warm golden glint, shifted toward the tip
    const fTRT = schlick(0.0465, cosThetaD.mul(0.5));
    const tTRT: N = pow(base, float(0.8).div(cosThetaD));
    const TRT: N = tTRT.mul(hairG(float(r2 * 2), sum.sub(4 * shift)).mul(exp(cosPhi.mul(17).sub(16.78))).mul(float(1).sub(fTRT).mul(float(1).sub(fTRT)).mul(fTRT)));
    // multiple scattering through the body of the hair (Kajiya diffuse blended with a wrapped fake normal)
    const kajiya = float(1).sub(abs(sinTL));
    const fake: N = normalize(V.sub(T.mul(sinTV)));
    const wrapNL = saturate(dot(fake, L).add(1).mul(0.25));
    const lumB = max(dot(base, LUMA), 1e-3);
    const scatter: N = mix(base, sqrt(base), 0.4).mul(mix(wrapNL, kajiya, 0.33)).mul(pow(base.div(lumB), float(1).sub(vis))).mul(1 / Math.PI);

    // a unit-albedo Lambert face under this sun returns 1, so the BSDF is scaled by pi
    const sunE = sunCol.mul(Math.PI).mul(vis).mul(mix(float(0.35), float(1), aoS));
    const direct: N = scatter.mul(RIDER.hairScatter)
      .add(vec3(1, 1, 1).mul(R).mul(RIDER.hairR))
      .add(TRT.mul(RIDER.hairTRT))
      .add(TT.mul(RIDER.hairTT));
    // shade side stays warm: the root colour under a little sky, deepest where AO buries the strand
    const up = saturate(Nn.y.mul(0.5).add(0.5));
    const ambient: N = mix(col(RIDER.hairShade), base, 0.4).mul(mix(float(0.3), float(0.8), aoS)).mul(mix(float(0.7), float(1.1), up));
    return ambient.add(direct.mul(sunE));
  })();
  return m;
}
