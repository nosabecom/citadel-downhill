// skyColor(dir): one function drives the background, stone shadow fill and haze (GAME_DESIGN §1.4).
// 13-stop LUT, interpolated in sRGB with monotone cubic, converted to linear, indexed by sqrt(e/90).
import { DataTexture, RGBAFormat, HalfFloatType, LinearFilter, ClampToEdgeWrapping, DataUtils } from 'three/webgpu';
import {
  Fn, texture, vec2, vec3, float, uniform, asin, clamp, sqrt, saturate, atan, smoothstep, mix, fwidth, abs, max, min, normalize, dot, pow, If,
} from 'three/tsl';
import { SKY, SKY_STOPS, SUN_COLOR, SUN_DIR } from '../../config/look';
import { monotoneCubic, hexToRgb, srgbToLinear } from '../../core/math';
import { col } from './palette';
import { fbm2, fbm2lo } from './noise';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

function buildLut(): DataTexture {
  const n = SKY.lutSize;
  const xs = SKY_STOPS.map((s) => s[0]);
  const ch = [0, 1, 2].map((k) => monotoneCubic(xs, SKY_STOPS.map((s) => hexToRgb(s[1])[k])));
  const data = new Uint16Array(n * 4);
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const e = 90 * t * t;
    for (let k = 0; k < 3; k++) data[i * 4 + k] = DataUtils.toHalfFloat(srgbToLinear(Math.min(1, Math.max(0, ch[k](e)))));
    data[i * 4 + 3] = DataUtils.toHalfFloat(1);
  }
  const tex = new DataTexture(data, n, 1, RGBAFormat, HalfFloatType);
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearFilter;
  tex.wrapS = tex.wrapT = ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

export const skyLut = buildLut();
export const skyUniforms = {
  /** Azimuth of the Citadel from the camera (rad, 0 = -Z, + = toward +X). */
  citadelAz: uniform(-0.05),
  camY: uniform(0),
  time: uniform(0),
};

const RAD2DEG = 180 / Math.PI;

/** Elevation in degrees of a unit direction. */
export const elevDeg = Fn(([dir]: [N]) => asin(clamp(dir.y, -1, 1)).mul(RAD2DEG));

/** Pure gradient sky colour (linear). Explicit level(0) keeps 1D LUT uniform-safe inside branches. */
export const skyColor = Fn(([dir]: [N]) => {
  const e = elevDeg(dir);
  const t = sqrt(saturate(e.div(90)));
  const u = t.mul((SKY.lutSize - 1) / SKY.lutSize).add(0.5 / SKY.lutSize);
  return vec3((texture(skyLut, vec2(u, 0.5)) as N).level(float(0)).rgb);
});

/** Sky colour with the elevation clamped to a window (stone shadow fill). */
export const skyColorClamped = Fn(([dir, lo, hi]: [N, N, N]) => {
  const e = clamp(elevDeg(dir), lo, hi);
  const t = sqrt(saturate(e.div(90)));
  const u = t.mul((SKY.lutSize - 1) / SKY.lutSize).add(0.5 / SKY.lutSize);
  return vec3((texture(skyLut, vec2(u, 0.5)) as N).level(float(0)).rgb);
});

/**
 * Where the far meadow dissolves. Shared by the terrain's aerial term and the backdrop under the
 * foothills, so wherever the terrain mesh ends the picture continues in exactly the same paint.
 */
export const farMeadowColor = Fn(([dir]: [N]) => {
  const floorY = Math.sin((0.5 * Math.PI) / 180);
  const d = normalize(vec3(dir.x, max(dir.y, floorY), dir.z));
  return mix(col(SKY.farMeadow), skyColor(d), 0.14);
});

/**
 * Background: gradient + sparse cirrus, and valley floor below the horizon line. The alpine range
 * and the spruce are real geometry now (objects/Mountains, objects/PineForest); nothing is painted
 * into the sky that could double them.
 */
export const skyBackground = Fn(([dirIn]: [N]) => {
  const dir = dirIn.normalize();
  const e = elevDeg(dir);
  const phi = atan(dir.x, dir.z.negate());
  const baseCol = skyColor(dir).toVar();
  const caz = skyUniforms.citadelAz;
  // valley side: left of the Citadel, fading out behind the rider
  const valley = smoothstep(caz.sub(0.08), caz.sub(0.36), phi).mul(float(1).sub(smoothstep(2.3, 2.8, phi.negate())));

  // Subtle physical Mie solar scatter aureole around the afternoon sun (keeps the cobalt-periwinkle sky palette pure)
  const sunCos = saturate(dot(dir, vec3(SUN_DIR[0], SUN_DIR[1], SUN_DIR[2])));
  const aboveHoriz = smoothstep(-0.5, 4.0, e);
  const sunAureole = pow(sunCos, 24).mul(0.085).add(pow(sunCos, 180).mul(0.22)).mul(aboveHoriz);
  baseCol.addAssign(col(SUN_COLOR).mul(sunAureole));

  // cirrus: long alpine brush strokes with fine wispy filaments, never behind the Citadel;
  // gate fbm2 strictly inside the visible sky band so ~75% of sky & below-horizon pixels skip all cirrus noise.
  const cirrusGate = smoothstep(SKY.cirrusElev[0], SKY.cirrusElev[0] + 1.5, e)
    .mul(float(1).sub(smoothstep(SKY.cirrusElev[1] - 2.5, SKY.cirrusElev[1], e)))
    .mul(valley)
    .mul(smoothstep(0.21, 0.32, abs(phi.sub(caz))));
  If(cirrusGate.greaterThan(0.001), () => {
    const cq = vec2(phi.mul(1.15).add(skyUniforms.time.mul(SKY.cirrusDrift)), e.mul(0.55));
    const cDetail = fbm2lo(cq.mul(vec2(2.6, 3.2)).add(vec2(7.3, 1.9))).sub(0.5).mul(0.14);
    const cmask = smoothstep(0.6, 0.78, fbm2(cq).add(cDetail)).mul(cirrusGate);
    const under = smoothstep(0.66, 0.8, fbm2lo(cq.add(vec2(0, 0.35))));
    const cirrusCol = mix(col(SKY.cirrusUnder), col(SKY.cirrus), under);
    baseCol.assign(mix(baseCol, cirrusCol, cmask.mul(SKY.cirrusOpacity)));
  });

  // everything below the horizon line is valley floor, never bare haze: pale where it is far,
  // deepening to plain sunlit meadow where a near crest cuts across it
  const fw = max(fwidth(e), 0.0005);
  const foot = skyUniforms.camY.mul(-0.006).add(SKY.floorFoot);
  const floorCol = mix(farMeadowColor(dir), col(SKY.valleyFloor), smoothstep(0.1, 1.5, foot.sub(e)));
  baseCol.assign(mix(baseCol, floorCol, saturate(foot.sub(e).div(fw))));
  return baseCol;
});

export const vec3Zero = vec3(0, 0, 0);
export { min };
