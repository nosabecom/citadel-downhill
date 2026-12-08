// Post chain (GAME_DESIGN §1.9): MSAA scene pass with a gbuffer (camera-relative position + ground
// mask, world normal), a two-pass velocity blur of the ground and the edge of vision
// (config/giLook.ts MOTION_BLUR), screen-space AO + one-bounce indirect light (config/giLook.ts GI),
// selective bloom, then the display transform: sRGB encode, identity below 0.90 with a tanh soft
// knee above, 1.2% grain and +/-1 LSB triangular dither.
import { RenderPipeline, Matrix4, Vector2, Vector3, Color, UnsignedByteType, type WebGPURenderer, type Scene, type Camera, type PerspectiveCamera } from 'three/webgpu';
import {
  Fn, pass, mrt, output, vec4, vec3, vec2, float, uniform, positionWorld, cameraPosition, screenUV, screenCoordinate, max, min, exp,
  select, smoothstep, length, clamp, mix, sRGBTransferOETF, Loop, luminance, ivec2, floor, normalize, cross, dot, acos,
  cos, sin, abs, If, rtt, dFdx, dFdy, mod, step, sqrt, saturate,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { POST, AERIAL } from '../../config/look';
import { GI, MOTION_BLUR } from '../../config/giLook';
import { tweak } from '../../debug/tweak';
import { aerialUniforms } from '../tsl/aerial';
import { ign } from '../tsl/noise';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

/**
 * With the effect on, gbuf.w carries three things: 1 on turf (its materials write it), 0 on other
 * geometry, and -1 on the sky. The background is a unit sphere left at the world origin (three's
 * Background mesh: rotation-only view, identity model matrix), so it alone has |positionWorld| <= 1.
 * The MSAA resolve turns that into coverage: a silhouette against the sky averages toward -1.
 * The speed blur tells turf (w > 0.5) from everything else, so it reads the same either way.
 */
const cover = (w: N): N => clamp(w.add(1), 0, 1);
const turf = (w: N): N => clamp(w, 0, 1);
/** Below half coverage a texel counts as sky for sampling. */
const GEO_MIN = 0.5;

/** Whether the scene pass allocates gbuffer / normal MRT targets (disabled on 1x tile GPUs for 2x GMEM capacity). */
export function sceneMrtFlags(msaa: number) {
  const hf = msaa >= 4;
  const giOn = tweak('gi', hf ? GI.enabled : 0) > 0.5;
  const mbOn = tweak('mb', hf ? MOTION_BLUR.enabled : 0) > 0.5;
  return { giOn, mbOn, useMrt: giOn || mbOn };
}

export class Pipeline {
  readonly rp: RenderPipeline;
  readonly u = {
    prevVP: uniform(new Matrix4()),
    /** Written by GameView from POST.blurSpeedLo/Hi; unused since the blur reads the speed off `prevVP` (updateBlur). */
    strength: uniform(0),
    riderUV: uniform(new Vector2(0.5, 0.7)),
    aspect: uniform(16 / 9),
    frame: uniform(0),
    bloomOn: uniform(1),
  };
  /** Speed blur, set each frame in render() from the reprojection matrix and the camera. */
  private mb = {
    /** Streak length as a multiple of the reprojected displacement: turf, and stone at the frame's corners. */
    gain: uniform(0),
    peri: uniform(0),
    /** Frame heights per metre at the rider's distance, and that distance (m). */
    riderScale: uniform(0.1),
    riderDist: uniform(5),
    /** Shortest streak worth drawing, in frame heights. */
    minFrac: uniform(0.001),
  };
  /** Per-frame camera basis and pixel footprint for the AO/GI and CAS passes. */
  private gu = {
    res: uniform(new Vector2(1, 1)),
    halfRes: uniform(new Vector2(1, 1)),
    /** Drawing buffer height / 1080 so screen-space AO radii preserve exact world depth at 4K/8K. */
    resScale: uniform(1),
    camRight: uniform(new Vector3(1, 0, 0)),
    camUp: uniform(new Vector3(0, 1, 0)),
    /** Scene camera height (world y), for the haze transmittance; a post quad's cameraPosition is its own. */
    camY: uniform(0),
    /** Full-resolution pixel's angular size (radians) at the centre of the view. */
    pxAngle: uniform(0.001),
  };
  readonly scenePass: N;
  private readonly giOn: boolean;
  private readonly renderer: WebGPURenderer;
  private readonly camera: Camera;
  private readonly size = new Vector2();
  /**
   * Look-dev only (`?debug=1&t.giTiming=1`): GPU timestamp queries round every render pass, the
   * per-frame total and per-pass times (ms) collected on window.__giTiming, so the effect's cost
   * can be read as a GPU-time delta against `t.gi=0` even while another process shares the GPU.
   */
  private readonly timing = tweak('giTiming', 0) > 0.5;
  private resolving = false;

  constructor(renderer: WebGPURenderer, scene: Scene, camera: Camera, msaa = Math.round(tweak('msaa', POST.msaa))) {
    const u = this.u;
    this.renderer = renderer;
    this.camera = camera;
    const samples = msaa >= 4 ? 4 : 1;
    // On 1x MSAA tile/integrated GPUs (e.g. Adreno X1-85), disable MRT GTAO/GI and velocity blur by default:
    // halves scenePass GMEM footprint (24 -> 12 B/px), saves ~90 MB unified VRAM and ~7 ms/frame while keeping
    // Bloom, FXAA 3.11, FidelityFX CAS, and every material's baked 64-ray AO & contact shadows.
    const { giOn, mbOn, useMrt } = sceneMrtFlags(samples);
    this.giOn = giOn;
    const scenePass = pass(scene, camera, { samples });
    let gbufTex: N = null;
    if (useMrt) {
      const rel = positionWorld.sub(cameraPosition);
      // The AO/GI normal is the triangle's own facet normal, from the screen derivatives of the
      // fragment's position at full float precision: no normal map, no smoothing across a bumpy
      // brick or a moss leaf, so it cannot shimmer as the stone slides under the pixels. (The gbuffer's
      // half-float positions are too coarse to difference: at 20 m their step is ~0.8 of a pixel.)
      const geoN: N = normalize(cross(dFdx(rel), dFdy(rel)));
      const targets: Record<string, N> = this.giOn
        ? { output, gbuf: vec4(rel, select(length(positionWorld).lessThan(1.01), float(-1), float(0))), nrm: vec4(geoN.mul(0.5).add(0.5), 1) }
        : { output, gbuf: vec4(rel, 0) };
      scenePass.setMRT(mrt(targets));
      gbufTex = scenePass.getTextureNode('gbuf');
      // a world normal needs no more than 8 bits a channel; half the bandwidth of the half-float default
      if (this.giOn) scenePass.getTexture('nrm').type = UnsignedByteType;
    }
    this.scenePass = scenePass;
    const colorTex = scenePass.getTextureNode('output');

    const blurred = mbOn ? this.speedBlur(colorTex, gbufTex, samples >= 4) : colorTex;
    const sharpen = Math.max(0, Math.min(1, tweak('sharpen', POST.sharpen)));

    let lit: N = blurred;
    let litIsTex = !mbOn;
    const wantFxaa = samples < 4 && tweak('fxaa', 1) > 0.5;
    if (this.giOn) {
      // one full-resolution texture feeds both the bloom and the display pass, so the blur and the
      // AO/GI composite run once per pixel instead of once for each reader
      lit = rtt(this.giComposite(blurred, colorTex, gbufTex, scenePass.getTextureNode('nrm'), samples >= 4));
      litIsTex = true;
    } else if (mbOn && (sharpen > 0.001 || wantFxaa)) {
      lit = rtt(blurred);
      litIsTex = true;
    }

    const bloomPass = bloom(lit, POST.bloomStrength, POST.bloomRadius, POST.bloomThreshold);
    const gu = this.gu;
    const useFxaa = samples < 4 && litIsTex && tweak('fxaa', 1) > 0.5;

    const display = Fn(() => {
      const fc: N = floor(screenCoordinate.xy);
      const maxP: N = gu.res.sub(1);
      const loadLit = (p: N): N => max(lit.load(ivec2(clamp(p, vec2(0, 0), maxP))).rgb, vec3(0, 0, 0));
      const c: N = max(litIsTex ? loadLit(fc) : (lit as N).rgb, vec3(0, 0, 0)).toVar();
      const isGeo: N = gbufTex ? cover(gbufTex.load(ivec2(fc)).w).greaterThanEqual(GEO_MIN) : float(1).greaterThan(0);
      const edgeAA: N = float(0).toVar();

      // Subpixel FXAA 3.11 edge anti-aliasing when running 1x MSAA (zero GMEM overhead on tile GPUs like Adreno X1-85):
      // eliminates stair-stepped jaggies on Citadel spires, birds, gate arches & cliff silhouettes at < 0.4 ms.
      if (useFxaa) {
        const rgbM: N = sqrt(c);
        const rgbN: N = sqrt(loadLit(fc.add(vec2(0, -1))));
        const rgbS: N = sqrt(loadLit(fc.add(vec2(0, 1))));
        const rgbW: N = sqrt(loadLit(fc.add(vec2(-1, 0))));
        const rgbE: N = sqrt(loadLit(fc.add(vec2(1, 0))));
        const lM: N = luminance(rgbM), lN: N = luminance(rgbN), lS: N = luminance(rgbS), lW: N = luminance(rgbW), lE: N = luminance(rgbE);
        const lMin: N = min(lM, min(min(lN, lS), min(lW, lE)));
        const lMax: N = max(lM, max(max(lN, lS), max(lW, lE)));
        const lRange: N = lMax.sub(lMin);
        If(lRange.greaterThanEqual(max(float(0.035), lMax.mul(0.09))), () => {
          const lNW: N = luminance(sqrt(loadLit(fc.add(vec2(-1, -1)))));
          const lNE: N = luminance(sqrt(loadLit(fc.add(vec2(1, -1)))));
          const lSW: N = luminance(sqrt(loadLit(fc.add(vec2(-1, 1)))));
          const lSE: N = luminance(sqrt(loadLit(fc.add(vec2(1, 1)))));
          const lNS: N = lN.add(lS), lWE: N = lW.add(lE);
          const subL: N = lNS.add(lWE).mul(2).add(lNW.add(lNE).add(lSW).add(lSE)).div(12);
          const subF0: N = saturate(abs(subL.sub(lM)).div(max(lRange, 1e-4)));
          const subF: N = smoothstep(0, 1, subF0);
          const subBlend: N = subF.mul(subF).mul(0.75);
          const edgeH: N = abs(lNW.add(lNE).sub(lN.mul(2)))
            .add(abs(lW.add(lE).sub(lM.mul(2))).mul(2))
            .add(abs(lSW.add(lSE).sub(lS.mul(2))));
          const edgeV: N = abs(lNW.add(lSW).sub(lW.mul(2)))
            .add(abs(lN.add(lS).sub(lM.mul(2))).mul(2))
            .add(abs(lNE.add(lSE).sub(lE.mul(2))));
          const isHoriz: N = edgeH.greaterThanEqual(edgeV);
          const lPos: N = select(isHoriz, lS, lE);
          const lNeg: N = select(isHoriz, lN, lW);
          const gPos: N = abs(lPos.sub(lM));
          const gNeg: N = abs(lNeg.sub(lM));
          const stepSign: N = select(gPos.greaterThanEqual(gNeg), float(1), float(-1));
          const invRes: N = vec2(1, 1).div(max(gu.res, vec2(1, 1)));
          const stepUV: N = select(isHoriz, vec2(float(0), invRes.y), vec2(invRes.x, float(0))).mul(stepSign);
          const tangUV: N = select(isHoriz, vec2(invRes.x, float(0)), vec2(float(0), invRes.y));
          // Directional 3-tap blur along the edge tangent + subpixel normal shift (explicit LOD 0 for WGSL uniformity)
          const uvBase: N = screenUV;
          const s0: N = max(lit.sample(uvBase.add(stepUV.mul(subBlend))).level(float(0)).rgb, vec3(0, 0, 0));
          const s1: N = max(lit.sample(uvBase.add(stepUV.mul(0.5)).add(tangUV.mul(1.25))).level(float(0)).rgb, vec3(0, 0, 0));
          const s2: N = max(lit.sample(uvBase.add(stepUV.mul(0.5)).sub(tangUV.mul(1.25))).level(float(0)).rgb, vec3(0, 0, 0));
          const aaCol: N = mix(s0, s1.add(s2).mul(0.5), subBlend.mul(0.45));
          c.assign(aaCol);
          edgeAA.assign(saturate(subBlend.mul(1.6)));
        });
      }

      // AMD FidelityFX CAS (Contrast-Adaptive Sharpening) in perceptual sqrt-linear space:
      // sharpens medium-contrast foliage, stone chisel relief, cape weave & mountain strata,
      // clamped strictly to local [min, max] so high-contrast silhouettes have ZERO ringing/halos.
      if (sharpen > 0.001 && litIsTex) {
        const applyCas = () => {
          const e: N = sqrt(c);
          const b: N = sqrt(loadLit(fc.add(vec2(0, -1))));
          const d: N = sqrt(loadLit(fc.add(vec2(-1, 0))));
          const f: N = sqrt(loadLit(fc.add(vec2(1, 0))));
          const h: N = sqrt(loadLit(fc.add(vec2(0, 1))));
          const mnC: N = min(min(min(d, e), min(f, b)), h);
          const mxC: N = max(max(max(d, e), max(f, b)), h);
          const lB: N = luminance(b), lD: N = luminance(d), lE: N = luminance(e), lF: N = luminance(f), lH: N = luminance(h);
          const mnL: N = min(min(min(lD, lE), min(lF, lB)), lH);
          const mxL: N = max(max(max(lD, lE), max(lF, lB)), lH);
          const amp: N = sqrt(clamp(min(mnL, max(float(1.25).sub(mxL), 0)).div(max(mxL, 1e-4)), 0, 1));
          // Ease CAS back on FXAA'd silhouette edges so anti-aliased edges stay silky smooth while interior detail pops
          const w: N = amp.mul(float(-0.175 * sharpen)).mul(float(1).sub(edgeAA.mul(0.7)));
          const sharp: N = clamp(e.add(b.add(d).add(f).add(h).mul(w)).div(float(1).add(w.mul(4))), mnC, mxC);
          c.assign(sharp.mul(sharp));
        };
        if (gbufTex) If(isGeo, applyCas);
        else applyCas();
      }
      const hdr: N = max(c.add((bloomPass as N).rgb.mul(u.bloomOn)), vec3(0, 0, 0));
      const s: N = (sRGBTransferOETF(vec4(hdr, 1)) as N).rgb.toVar();
      // soft knee: identity below 0.90, 0.90 + 0.10*tanh((s-0.90)/0.10) above
      const x = s.sub(POST.kneeStart).div(1 - POST.kneeStart).max(0);
      const e = exp(x.mul(-2));
      const th = float(1).sub(e).div(float(1).add(e));
      const knee = th.mul(1 - POST.kneeStart).add(POST.kneeStart);
      const outc = select(s.greaterThan(vec3(POST.kneeStart, POST.kneeStart, POST.kneeStart)), knee, s);
      const g = ign(fc.add(vec2(u.frame.mul(5.588238), u.frame.mul(3.7)))).sub(0.5).mul(POST.grain * 2);
      const d1 = ign(fc.add(vec2(17.3, 41.1)).add(u.frame.mul(1.618)));
      const d2 = ign(fc.add(vec2(91.7, 7.9)).sub(u.frame.mul(2.414)));
      const dither = d1.add(d2).sub(1).div(255);
      return vec4((clamp((outc as N).add(g).add(dither), 0, 1) as N), 1);
    })();

    this.rp = new RenderPipeline(renderer);
    this.rp.outputColorTransform = false;
    this.rp.outputNode = display;
    this.startTiming();
  }

  /**
   * Speed blur. A pixel's streak is its own screen velocity (its world position reprojected into the
   * camera `prevVP` describes) scaled by what it is:
   *  - turf streaks in full, except round the rider, whose keep is measured in metres at the rider's
   *    distance so it shrinks and grows with them;
   *  - anything else solid (wall, gates, cliff) takes a share toward the corners of the frame only;
   *  - the sky, and whatever is too far to move (the Citadel), stay exactly as rendered.
   * A streak only ever gathers its own kind (turf from turf; stone from stone at a similar depth),
   * so the rider, the cape and the bike are never smeared and never bleed into the grass round them.
   * Pass 1 (its own full-resolution target) takes `taps` samples across the whole streak; pass 2,
   * folded into the next full-screen pass, takes `taps` more across one gap of pass 1. Together they
   * are a taps^2 box along the streak, dense enough to need no noise: nothing in it changes from
   * frame to frame but the picture.
   */
  private speedBlur(colorTex: N, gbufTex: N, highFidelity: boolean): N {
    const u = this.u, mb = this.mb;
    const P = (k: string, v: number) => tweak('mb_' + k, v);
    if (tweak('mb', MOTION_BLUR.enabled) < 0.5) return colorTex.sample(screenUV);
    const TAPS = Math.max(2, Math.round(P('taps', highFidelity ? MOTION_BLUR.taps : Math.min(6, MOTION_BLUR.taps))));
    const maxFrac = P('maxFrac', MOTION_BLUR.maxFrac);
    const riderIn = P('riderInner', MOTION_BLUR.riderInner), riderOut = P('riderOuter', MOTION_BLUR.riderOuter);
    const periIn = P('periInner', MOTION_BLUR.periInner), periOut = P('periOuter', MOTION_BLUR.periOuter);
    const periRiderIn = P('periRiderInner', MOTION_BLUR.periRiderInner), periRiderOut = P('periRiderOuter', MOTION_BLUR.periRiderOuter);
    const periDepth = P('periDepth', MOTION_BLUR.periDepth);
    const keepNear = P('riderDepthInner', MOTION_BLUR.riderDepthInner), keepFar = P('riderDepthOuter', MOTION_BLUR.riderDepthOuter);
    const debug = Math.round(tweak('mbDebug', 0));

    /** The streak (UV) of the pixel at `st` with gbuffer texel `g`, its length in frame heights, and whether it is turf. */
    const streak = (st: N, g: N) => {
      const prevClip: N = u.prevVP.mul(vec4(g.xyz, 1));
      const prevUV: N = prevClip.xy.div(max(prevClip.w, 0.001)).mul(vec2(0.5, -0.5)).add(0.5);
      const vel: N = st.sub(prevUV);
      const tf: N = step(0.5, g.w);
      const solid: N = step(GEO_MIN, cover(g.w));
      // the rider's keep: near their place in the picture (frame heights) and near their distance,
      // both; the meadow far below a jump streaks straight through behind them
      const dr: N = length(vec2(st.x.sub(u.riderUV.x).mul(u.aspect), st.y.sub(u.riderUV.y)));
      const apart: N = smoothstep(keepNear, keepFar, abs(length(g.xyz).sub(mb.riderDist)));
      const keepTurf: N = max(smoothstep(mb.riderScale.mul(riderIn), mb.riderScale.mul(riderOut), dr), apart);
      const keepStone: N = max(smoothstep(mb.riderScale.mul(periRiderIn), mb.riderScale.mul(periRiderOut), dr), apart);
      // 0 at the centre of the frame, 1 in its corners
      const rc: N = length(vec2(st.x.sub(0.5).mul(u.aspect), st.y.sub(0.5))).div(length(vec2(u.aspect.mul(0.5), 0.5)));
      const k: N = mix(solid.mul(mb.peri).mul(smoothstep(periIn, periOut, rc)).mul(keepStone), mb.gain.mul(keepTurf), tf);
      const raw: N = vel.mul(k);
      const len: N = length(vec2(raw.x.mul(u.aspect), raw.y));
      // lengths approach maxFrac smoothly: near ground does not all clip to one streak length
      const sat: N = float(maxFrac).div(len.add(maxFrac));
      return { v: raw.mul(sat) as N, len: len.mul(sat) as N, tf };
    };

    // --- pass 1: `TAPS` samples across the whole streak, own kind only. Alpha carries the turf flag on.
    const pass1 = Fn(() => {
      const st: N = screenUV;
      const base: N = colorTex.sample(st);
      const g: N = gbufTex.sample(st);
      const tf0: N = step(0.5, g.w);
      const out: N = vec4(base.rgb, tf0).toVar();
      If(cover(g.w).greaterThanEqual(GEO_MIN).and(mb.gain.add(mb.peri).greaterThan(0.0001)), () => {
        const { v, len, tf } = streak(st, g);
        If(len.greaterThan(mb.minFrac), () => {
          const dC: N = length(g.xyz);
          const acc: N = vec4(0).toVar();
          Loop(TAPS, ({ i }: { i: N }) => {
            const t: N = float(i).add(0.5).div(TAPS).sub(0.5);
            const uvi: N = st.sub(v.mul(t));
            const gi: N = gbufTex.sample(uvi).level(0);
            const ci: N = colorTex.sample(uvi).level(0);
            const same: N = float(1).sub(abs(tf.sub(step(0.5, gi.w))));
            const dd: N = abs(length(gi.xyz).sub(dC)).div(max(dC, 1e-3));
            const near: N = float(1).sub(smoothstep(periDepth * 0.5, periDepth, dd)).mul(step(GEO_MIN, cover(gi.w)));
            const w: N = same.mul(mix(near, float(1), tf));
            acc.addAssign(vec4(ci.rgb.mul(w), w));
          });
          If(acc.w.greaterThan(0.5), () => { out.assign(vec4(acc.rgb.div(acc.w), tf)); });
        });
      });
      return out;
    })();
    const p1: N = rtt(pass1);

    // --- pass 2: `TAPS` samples across one gap of pass 1
    return Fn(() => {
      const st: N = screenUV;
      const a: N = p1.sample(st);
      const g: N = gbufTex.sample(st);
      const out: N = vec4(a.rgb, 1).toVar();
      const dbgLen: N = float(0).toVar();
      If(cover(g.w).greaterThanEqual(GEO_MIN).and(mb.gain.add(mb.peri).greaterThan(0.0001)), () => {
        const { v, len, tf } = streak(st, g);
        dbgLen.assign(len);
        If(len.greaterThan(mb.minFrac), () => {
          const acc: N = vec4(0).toVar();
          Loop(TAPS, ({ i }: { i: N }) => {
            const t: N = float(i).add(0.5).div(TAPS).sub(0.5).div(TAPS);
            const ai: N = p1.sample(st.sub(v.mul(t))).level(0);
            const w: N = clamp(float(1).sub(abs(tf.sub(ai.a)).mul(2)), 0, 1);
            acc.addAssign(vec4(ai.rgb.mul(w), w));
          });
          If(acc.w.greaterThan(0.25), () => { out.assign(vec4(acc.rgb.div(acc.w), 1)); });
        });
      });
      // look-dev: streak length as a heat map (red = maxFrac), `?debug=1&t.mbDebug=1`
      if (debug === 1) out.assign(vec4(mix(a.rgb.mul(0.25), vec3(1, 0.1, 0.02), clamp(dbgLen.div(maxFrac), 0, 1)), 1));
      return out;
    })();
  }

  /**
   * Ambient occlusion + one bounce of indirect light, in three passes. Everything here is built to
   * hold still while the camera moves:
   *  1. half resolution: per pixel, `slices` screen directions, `steps` samples each way along
   *     each, out to a radius that follows view distance but is capped in pixels (GI.pxMax), so the
   *     steps stay a few pixels apart and never skip across a brick. GTAO's horizon search and
   *     cosine-weighted slice integral give the occlusion; every sample that rises above the horizon
   *     found so far is a surface the point can see, and its lit colour (x the cosines at both ends
   *     x the angle it newly covers) is gathered as bounce. The slice rotation and step offset come
   *     from a 4x4 ordered pattern, so pass 2 sees all sixteen variants in every window.
   *  2. half resolution: a 5x5 filter whose [.5 1 1 1 .5] weights sum every residue of that 4x4
   *     pattern exactly once, so the pattern integrates out instead of crawling; neighbours are
   *     weighted (smoothly, never switched) by distance to the centre texel's plane and coverage,
   *     and turf is kept apart from everything else (as it is in the upsample).
   *  3. full resolution, folded into the frame: a depth-aware upsample, then the colour is
   *     multiplied by multi-bounce AO tinted by the surface's own hue and the bounce is added,
   *     both held off sunlit white and out of the valley haze. The sky is never touched.
   * Normals are facet normals from the scene pass (constructor), and partially covered silhouette
   * texels (whose MSAA-resolved position floats between surface and sky) never act as occluders.
   */
  private giComposite(colorIn: N, colorTex: N, gbufTex: N, nrmTex: N, highFidelity: boolean): N {
    const gu = this.gu;
    const P = (k: string, v: number) => tweak('gi_' + k, v);
    const S = Math.max(1, Math.round(P('slices', highFidelity ? GI.slices : Math.min(2, GI.slices))));
    const STEPS = Math.max(1, Math.round(P('steps', highFidelity ? GI.steps : Math.min(6, GI.steps))));
    const radiusFrac = P('radiusFrac', GI.radiusFrac), radiusMin = P('radiusMin', GI.radiusMin), radiusMax = P('radiusMax', GI.radiusMax);
    const pxMin = P('pxMin', GI.pxMin), pxMax = P('pxMax', GI.pxMax), pxStep = P('pxStepMin', GI.pxStepMin);
    const bias = P('horizonBias', GI.horizonBias);
    const canopy = P('groundCanopyUp', GI.groundCanopyUp);
    const sampleMax = P('giSampleMax', GI.giSampleMax);
    const crossGround = P('giCrossGround', GI.giCrossGround);
    const fromGround = P('giFromGround', GI.giFromGround);
    const classLeak = P('classLeak', GI.classLeak);
    const debug = Math.round(tweak('giDebug', 0));

    /** World normal at a full-res texel, facing the camera, bent toward up on grass/turf. */
    const normalAt = (ip: N, Pw: N, ground: N) => {
      const n0: N = normalize(nrmTex.load(ip).xyz.mul(2).sub(1));
      const n1: N = select(dot(n0, Pw).greaterThan(0), n0.negate(), n0);
      return normalize(mix(n1, vec3(0, 1, 0), ground.mul(canopy)));
    };
    /** Weight of a texel as solid surface: 0 for sky and for silhouette texels mostly sky, 1 when fully covered. */
    const solidW = (w: N) => smoothstep(GEO_MIN, 0.95, cover(w));
    /** 4x4 ordered (Bayer) index 0..15 of a half-res texel. */
    const bayer4 = (p: N) => {
      const b2 = (q: N) => mod(q.x.mul(2).add(q.y.mul(3)), 4);
      const lo: N = mod(p, 2);
      const hi: N = mod(floor(p.mul(0.5)), 2);
      return b2(lo).mul(4).add(b2(hi));
    };

    // --- 1. horizon AO + bounce gather (half res) ----------------------------------------------
    const fadeStart = P('fadeStart', GI.fadeStart), fadeEnd = P('fadeEnd', GI.fadeEnd);
    const groundAO = P('groundAOStrength', GI.groundAOStrength);
    const skipTurfAO = groundAO <= 0 && debug === 0;
    const raw = Fn(() => {
      const hp: N = floor(screenCoordinate.xy);
      const fp: N = ivec2(hp.mul(2));
      const g: N = gbufTex.load(fp);
      const Pc: N = g.xyz.toVar();
      const d: N = length(Pc).toVar();
      const out: N = vec4(0, 0, 0, 1).toVar();
      const activeCond: N = debug > 0 ? cover(g.w).greaterThanEqual(GEO_MIN) : cover(g.w).greaterThanEqual(GEO_MIN).and(d.lessThan(fadeEnd + 50));
      If(activeCond, () => {
        const V: N = Pc.negate().div(d).toVar();
        const gc: N = turf(g.w).toVar();
        const Nc: N = normalAt(fp, Pc, gc).toVar();
        const rpx: N = clamp(clamp(d.mul(radiusFrac), radiusMin, radiusMax).div(d.mul(gu.pxAngle)), gu.resScale.mul(pxMin), gu.resScale.mul(pxMax)).toVar();
        const invR: N = float(1).div(rpx.mul(d).mul(gu.pxAngle)).toVar();
        // slice rotation and step offset: two decorrelated orderings of the same 4x4 tile
        const k: N = bayer4(hp).toVar();
        const n1: N = k.add(0.5).div(16);
        const n2: N = mod(k.mul(7).add(3), 16).add(0.5).div(16);
        const ao: N = float(0).toVar();
        const open: N = float(0).toVar();
        const gi: N = vec3(0).toVar();
        for (let s = 0; s < S; s++) {
          const a: N = float(s).add(n1).mul(Math.PI / S);
          const ca: N = cos(a), sa: N = sin(a);
          // the world direction that this screen direction runs along (screen y grows downward)
          const Tw: N = gu.camRight.mul(ca).add(gu.camUp.mul(sa));
          const pxDir: N = vec2(ca, sa.negate()).toVar();
          const bit: N = normalize(cross(Tw, V)).toVar();
          const tan: N = cross(bit, V);
          const projNRaw: N = Nc.sub(bit.mul(dot(Nc, bit)));
          const projNLen: N = length(projNRaw).toVar();
          const projN: N = projNRaw.div(max(projNLen, 1e-4)).toVar();
          // Triple product identity: dot(V, cross(projN, bit)) === dot(projN, cross(bit, V)) === dot(projN, tan)
          const cosH: N = dot(projN, tan).toVar();
          // horizons start at the tangent plane: +Tw side in hx, -Tw side in hy
          const hx: N = cosH.toVar();
          const hy: N = cosH.negate().toVar();
          Loop(STEPS, ({ i }: { i: N }) => {
            const t: N = float(i).add(n2).div(STEPS);
            // quadratic spacing, but never closer than pxStep per step: half-float positions are
            // quantised to most of a pixel, so a sample one pixel away would read a flat wall as bumpy
            const dpx: N = max(t.mul(t).mul(rpx), float(i).add(n2).add(0.5).mul(gu.resScale.mul(pxStep)));
            for (const sgn of [1, -1]) {
              const h: N = sgn > 0 ? hx : hy;
              const sp: N = vec2(fp).add(0.5).add(pxDir.mul(dpx.mul(sgn)));
              const inb: N = sp.x.greaterThanEqual(0).and(sp.y.greaterThanEqual(0)).and(sp.x.lessThan(gu.res.x)).and(sp.y.lessThan(gu.res.y));
              If(inb, () => {
                const ip: N = ivec2(floor(sp) as N);
                const gs: N = gbufTex.load(ip);
                const Ps: N = gs.xyz;
                const delta: N = Ps.sub(Pc);
                const len: N = length(delta);
                const L: N = delta.div(max(len, 1e-4));
                // a small angular bias keeps quantisation ripples on a flat face from reading as occluders
                const sH: N = dot(V, L).sub(bias);
                const f: N = min(len.mul(invR), 1);
                // falloff with distance, and silhouette texels (part sky) fade out as occluders
                const fall: N = float(1).sub(float(1).sub(f.mul(f)).mul(solidW(gs.w)));
                If(fall.lessThan(0.999), () => {
                  // a surface rising above the horizon is seen from here: gather its light
                  const rise: N = max(sH.sub(h), 0).mul(float(1).sub(fall));
                  If(rise.greaterThan(0.002), () => {
                    const gsT: N = turf(gs.w);
                    const recv: N = clamp(dot(Nc, L), 0, 1);
                    const fromW: N = mix(float(1), float(fromGround), gsT.mul(float(1).sub(gc)));
                    const crossW: N = mix(float(1), float(crossGround), gc.mul(float(1).sub(gsT)));
                    const wPre: N = rise.mul(recv).mul(crossW).mul(fromW);
                    If(wPre.greaterThan(0.0005), () => {
                      const ns: N = normalAt(ip, Ps, gsT);
                      const emit: N = clamp(dot(ns, L.negate()), 0, 1);
                      If(emit.greaterThan(0.001), () => {
                        const col: N = min(colorTex.load(ip).rgb, vec3(sampleMax));
                        gi.addAssign(col.mul(wPre.mul(emit)));
                      });
                    });
                  });
                  h.assign(mix(max(h, sH), h, fall));
                });
              });
            }
          });
          // cosine-weighted inner integral (Activision GTAO, eq. 7); skip AO trig completely on turf when groundAOStrength == 0
          const doSlice = () => {
            const nSin: N = cosH;
            const nCos: N = clamp(dot(projN, V), 0, 1);
            const sinN: N = select(nSin.greaterThanEqual(0), float(1), float(-1)).mul(sqrt(saturate(float(1).sub(nCos.mul(nCos)))));
            const cxc: N = clamp(hx, -1, 1);
            const cyc: N = clamp(hy, -1, 1);
            const hPos: N = acos(cyc);
            const hNeg: N = acos(cxc).negate();
            const sinP: N = sqrt(saturate(float(1).sub(cyc.mul(cyc))));
            const sinN2: N = sqrt(saturate(float(1).sub(cxc.mul(cxc))));
            const cos2Pos: N = cyc.mul(cyc).mul(2).sub(1).mul(nCos).add(cyc.mul(sinP).mul(2).mul(sinN));
            const cos2Neg: N = cxc.mul(cxc).mul(2).sub(1).mul(nCos).sub(cxc.mul(sinN2).mul(2).mul(sinN));
            const termPos: N = cos2Pos.negate().add(nCos).add(hPos.mul(2).mul(nSin));
            const termNeg: N = cos2Neg.negate().add(nCos).add(hNeg.mul(2).mul(nSin));
            ao.addAssign(projNLen.mul(termPos.add(termNeg).mul(0.25)));
            // open horizon: cy = -cosH, cx = cosH -> acos(-c) = PI - acos(c), sin(-c) = sin(c) (half the trig!)
            const oc: N = clamp(cosH, -1, 1);
            const oa: N = acos(oc);
            const oPos: N = float(Math.PI).sub(oa);
            const oNeg: N = oa.negate();
            const oSin: N = sqrt(saturate(float(1).sub(oc.mul(oc))));
            const o2c: N = oc.mul(oc).mul(2).sub(1).mul(nCos);
            const o2s: N = oc.mul(oSin).mul(2).mul(sinN);
            const oTermPos: N = o2c.sub(o2s).negate().add(nCos).add(oPos.mul(2).mul(nSin));
            const oTermNeg: N = o2c.sub(o2s).negate().add(nCos).add(oNeg.mul(2).mul(nSin));
            open.addAssign(projNLen.mul(oTermPos.add(oTermNeg).mul(0.25)));
          };
          if (skipTurfAO) {
            If(gc.lessThan(0.999), doSlice);
          } else {
            doSlice();
          }
        }
        const aoFinal: N = skipTurfAO ? select(gc.greaterThanEqual(0.999), float(1), clamp(ao.div(max(open, 1e-3)), 0, 1)) : clamp(ao.div(max(open, 1e-3)), 0, 1);
        out.assign(vec4(gi.div(S), aoFinal));
      });
      return out;
    })();
    const rawTex: N = (rtt as N)(raw, null, null, { resolutionScale: 0.5 });

    // --- 2. separable bilateral denoise (half res, 5-tap H + 5-tap V = 20 loads vs 50 for 2D 5x5)
    // [.5 1 1 1 .5] weights sum every residue of the 4x4 noise tile with equal total weight, so
    // the per-pixel rotation integrates out completely on a plane while running 2.5x faster.
    const TAPS_1D: readonly [number, number][] = [[-2, 0.5], [-1, 1], [0, 1], [1, 1], [2, 0.5]];
    const ws1D = 4.0;
    const makeDenoise1D = (srcTex: N, horiz: boolean) => Fn(() => {
      const hp: N = floor(screenCoordinate.xy);
      const fp: N = ivec2(hp.mul(2));
      const g: N = gbufTex.load(fp);
      const Pc: N = g.xyz.toVar();
      const d: N = length(Pc).toVar();
      const out: N = vec4(0, 0, 0, 1).toVar();
      const activeDen: N = debug > 0 ? cover(g.w).greaterThanEqual(GEO_MIN) : cover(g.w).greaterThanEqual(GEO_MIN).and(d.lessThan(fadeEnd + 50));
      If(activeDen, () => {
        const gcD: N = turf(g.w).toVar();
        const Nc: N = normalAt(fp, Pc, gcD).toVar();
        const tol: N = d.mul(0.015).add(0.05).toVar();
        const acc: N = vec4(0).toVar();
        const wsum: N = float(0).toVar();
        // the plain (spatial x coverage) average, for texels whose plane none of their neighbours share
        const accP: N = vec4(0).toVar();
        const wsumP: N = float(0).toVar();
        for (const [off, ws] of TAPS_1D) {
          const stepVec = horiz ? vec2(off, 0) : vec2(0, off);
          const q: N = clamp(hp.add(stepVec), vec2(0, 0), gu.halfRes.sub(1));
          const gq: N = gbufTex.load(ivec2(q.mul(2)));
          // turf and stone are filtered apart: at a wall or cliff foot they lie inside each other's
          // plane tolerance, and their values mean different things downstream
          const sw: N = solidW(gq.w).mul(ws).mul(mix(float(1), float(classLeak), abs(gcD.sub(turf(gq.w)))));
          const pd: N = dot(Nc, gq.xyz.sub(Pc)).div(tol);
          const w: N = sw.mul(exp(pd.mul(pd).negate()));
          const v: N = srcTex.load(ivec2(q));
          accP.addAssign(v.mul(sw));
          wsumP.addAssign(sw);
          acc.addAssign(v.mul(w));
          wsum.addAssign(w);
        }
        // A texel on a silhouette holds an MSAA-blended position floating between two surfaces and
        // sees both as occluders; with few neighbours on its plane it eases (never switches) over to
        // its neighbours' plain average.
        const agree: N = smoothstep(0.15, 0.4, wsum.div(ws1D));
        const vB: N = acc.div(max(wsum, 1e-4));
        const vP: N = select(wsumP.greaterThan(1e-3), accP.div(max(wsumP, 1e-4)), vB);
        out.assign(mix(vP, vB, agree));
      });
      return out;
    })();
    const denHTex: N = (rtt as N)(makeDenoise1D(rawTex, true), null, null, { resolutionScale: 0.5 });
    const denTex: N = (rtt as N)(makeDenoise1D(denHTex, false), null, null, { resolutionScale: 0.5 });

    // --- 3. upsample + composite (full res) ----------------------------------------------------
    const aoStrength = P('aoStrength', GI.aoStrength), aoPower = P('aoPower', GI.aoPower), aoMin = P('aoMin', GI.aoMin);
    const albedoLevel = P('albedoLevel', GI.albedoLevel);
    const hlLo = P('highlightLo', GI.highlightLo), hlHi = P('highlightHi', GI.highlightHi);
    const hlAO = P('highlightAOKeep', GI.highlightAOKeep), hlGI = P('highlightGIKeep', GI.highlightGIKeep);
    const giGain = P('giGain', GI.giGain), giAlbedoMix = P('giAlbedoMix', GI.giAlbedoMix);
    const whiteLumLo = P('whiteLumLo', GI.whiteLumLo), whiteLumHi = P('whiteLumHi', GI.whiteLumHi);
    const whiteSatLo = P('whiteSatLo', GI.whiteSatLo), whiteSatHi = P('whiteSatHi', GI.whiteSatHi);
    // per-channel occlusion exponents that steer a blue surface's crevices toward the cobalt tint
    const tint = new Color(GI.cobaltTint);
    const tMax = Math.max(tint.r, tint.g, tint.b);
    const push = P('cobaltPush', GI.cobaltPush);
    const cobaltExp: N = vec3(1 + push * (1 - tint.r / tMax), 1 + push * (1 - tint.g / tMax), 1 + push * (1 - tint.b / tMax));

    return Fn(() => {
      const c: N = colorIn.rgb.toVar();
      const fc: N = floor(screenCoordinate.xy);
      const g: N = gbufTex.load(ivec2(fc));
      const cov: N = cover(g.w).toVar();
      const gt: N = turf(g.w).toVar();
      const Pc: N = g.xyz.toVar();
      const d: N = length(Pc).toVar();
      const res: N = vec4(c, 1).toVar();
      if (debug > 0) res.assign(vec4(0.02, 0.03, 0.08, 1));
      const compCond: N = debug > 0 ? cov.greaterThan(0.01) : cov.greaterThan(0.01).and(d.lessThan(fadeEnd));
      If(compCond, () => {
        const Nc: N = normalAt(ivec2(fc), Pc, gt).toVar();
        // Joint bilateral upsample from the four nearest half-res texels. Half-res texel q was
        // computed at full-res texel 2q, so the bilinear weights are taken about those points
        // (an even pixel is its own texel); each is weighted by how near it lies to this pixel's
        // plane, with a small floor so a pixel whose plane none of them share (a blended silhouette
        // texel) eases to a plain bilinear blend instead of switching.
        const hpf: N = fc.mul(0.5);
        const h0: N = floor(hpf);
        const fr: N = hpf.sub(h0);
        const tol: N = d.mul(0.012).add(0.04).toVar();
        const acc: N = vec4(0).toVar();
        const wsum: N = float(0).toVar();
        for (const [ox, oy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
          const q: N = clamp(h0.add(vec2(ox, oy)), vec2(0, 0), gu.halfRes.sub(1));
          const gq: N = gbufTex.load(ivec2(q.mul(2)));
          const wb: N = (ox ? fr.x : float(1).sub(fr.x)).mul(oy ? fr.y : float(1).sub(fr.y)).add(0.002);
          const pd: N = dot(Nc, gq.xyz.sub(Pc)).div(tol);
          const wd: N = exp(pd.mul(pd).negate()).add(0.01);
          const w: N = wb.mul(wd).mul(solidW(gq.w).add(1e-3)).mul(mix(float(1), float(classLeak), abs(gt.sub(turf(gq.w)))));
          acc.addAssign(denTex.load(ivec2(q)).mul(w));
          wsum.addAssign(w);
        }
        const r: N = acc.div(max(wsum, 1e-6));
        // Partial coverage (a silhouette against the sky) gets the matching share of the effect, and
        // only the part of the colour that is still surface takes it: the valley haze in front of
        // it (render/tsl/aerial: the same height fog, evaluated here from the gbuffer) stays as lit.
        const camY: N = gu.camY;
        const dy: N = Pc.y;
        const Hs = AERIAL.hazeHs;
        const ec: N = exp(camY.sub(aerialUniforms.h0).negate().div(Hs));
        const ef: N = exp(camY.add(dy).sub(aerialUniforms.h0).negate().div(Hs));
        const steep: N = abs(dy).greaterThan(0.5);
        const integ: N = select(steep, ec.sub(ef).mul(Hs).div(select(steep, dy, float(0.5))), ec);
        const tau: N = max(integ, 0).mul(d).mul(AERIAL.hazeBeta).mul(smoothstep(AERIAL.hazeNear, AERIAL.hazeFar, d));
        const T: N = max(exp(tau.negate()), AERIAL.hazeMinTransmit);
        const fade: N = float(1).sub(smoothstep(fadeStart, fadeEnd, d)).mul(cov).mul(T);
        const lum: N = luminance(c);
        const cMax: N = max(max(max(c.r, c.g), c.b), 1e-3);
        const sat: N = cMax.sub(min(min(c.r, c.g), c.b)).div(cMax);
        // sunlit alabaster: bright and nearly colourless; it takes none of the effect
        const white: N = smoothstep(whiteLumLo, whiteLumHi, lum).mul(float(1).sub(smoothstep(whiteSatLo, whiteSatHi, sat)));
        const hl: N = smoothstep(hlLo, hlHi, lum);
        const strength: N = mix(float(aoStrength), float(groundAO), gt).mul(mix(float(1), float(hlAO), hl)).mul(fade).mul(float(1).sub(white));
        // the surface's hue at a fixed brightness stands in for its albedo
        const hue: N = c.div(cMax);
        const aoC: N = vec3(1).toVar();
        const blue: N = float(0).toVar();
        // Skip 4 pow() + multi-bounce polynomial on ~60% turf pixels where groundAOStrength == 0 -> strength == 0!
        If(strength.greaterThan(0.001).or(float(debug).greaterThan(0)), () => {
          const ao: N = mix(float(1), mix(float(aoMin), float(1), r.w.pow(aoPower)), strength);
          const alb: N = hue.mul(albedoLevel);
          // blue-dominant pixels lose red and green faster than blue: crevices deepen toward cobalt
          blue.assign(smoothstep(0.15, 0.45, c.b.sub(max(c.r, c.g)).div(cMax)));
          const aoV: N = vec3(ao).pow(mix(vec3(1), cobaltExp, blue));
          // multi-bounce AO (Jimenez et al. 2016): light-coloured surfaces keep more, and keep their colour
          const ka: N = alb.mul(2.0404).sub(0.3324);
          const kb: N = alb.mul(-4.7951).add(0.6417);
          const kc: N = alb.mul(2.7552).add(0.6903);
          aoC.assign(max(aoV, aoV.mul(ka).add(kb).mul(aoV).add(kc).mul(aoV)));
        });
        const bounce: N = r.rgb.mul(giGain).mul(mix(vec3(1), hue, giAlbedoMix)).mul(mix(float(1), float(hlGI), hl)).mul(fade).mul(float(1).sub(white));
        // debug views are linear values pushed through the display's sRGB encode, so AO is shown as ao^2.2
        if (debug === 1) res.assign(vec4(vec3(r.w.pow(2.2)), 1));
        else if (debug === 2) res.assign(vec4(r.rgb.mul(3), 1));
        else if (debug === 3) res.assign(vec4(select(fc.x.lessThan(gu.res.x.mul(0.5)), vec3(r.w.pow(2.2)), r.rgb.mul(3)), 1));
        else if (debug === 4) res.assign(vec4(aoC.pow(2.2), 1));
        else if (debug === 5) res.assign(vec4(white, blue.mul(0.5), strength, 1));
        else res.assign(vec4(c.mul(aoC).add(bounce), 1));
      });
      return res;
    })();
  }

  render() {
    this.u.frame.value = (this.u.frame.value + 1) % 4096;
    this.updateBlur();
    const size = this.renderer.getDrawingBufferSize(this.size);
    this.gu.res.value.set(size.x, size.y);
    this.gu.halfRes.value.set(Math.floor(size.x * 0.5), Math.floor(size.y * 0.5));
    this.gu.resScale.value = Math.max(0.5, size.y / 1080);
    if (this.giOn) {
      const cam = this.camera as PerspectiveCamera;
      cam.updateMatrixWorld();
      const e = cam.matrixWorld.elements;
      this.gu.camRight.value.set(e[0], e[1], e[2]).normalize();
      this.gu.camUp.value.set(e[4], e[5], e[6]).normalize();
      this.gu.camY.value = e[13];
      this.gu.pxAngle.value = (2 * Math.tan(((cam.fov ?? 50) * Math.PI) / 360)) / Math.max(1, size.y);
    }
    this.rp.render();
    if (this.timing && !this.resolving) {
      this.resolving = true;
      this.renderer.resolveTimestampsAsync('render').then((ms) => {
        this.resolving = false;
        if (typeof ms !== 'number' || !(ms > 0)) return;
        const t = (window as unknown as { __giTiming: { samples: number[]; passes: Record<string, number[]> } }).__giTiming;
        t.samples.push(ms);
        if (t.samples.length > 600) t.samples.shift();
        // per pass (render context) for the frame just resolved: a pass preempted by another
        // process inflates only itself, so a sum of per-pass medians shrugs off GPU sharing
        const pool = (this.renderer.backend as unknown as { timestampQueryPool: { render?: { frames: number[]; timestamps: Map<string, number> } } }).timestampQueryPool.render;
        if (!pool || !pool.frames.length) return;
        const last = pool.frames[pool.frames.length - 1];
        for (const [uid, dur] of pool.timestamps) {
          const m = /^(.*):f(\d+)$/.exec(uid);
          if (!m || Number(m[2]) !== last) continue;
          (t.passes[m[1]] ??= []).push(dur);
        }
      }, () => { this.resolving = false; });
    }
  }

  /**
   * The blur's strength follows the speed the reprojection matrix itself stands for: its last column
   * is the camera's own position seen from the displaced camera, i.e. velocity x shutter in view space.
   */
  private updateBlur() {
    const cam = this.camera as PerspectiveCamera;
    const e = this.u.prevVP.value.elements, pe = cam.projectionMatrix.elements;
    const dx = e[12] / (pe[0] || 1), dy = e[13] / (pe[5] || 1), dz = e[15];
    const speed = Math.hypot(dx, dy, dz) / MOTION_BLUR.sourceShutter;
    const ramp = (lo: number, hi: number) => { const t = Math.min(1, Math.max(0, (speed - lo) / (hi - lo))); return t * t * (3 - 2 * t); };
    const exposure = tweak('mb_shutter', MOTION_BLUR.shutter) / MOTION_BLUR.sourceShutter;
    this.mb.gain.value = exposure * ramp(tweak('mb_speedLo', MOTION_BLUR.speedLo), tweak('mb_speedHi', MOTION_BLUR.speedHi));
    this.mb.peri.value = exposure * tweak('mb_periGain', MOTION_BLUR.periGain) * ramp(tweak('mb_periLo', MOTION_BLUR.periLo), tweak('mb_periHi', MOTION_BLUR.periHi));
    const tanHalf = Math.tan(((cam.fov ?? 50) * Math.PI) / 360);
    const riderDist = typeof cam.userData.riderDist === 'number' ? cam.userData.riderDist : 5;
    this.mb.riderScale.value = 1 / (riderDist * 2 * tanHalf);
    this.mb.riderDist.value = riderDist;
    const h = this.renderer.getDrawingBufferSize(this.size).y;
    this.mb.minFrac.value = tweak('mb_minPx', MOTION_BLUR.minPx) / Math.max(1, h);
  }

  private startTiming() {
    if (!this.timing) return;
    const backend = this.renderer.backend as unknown as { trackTimestamp: boolean };
    backend.trackTimestamp = this.renderer.hasFeature('timestamp-query');
    (window as unknown as { __giTiming: object }).__giTiming = { samples: [], passes: {}, enabled: backend.trackTimestamp };
  }
}
