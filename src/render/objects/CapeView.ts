// The live vermilion cape: the cloth of sim/cape/ClothSim shaded as a painted hero mantle of heavy
// woven wool. One continuous wrapped sun rolls ruby trough into vermilion body into sunlit
// scarlet-orange. Every travelling fold is modelled twice over: by its normal (the sun slides across
// it) and by its curvature (a trough holds less light and goes deep ruby, a crest catches a little
// more). The side turned from the sun glows with light coming through the weave, single cloth
// glowing, doubled folds staying deep, with a warm rim where a thin backlit fold turns edge-on.
// The only warm accent in the world; its shadows go red-brown to crimson, never cobalt (GAME_DESIGN §1.7).
//
// The cloth itself: a 2/2 wool twill baked into a small mipmapped texture (thread relief as a
// normal, crown-versus-gap occlusion, per-thread dye and slub), laid on the cape in metres of cloth
// so it never stretches with the cut. Up close the threads catch the sun; with distance the mips
// fold them back into the plain colour (the albedo terms are mean-preserving), so the cape never
// shimmers at chase distance. A corded selvedge band with a running stitch finishes the trailing
// hem, the sides and the collar. Wool's soft grazing fuzz is a Charlie sheen lobe.
//
// The 13 x 17 sim lattice is drawn through a Catmull-Rom surface (3x per cell) so the silhouette
// and the folds sweep instead of faceting. Normals and curvature are rebuilt from that fine
// lattice every frame. The hem is finished here: its corners are rounded off (a cut cape, not a
// rectangle of card) and a fine ripple, below what the sim can carry, runs along the trailing edge.
import {
  BufferGeometry, BufferAttribute, Mesh, MeshBasicNodeMaterial, DoubleSide, DynamicDrawUsage, Color,
  DataTexture, RGBAFormat, UnsignedByteType, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping, NoColorSpace,
} from 'three/webgpu';
import {
  Fn, attribute, positionWorld, cameraPosition, normalize, dot, saturate, pow, mix, float, select, uniform,
  smoothstep, max, min, varying, vec2, vec3, texture, fwidth, dFdx, dFdy, cross, inverseSqrt, abs, fract,
} from 'three/tsl';
import { CAPE, SUN_COLOR } from '../../config/look';
import { col } from '../tsl/palette';
import { fbm2lo } from '../tsl/noise';
import { sunDirNode, type SunMap, LAYER_CASTER } from '../tsl/sunVisibility';
import { ClothSim, CAPE_CLOTH, type CapeDrive } from '../../sim/cape/ClothSim';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

const SUB = 4;

/** Shading weights (the body colours come from config/look CAPE). */
const SHADE = {
  /** How far the sun wraps round a fold, and the gamma of the roll-off. */
  wrap: 0.22,
  gamma: 1.5,
  /** Light a doubled fold and a trough lose; light a crest gains. */
  foldShade: 0.5,
  troughShade: 0.6,
  crestLift: 0.14,
  /** Ruby that pools in a shadowed trough. */
  troughDeep: 0.6,
  /** A hard painted crease line down the floor of the deepest troughs. */
  crease: 0.32,
  /**
   * Curvature that reads as a full trough or crest, measured over a coarse cell (it was two fine
   * samples, which read every sub-cell buckle as a fold: the gain is scaled for the longer arm).
   */
  cavGain: 3.2,
  /** Smoothing passes over the curvature field, and the dead zone below which it reads as flat. */
  cavPasses: 2,
  cavDead: 0.1,
  /** Smoothing passes over the shading normals. */
  normalPasses: 2,
  /** In full shade a fold is modelled by the sky alone: how much of the fold colour faces turned down / up hold. */
  skyForm: [0.1, 0.6] as const,
  /** How far a shaded face turned up to the sky leans toward CLOTH.skyRed. */
  skyRed: 0.42,
  /** Warm rim on thin backlit cloth seen edge-on. */
  rim: 0.34,
  /** Charlie sheen (wool fuzz): fibre roughness and gain. */
  sheenRough: 0.5,
  sheen: 0.55,
  /**
   * Relief: the sun is read off a normal whose departure from the cloth's broad sweep is
   * exaggerated, the way a painter overstates a fold. `reliefBlur` is the radius (fine samples) of
   * the sweep it departs from.
   */
  relief: 1.7,
  reliefBlur: 5,
  /** How far the brightest crests run from scarlet toward the hem's sunlit orange. */
  highlight: 0.4,
  /** Shadowed troughs lean from red-brown toward crimson (a red, never a blue). */
  crimson: 0.55,
  /** In a wall's shadow lane the cape takes CAPE.laneTint by this much, keeping its folds and weave. */
  lane: 0.7,
};

/** The weave. Sizes are metres of cloth. */
const WEAVE = {
  /** One texture tile: `threads` x `threads` of a heavy wool twill, ~3.5 mm a thread. */
  tile: 0.056,
  threads: 16,
  /** Baked thread relief (m), and how hard it bends the shading normal. */
  relief: 0.0011,
  bump: 0.62,
  /** Threads per pixel over which the weave relief fades out (the mips carry it from there). */
  fade: [0.9, 2.6] as const,
  /** Albedo swing between a thread's crown and the gap beside it (mean-preserving). */
  occlusion: 0.6,
  /** Light through the gaps between threads, against the sun (mean-preserving). */
  pinhole: 0.9,
  /** Selvedge bands (m from the edge) and the running stitch inside each. */
  hemBand: 0.046, sideBand: 0.022, collarBand: 0.034,
  stitchInset: 0.009, stitchHalf: 0.0011, stitchPitch: 0.0095,
  /** Macro slub: yarn-lot streaks running down the cape. Tone swing, size across / down (m). */
  slub: 0.075, slubAcross: 0.06, slubDown: 0.5,
};

/** Cloth colours beyond config/look CAPE. All reds: the cape keeps its no-cobalt rule. */
const CLOTH = {
  /** Sun through two layers of red wool. */
  ruby: 0xd8261a,
  /** Running stitch: a paler vermilion thread. */
  stitch: 0xff9a5c,
  /** Warm airy fuzz on wool at grazing angles. */
  sheen: 0xff9e62,
  /**
   * Shade planes turned up to the blue sky: a cool crimson. The sky's coolness reaches the cape as
   * a bluer red, never as blue (HSV saturation 0.88, inside the cape's 0.85 floor).
   */
  skyRed: 0xa81424,
};
/** Linear multipliers: a shadowed trough's red-brown toward crimson; the selvedge band's deeper dye. */
const CRIMSON = [0.95, 0.55, 2.6] as const;
const TRIM_DYE = [0.8, 0.5, 1.5] as const;

const rnd = (n: number) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };

/**
 * A woven tile, `nu` warp threads (running down the cape) by `nv` weft threads (running across).
 * `over(i, j)` says whether warp thread i lies on top at weft j. Baked RGBA8:
 * RG = thread-relief normal (tangent space: x across, y down), B = height, A = thread tone.
 * Every thread has its own thickness, dye and slubs; all of it repeats in whole cycles per tile.
 */
function weaveTexture(nu: number, nv: number, over: (i: number, j: number) => boolean, warpW: number, weftW: number, seed: number) {
  const S = 512;
  const H = new Float32Array(S * S), Tn = new Float32Array(S * S);
  const thread = (k: number, s: number) => ({
    w: 1 + 0.12 * (rnd(k * 7.13 + s) * 2 - 1), tone: 1 + 0.07 * (rnd(k * 3.31 + s + 1) * 2 - 1),
    p1: rnd(k * 5.71 + s + 2), p2: rnd(k * 9.17 + s + 3),
  });
  const warp = Array.from({ length: nu }, (_, i) => thread(i, seed));
  const weft = Array.from({ length: nv }, (_, j) => thread(j, seed + 50));
  const wrap = (k: number, n: number) => ((k % n) + n) % n;
  const top = (i: number, j: number) => over(wrap(i, nu), wrap(j, nv));
  // a slub: a few places along a thread where the yarn runs thick (0..1)
  const slub = (t: { p1: number; p2: number }, x: number) => {
    const n = 0.6 * Math.sin(2 * Math.PI * (x + t.p1)) + 0.4 * Math.sin(2 * Math.PI * (3 * x + t.p2));
    return Math.max(0, n - 0.45) / 0.55;
  };
  // where (0..1) along its float the top thread is at cell (i, j): a float dips at both ends
  const runPos = (i: number, j: number, warpTop: boolean, f: number) => {
    let back = 0, fwd = 0;
    if (warpTop) { while (back < 6 && top(i, j - back - 1)) back++; while (fwd < 6 && top(i, j + fwd + 1)) fwd++; }
    else { while (back < 6 && !top(i - back - 1, j)) back++; while (fwd < 6 && !top(i + fwd + 1, j)) fwd++; }
    return (back + f) / (back + fwd + 1);
  };
  const crown = (a: number, w: number) => { const e = (a - 0.5) / (0.5 * w); return e * e < 1 ? Math.sqrt(1 - e * e) : 0; };
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const u = ((x + 0.5) / S) * nu, v = ((y + 0.5) / S) * nv;
      const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j;
      const tw = warp[i], tf = weft[j];
      const sw = slub(tw, y / S), sf = slub(tf, x / S);
      const cw = crown(a, warpW * tw.w * (1 + 0.22 * sw)), cf = crown(b, weftW * tf.w * (1 + 0.22 * sf));
      const warpTop = top(i, j);
      const along = 0.55 + 0.45 * Math.sin(Math.PI * runPos(i, j, warpTop, warpTop ? b : a));
      // yarn twist: faint diagonal striations along the thread
      const twist = warpTop ? Math.sin(2 * Math.PI * (a + 1.7 * v + tw.p1)) : Math.sin(2 * Math.PI * (b + 1.7 * u + tf.p1));
      const hTop = (warpTop ? cw : cf) * along * (1 + 0.07 * twist);
      const hBot = 0.42 * (warpTop ? cf : cw);
      const showTop = hTop >= hBot;
      H[y * S + x] = Math.max(hTop, hBot);
      const t = warpTop === showTop ? tw : tf, sl = warpTop === showTop ? sw : sf;
      Tn[y * S + x] = t.tone * (1 + 0.08 * sl);
    }
  let tMean = 0;
  for (let k = 0; k < S * S; k++) tMean += Tn[k];
  tMean /= S * S;
  const at = (x: number, y: number) => H[wrap(y, S) * S + wrap(x, S)];
  // thread relief in metres over two texels of the tile: a slope
  const g = WEAVE.relief / (2 * (WEAVE.tile / S));
  const data = new Uint8Array(S * S * 4);
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      let dx = (at(x + 1, y) - at(x - 1, y)) * g, dy = (at(x, y + 1) - at(x, y - 1)) * g;
      const sl = Math.hypot(dx, dy);
      if (sl > 2) { dx *= 2 / sl; dy *= 2 / sl; }
      const l = Math.hypot(dx, dy, 1);
      const k = (y * S + x) * 4;
      data[k] = Math.round((-dx / l * 0.5 + 0.5) * 255);
      data[k + 1] = Math.round((-dy / l * 0.5 + 0.5) * 255);
      data[k + 2] = Math.round(Math.min(1, H[y * S + x]) * 255);
      data[k + 3] = Math.round(Math.min(1, Math.max(0, (Tn[y * S + x] / tMean - 0.7) / 0.6)) * 255);
    }
  const tex = new DataTexture(data, S, S, RGBAFormat, UnsignedByteType);
  tex.colorSpace = NoColorSpace;
  tex.wrapS = tex.wrapT = RepeatWrapping;
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  // the means as the texture stores them (8-bit), so a fully mipped sample shades exactly as plain cloth
  let bMean = 0, aMean = 0;
  for (let k = 0; k < S * S; k++) { bMean += data[k * 4 + 2]; aMean += data[k * 4 + 3]; }
  return { tex, hMean: bMean / (S * S * 255), tMean: aMean / (S * S * 255) };
}

type Weave = ReturnType<typeof weaveTexture>;
let weaves: { body: Weave; trim: Weave } | null = null;
/** Body: 2/2 twill, 16 x 16 threads a tile. Trim: a corded rep, fine warp packed over 8 heavy weft cords. */
const weaveTextures = () => (weaves ??= {
  body: weaveTexture(16, 16, (i, j) => (i + j) % 4 < 2, 0.92, 0.88, 11),
  trim: weaveTexture(32, 8, (i, j) => (i + j) % 2 === 0, 0.9, 0.96, 29),
});

const widthAt = (t: number) => CAPE_CLOTH.widthTop + (CAPE_CLOTH.widthBottom - CAPE_CLOTH.widthTop) * Math.pow(t, CAPE_CLOTH.yoke);
const LUMA = vec3(0.2126, 0.7152, 0.0722);

/** Catmull-Rom weights for a fine lattice over n coarse samples: [index x4, weight x4] per fine sample. */
function splineTable(n: number) {
  const fine = (n - 1) * SUB + 1;
  const idx = new Int32Array(fine * 4), w = new Float32Array(fine * 4);
  for (let i = 0; i < fine; i++) {
    const u = i / SUB;
    const k = Math.min(Math.floor(u), n - 2);
    const t = u - k, t2 = t * t, t3 = t2 * t;
    const cl = (v: number) => Math.min(n - 1, Math.max(0, v));
    idx.set([cl(k - 1), k, k + 1, cl(k + 2)], i * 4);
    w.set([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1, -1.5 * t3 + 2 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2], i * 4);
  }
  return { fine, idx, w };
}

export class CapeView {
  readonly sim = new ClothSim();
  readonly mesh: Mesh;
  private geo: BufferGeometry;
  private posAttr: BufferAttribute;
  private nrmAttr: BufferAttribute;
  /** The exaggerated normal the sun is read off (see SHADE.relief). */
  private relAttr: BufferAttribute;
  private blurA: Float32Array;
  private blurB: Float32Array;
  private foldAttr: BufferAttribute;
  /** Signed curvature seen from the outer face: + trough, - crest. */
  private cavAttr: BufferAttribute;
  private cx: ReturnType<typeof splineTable>;
  private cy: ReturnType<typeof splineTable>;
  /** Columns interpolated, rows still coarse: xyz + fold per (row, fine column). */
  private tmp: Float32Array;
  /** The live drive (the renderer refreshes its anchors every frame, whether or not the sim ticks). */
  private drive: CapeDrive | null = null;
  readonly lane = uniform(0);
  readonly hemBoost = uniform(0);

  constructor(dyn: SunMap) {
    const { cols, rows } = this.sim;
    this.cx = splineTable(cols);
    this.cy = splineTable(rows);
    const fc = this.cx.fine, fr = this.cy.fine;
    const n = fc * fr;
    this.tmp = new Float32Array(rows * fc * 4);
    this.geo = new BufferGeometry();
    this.posAttr = new BufferAttribute(new Float32Array(n * 3), 3);
    this.posAttr.setUsage(DynamicDrawUsage);
    this.nrmAttr = new BufferAttribute(new Float32Array(n * 3), 3);
    this.nrmAttr.setUsage(DynamicDrawUsage);
    this.relAttr = new BufferAttribute(new Float32Array(n * 3), 3);
    this.relAttr.setUsage(DynamicDrawUsage);
    this.blurA = new Float32Array(n * 3);
    this.blurB = new Float32Array(n * 3);
    this.foldAttr = new BufferAttribute(new Float32Array(n), 1);
    this.foldAttr.setUsage(DynamicDrawUsage);
    this.cavAttr = new BufferAttribute(new Float32Array(n), 1);
    this.cavAttr.setUsage(DynamicDrawUsage);
    // the weave is laid in metres of the flat cut (yoke widening to the hem), so threads keep their
    // size wherever the cape is wide or narrow; `edge` is metres to the hem, the nearer side, the
    // collar, and the coarse hem mask (packed: the geometry stays at seven vertex buffers)
    const cloth = new Float32Array(n * 2), edge = new Float32Array(n * 4);
    const L = CAPE_CLOTH.length;
    for (let r = 0; r < fr; r++)
      for (let c = 0; c < fc; c++) {
        const bottom = Math.max(0, 1 - (fr - 1 - r) / SUB);
        const side = Math.max(0, 1 - Math.min(c, fc - 1 - c) / SUB) * 0.5;
        const i = r * fc + c;
        const u = c / (fc - 1), v = r / (fr - 1), w = widthAt(v);
        cloth[i * 2] = (u - 0.5) * w; cloth[i * 2 + 1] = v * L;
        edge[i * 4] = (1 - v) * L; edge[i * 4 + 1] = (0.5 - Math.abs(u - 0.5)) * w; edge[i * 4 + 2] = v * L;
        edge[i * 4 + 3] = Math.max(bottom, side);
      }
    const idx: number[] = [];
    for (let r = 0; r < fr - 1; r++)
      for (let c = 0; c < fc - 1; c++) {
        const a = r * fc + c, b = a + 1, d = a + fc, e = d + 1;
        idx.push(a, d, b, b, d, e);
      }
    this.geo.setAttribute('position', this.posAttr);
    this.geo.setAttribute('normal', this.nrmAttr);
    this.geo.setAttribute('relief', this.relAttr);
    this.geo.setAttribute('fold', this.foldAttr);
    this.geo.setAttribute('cav', this.cavAttr);
    this.geo.setAttribute('cloth', new BufferAttribute(cloth, 2));
    this.geo.setAttribute('edge', new BufferAttribute(edge, 4));
    this.geo.setIndex(idx);

    const m = new MeshBasicNodeMaterial();
    m.side = DoubleSide;
    const wv = weaveTextures();
    m.colorNode = Fn(() => {
      // the mesh lives in world space, so its normal attribute is the world normal of the outer
      // face (the side turned from the rider). Which face the eye is on is decided here, from the
      // geometry itself, so the shading can never be lit from the wrong side.
      const No = normalize(varying(attribute('normal', 'vec3')));
      const V = normalize(cameraPosition.sub(positionWorld));
      const side = select(dot(No, V).greaterThanEqual(0), float(1), float(-1));
      const N = No.mul(side);
      const vis = dyn.visibility(positionWorld, N);
      const Nr = normalize(varying(attribute('relief', 'vec3'))).mul(side);
      const fold = saturate(attribute('fold', 'float').mul(1.4));
      const cav = attribute('cav', 'float').mul(side);
      const trough = saturate(cav);
      const crest = saturate(cav.negate());
      const ed = attribute('edge', 'vec4');
      const hemV = ed.w;
      const under = select(side.lessThan(0), float(1), float(0));

      // ---- the cloth: twill body, corded selvedge bands, running stitch
      const st = attribute('cloth', 'vec2');
      const fw = max(fwidth(st.x), fwidth(st.y));
      const thread = WEAVE.tile / WEAVE.threads;
      // weave relief fades out as threads drop below a pixel; the mips already hold their mean
      const near = float(1).sub(smoothstep(WEAVE.fade[0] * thread, WEAVE.fade[1] * thread, fw));
      const band = (d: N, w: number) => float(1).sub(smoothstep(float(w).sub(fw), float(w).add(fw), d));
      const bHem = band(ed.x, WEAVE.hemBand), bSide = band(ed.y, WEAVE.sideBand), bCol = band(ed.z, WEAVE.collarBand);
      const bAcross = max(bHem, bCol); // cords run across the cape
      const trim = max(bAcross, bSide);
      const sBody = texture(wv.body.tex, st.div(WEAVE.tile));
      const sTrimA = texture(wv.trim.tex, st.div(WEAVE.tile));
      const sTrimS = texture(wv.trim.tex, vec2(st.y, st.x).div(WEAVE.tile));
      // side cords run down the cape: the swapped sample's relief turned back into cloth axes
      const trimS = vec3(sTrimS.y, sTrimS.x, sTrimS.z);
      const sideW = bSide.mul(float(1).sub(bAcross));
      const tex3: N = mix(mix(sBody.xyz, sTrimA.xyz, bAcross), trimS, sideW);
      const tone = mix(mix(sBody.w, sTrimA.w, bAcross), sTrimS.w, sideW);
      const hMean = mix(float(wv.body.hMean), float(wv.trim.hMean), trim);
      const tMean = mix(float(wv.body.tMean), float(wv.trim.tMean), trim);
      const dh = tex3.z.sub(hMean); // + on a thread's crown, - in the gap beside it (0 when mipped out)
      // thread relief bends the shading normal (a screen-derivative frame over the cloth coordinates)
      const nT = tex3.xy.mul(2).sub(1).mul(near.mul(WEAVE.bump));
      const dpx = dFdx(positionWorld), dpy = dFdy(positionWorld);
      const dux = dFdx(st), duy = dFdy(st);
      const p2 = cross(dpy, Nr), p1 = cross(Nr, dpx);
      const T = p2.mul(dux.x).add(p1.mul(duy.x)), B = p2.mul(dux.y).add(p1.mul(duy.y));
      const inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), float(1e-14)));
      const Nw = normalize(Nr.add(T.mul(nT.x.mul(inv))).add(B.mul(nT.y.mul(inv))));
      // macro slub: yarn-lot streaks running down the cape (a few centimetres across)
      const slub = fbm2lo(vec2(st.x.div(WEAVE.slubAcross), st.y.div(WEAVE.slubDown)).add(3.7)).sub(0.5).mul(2 * WEAVE.slub);

      // the sun is read off the relief normal (every fold a little more modelled than it is), with
      // the threads' own relief on top
      const ndl = dot(Nw, sunDirNode);
      const ndlBroad = dot(Nr, sunDirNode);
      // sunlit face: one continuous wrapped term. A doubled fold and the floor of a trough hold
      // less of it, the back of a crest a little more: every wave reads as a modelled form.
      const wrapped = saturate(ndl.add(SHADE.wrap).div(1 + SHADE.wrap));
      const D = saturate(pow(wrapped, SHADE.gamma).mul(vis)
        .mul(float(1).sub(fold.mul(SHADE.foldShade)))
        .mul(float(1).sub(trough.mul(SHADE.troughShade)))
        .add(crest.mul(wrapped).mul(vis).mul(SHADE.crestLift)));
      // out of the sun a fold is modelled by the sky alone: faces turned up hold a little more of
      // the warm fold colour, faces turned down and trough floors sink to ruby
      const sky = saturate(Nr.y.mul(0.5).add(0.5)).mul(float(1).sub(trough.mul(0.6)));
      const shadeK = mix(float(SHADE.skyForm[0]), float(SHADE.skyForm[1]), sky);
      const shade0 = mix(col(CAPE.foldDeep), col(CAPE.fold), smoothstep(0.0, 0.14, D).mul(float(1).sub(shadeK)).add(shadeK));
      // and what the sky lights is a cooler red: crimson on the planes turned up to it
      const shade = mix(shade0, col(CLOTH.skyRed), smoothstep(0.35, 0.95, sky).mul(SHADE.skyRed).mul(float(1).sub(smoothstep(0.0, 0.3, D))));
      const c = vec3(mix(shade, col(CAPE.mid), smoothstep(0.16, 0.5, D))).toVar();
      c.assign(mix(c, col(CAPE.lit), smoothstep(0.5, 0.8, D)));
      c.assign(mix(c, col(CAPE.hem), smoothstep(0.8, 1.0, D).mul(SHADE.highlight)));
      // velvet depth: ruby pools in the shadowed troughs and under doubled cloth, leaning crimson
      const deep = col(CAPE.foldDeep).mul(mix(vec3(1, 1, 1), vec3(...CRIMSON), SHADE.crimson));
      c.assign(mix(c, deep, max(trough, fold.mul(0.6)).mul(SHADE.troughDeep).mul(float(1).sub(D.mul(0.6)))));
      // a painted crease line down the floor of a deep trough
      c.assign(mix(c, deep.mul(0.8), smoothstep(0.55, 0.85, trough).mul(SHADE.crease).mul(float(1).sub(D.mul(0.5)))));
      // the face turned from the sun: the light comes through. Single cloth glows orange-crimson,
      // a fold is two or three layers and stays deep, so every fold reads as a dark stroke in the glow
      const thin = float(1).sub(max(fold, trough.mul(0.7)));
      // (only once it is well turned away: a fold's own shadow side stays a shadow)
      const through = smoothstep(0.12, 0.72, ndlBroad.negate()).mul(vis);
      // light comes through the gaps between the threads: the weave shows as a glowing lattice
      const pin = float(1).sub(dh.mul(WEAVE.pinhole));
      const glow = mix(col(CAPE.trans), mix(col(CLOTH.ruby), col(CAPE.foldDeep), 0.4), saturate(fold.mul(1.15).add(trough.mul(0.5))));
      c.assign(mix(c, glow.mul(pin), through.mul(CAPE.transGain).mul(float(1).sub(D))));
      c.assign(mix(c, col(CAPE.under), under.mul(float(1).sub(D)).mul(float(1).sub(through)).mul(0.4)));
      // against the sun the whole cape lights like a lantern
      const toSun = saturate(dot(V.negate(), sunDirNode));
      const back = pow(toSun, 2).mul(float(1).sub(D));
      c.addAssign(mix(col(CAPE.trans), col(CLOTH.ruby), fold.mul(0.5)).mul(back).mul(CAPE.transGain * 0.6).mul(float(1).sub(fold.mul(0.7))).mul(pin));
      // the selvedge bands: a deeper dye, the cords' relief catching the light
      c.assign(c.mul(mix(vec3(1, 1, 1), vec3(...TRIM_DYE), trim.mul(0.55))));
      // the weave as value: crowns catch light, gaps hold shadow; each thread its own dye lot
      const weaveK = float(1).add(dh.mul(WEAVE.occlusion).mul(mix(float(0.55), float(1), D)))
        .mul(float(1).add(tone.sub(tMean).mul(0.6))).mul(float(1).add(slub));
      c.assign(c.mul(weaveK));
      // subsurface rim: thin cloth turning edge-on with the sun behind or beside it carries a warm line
      const graze = float(1).sub(saturate(dot(N, V)));
      const rim = pow(graze, 3).mul(thin).mul(vis).mul(saturate(ndlBroad.negate().add(0.55))).mul(float(0.45).add(toSun.mul(0.55)));
      c.addAssign(col(CAPE.trans).mul(rim).mul(SHADE.rim));
      // wool fuzz: a Charlie sheen lobe (Estevez-Kulla, Neubelt visibility), the soft warm bloom
      // fibres standing off the cloth throw at grazing angles
      const H = normalize(sunDirNode.add(V));
      const nh = dot(Nw, H), nl = saturate(ndl), nv = saturate(dot(Nw, V));
      const invR = 1 / SHADE.sheenRough;
      const dCh = pow(max(float(1).sub(nh.mul(nh)), 1e-4), invR * 0.5).mul((2 + invR) / (2 * Math.PI));
      const vCh = float(1).div(nl.add(nv).sub(nl.mul(nv)).mul(4).add(1e-3));
      const sheen = min(dCh.mul(vCh).mul(nl).mul(vis), 0.6).mul(float(1).sub(trough.mul(0.7)));
      c.addAssign(col(CLOTH.sheen).mul(col(SUN_COLOR)).mul(sheen).mul(SHADE.sheen * (CAPE.sheen / 0.22)));
      // the bright rolled hem: the glide charge reads off it
      c.assign(mix(c, col(CAPE.hem), hemV.mul(max(D, through.mul(0.6))).mul(float(0.5).add(this.hemBoost.mul(0.3))).mul(0.5)));
      // running stitch inside each band, in a paler thread lit as the cloth around it is; it thins
      // to a faint line once a stitch is under a couple of pixels
      const stitchLine = (d: N, along: N) => {
        const line = float(1).sub(smoothstep(float(WEAVE.stitchHalf), float(WEAVE.stitchHalf).add(fw), abs(d.sub(WEAVE.stitchInset))));
        const ph = fract(along.div(WEAVE.stitchPitch));
        const dash = smoothstep(0.0, 0.08, ph).mul(float(1).sub(smoothstep(0.58, 0.66, ph)));
        const far = smoothstep(0.0012, 0.004, fw);
        return line.mul(mix(dash, float(0.35), far));
      };
      const stitch = max(max(stitchLine(ed.x, st.x), stitchLine(ed.z, st.x)), stitchLine(ed.y, st.y));
      const lum = dot(c, LUMA).div(dot(col(CAPE.mid), LUMA));
      c.assign(mix(c, col(CLOTH.stitch).mul(min(lum, 1.6)), stitch.mul(0.38)));
      // a wall's shadow lane: the whole cape deepens toward its lane red (never sky blue), keeping
      // its folds and weave: the colour is scaled, not replaced
      const laneC = c.mul(col(CAPE.laneTint).div(col(CAPE.mid))).mul(CAPE.laneDim);
      c.assign(mix(c, laneC, this.lane.mul(SHADE.lane)));
      return c;
    })();
    this.mesh = new Mesh(this.geo, m);
    this.mesh.renderOrder = -5;
    this.mesh.frustumCulled = false;
    this.mesh.name = 'cape';
    this.mesh.layers.enable(LAYER_CASTER);
  }

  step(d: CapeDrive, dt: number) {
    this.drive = d;
    this.sim.step(d, dt);
  }

  reset(d: CapeDrive) { this.drive = d; this.sim.reset(d); }

  /**
   * Rebuild the render lattice from the sim. `time` drives the fine hem ripple (frozen
   * verification shots pass their frozen time, so a still is a still).
   */
  upload(time = 0, _speed = 0) {
    const { pos, fold, cols, rows } = this.sim;
    const { cx, tmp } = this;
    const fc = cx.fine, fr = this.cy.fine;
    // The sim ticks at 120 Hz; frames come when they come. Between the sim's last tick and this
    // frame's pose the rider has moved on (up to a tick's travel, more on a frame with no tick) and
    // the cloth has not: at speed the collar would hang 10-20 cm behind the shoulders. Carry the
    // cloth with the collar: draw it where the anchors are now.
    let ox = 0, oy = 0, oz = 0;
    const d = this.drive;
    if (d) {
      const a = this.sim.anchorPrev;
      ox = d.ac[0] - a[3]; oy = d.ac[1] - a[4]; oz = d.ac[2] - a[5];
      // (a cut or respawn is a reset, which lands the cloth on the collar before this runs)
      if (!(ox * ox + oy * oy + oz * oz < 400)) { ox = 0; oy = 0; oz = 0; }
    }
    // pass 1: along the columns of every coarse row
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < fc; c++) {
        let x = ox, y = oy, z = oz, f = 0;
        for (let k = 0; k < 4; k++) {
          const i = r * cols + cx.idx[c * 4 + k], w = cx.w[c * 4 + k];
          x += pos[i * 3] * w; y += pos[i * 3 + 1] * w; z += pos[i * 3 + 2] * w; f += fold[i] * w;
        }
        const o = (r * fc + c) * 4;
        tmp[o] = x; tmp[o + 1] = y; tmp[o + 2] = z; tmp[o + 3] = f;
      }
    // pass 2: down the rows. Each column is read a little short of the full length toward the
    // corners, which rounds the hem into a soft curve instead of two square corners.
    const P = this.posAttr.array as Float32Array, F = this.foldAttr.array as Float32Array;
    const cl = (v: number) => (v < 0 ? 0 : v > rows - 1 ? rows - 1 : v);
    for (let c = 0; c < fc; c++) {
      const e = Math.abs((2 * c) / (fc - 1) - 1);
      const reach = (rows - 1) * (1 - CAPE_CLOTH.hemRound * Math.pow(e, CAPE_CLOTH.hemRoundPow));
      for (let r = 0; r < fr; r++) {
        const v = (r / (fr - 1)) * reach;
        const k0 = Math.min(Math.floor(v), rows - 2);
        const t = v - k0, t2 = t * t, t3 = t2 * t;
        const w0 = -0.5 * t3 + t2 - 0.5 * t, w1 = 1.5 * t3 - 2.5 * t2 + 1, w2 = -1.5 * t3 + 2 * t2 + 0.5 * t, w3 = 0.5 * t3 - 0.5 * t2;
        const o0 = (cl(k0 - 1) * fc + c) * 4, o1 = (k0 * fc + c) * 4, o2 = ((k0 + 1) * fc + c) * 4, o3 = (cl(k0 + 2) * fc + c) * 4;
        const i = r * fc + c;
        P[i * 3] = tmp[o0] * w0 + tmp[o1] * w1 + tmp[o2] * w2 + tmp[o3] * w3;
        P[i * 3 + 1] = tmp[o0 + 1] * w0 + tmp[o1 + 1] * w1 + tmp[o2 + 1] * w2 + tmp[o3 + 1] * w3;
        P[i * 3 + 2] = tmp[o0 + 2] * w0 + tmp[o1 + 2] * w1 + tmp[o2 + 2] * w2 + tmp[o3 + 2] * w3;
        const f = tmp[o0 + 3] * w0 + tmp[o1 + 3] * w1 + tmp[o2 + 3] * w2 + tmp[o3 + 3] * w3;
        F[i] = f < 0 ? 0 : f > 1 ? 1 : f;
      }
    }
    // fine hem ripple: the sim carries the S and the flutter; this is the last centimetre of silk,
    // two short waves along the trailing edge, out of the cloth's own plane, livelier as the air
    // works the cloth harder. Normals are taken before (the direction to move in) and after.
    const amp = CAPE_CLOTH.hemWave * (0.25 + 0.75 * this.sim.energy);
    if (amp > 1e-5) {
      const r0 = Math.floor(fr * 0.6);
      this.normals(r0);
      const nr = this.nrmAttr.array as Float32Array;
      for (let r = r0; r < fr; r++) {
        const dv = (r / (fr - 1) - 0.6) / 0.4;
        const w = dv * dv * amp;
        for (let c = 0; c < fc; c++) {
          const u = c / (fc - 1);
          const d = w * (Math.sin(Math.PI * 2 * (u * 3.1 - time * 2.3) + r * 0.21)
            + 0.5 * Math.sin(Math.PI * 2 * (u * 5.3 + time * 3.1) - r * 0.33));
          const i = (r * fc + c) * 3;
          P[i] += nr[i] * d; P[i + 1] += nr[i + 1] * d; P[i + 2] += nr[i + 2] * d;
        }
      }
    }
    this.normals(0);
    // the shading normal is the cloth's broad drape: what is left of a buckle below a coarse cell
    // never reaches the sun term
    this.smooth(this.nrmAttr.array as Float32Array, 3, SHADE.normalPasses, true);
    this.relief();
    this.curvature();
    this.posAttr.needsUpdate = true;
    this.nrmAttr.needsUpdate = true;
    this.relAttr.needsUpdate = true;
    this.foldAttr.needsUpdate = true;
    this.cavAttr.needsUpdate = true;
    this.geo.computeBoundingSphere();
  }

  /** Smooth per-vertex normals of the outer face, from central differences on the fine lattice. */
  private normals(fromRow: number) {
    const fc = this.cx.fine, fr = this.cy.fine;
    const P = this.posAttr.array as Float32Array;
    const nr = this.nrmAttr.array as Float32Array;
    for (let r = fromRow; r < fr; r++)
      for (let c = 0; c < fc; c++) {
        const i = r * fc + c;
        const il = r * fc + Math.max(c - 1, 0), ir = r * fc + Math.min(c + 1, fc - 1);
        const iu = Math.max(r - 1, 0) * fc + c, id = Math.min(r + 1, fr - 1) * fc + c;
        const ax = P[ir * 3] - P[il * 3], ay = P[ir * 3 + 1] - P[il * 3 + 1], az = P[ir * 3 + 2] - P[il * 3 + 2];
        const bx = P[id * 3] - P[iu * 3], by = P[id * 3 + 1] - P[iu * 3 + 1], bz = P[id * 3 + 2] - P[iu * 3 + 2];
        // (down the cloth) x (across it): the face turned from the rider, the same side the triangles wind to
        const nx = by * az - bz * ay, ny = bz * ax - bx * az, nz = bx * ay - by * ax;
        const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nr[i * 3] = nx / l; nr[i * 3 + 1] = ny / l; nr[i * 3 + 2] = nz / l;
      }
  }

  /** Relief normals: the true normal pushed away from a box-blurred copy of the normal field. */
  private relief() {
    const fc = this.cx.fine, fr = this.cy.fine;
    const nr = this.nrmAttr.array as Float32Array, out = this.relAttr.array as Float32Array;
    const A = this.blurA, B = this.blurB;
    const R = SHADE.reliefBlur;
    // separable box blur: across, then down
    for (let r = 0; r < fr; r++)
      for (let c = 0; c < fc; c++) {
        let x = 0, y = 0, z = 0;
        const c0 = Math.max(0, c - R), c1 = Math.min(fc - 1, c + R);
        for (let k = c0; k <= c1; k++) { const j = (r * fc + k) * 3; x += nr[j]; y += nr[j + 1]; z += nr[j + 2]; }
        const i = (r * fc + c) * 3, w = 1 / (c1 - c0 + 1);
        A[i] = x * w; A[i + 1] = y * w; A[i + 2] = z * w;
      }
    for (let r = 0; r < fr; r++) {
      const r0 = Math.max(0, r - R), r1 = Math.min(fr - 1, r + R);
      for (let c = 0; c < fc; c++) {
        let x = 0, y = 0, z = 0;
        for (let k = r0; k <= r1; k++) { const j = (k * fc + c) * 3; x += A[j]; y += A[j + 1]; z += A[j + 2]; }
        const i = (r * fc + c) * 3, w = 1 / (r1 - r0 + 1);
        B[i] = x * w; B[i + 1] = y * w; B[i + 2] = z * w;
      }
    }
    const g = SHADE.relief;
    for (let i = 0; i < out.length; i += 3) {
      const x = B[i] + (nr[i] - B[i]) * g, y = B[i + 1] + (nr[i + 1] - B[i + 1]) * g, z = B[i + 2] + (nr[i + 2] - B[i + 2]) * g;
      const l = Math.sqrt(x * x + y * y + z * z) || 1;
      out[i] = x / l; out[i + 1] = y / l; out[i + 2] = z / l;
    }
  }

  /**
   * Laplacian smoothing of a per-vertex field on the fine lattice (`k` components): `passes` of a
   * 1-2-1 kernel along each axis (clamped at the edges). `unit` renormalises (normals).
   */
  private smooth(f: Float32Array, k: number, passes: number, unit = false) {
    const fc = this.cx.fine, fr = this.cy.fine;
    const A = this.blurA, n = fc * fr;
    for (let p = 0; p < passes; p++) {
      for (let r = 0; r < fr; r++)
        for (let c = 0; c < fc; c++) {
          const i = r * fc + c, l = r * fc + (c > 0 ? c - 1 : c), rr = r * fc + (c < fc - 1 ? c + 1 : c);
          for (let a = 0; a < k; a++) A[i * k + a] = 0.25 * (f[l * k + a] + f[rr * k + a]) + 0.5 * f[i * k + a];
        }
      for (let r = 0; r < fr; r++)
        for (let c = 0; c < fc; c++) {
          const i = r * fc + c, u = (r > 0 ? r - 1 : r) * fc + c, d = (r < fr - 1 ? r + 1 : r) * fc + c;
          for (let a = 0; a < k; a++) f[i * k + a] = 0.25 * (A[u * k + a] + A[d * k + a]) + 0.5 * A[i * k + a];
        }
    }
    if (unit)
      for (let i = 0; i < n; i++) {
        const x = f[i * 3], y = f[i * 3 + 1], z = f[i * 3 + 2];
        const l = Math.sqrt(x * x + y * y + z * z) || 1;
        f[i * 3] = x / l; f[i * 3 + 1] = y / l; f[i * 3 + 2] = z / l;
      }
  }

  /**
   * Signed curvature per vertex: how far the cloth a coarse cell away, along and across, stands
   * out of this vertex's tangent plane on the outer side. Positive in a trough, negative on a
   * crest. Smoothed, then dead-zoned: only a real fold, broad and deep enough to read as one, gets
   * the ruby trough or the crest lift; the jitter of a cloth at rest gets neither.
   */
  private curvature() {
    const fc = this.cx.fine, fr = this.cy.fine;
    const P = this.posAttr.array as Float32Array;
    const nr = this.nrmAttr.array as Float32Array;
    const cav = this.cavAttr.array as Float32Array;
    const S = SUB;
    for (let r = 0; r < fr; r++)
      for (let c = 0; c < fc; c++) {
        const i = r * fc + c;
        const px = P[i * 3], py = P[i * 3 + 1], pz = P[i * 3 + 2];
        const nx = nr[i * 3], ny = nr[i * 3 + 1], nz = nr[i * 3 + 2];
        let h = 0, dist = 0;
        for (let k = 0; k < 4; k++) {
          const rr = k === 0 ? Math.max(r - S, 0) : k === 1 ? Math.min(r + S, fr - 1) : r;
          const cc = k === 2 ? Math.max(c - S, 0) : k === 3 ? Math.min(c + S, fc - 1) : c;
          const j = (rr * fc + cc) * 3;
          const dx = P[j] - px, dy = P[j + 1] - py, dz = P[j + 2] - pz;
          h += dx * nx + dy * ny + dz * nz;
          dist += Math.sqrt(dx * dx + dy * dy + dz * dz);
        }
        cav[i] = dist > 1e-6 ? (h / dist) * SHADE.cavGain : 0;
      }
    this.smooth(cav, 1, SHADE.cavPasses);
    const dz = SHADE.cavDead, inv = 1 / (1 - dz);
    for (let i = 0; i < cav.length; i++) {
      const v = cav[i], a = (Math.abs(v) - dz) * inv;
      cav[i] = a <= 0 ? 0 : (v < 0 ? -1 : 1) * (a > 1 ? 1 : a);
    }
  }
}
