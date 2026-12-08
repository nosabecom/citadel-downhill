// Terrain surface: camera-snapped frustum-culled tiled grids displaced on the GPU from the world
// height array. The near grid matches the sim's triangulation exactly. Carries the look alone beyond 180 m.
import { BufferGeometry, Float32BufferAttribute, Uint32BufferAttribute, Mesh, MeshBasicNodeMaterial, Group, Sphere, Vector3, Vector4 } from 'three/webgpu';
import {
  Fn, uniform, positionLocal, positionWorld, cameraPosition, vec2, vec3, vec4, float, normalize, varying, mix, max, abs, smoothstep, If,
  mrt, saturate, dot, select, length, floor, step, exp, sin, fwidth,
} from 'three/tsl';
import { MEADOW, CITADEL, SHADOW, SUN_DIR, EMBANK } from '../../config/look';
import { col } from '../tsl/palette';
import type { TerrainGPU } from '../tsl/terrainSample';
import { type SunMap, sunDirNode } from '../tsl/sunVisibility';
import {
  fieldShadow, meadowTone, groundDiffuse, canopyColor, fieldLight, bladeCover, WIND_DIR, riderContact, clumpAt, clumpFromWarp, clumpWarpRaw,
  domeLight, windBand, flowerDrift, grazeOf, farGold, palePatch, driftPatch, driftPatchFromCache, driftColor, skim, farStroke, farMass,
  farMassFactorFromRaw, farBloom, farBloomFromBase, swardGrain, swardGrainFromParts, meadowFrame,
} from '../tsl/wind';
import { applyWorldAerial, hazeTransmit, hazeColor, endlessVeil } from '../tsl/aerial';
import { skyColorClamped, farMeadowColor } from '../tsl/skyColor';
import { stepAA } from '../tsl/ramp';
import { vnoise2 } from '../tsl/noise';
import { WALL_X } from '../../world/types';
import { tweak } from '../../debug/tweak';
import { TRAIL_SIZE, type TrailMap } from './TrailMap';
import type { MeadowCache } from './MeadowCache';
import { sceneMrtFlags } from '../post/Pipeline';

/* eslint-disable @typescript-eslint/no-explicit-any */
type N = any;

interface TerrainTileSpec {
  indices: Uint32Array;
  lcx: number;
  lcz: number;
  halfW: number;
}

function buildTiledGrid(cells: number, spacing: number, inner: number, tilesPerAxis: number) {
  const n = cells + 1;
  const pos = new Float32Array(n * n * 3);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const k = (j * n + i) * 3;
      pos[k] = (i - cells / 2) * spacing;
      pos[k + 1] = 0;
      pos[k + 2] = (cells / 2 - j) * spacing; // row j runs toward -Z
    }
  }
  // Skip cells strictly inside the inner LOD's hole (with 3-cell snap slack so seams never crack)
  const holeCut = inner > 0 ? inner - spacing * 3 : -1;
  const perTile = cells / tilesPerAxis;
  const tiles: TerrainTileSpec[] = [];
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
          if (holeCut > 0 && Math.max(Math.abs(cx), Math.abs(cz)) < holeCut) continue;
          const a = j * n + i, b = a + 1, c = a + n, d = c + 1;
          // split along (c,r)->(c+1,r+1) to match Heightfield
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
        tiles.push({ indices: new Uint32Array(idx), lcx, lcz, halfW });
      }
    }
  }
  return { pos, tiles };
}

export interface GroundShading {
  terrain: TerrainGPU;
  dyn: SunMap;
  trail: TrailMap;
  cache?: MeadowCache;
}

/**
 * Shared sunVis for ground-level things: dynamic map near, baked ceiling everywhere. The meadow
 * takes the fixed bilinear kernel: grass shadows are a clean velvet edge, never a stipple.
 */
/** GPU mirror of Course.wallX(z) = WALL_X + a1*sin(z*k1+ph1) + a2*sin(z*k2+ph2) (0 on Descent). */
export const wallCurveUniforms = {
  u0: uniform(new Vector4(0, 0, 0, 0)), // (a1, k1, ph1, a2)
  u1: uniform(new Vector4(0, 0, 0, 0)), // (k2, ph2, 0, 0)
};

export const wallXNode = (z: N): N => {
  const u0 = wallCurveUniforms.u0, u1 = wallCurveUniforms.u1;
  return float(WALL_X)
    .add(u0.x.mul(sin(z.mul(u0.y).add(u0.z))))
    .add(u0.w.mul(sin(z.mul(u1.x).add(u1.y))));
};

export const groundVis = (sh: GroundShading, p: N, heightAbove: N, taps: number = SHADOW.groundTaps) => {
  const ceil = sh.terrain.ceilingAt(p.xz);
  const ceilVis = smoothstep(ceil.sub(0.09), ceil.add(0.09), heightAbove);
  const d = p.xz.sub(sh.dyn.center.xz);
  const far = smoothstep(sh.dyn.halfWidth * 0.62, sh.dyn.halfWidth * 0.74, max(abs(d.x), abs(d.y)));
  const vis = ceilVis.toVar();
  If(far.lessThan(0.999).and(ceilVis.greaterThan(0.001)), () => {
    const dynVis = sh.dyn.visibilitySmooth(p, taps);
    vis.assign(mix(dynVis.mul(ceilVis), ceilVis, far));
  });
  const wx = wallXNode(p.z);
  If(p.x.greaterThan(wx.add(8)), () => {
    const shade = spurShade(p.xz, wx).mul(mix(float(EMBANK.openHill), float(1), wallStands(sh, p.z, wx)));
    vis.assign(vis.mul(float(1).sub(shade)));
  });
  return vis;
};

/** 1 where the retaining wall stands at this z (the sun ceiling is several metres tall at its face), 0 on the open hill. */
export const wallStands = (sh: GroundShading, z: N, wx: N = wallXNode(z)): N => smoothstep(4, 9, sh.terrain.ceilingAt(vec2(wx.sub(0.6), z)));

const SHADE_FROM = tweak('embankEdge', EMBANK.shadeFrom);
export const spurShade = (xz: N, wx: N = wallXNode(xz.y)): N => {
  const d = xz.x.sub(wx);
  // shadows run down-sun: constant along (z - x * sunZ / sunX)
  const along = xz.y.sub(xz.x.mul(SUN_DIR[2] / SUN_DIR[0]));
  const sky = vnoise2(vec2(along.div(23), 0.5).add(vec2(8.3, 2.1)));
  // a spur is a peak of this noise: the higher the peak, the longer its shadow
  const spur = smoothstep(0.55, 0.78, vnoise2(vec2(along.div(11), 3.7)));
  const edge = float(SHADE_FROM).add(sky.sub(0.5).mul(EMBANK.wander)).sub(spur.mul(EMBANK.tongue));
  return smoothstep(edge.sub(EMBANK.feather), edge.add(EMBANK.feather), d).mul(0.97);
};

export const groundContact = (sh: GroundShading, xz: N): N => {
  const wall = float(0).toVar();
  const wx = wallXNode(xz.y);
  // exp(-10 / 1.25) = 0.00033: skip wallStands (ceilingAt texture fetch) + exp() on ~90% of the meadow
  If(xz.x.greaterThan(wx.sub(10)), () => {
    wall.assign(exp(max(wx.sub(xz.x), 0).negate().div(1.25)).mul(wallStands(sh, xz.y, wx)).mul(MEADOW.contactWall));
  });
  return float(1).sub(max(wall, riderContact(xz)));
};


interface TerrainLod {
  spacing: number;
  offset: ReturnType<typeof uniform>;
  mat: MeshBasicNodeMaterial;
  tiles: { mesh: Mesh; geo: BufferGeometry; lcx: number; lcz: number; halfW: number }[];
}

export class Terrain {
  readonly group = new Group();
  private lods: TerrainLod[] = [];

  constructor(sh: GroundShading, highFidelity = true) {
    const specs = highFidelity
      ? [
          { cells: 224, spacing: 1, inner: 0, grid: 4 },
          { cells: 192, spacing: 4, inner: 224 / 2 - 2, grid: 4 },
          { cells: 192, spacing: 16, inner: (192 * 4) / 2 - 8, grid: 2 },
          { cells: 160, spacing: 64, inner: (192 * 16) / 2 - 32, grid: 2 },
        ]
      : [
          { cells: 160, spacing: 1, inner: 0, grid: 4 },
          { cells: 128, spacing: 4, inner: 160 / 2 - 2, grid: 4 },
          { cells: 128, spacing: 16, inner: (128 * 4) / 2 - 8, grid: 2 },
          { cells: 112, spacing: 64, inner: (128 * 16) / 2 - 32, grid: 2 },
        ];
    let prevOffset: N = null;
    for (const s of specs) {
      const offset = uniform(new Vector3());
      const built = buildTiledGrid(s.cells, s.spacing, s.inner, s.grid);
      const sharedPos = new Float32BufferAttribute(built.pos, 3);
      const mat = this.makeMaterial(sh, offset, s.inner, prevOffset, s.spacing, highFidelity);
      const tiles: TerrainLod['tiles'] = [];
      for (let i = 0; i < built.tiles.length; i++) {
        const t = built.tiles[i];
        const geo = new BufferGeometry();
        geo.setAttribute('position', sharedPos);
        geo.setIndex(new Uint32BufferAttribute(t.indices, 1));
        geo.boundingSphere = new Sphere(new Vector3(t.lcx, 0, t.lcz), t.halfW * 1.5 + 300);
        const mesh = new Mesh(geo, mat);
        mesh.frustumCulled = true;
        mesh.name = `terrain-lod${s.spacing}-t${i}`;
        this.group.add(mesh);
        tiles.push({ mesh, geo, lcx: t.lcx, lcz: t.lcz, halfW: t.halfW });
      }
      this.lods.push({ spacing: s.spacing, offset, mat, tiles });
      prevOffset = offset;
    }
  }

  private makeMaterial(sh: GroundShading, offset: N, inner: number, innerOffset: N, spacing: number, highFidelity: boolean) {
    const m = new MeshBasicNodeMaterial();
    const T = sh.terrain;
    const cache = inner < 300 ? sh.cache : undefined;
    let wxz: N = positionLocal.xz.add(offset.xz);
    if (spacing > 1) {
      // The retaining wall is a 12.7 m step that lives inside the wall body. A coarse grid cannot
      // hold a step: it smears it into a ramp that pokes out of the wall base as dark triangles.
      // Pull grid columns spanning the step onto the meadow side of the wall face instead.
      const z = wxz.y;
      const wx = wallXNode(z);
      const curved = abs(wallCurveUniforms.u0.x).add(abs(wallCurveUniforms.u0.w)).greaterThan(0.01);
      const stepCenter = select(curved, wx.add(3.2), wx.add(1.0));
      const lift = T.heightAt(vec2(stepCenter.add(1.2), z)).sub(T.heightAt(vec2(wx.sub(0.5), z)));
      const inStep = wxz.x.greaterThan(wx.sub(0.5)).and(wxz.x.lessThan(stepCenter.add(spacing * 0.5 + 0.5))).and(lift.greaterThan(6));
      wxz = vec2(select(inStep, wx.sub(0.02), wxz.x), z);
    }
    let h: N = T.heightAt(wxz);
    if (inner > 0) {
      // Tuck overlap skirt smoothly underneath the finer inner LOD instead of fragment Discard():
      // zero cracks, zero z-fighting, and keeps hardware Early-Z (LRZ) active on Adreno/tile GPUs!
      const dIn = wxz.sub(innerOffset.xz);
      const edgeD = max(abs(dIn.x), abs(dIn.y));
      const skirt = smoothstep(float(inner), float(inner - spacing), edgeD);
      h = h.sub(skirt.mul(spacing * 0.35 + 0.45));
    }
    m.positionNode = vec3(wxz.x, h, wxz.y);
    const Nt: N = varying(T.normalAt(wxz), 'vTerrainN');
    const mapV: N = varying(T.mapAt(wxz), 'vCourseMap');
    const groundTaps = highFidelity ? SHADOW.groundTaps : 1;
    m.colorNode = Fn(() => {
      const p = positionWorld;
      const N = normalize(Nt);
      const toCam = cameraPosition.sub(p);
      const dist = length(toCam);
      const V = toCam.div(max(dist, 0.001));
      const vis = groundVis(sh, p, float(0.15), groundTaps);
      const tone = meadowTone(p.xz);
      // Under the shell canopy this surface is its floor: forest-emerald dark, all but hidden.
      // Past the shells it is the canopy itself, as paint, lit by the same stands and swells.
      const cover = bladeCover(p.xz);
      const farK = smoothstep(60, 240, dist);
      // the painted canopy keeps the sward's grain: wind-combed strokes of tip light, and the dark
      // between stands at the same 1 m and 3 m scales the blades clump at. Each scale fades out
      // before it would drop under a pixel.
      const airK = float(1).sub(smoothstep(MEADOW.paintFade[0], MEADOW.paintFade[1], dist));
      const inCache = cache ? cache.inRange(p.xz).toVar() : float(0).greaterThan(1);
      const cacheC = vec4(0).toVar();
      const rawWarp = vec2(0).toVar();
      if (cache) {
        If(inCache, () => {
          const cC = cache.sampleC(p.xz);
          cacheC.assign(cC);
          rawWarp.assign(cC.zw);
        }).Else(() => {
          rawWarp.assign(clumpWarpRaw(p.xz));
        });
      }
      // Keep clumpFromWarp in outer uniform control flow (clumpTexture uses implicit-LOD filtering)
      const clump = cache ? clumpFromWarp(p.xz, rawWarp) : clumpAt(p.xz);
      const paint = canopyColor(tone, V, N, farK).mul(domeLight(clump, airK.mul(0.9))).toVar();
      If(airK.greaterThan(0.001), () => {
        paint.assign(paint.add(col(MEADOW.gust).mul(MEADOW.gustGain).mul(windBand(p.xz)).mul(max(grazeOf(V, N), farK.mul(0.6))).mul(airK)));
      });
      const openCov = float(1).sub(cover);
      if (inner < 240) {
        If(openCov.greaterThan(0.02).and(dist.lessThan(220)), () => {
          const along = dot(p.xz, WIND_DIR), across = dot(p.xz, vec2(WIND_DIR.y.negate(), WIND_DIR.x));
          const warp = vnoise2(p.xz.div(9).add(vec2(2.2, 5.1))).sub(0.5).mul(6);
          const comb = vnoise2(vec2(across.add(warp).mul(2.9), along.mul(0.75))).mul(0.6).add(vnoise2(vec2(across.mul(0.9), along.mul(0.28)).add(31.7)).mul(0.4)).sub(0.5);
          const fineK = float(1).sub(smoothstep(90, 220, dist));
          paint.assign(paint.mul(float(1).add(saturate(comb.mul(2.2)).mul(0.12).mul(fineK)).sub(saturate(comb.mul(-2.2)).mul(0.1).mul(fineK))));
        });
      }
      If(openCov.greaterThan(0.001), () => {
        const gVal = float(0).toVar();
        if (cache) {
          If(inCache, () => {
            gVal.assign(swardGrainFromParts(cacheC.x, cacheC.y, dist.mul(meadowFrame.pxAngle)));
          }).Else(() => {
            gVal.assign(swardGrain(p.xz, dist.mul(meadowFrame.pxAngle)));
          });
        } else {
          gVal.assign(swardGrain(p.xz, dist.mul(meadowFrame.pxAngle)));
        }
        paint.assign(paint.mul(float(1).add(gVal.mul(MEADOW.grainAmt).mul(openCov))));
      });
      const fl = fieldLight(N, p.xz);
      const sk = skim(abs(dot(V, N)));
      const c = farGold(mix(paint, groundDiffuse(tone), cover.mul(0.92)).mul(fl), dist, sk).toVar();
      const cacheA = vec4(0).toVar();
      const cacheB = vec4(0).toVar();
      const needAB = openCov.greaterThan(0.001).or(dist.greaterThan(40));
      if (cache) {
        If(inCache.and(needAB), () => {
          cacheA.assign(cache.sampleA(p.xz));
          cacheB.assign(cache.sampleB(p.xz));
        });
      }
      If(dist.greaterThan(MEADOW.farMassAt[0]), () => {
        if (cache) {
          If(inCache, () => {
            c.assign(c.mul(mix(vec3(1, 1, 1), vec3(...MEADOW.farMassTint), farMassFactorFromRaw(cacheA.w, dist))));
          }).Else(() => {
            c.assign(c.mul(farMass(p.xz, dist)));
          });
        } else {
          c.assign(c.mul(farMass(p.xz, dist)));
        }
      });
      const driftRaw = float(0).toVar();
      const needDrift = cache
        ? dist.greaterThan(40).or(openCov.greaterThan(0.001).and(inCache.not()))
        : openCov.greaterThan(0.001).or(dist.greaterThan(40));
      If(needDrift, () => {
        driftRaw.assign(flowerDrift(p.xz));
      });
      If(openCov.greaterThan(0.001), () => {
        if (cache) {
          If(inCache, () => {
            If(airK.greaterThan(0.001), () => {
              c.assign(mix(c, col(MEADOW.farStroke).mul(fl), cacheB.x.mul(airK).mul(openCov).mul(MEADOW.farStrokeAmt)));
            });
            If(dist.greaterThan(MEADOW.farBloomAt[0]), () => {
              c.assign(mix(c, col(MEADOW.farBloom).mul(fl), farBloomFromBase(cacheB.y, dist).mul(openCov).mul(MEADOW.farBloomAmt)));
            });
            If(airK.greaterThan(0.001), () => {
              c.assign(mix(c, col(MEADOW.patch).mul(fl), cacheB.z.mul(airK).mul(openCov).mul(MEADOW.patchAmt)));
            });
          }).Else(() => {
            If(airK.greaterThan(0.001), () => {
              c.assign(mix(c, col(MEADOW.farStroke).mul(fl), farStroke(p.xz).mul(airK).mul(openCov).mul(MEADOW.farStrokeAmt)));
            });
            If(dist.greaterThan(MEADOW.farBloomAt[0]), () => {
              c.assign(mix(c, col(MEADOW.farBloom).mul(fl), farBloom(p.xz, driftRaw, dist).mul(openCov).mul(MEADOW.farBloomAmt)));
            });
            If(airK.greaterThan(0.001), () => {
              const pp = palePatch(p.xz, driftRaw).mul(airK).mul(openCov);
              c.assign(mix(c, col(MEADOW.patch).mul(fl), pp.mul(MEADOW.patchAmt)));
            });
          });
        } else {
          If(airK.greaterThan(0.001), () => {
            c.assign(mix(c, col(MEADOW.farStroke).mul(fl), farStroke(p.xz).mul(airK).mul(openCov).mul(MEADOW.farStrokeAmt)));
          });
          If(dist.greaterThan(MEADOW.farBloomAt[0]), () => {
            c.assign(mix(c, col(MEADOW.farBloom).mul(fl), farBloom(p.xz, driftRaw, dist).mul(openCov).mul(MEADOW.farBloomAmt)));
          });
          If(airK.greaterThan(0.001), () => {
            const pp = palePatch(p.xz, driftRaw).mul(airK).mul(openCov);
            c.assign(mix(c, col(MEADOW.patch).mul(fl), pp.mul(MEADOW.patchAmt)));
          });
        }
      });
      // tyre furrow and landing disc: only sampled inside the 64 m trail window (LOD 0 only)
      if (inner < TRAIL_SIZE) {
        const td = p.xz.sub(sh.trail.u.center);
        If(max(abs(td.x), abs(td.y)).lessThan(TRAIL_SIZE * 0.5 - 1.0), () => {
          const tr = sh.trail.sample(p.xz);
          c.assign(mix(c, col(MEADOW.trail), saturate(tr.trench.mul(0.96).add(tr.landed.mul(0.45)))));
        });
      }
      const ndl = dot(N, sunDirNode);
      const grassCol = mix(fieldShadow(float(0.25)), c, vis).mul(groundContact(sh, p.xz)).toVar();
      // distant wildflower drifts: a soft cream bloom over the tips where the heads are too small to draw
      If(dist.greaterThan(40).and(vis.greaterThan(0.001)), () => {
        const drift = driftRaw.mul(smoothstep(40, 90, dist)).mul(airK.mul(0.7).add(0.3)).mul(mapV.x);
        const dpv = vec2(0, 0).toVar();
        if (cache) {
          If(inCache, () => {
            dpv.assign(driftPatchFromCache(cacheA.x, cacheA.y, drift, dist, sk).patch);
          }).Else(() => {
            dpv.assign(driftPatch(p.xz, drift, dist, sk));
          });
        } else {
          dpv.assign(driftPatch(p.xz, drift, dist, sk));
        }
        grassCol.assign(mix(grassCol, driftColor(dist, sk, dpv.y).mul(fl), dpv.x.mul(vis)));
      });
      // aerial: the far meadow pales into its own distance colour, the causeway into the sky;
      // in Endless, everything past ~250..565 m dissolves smoothly into sunlit horizon mist
      const viewDir = V.negate();
      const veil = endlessVeil(p);
      const grassBase = mix(farMeadowColor(viewDir), grassCol, hazeTransmit(p));
      const outCol: N = mix(grassBase, hazeColor(viewDir), veil).toVar();
      // stone causeway: only evaluate skyColorClamped + applyWorldAerial on the ~2% of terrain carrying stone
      const stone = mapV.w;
      const ndlW = max(fwidth(ndl), 1e-4);
      If(stone.greaterThan(0.001), () => {
        const stoneLit = smoothstep(float(0.3).sub(ndlW), float(0.3).add(ndlW), ndl).mul(vis);
        const stoneHalf = smoothstep(float(0.02).sub(ndlW), float(0.02).add(ndlW), ndl).mul(vis);
        const sky = skyColorClamped(viewDir, 2, 35);
        const stoneShade = mix(col(CITADEL.shadowCore), sky, 0.6);
        const stoneCol = mix(mix(stoneShade, col(CITADEL.limestoneHalf), stoneHalf.mul(0.4)), col(MEADOW.pathStone), stoneLit);
        const stoneFar = applyWorldAerial(stoneCol, p, float(1).sub(vis).mul(0.6));
        outCol.assign(mix(outCol, stoneFar, stone));
      });
      void stepAA;
      return outCol;
    })();
    if (sceneMrtFlags(highFidelity ? 4 : 1).useMrt) {
      m.mrtNode = mrt({ gbuf: vec4(positionWorld.sub(cameraPosition), 1) });
    }
    return m;
  }

  update(cam: Vector3, heightAt?: (x: number, z: number) => number) {
    for (const l of this.lods) {
      const s = l.spacing * 2;
      const ox = Math.round(cam.x / s) * s;
      const oz = Math.round(cam.z / s) * s;
      (l.offset.value as Vector3).set(ox, 0, oz);
      const sampleHf = heightAt && l.spacing <= 4;
      for (const t of l.tiles) {
        const wx = ox + t.lcx;
        const wz = oz + t.lcz;
        const hw = t.halfW;
        const bs = t.geo.boundingSphere!;
        if (sampleHf) {
          let yMin = Infinity, yMax = -Infinity;
          for (let sj = -1; sj <= 1; sj++) {
            for (let si = -1; si <= 1; si++) {
              const y = heightAt(wx + si * hw, wz + sj * hw);
              if (y < yMin) yMin = y;
              if (y > yMax) yMax = y;
            }
          }
          const cy = (yMin + yMax) * 0.5;
          const hy = (yMax - yMin) * 0.5 + 28;
          bs.center.set(wx, cy, wz);
          bs.radius = Math.hypot(hw + l.spacing * 2, hy, hw + l.spacing * 2);
        } else {
          bs.center.set(wx, cam.y - 100, wz);
          bs.radius = Math.hypot(hw + l.spacing * 2, 1000, hw + l.spacing * 2);
        }
      }
    }
  }

  dispose() {
    for (const l of this.lods) {
      for (let i = 0; i < l.tiles.length; i++) {
        const g = l.tiles[i].geo;
        if (i > 0) g.deleteAttribute('position');
        g.dispose();
      }
      l.mat.dispose();
    }
  }
}

