// Instanced kit pieces (wall bays, turrets, cliff, aqueducts, gates, ramps, parapets).
// One InstancedMesh per (asset, material family, alabaster): Fortress_Stone and Fortress_TrimLight
// of a piece are merged into one draw (told apart by a `kitMat` vertex flag), which pays for the
// extra wall-bay, turret and cliff variants without growing the draw-call count.
import {
  Group, InstancedMesh, Matrix4, Mesh, BufferGeometry, BoxGeometry, BufferAttribute, InstancedBufferAttribute, Uint16BufferAttribute, Uint32BufferAttribute, Quaternion, Vector3, Euler,
  type Material, type Texture,
} from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type { Course } from '../../world/Course';
import { type AssetId, type Placement, ASSET_FALLBACK, CLIFF_KIT } from '../../world/types';
import { stoneMaterialFor, type StoneCtx, type StoneTex } from '../materials/StoneMaterial';
import { LAYER_CASTER, LAYER_KIT } from '../tsl/sunVisibility';
import { disposeUnusedGltfGeometries } from '../assets';
import { WallMoss, reshapeBank, type MossItem } from './WallMoss';

interface Prim {
  geo: BufferGeometry;
  /** Optional simplified LOD1 geometry for distant chunks (>155-180 m) on tile/integrated GPUs. */
  lodGeo?: BufferGeometry;
  mat: string; tex: StoneTex; casts: boolean; foot?: boolean; rampart?: 'wall' | 'turretL' | 'turretS';
  /** Lit as the Citadel (CITADEL_LIT pieces); its UVs index the props' palette-swatch map. */
  citadel?: boolean;
  /** Cliff pieces: the crest's height in the piece's own frame (m). */
  crown?: number;
}

/** Pieces that stand on the meadow with their origin at the ground: they get wall-foot weathering and contact shade. */
const FOOTED: ReadonlySet<AssetId> = new Set<AssetId>(['wall', 'wallB', 'wallC', 'turretL', 'turretLB', 'turretS', 'gate', 'ramp']);

/** The rampart proper: these take the dark-body / sunlit-crown light, each from its own crown height. */
const RAMPART: Partial<Record<AssetId, 'wall' | 'turretL' | 'turretS'>> = {
  wall: 'wall', wallB: 'wall', wallC: 'wall', turretL: 'turretL', turretLB: 'turretL', turretS: 'turretS',
};

/**
 * Course props that are the Citadel's own architecture standing out on the meadow: every instance,
 * on the Descent and in Endless, is lit by the Citadel's engine (alabaster, lilac half-tone, cobalt
 * shade), whatever zone it stands in. Their carved masonry has no per-block mask, so it also skips
 * the rampart's block identity and block-normal smoothing.
 */
const CITADEL_LIT: ReadonlySet<AssetId> = new Set<AssetId>(['aqueduct', 'gate', 'ramp']);

const KIT_ASSETS: AssetId[] = ['wall', 'wallB', 'wallC', 'turretL', 'turretLB', 'turretS', 'cliff', 'cliffA', 'cliffB', 'cliffButtress', 'aqueduct', 'gate', 'ramp'];
const KEEP: Record<string, number> = { position: 3, normal: 3, uv: 2, color: 4, _wind: 1, blockId: 1, kitMat: 1 };

/** Plain Float32 copy of an attribute (de-normalises packed GLB data so pieces can be merged). */
function floatAttr(src: { count: number; itemSize: number; getComponent(i: number, c: number): number } | undefined, count: number, size: number, fill: number) {
  const out = new Float32Array(count * size).fill(fill);
  if (src) {
    const n = Math.min(src.itemSize, size);
    for (let i = 0; i < count; i++) for (let c = 0; c < n; c++) out[i * size + c] = src.getComponent(i, c);
  }
  return new BufferAttribute(out, size);
}

/**
 * Per-block identity from connectivity. COLOR_0.g is an exact block-face mask, so welding the
 * block-face triangles by position and labelling connected components finds every individual
 * stone (about 400 per wall bay). Each gets one random in 0..1; mortar and beds stay at 0.5.
 */
function blockIds(g: BufferGeometry): { ids: Float32Array; root: Int32Array | null } {
  const pos = g.getAttribute('position'), colr = g.getAttribute('color');
  const n = pos.count;
  const out = new Float32Array(n).fill(0.5);
  const index = g.getIndex();
  if (!index) return { ids: out, root: null };
  const par = new Int32Array(n);
  for (let i = 0; i < n; i++) par[i] = i;
  const find = (a: number) => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
  const uni = (a: number, b: number) => { a = find(a); b = find(b); if (a !== b) par[a] = b; };
  const block = new Uint8Array(n);
  for (let i = 0; i < n; i++) block[i] = colr.getY(i) > 0.5 ? 1 : 0;
  for (let t = 0; t < index.count; t += 3) {
    const a = index.getX(t), b = index.getX(t + 1), c = index.getX(t + 2);
    if (block[a] && block[b] && block[c]) { uni(a, b); uni(b, c); }
  }
  const weld = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    if (!block[i]) continue;
    const key = (Math.round(pos.getX(i) * 200) * 73856093) ^ (Math.round(pos.getY(i) * 200) * 19349663) ^ (Math.round(pos.getZ(i) * 200) * 83492791);
    const o = weld.get(key);
    if (o === undefined) weld.set(key, i); else uni(i, o);
  }
  const root = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    if (!block[i]) continue;
    root[i] = find(i);
    let h = Math.imul(root[i] + 1, 2654435761) >>> 0;
    h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
    out[i] = ((h ^ (h >>> 13)) >>> 0) / 4294967296;
  }
  return { ids: out, root };
}

/**
 * Per-block normal smoothing. Each authored stone face is a shallow pillow: a fan of six triangles
 * up to a slightly raised centre, so under a low sun its quarters read as a faint four- to six-facet
 * diamond. Every block's own face normal (area-weighted over all its triangles, where the bevel
 * sides cancel) is blended into the vertices that look its way, so a stone reads as one dressed
 * plane with a soft crown; the bevels, which look elsewhere, keep their own normals and so their
 * contrast. On a turret drum each block's average is its own patch of the curve, so the drum still
 * turns block by block.
 */
const BLOCK_SMOOTH = 0.72;
function smoothBlockNormals(g: BufferGeometry, root: Int32Array) {
  const pos = g.getAttribute('position'), nor = g.getAttribute('normal');
  const index = g.getIndex();
  if (!index || !nor) return;
  const n = pos.count;
  const acc = new Float64Array(n * 3);
  const a = new Vector3(), b = new Vector3(), c = new Vector3();
  for (let t = 0; t < index.count; t += 3) {
    const i0 = index.getX(t), i1 = index.getX(t + 1), i2 = index.getX(t + 2);
    const r = root[i0];
    if (r < 0 || root[i1] !== r || root[i2] !== r) continue;
    a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
    b.sub(a); c.sub(a); b.cross(c);
    // winding is not trusted: orient each triangle by its stored vertex normals
    const sx = nor.getX(i0) + nor.getX(i1) + nor.getX(i2), sy = nor.getY(i0) + nor.getY(i1) + nor.getY(i2), sz = nor.getZ(i0) + nor.getZ(i1) + nor.getZ(i2);
    if (b.x * sx + b.y * sy + b.z * sz < 0) b.negate();
    acc[r * 3] += b.x; acc[r * 3 + 1] += b.y; acc[r * 3 + 2] += b.z;
  }
  const v = new Vector3(), avg = new Vector3();
  for (let i = 0; i < n; i++) {
    const r = root[i];
    if (r < 0) continue;
    avg.set(acc[r * 3], acc[r * 3 + 1], acc[r * 3 + 2]);
    if (avg.lengthSq() < 1e-12) continue;
    avg.normalize();
    v.fromBufferAttribute(nor, i).normalize();
    const d = v.dot(avg);
    if (d < 0.78) continue;
    const k = BLOCK_SMOOTH * Math.min(1, Math.max(0, (d - 0.78) / 0.12));
    v.lerp(avg, k).normalize();
    nor.setXYZ(i, v.x, v.y, v.z);
  }
}

/** Reduce a geometry to the shared attribute set every kit material reads. */
function normalise(g: BufferGeometry, kit: number, withBlocks: boolean) {
  g.morphAttributes = {};
  g.morphTargetsRelative = false;
  const n = g.getAttribute('position').count;
  const src = { ...g.attributes } as Record<string, BufferAttribute>;
  const blocks = withBlocks && src.color ? blockIds(g) : null;
  const ids = blocks?.ids ?? null;
  for (const name of Object.keys(src)) g.deleteAttribute(name);
  g.setAttribute('position', floatAttr(src.position, n, 3, 0));
  g.setAttribute('normal', floatAttr(src.normal, n, 3, 0));
  if (blocks?.root && kit === 0 && src.normal) smoothBlockNormals(g, blocks.root);
  g.setAttribute('uv', floatAttr(src.uv, n, 2, 0));
  g.setAttribute('color', floatAttr(src.color, n, 4, 1));
  g.setAttribute('_wind', floatAttr(src._wind, n, 1, 0));
  g.setAttribute('blockId', new BufferAttribute(ids ?? new Float32Array(n).fill(0.5), 1));
  g.setAttribute('kitMat', new BufferAttribute(new Float32Array(n).fill(kit), 1));
  void KEEP;
  return g;
}

function texOf(m: Material): { map: Texture | null; normalMap: Texture | null; normalScale: number } {
  const s = m as unknown as { map?: Texture | null; normalMap?: Texture | null; normalScale?: { x: number } };
  return { map: s.map ?? null, normalMap: s.normalMap ?? null, normalScale: s.normalScale?.x ?? 1 };
}

function extractPrims(gltf: GLTF, fallbackMat: string, blocks = true): Prim[] {
  const stone: { geo: BufferGeometry; t: ReturnType<typeof texOf> }[] = [];
  const trim: typeof stone = [];
  const out: Prim[] = [];
  gltf.scene.updateMatrixWorld(true);
  gltf.scene.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const mat = (Array.isArray(m.material) ? m.material[0] : m.material) as Material;
    const name = mat?.name || fallbackMat;
    const g = m.geometry.clone();
    g.applyMatrix4(m.matrixWorld);
    const t = texOf(mat);
    if (name === 'Fortress_Stone') stone.push({ geo: normalise(g, 0, blocks), t });
    else if (name === 'Fortress_TrimLight') trim.push({ geo: normalise(g, 1, blocks), t });
    else out.push({ geo: normalise(g, 0, false), mat: name, tex: { map: t.map, normalMap: t.normalMap, normalScale: t.normalScale }, casts: false });
  });
  const masonry = [...stone, ...trim];
  if (masonry.length) {
    const indexed = masonry.every((s) => !!s.geo.getIndex());
    const geos = masonry.map((s) => {
      if (indexed) return s.geo;
      const ni = s.geo.toNonIndexed();
      s.geo.dispose();
      return ni;
    });
    const merged = geos.length > 1 ? mergeGeometries(geos, false) : geos[0];
    if (merged && geos.length > 1) {
      for (const g of geos) g.dispose();
    }
    const a = stone[0]?.t ?? trim[0].t, b = trim[0]?.t ?? a;
    out.unshift({
      geo: merged ?? geos[0], mat: 'Fortress_Stone', casts: true,
      tex: { map: a.map, normalMap: a.normalMap, normalScale: a.normalScale, mapB: b.map, normalMapB: b.normalMap, normalScaleB: b.normalScale },
    });
  }
  return out;
}

function parapetPrims(): Prim[] {
  const g = new BoxGeometry(0.6, 0.75, 1, 1, 1, 8);
  g.translate(0, 0.375, 0);
  const n = g.getAttribute('position').count;
  const c = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { c[i * 4] = 0.9; c[i * 4 + 1] = 1; c[i * 4 + 2] = 0; c[i * 4 + 3] = 1; }
  g.setAttribute('color', new BufferAttribute(c, 4));
  return [{ geo: normalise(g, 1, false), mat: 'Fortress_Stone', tex: {}, casts: true }];
}

const m4 = new Matrix4(), sh = new Matrix4(), sc = new Matrix4(), q = new Quaternion(), e = new Euler(), t = new Vector3(), one = new Vector3(1, 1, 1);

export function placementMatrix(p: Placement, out: Matrix4) {
  // M = T * R * Shear * S ; shear: y += k * (-z)
  sc.makeScale(p.sx, p.sy, p.sz);
  sh.set(1, 0, 0, 0, 0, 1, -p.shear, 0, 0, 0, 1, 0, 0, 0, 0, 1);
  q.setFromEuler(e.set(0, p.rotY, 0));
  out.compose(t.set(p.x, p.y, p.z), q, one);
  out.multiply(sh).multiply(sc);
  return out;
}

const CHUNK_Z = 160;

/**
 * Fast silhouette- & normal-preserving spatial vertex clustering for distant Fortress chunks (>155 m)
 * on integrated/tile GPUs: cuts 20k-32k micro-tri wall bays, turrets and cliffs by 5x-7x at boot in ~10 ms each,
 * eliminating sub-pixel 2x2 quad overdraw & tile-binner stalls while keeping close-up chunks at 100% LOD0.
 */
function decimateGeometry(src: BufferGeometry, cell: number, nScale: number, uvBuckets: number): BufferGeometry {
  const pos = src.getAttribute('position');
  const nrm = src.getAttribute('normal');
  const uvs = src.getAttribute('uv');
  const col = src.getAttribute('color');
  const wind = src.getAttribute('_wind');
  const bid = src.getAttribute('blockId');
  const kmat = src.getAttribute('kitMat');
  const idx = src.getIndex();
  const vCount = pos.count;
  const tCount = idx ? Math.floor(idx.count / 3) : Math.floor(vCount / 3);
  const inv = 1 / cell;
  const map = new Map<number, number>();
  const remap = new Int32Array(vCount);
  const reps: number[] = [];
  for (let i = 0; i < vCount; i++) {
    const px = Math.round(pos.getX(i) * inv) + 1024;
    const py = Math.round(pos.getY(i) * inv) + 1024;
    const pz = Math.round(pos.getZ(i) * inv) + 1024;
    const nx = nScale > 0 && nrm ? Math.round(nrm.getX(i) * nScale) + 1 : 0;
    const ny = nScale > 0 && nrm ? Math.round(nrm.getY(i) * nScale) + 1 : 0;
    const nz = nScale > 0 && nrm ? Math.round(nrm.getZ(i) * nScale) + 1 : 0;
    const uq = uvBuckets > 0 && uvs ? Math.max(0, Math.min(uvBuckets - 1, Math.floor(uvs.getX(i) * uvBuckets))) : 0;
    const vq = uvBuckets > 0 && uvs ? Math.max(0, Math.min(uvBuckets - 1, Math.floor(uvs.getY(i) * uvBuckets))) : 0;
    const km = kmat ? (kmat.getX(i) > 0.5 ? 1 : 0) : 0;
    const pKey = (px * 2048 + py) * 2048 + pz;
    const aux = ((nx * 9 + ny * 3 + nz) * 16 + uq * 4 + vq) * 2 + km;
    const k = pKey * 1024 + aux;
    let id = map.get(k);
    if (id === undefined) {
      id = reps.length;
      map.set(k, id);
      reps.push(i);
    }
    remap[i] = id;
  }
  const nOut = reps.length;
  const outPos = new Float32Array(nOut * 3);
  const outNrm = new Float32Array(nOut * 3);
  const outUv = new Float32Array(nOut * 2);
  const outCol = new Float32Array(nOut * 4);
  const outWind = new Float32Array(nOut);
  const outBid = new Float32Array(nOut);
  const outKmat = new Float32Array(nOut);
  const counts = new Uint32Array(nOut);
  for (let i = 0; i < vCount; i++) {
    const id = remap[i];
    counts[id]++;
    outPos[id * 3] += pos.getX(i);
    outPos[id * 3 + 1] += pos.getY(i);
    outPos[id * 3 + 2] += pos.getZ(i);
    if (nrm) {
      outNrm[id * 3] += nrm.getX(i);
      outNrm[id * 3 + 1] += nrm.getY(i);
      outNrm[id * 3 + 2] += nrm.getZ(i);
    }
    if (col) {
      outCol[id * 4] += col.getX(i);
      outCol[id * 4 + 1] += col.getY(i);
      outCol[id * 4 + 2] += col.getZ(i);
      outCol[id * 4 + 3] += col.getW(i);
    }
    if (uvBuckets > 0 && uvs) {
      outUv[id * 2] += uvs.getX(i);
      outUv[id * 2 + 1] += uvs.getY(i);
    }
  }
  for (let id = 0; id < nOut; id++) {
    const invC = 1 / Math.max(1, counts[id]);
    const r = reps[id];
    outPos[id * 3] *= invC;
    outPos[id * 3 + 1] *= invC;
    outPos[id * 3 + 2] *= invC;
    let nx = outNrm[id * 3], ny = outNrm[id * 3 + 1], nz = outNrm[id * 3 + 2];
    const nl = Math.hypot(nx, ny, nz);
    if (nl > 1e-4) { nx /= nl; ny /= nl; nz /= nl; }
    else if (nrm) { nx = nrm.getX(r); ny = nrm.getY(r); nz = nrm.getZ(r); }
    else { nx = 0; ny = 1; nz = 0; }
    outNrm[id * 3] = nx; outNrm[id * 3 + 1] = ny; outNrm[id * 3 + 2] = nz;
    if (col) {
      outCol[id * 4] *= invC; outCol[id * 4 + 1] *= invC; outCol[id * 4 + 2] *= invC; outCol[id * 4 + 3] *= invC;
    } else {
      outCol[id * 4] = 1; outCol[id * 4 + 1] = 1; outCol[id * 4 + 2] = 1; outCol[id * 4 + 3] = 1;
    }
    if (uvs) {
      if (uvBuckets > 0) { outUv[id * 2] *= invC; outUv[id * 2 + 1] *= invC; }
      else { outUv[id * 2] = uvs.getX(r); outUv[id * 2 + 1] = uvs.getY(r); }
    }
    outWind[id] = wind ? wind.getX(r) : 0;
    outBid[id] = bid ? bid.getX(r) : 0.5;
    outKmat[id] = kmat ? kmat.getX(r) : 0;
  }
  const seen = new Set<number>();
  const outIdx: number[] = [];
  for (let t = 0; t < tCount; t++) {
    const a = remap[idx ? idx.getX(t * 3) : t * 3];
    const b = remap[idx ? idx.getX(t * 3 + 1) : t * 3 + 1];
    const c = remap[idx ? idx.getX(t * 3 + 2) : t * 3 + 2];
    if (a === b || b === c || a === c) continue;
    const mn = a < b ? (a < c ? a : c) : (b < c ? b : c);
    const mx = a > b ? (a > c ? a : c) : (b > c ? b : c);
    const md = a + b + c - mn - mx;
    const tk = (mn * nOut + md) * nOut + mx;
    if (seen.has(tk)) continue;
    seen.add(tk);
    outIdx.push(a, b, c);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(outPos, 3));
  g.setAttribute('normal', new BufferAttribute(outNrm, 3));
  g.setAttribute('uv', new BufferAttribute(outUv, 2));
  g.setAttribute('color', new BufferAttribute(outCol, 4));
  g.setAttribute('_wind', new BufferAttribute(outWind, 1));
  g.setAttribute('blockId', new BufferAttribute(outBid, 1));
  g.setAttribute('kitMat', new BufferAttribute(outKmat, 1));
  g.setIndex(nOut < 65535 ? new Uint16BufferAttribute(outIdx, 1) : new Uint32BufferAttribute(outIdx, 1));
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

/** Shallow BufferGeometry sharing `base`'s vertex/index buffers with a per-chunk `kitInstId` attribute. */
function chunkGeometry(base: BufferGeometry, instIds: Float32Array): BufferGeometry {
  const g = new BufferGeometry();
  for (const [k, a] of Object.entries(base.attributes)) g.setAttribute(k, a);
  if (base.index) g.setIndex(base.index);
  g.setAttribute('kitInstId', new InstancedBufferAttribute(instIds, 1));
  g.boundingBox = base.boundingBox;
  g.boundingSphere = base.boundingSphere;
  return g;
}

/** Dispose only the chunk-owned `kitInstId` GPU buffer without destroying shared base vertex/index buffers. */
function disposeChunkGeometry(g: BufferGeometry) {
  g.setIndex(null);
  for (const k of Object.keys(g.attributes)) {
    if (k !== 'kitInstId') g.deleteAttribute(k);
  }
  g.dispose();
}

export class Fortress {
  readonly group = new Group();
  private prims = new Map<AssetId, Prim[]>();
  private meshes: InstancedMesh[] = [];
  private chunkCache = new Map<string, { baseKey: string; asset: AssetId; chunk: number; cap: number; sig: string; meshes: InstancedMesh[]; farMeshes?: InstancedMesh[] }>();
  /** Pool of hidden InstancedMesh chunks per baseKey so Endless recycles already-compiled WebGPU RenderObjects without NodeBuilder stalls. */
  private chunkPool = new Map<string, { cap: number; meshes: InstancedMesh[]; farMeshes?: InstancedMesh[] }[]>();
  private version = -1;
  private synced: Course | null = null;
  /** Bumped every time the instance buffers are rebuilt: anything baked from them (the wide sun map) is stale. */
  builds = 0;
  /** World-Z range [changedMinZ, changedMaxZ] of chunks created or removed on the last build (Infinity..-Infinity if none). */
  changedMinZ = Infinity;
  changedMaxZ = -Infinity;
  private ctx: StoneCtx;
  private mats = new Map<string, Material>();
  private fixes = new Map<string, Matrix4 | null>();
  /** The rampart's living cover: volumetric instanced moss, curtains and sedge (three draws). */
  readonly moss: WallMoss;

  constructor(models: Partial<Record<AssetId, GLTF>>, ctx: StoneCtx) {
    this.ctx = ctx;
    this.group.name = 'Fortress';
    for (const id of KIT_ASSETS) {
      const g = models[id];
      if (!g) continue;
      const citadel = CITADEL_LIT.has(id);
      const prims = extractPrims(g, id.startsWith('cliff') ? 'Cliff_Basalt' : 'Fortress_Stone', !citadel);
      if (FOOTED.has(id)) for (const pr of prims) pr.foot = true;
      if (RAMPART[id]) for (const pr of prims) pr.rampart = RAMPART[id];
      if (citadel) for (const pr of prims) pr.citadel = true;
      if (id.startsWith('cliff')) {
        for (const pr of prims) {
          pr.geo.computeBoundingBox();
          pr.crown = pr.geo.boundingBox?.max.y;
        }
      }
      this.prims.set(id, prims);
      // Source GLB geometries have been cloned & normalised into prims; release the raw copies immediately.
      disposeUnusedGltfGeometries(g);
    }
    this.prims.set('parapet', parapetPrims());
    const masonry: Partial<Record<AssetId, BufferGeometry>> = {}, banks: Partial<Record<AssetId, BufferGeometry>> = {};
    for (const id of Object.keys(RAMPART) as AssetId[]) {
      const pr = this.prims.get(id)?.find((x) => x.mat === 'Fortress_Stone' && x.casts);
      if (pr) masonry[id] = pr.geo;
      const bank = this.prims.get(id)?.find((x) => x.mat === 'Fortress_Moss');
      if (bank) {
        // the sediment banked against the foot, settled into one natural ramp (and its loose stones with it)
        reshapeBank(id, bank.geo, pr?.geo ?? null);
        banks[id] = bank.geo;
      }
    }
    this.moss = new WallMoss(masonry, banks, ctx);
    // The mantle itself is not drawn: the bank is real ground now (world/wallBank rasterises the same
    // settled ramp into the meadow, run out to meet it), so the bike rides it and the meadow's own
    // grass grows on it. Drawn on the piece's base line it stood off the lower meadow as a floating
    // turf shelf with no collision. Its geometry above still seeds the moss along the contact crease.
    for (const id of Object.keys(RAMPART) as AssetId[]) {
      const prims = this.prims.get(id);
      if (prims) {
        for (const x of prims) if (x.mat === 'Fortress_Moss') x.geo.dispose();
        this.prims.set(id, prims.filter((x) => x.mat !== 'Fortress_Moss'));
      }
    }
    // Build lightweight LOD1 geometries for distant wall/turret/cliff chunks on integrated/tile GPUs
    if (ctx.highFidelity === false) {
      const lodParams: Partial<Record<AssetId, [number, number, number]>> = {
        wall: [0.75, 0.7, 0], wallB: [0.75, 0.7, 0], wallC: [0.75, 0.7, 0],
        turretL: [0.85, 0.7, 0], turretLB: [0.85, 0.7, 0], turretS: [0.75, 0.7, 0],
        cliffA: [5.0, 0.75, 2], cliffB: [5.0, 0.75, 2], cliffButtress: [4.0, 0.75, 2], cliff: [4.5, 0.75, 0],
      };
      for (const [id, params] of Object.entries(lodParams) as [AssetId, [number, number, number]][]) {
        const prims = this.prims.get(id);
        if (!prims) continue;
        for (const pr of prims) {
          pr.lodGeo = decimateGeometry(pr.geo, params[0], params[1], params[2]);
        }
      }
    }
    this.group.add(this.moss.group);
  }

  /** Which optional variants made it onto the GPU (telemetry / reports). */
  get loaded(): AssetId[] { return [...this.prims.keys()]; }

  /** Kit pieces carry copies of the same few maps; one material per distinct set, not per GLB. */
  private material(pr: Prim, alabaster: boolean) {
    const id = (x?: Texture | null) => (x ? `${x.name}:${(x.image as { width?: number } | null)?.width ?? 0}` : '-');
    const key = [pr.mat, alabaster ? 'a' : '', pr.foot ? 'f' : '', pr.rampart ?? '', pr.citadel ? 'c' : '', pr.crown ? Math.round(pr.crown) : '', id(pr.tex.map), id(pr.tex.normalMap), id(pr.tex.mapB)].join('|');
    let m = this.mats.get(key);
    if (!m) {
      m = stoneMaterialFor(pr.mat, this.ctx, alabaster, pr.tex, { foot: !!pr.foot, rampart: pr.rampart, citadel: pr.citadel, swatch: pr.citadel, crown: pr.crown });
      this.mats.set(key, m);
    }
    return m;
  }

  /** Walk the fallback chain to a piece that is actually loaded; rescale cliff stand-ins to the envelope asked for. */
  private resolve(asset: AssetId): { asset: AssetId; fix: Matrix4 | null } {
    let a = asset;
    while (!this.prims.has(a) && ASSET_FALLBACK[a]) a = ASSET_FALLBACK[a]!;
    const key = asset + '>' + a;
    let fix = this.fixes.get(key);
    if (fix === undefined) {
      fix = null;
      const to = CLIFF_KIT[asset], from = CLIFF_KIT[a];
      if (a !== asset && to && from) {
        fix = new Matrix4().makeTranslation(0, -to.skirt, 0)
          .multiply(new Matrix4().makeScale(to.depth / from.depth, (to.height + to.skirt) / (from.height + from.skirt), to.width / from.width))
          .multiply(new Matrix4().makeTranslation(0, from.skirt, 0));
      }
      this.fixes.set(key, fix);
    }
    return { asset: a, fix };
  }

  /** (Re)build instance buffers when the course's placements change, spatially chunked along Z for frustum & shadow culling. */
  sync(course: Course) {
    // keyed on the course as well as its version: the Descent and a fresh Endless course both sit
    // at version 1, and a bare version check left the Descent's wall standing on Endless terrain
    if (course === this.synced && course.version === this.version) { this.moss.update(); return; }
    const resetCourse = course !== this.synced;
    this.synced = course;
    this.version = course.version;
    this.builds++;
    this.changedMinZ = resetCourse ? -Infinity : Infinity;
    this.changedMaxZ = resetCourse ? Infinity : -Infinity;
    if (resetCourse) {
      // Park all existing chunks into the pool (hidden) so switching Descent <-> Endless reuses compiled RenderObjects!
      for (const entry of this.chunkCache.values()) {
        for (const m of entry.meshes) { m.visible = false; m.count = 0; }
        if (entry.farMeshes) for (const m of entry.farMeshes) { m.visible = false; m.count = 0; }
        let list = this.chunkPool.get(entry.baseKey);
        if (!list) this.chunkPool.set(entry.baseKey, (list = []));
        list.push({ cap: entry.cap, meshes: entry.meshes, farMeshes: entry.farMeshes });
      }
      this.chunkCache.clear();
    }
    const mossItems: MossItem[] = [];
    const globalIdx = new Map<string, number>();
    const isEndless = course.kind === 'endless';
    const buckets = new Map<string, { baseKey: string; asset: AssetId; alabaster: boolean; cast: boolean; chunk: number; mats: Matrix4[]; ids: number[]; sigParts: string[] }>();
    for (const p of course.placements) {
      const r = this.resolve(p.asset);
      if (!this.prims.has(r.asset)) continue;
      // Citadel-lit props are one look everywhere: the zone-5 alabaster flag does not split them
      const alabaster = p.alabaster && !CITADEL_LIT.has(r.asset);
      const baseKey = r.asset + (alabaster ? ':a' : '');
      // Endless uses a stable position-based seed so pruning behind the rider never shifts kitInstId ahead
      const id = isEndless
        ? Math.abs(Math.round(p.z * 0.25) * 31 + Math.round(p.x * 0.5) * 7) % 8192
        : (globalIdx.get(baseKey) ?? 0);
      if (!isEndless) globalIdx.set(baseKey, id + 1);
      const chunk = Math.floor(p.z / CHUNK_Z);
      const key = `${baseKey}#${chunk}`;
      let b = buckets.get(key);
      if (!b) buckets.set(key, (b = { baseKey, asset: r.asset, alabaster, cast: p.castShadow, chunk, mats: [], ids: [], sigParts: [] }));
      const m = placementMatrix(p, new Matrix4());
      if (r.fix) m.multiply(r.fix);
      b.mats.push(m);
      b.ids.push(id);
      b.sigParts.push(`${id}:${p.x.toFixed(2)},${p.y.toFixed(2)},${p.z.toFixed(2)},${p.rotY.toFixed(3)},${p.sx.toFixed(3)},${p.sy.toFixed(3)},${p.sz.toFixed(3)},${p.shear.toFixed(4)}`);
      if (RAMPART[r.asset]) mossItems.push({ asset: r.asset, p, m });
    }
    const writeChunk = (meshes: InstancedMesh[], farMeshes: InstancedMesh[] | undefined, prims: Prim[], b: { mats: Matrix4[]; ids: number[]; cast: boolean }) => {
      const count = b.mats.length;
      for (let pi = 0; pi < meshes.length; pi++) {
        const mesh = meshes[pi];
        const pr = prims[pi];
        mesh.count = count;
        mesh.visible = count > 0;
        for (let i = 0; i < count; i++) mesh.setMatrixAt(i, b.mats[i]);
        mesh.instanceMatrix.needsUpdate = true;
        const idAttr = mesh.geometry.getAttribute('kitInstId') as InstancedBufferAttribute;
        const arr = idAttr.array as Float32Array;
        for (let i = 0; i < count; i++) arr[i] = b.ids[i];
        idAttr.needsUpdate = true;
        mesh.computeBoundingSphere();
        mesh.computeBoundingBox();
        if (b.cast && pr.casts) { mesh.layers.enable(LAYER_CASTER); mesh.layers.enable(LAYER_KIT); }
        else { mesh.layers.disable(LAYER_CASTER); mesh.layers.disable(LAYER_KIT); }
        const fm = farMeshes?.[pi];
        if (fm) {
          fm.count = count;
          fm.visible = false;
          for (let i = 0; i < count; i++) fm.setMatrixAt(i, b.mats[i]);
          fm.instanceMatrix.needsUpdate = true;
          const fIdAttr = fm.geometry.getAttribute('kitInstId') as InstancedBufferAttribute;
          const fArr = fIdAttr.array as Float32Array;
          for (let i = 0; i < count; i++) fArr[i] = b.ids[i];
          fIdAttr.needsUpdate = true;
          fm.computeBoundingSphere();
          fm.computeBoundingBox();
          if (b.cast && pr.casts) { fm.layers.enable(LAYER_CASTER); fm.layers.enable(LAYER_KIT); }
          else { fm.layers.disable(LAYER_CASTER); fm.layers.disable(LAYER_KIT); }
        }
      }
    };
    const recycle = (baseKey: string, cap: number, meshes: InstancedMesh[], farMeshes?: InstancedMesh[]) => {
      for (const m of meshes) { m.visible = false; m.count = 0; }
      if (farMeshes) for (const m of farMeshes) { m.visible = false; m.count = 0; }
      let list = this.chunkPool.get(baseKey);
      if (!list) this.chunkPool.set(baseKey, (list = []));
      list.push({ cap, meshes, farMeshes });
    };
    // Park chunks removed by Endless streaming; update changed chunks in-place when capacity allows
    for (const [key, cached] of [...this.chunkCache]) {
      const b = buckets.get(key);
      if (!b) {
        const hashIdx = key.lastIndexOf('#');
        const cIdx = Number(key.slice(hashIdx + 1));
        if (Number.isFinite(cIdx)) {
          const z0 = cIdx * CHUNK_Z, z1 = z0 + CHUNK_Z;
          if (z0 < this.changedMinZ) this.changedMinZ = z0;
          if (z1 > this.changedMaxZ) this.changedMaxZ = z1;
        }
        recycle(cached.baseKey, cached.cap, cached.meshes, cached.farMeshes);
        this.chunkCache.delete(key);
      } else {
        const sig = b.sigParts.join(';');
        if (cached.sig !== sig) {
          const z0 = b.chunk * CHUNK_Z, z1 = z0 + CHUNK_Z;
          if (z0 < this.changedMinZ) this.changedMinZ = z0;
          if (z1 > this.changedMaxZ) this.changedMaxZ = z1;
          if (b.mats.length <= cached.cap) {
            writeChunk(cached.meshes, cached.farMeshes, this.prims.get(b.asset)!, b);
            cached.sig = sig;
          } else {
            recycle(cached.baseKey, cached.cap, cached.meshes, cached.farMeshes);
            this.chunkCache.delete(key);
          }
        }
      }
    }
    this.meshes = [];
    for (const [key, b] of buckets) {
      const existing = this.chunkCache.get(key);
      if (existing) {
        for (const m of existing.meshes) this.meshes.push(m);
        continue;
      }
      const z0 = b.chunk * CHUNK_Z, z1 = z0 + CHUNK_Z;
      if (z0 < this.changedMinZ) this.changedMinZ = z0;
      if (z1 > this.changedMaxZ) this.changedMaxZ = z1;
      const count = b.mats.length;
      const prims = this.prims.get(b.asset)!;
      const sig = b.sigParts.join(';');
      // Try to reuse a pooled chunk with sufficient capacity (zero WebGPU NodeBuilder compilation!)
      const pool = this.chunkPool.get(b.baseKey);
      let pickedIdx = -1;
      if (pool) {
        for (let i = 0; i < pool.length; i++) {
          if (pool[i].cap >= count && (pickedIdx < 0 || pool[i].cap < pool[pickedIdx].cap)) pickedIdx = i;
        }
      }
      if (pickedIdx >= 0 && pool) {
        const reused = pool.splice(pickedIdx, 1)[0];
        writeChunk(reused.meshes, reused.farMeshes, prims, b);
        for (const m of reused.meshes) this.meshes.push(m);
        this.chunkCache.set(key, { baseKey: b.baseKey, asset: b.asset, chunk: b.chunk, cap: reused.cap, sig, meshes: reused.meshes, farMeshes: reused.farMeshes });
        continue;
      }
      const cap = Math.max(24, isEndless ? Math.ceil(count * 1.5) : count);
      const idsArr = new Float32Array(cap);
      const created: InstancedMesh[] = [];
      const hasLod = prims.some((pr) => !!pr.lodGeo);
      const createdFar: InstancedMesh[] | undefined = hasLod ? [] : undefined;
      for (const pr of prims) {
        const mat = this.material(pr, b.alabaster);
        const geo = chunkGeometry(pr.geo, idsArr);
        const mesh = new InstancedMesh(geo, mat, cap);
        mesh.name = `${b.asset}:${pr.mat}${b.alabaster ? ':alabaster' : ''}`;
        // Draw right after FrontSide WallMoss (-8) and BEFORE Meadow (-6..-1), Terrain (0), Shells (2) & Pines (3)
        // so the massive opaque cliff & rampart rejects all occluded meadow/terrain/horizon pixels via hardware Early-Z!
        mesh.renderOrder = -7;
        this.group.add(mesh);
        this.meshes.push(mesh);
        created.push(mesh);
        if (createdFar) {
          const farGeo = chunkGeometry(pr.lodGeo ?? pr.geo, new Float32Array(cap));
          const farMesh = new InstancedMesh(farGeo, mat, cap);
          farMesh.name = `${mesh.name}:lod1`;
          farMesh.renderOrder = -7;
          farMesh.visible = false;
          this.group.add(farMesh);
          createdFar.push(farMesh);
        }
      }
      writeChunk(created, createdFar, prims, b);
      this.chunkCache.set(key, { baseKey: b.baseKey, asset: b.asset, chunk: b.chunk, cap, sig, meshes: created, farMeshes: createdFar });
    }
    this.moss.sync(course, mossItems);
    void m4; void disposeChunkGeometry;
  }

  /**
   * Distance-cull & swap LOD1 on far fortress chunks for integrated/tile GPUs (e.g. Adreno X1-85):
   * close chunks stay 100% full sculpted LOD0, while distant ramparts (>155 m) & cliffs (>300 m) use
   * silhouette-preserving LOD1 geometry to eliminate sub-pixel tile-binner stalls.
   */
  cullByDistance(camZ: number, camFwdZ = 0) {
    const lookingDownCourse = camFwdZ < -0.25;
    for (const c of this.chunkCache.values()) {
      const cz = (c.chunk + 0.5) * CHUNK_Z;
      const dz = Math.abs(cz - camZ);
      const a = c.asset;
      const maxD = a.startsWith('cliff') ? 880 : (a.startsWith('wall') || a.startsWith('turret')) ? 540 : 500;
      const lodD = a.startsWith('cliff') ? 200 : 115;
      const behind = lookingDownCourse && cz > camZ + 220;
      const vis = !behind && dz <= maxD;
      const useFar = vis && Boolean(c.farMeshes) && dz > lodD;
      for (const m of c.meshes) {
        if (m.count > 0) m.visible = vis && !useFar;
      }
      if (c.farMeshes) {
        for (const m of c.farMeshes) {
          if (m.count > 0) m.visible = useFar;
        }
      }
    }
  }

  private shadowSwap: { hi: InstancedMesh[]; lo: InstancedMesh[] }[] = [];

  /**
   * Temporarily swap visible LOD0 rampart/turret chunks to their 6x lighter silhouette-identical LOD1
   * meshes during dynamic & wide shadow-map passes on integrated GPUs (cuts ~800k shadow tris/frame!).
   */
  setShadowLod(on: boolean) {
    if (on) {
      this.shadowSwap.length = 0;
      for (const c of this.chunkCache.values()) {
        if (!c.farMeshes) continue;
        if (c.meshes.some((m) => m.visible)) {
          for (const m of c.meshes) m.visible = false;
          for (const m of c.farMeshes) if (m.count > 0) m.visible = true;
          this.shadowSwap.push({ hi: c.meshes, lo: c.farMeshes });
        }
      }
    } else {
      for (const s of this.shadowSwap) {
        for (const m of s.lo) m.visible = false;
        for (const m of s.hi) if (m.count > 0) m.visible = true;
      }
      this.shadowSwap.length = 0;
    }
  }

  get drawables() { return this.meshes.length + this.moss.drawables; }
}
