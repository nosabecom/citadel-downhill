// GLB loading with graceful fallbacks. Assets may be rebuilt in place by the asset pipeline,
// so nothing here assumes a primitive count: materials are bound by SPEC name at load time.
// Optional upgrade variants (extra wall bays, a second large turret, the planar-fractured cliff
// kit) are probed and used when present; when they are absent the base pieces stand in silently.
import { GLTFLoader, type GLTF, type GLTFLoaderPlugin, type GLTFParser } from 'three/addons/loaders/GLTFLoader.js';
import { LinearFilter, LinearMipmapLinearFilter, type Texture } from 'three/webgpu';
import type { AssetId } from '../world/types';

const DIR = 'assets/models/';

/** Rampart pieces whose Fortress_Moss primitive is geometry-only (sampled by WallMoss, never rendered). */
const SKIP_MOSS_TEX = new Set(['wall', 'wallB', 'wallC', 'turretL', 'turretLB', 'turretS']);

/** Fast 64-bit content hash (dual FNV-1a) of a byte slice for cross-GLB texture deduplication. */
function hashBytes(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  // Sample every byte for small images; stride for huge buffers while still hashing head/tail/body
  const n = bytes.length;
  const step = n > 65536 ? Math.floor(n / 16384) : 1;
  for (let i = 0; i < n; i += step) {
    const b = bytes[i];
    h1 = Math.imul(h1 ^ b, 0x01000193);
    h2 = Math.imul(h2 ^ ((b + i) & 0xff), 0x85ebca6b);
  }
  // Always include tail bytes
  const tailStart = Math.max(0, n - 256);
  for (let i = tailStart; i < n; i++) {
    const b = bytes[i];
    h1 = Math.imul(h1 ^ b, 0x01000193);
    h2 = Math.imul(h2 ^ b, 0x27d4eb2d);
  }
  return `${n}:${(h1 >>> 0).toString(16)}:${(h2 >>> 0).toString(16)}`;
}

/**
 * GLTFLoader plugin that eliminates ~350 MB of duplicate & unused 2K textures across kit GLBs:
 * 1. Skips decoding textures only bound to metallicRoughness / occlusion / emissive slots (no shader reads them)
 *    and skips Fortress_Moss textures on rampart pieces whose soil mantle is never rendered.
 * 2. Shares one decoded Texture (and GPU upload) across every GLB that embeds byte-identical image data.
 */
function makeTexDedupPlugin(
  sharedCache: Map<string, Promise<Texture | null>>,
  assetId: string,
): (parser: GLTFParser) => GLTFLoaderPlugin {
  return (parser: GLTFParser) => {
    const needed = new Map<number, string>(); // textureIndex -> 'srgb' | 'linear'
    const json = parser.json as {
      materials?: Array<{
        name?: string;
        pbrMetallicRoughness?: { baseColorTexture?: { index: number } };
        normalTexture?: { index: number };
      }>;
      textures?: Array<{ source?: number; sampler?: number }>;
      images?: Array<{ bufferView?: number; uri?: string }>;
      samplers?: Array<Record<string, unknown>>;
    };
    const skipMoss = SKIP_MOSS_TEX.has(assetId);
    for (const mat of json.materials ?? []) {
      if (skipMoss && mat.name === 'Fortress_Moss') continue;
      const bc = mat.pbrMetallicRoughness?.baseColorTexture?.index;
      if (typeof bc === 'number') needed.set(bc, 'srgb');
      const nm = mat.normalTexture?.index;
      if (typeof nm === 'number' && !needed.has(nm)) needed.set(nm, 'linear');
    }
    return {
      name: 'CITADEL_tex_dedup',
      loadTexture(textureIndex: number): Promise<Texture> | null {
        const usage = needed.get(textureIndex);
        if (!usage) return Promise.resolve(null as unknown as Texture);
        const texDef = json.textures?.[textureIndex];
        const srcIdx = texDef?.source;
        const srcDef = srcIdx !== undefined ? json.images?.[srcIdx] : undefined;
        if (srcIdx === undefined || !srcDef || srcDef.bufferView === undefined) return null;
        const sampler = texDef?.sampler !== undefined ? JSON.stringify(json.samplers?.[texDef.sampler] ?? {}) : '';
        return (parser.getDependency('bufferView', srcDef.bufferView) as Promise<ArrayBuffer>).then((bv) => {
          const key = `${usage}|${sampler}|${hashBytes(bv)}`;
          let cached = sharedCache.get(key);
          if (!cached) {
            cached = (parser.loadTextureImage(textureIndex, srcIdx, (parser as unknown as { textureLoader: unknown }).textureLoader as never) as Promise<Texture | null>).then((tex) => {
              if (tex) {
                tex.anisotropy = 16;
                tex.magFilter = LinearFilter;
                tex.minFilter = LinearMipmapLinearFilter;
                tex.generateMipmaps = true;
              }
              return tex;
            });
            sharedCache.set(key, cached);
          }
          return cached as Promise<Texture>;
        });
      },
    };
  };
}

/** Pieces the game cannot look right without. A failure here is reported. */
export const MODEL_URLS: Record<string, string> = {
  wall: 'fortress_wall_bay.glb',
  turretL: 'fortress_turret_large.glb',
  turretS: 'fortress_turret_small.glb',
  cliff: 'cliff_slab.glb',
  aqueduct: 'aqueduct_arch.glb',
  gate: 'gate_arch.glb',
  ramp: 'bastion_ramp.glb',
  citadel: 'citadel.glb',
  rider: 'rider_bike.glb',
};

/** Upgrade variants: loaded if on disk and complete, otherwise skipped without a word. */
export const OPTIONAL_URLS: Record<string, string> = {
  wallB: 'fortress_wall_bay_b.glb',
  wallC: 'fortress_wall_bay_c.glb',
  turretLB: 'fortress_turret_large_b.glb',
  cliffA: 'cliff_monolith_a.glb',
  cliffB: 'cliff_monolith_b.glb',
  cliffButtress: 'cliff_buttress.glb',
  mountains: 'alpine_range.glb',
};

export type Models = Partial<Record<AssetId | 'citadel' | 'rider' | 'mountains', GLTF>>;

/**
 * Fetch and sanity-check a GLB before parsing: dev/preview servers answer a missing file with
 * index.html, and the asset pipeline may be half-way through rewriting a file. Returns null for
 * anything that is not one whole binary glTF.
 */
async function fetchGlb(url: string): Promise<ArrayBuffer | null> {
  const res = await fetch(url);
  if (!res.ok) return null;
  const buf = await res.arrayBuffer();
  if (buf.byteLength < 20) return null;
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) return null; // 'glTF'
  if (dv.getUint32(8, true) !== buf.byteLength) return null;
  return buf;
}

/** An optional variant only counts once it carries real geometry and its baked maps. */
function complete(g: GLTF): boolean {
  let tris = 0;
  let mapped = false;
  g.scene.traverse((o) => {
    const m = o as unknown as { isMesh?: boolean; geometry?: { index?: { count: number } | null; getAttribute(n: string): { count: number } }; material?: unknown };
    if (!m.isMesh || !m.geometry) return;
    tris += (m.geometry.index ? m.geometry.index.count : m.geometry.getAttribute('position').count) / 3;
    const mats = (Array.isArray(m.material) ? m.material : [m.material]) as { map?: unknown }[];
    if (mats.some((x) => x && x.map)) mapped = true;
  });
  return tris > 4000 && mapped;
}

export async function loadModels(onProgress?: (done: number, total: number) => void): Promise<{ models: Models; errors: string[] }> {
  const sharedTexCache = new Map<string, Promise<Texture | null>>();
  const base = (import.meta.env.BASE_URL || '/') + DIR;
  const required = Object.entries(MODEL_URLS).map(([id, file]) => ({ id, file, req: true }));
  const optional = Object.entries(OPTIONAL_URLS).map(([id, file]) => ({ id, file, req: false }));
  const jobs = [...required, ...optional];
  const total = jobs.length;
  const models: Models = {};
  const errors: string[] = [];
  let done = 0;
  const tick = () => { done++; onProgress?.(done, total); };

  // Fetch & parse with bounded concurrency (4) so peak boot RAM stays low under Helium Memory Saver
  let cursor = 0;
  const worker = async () => {
    while (cursor < jobs.length) {
      const job = jobs[cursor++];
      try {
        const buf = await fetchGlb(base + job.file);
        if (!buf) {
          if (job.req) errors.push(`${job.id}: missing or incomplete ${job.file}`);
          tick();
          continue;
        }
        const loader = new GLTFLoader();
        loader.register(makeTexDedupPlugin(sharedTexCache, job.id));
        const g = await loader.parseAsync(buf, base);
        if (job.req || complete(g)) {
          // Enforce 16x hardware anisotropic filtering on all albedo & normal maps for razor-sharp grazing stone/cliff/suit detail
          g.scene.traverse((o) => {
            const m = o as unknown as { isMesh?: boolean; material?: unknown };
            if (!m.isMesh || !m.material) return;
            const mats = (Array.isArray(m.material) ? m.material : [m.material]) as Array<{ map?: Texture | null; normalMap?: Texture | null }>;
            for (const mt of mats) {
              for (const tx of [mt?.map, mt?.normalMap]) {
                if (!tx) continue;
                tx.anisotropy = 16;
                tx.magFilter = LinearFilter;
                tx.minFilter = LinearMipmapLinearFilter;
                tx.generateMipmaps = true;
              }
            }
          });
          models[job.id as keyof Models] = g;
        } else {
          disposeUnusedGltfGeometries(g);
        }
      } catch (e) {
        if (job.req) errors.push(`${job.id}: ${(e as Error).message}`);
      }
      tick();
    }
  };
  await Promise.all(Array.from({ length: 4 }, worker));
  return { models, errors };
}

/** Dispose geometries of a GLTF scene after its meshes have been extracted/cloned (keeps shared textures alive). */
export function disposeUnusedGltfGeometries(gltf: GLTF | undefined) {
  if (!gltf) return;
  gltf.scene.traverse((o) => {
    const m = o as unknown as { isMesh?: boolean; geometry?: { dispose?: () => void }; material?: unknown };
    if (m.isMesh && m.geometry?.dispose) m.geometry.dispose();
  });
}
