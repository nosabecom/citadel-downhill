// The Grand White Citadel: merged static sub-meshes per material, stylized by SPEC material name.
import { Group, Mesh, Vector3, type Material } from 'three/webgpu';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import { CITADEL_PLACEMENT, SUN_DIR } from '../../config/look';
import { stoneMaterialFor, type StoneCtx, type StoneTex } from '../materials/StoneMaterial';
import { LAYER_CITADEL } from '../tsl/sunVisibility';
import { tweak } from '../../debug/tweak';

export class Citadel {
  readonly group = new Group();
  readonly basePos = new Vector3(tweak('citX', CITADEL_PLACEMENT.pos[0]), CITADEL_PLACEMENT.pos[1], tweak('citZ', CITADEL_PLACEMENT.pos[2]));
  /** World-space bounding centre & radius for the static shadow fit. */
  readonly center = new Vector3();
  radius = 600;
  /** Corners of the sun-aligned box round every vertex, relative to the group position (xyz x 8). */
  private lightBox = new Float32Array(24);

  constructor(gltf: GLTF | undefined, ctx: StoneCtx) {
    this.group.name = 'Citadel';
    if (!gltf) return;
    const root = gltf.scene;
    root.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh) return;
      const src = (Array.isArray(m.material) ? m.material[0] : m.material) as Material;
      const t = src as unknown as { map?: StoneTex['map']; normalMap?: StoneTex['normalMap']; normalScale?: { x: number } };
      m.material = stoneMaterialFor(src.name, ctx, false, { map: t.map ?? null, normalMap: t.normalMap ?? null, normalScale: t.normalScale?.x ?? 1 });
      m.layers.enable(LAYER_CITADEL);
      m.renderOrder = 1;
      m.frustumCulled = true;
    });
    this.group.add(root);
    this.group.position.copy(this.basePos);
    this.group.rotation.y = (tweak('citYaw', (CITADEL_PLACEMENT.rotY * 180) / Math.PI) * Math.PI) / 180;
    this.group.scale.setScalar(CITADEL_PLACEMENT.scale);
    this.group.updateMatrixWorld(true);
    const s = CITADEL_PLACEMENT.scale;
    this.center.set(this.basePos.x - 60 * s, this.basePos.y + 230 * s, this.basePos.z);
    this.radius = 330 * s;
    this.measure(root);
  }

  /**
   * The static shadow map is fitted to the stone itself, not to a guessed sphere: project every
   * vertex onto the sun camera's axes once and keep the box. At 4096 px that is about 0.37 m a texel.
   */
  private measure(root: Group['children'][number]) {
    const sun = new Vector3(SUN_DIR[0], SUN_DIR[1], SUN_DIR[2]);
    const r = new Vector3(0, 1, 0).cross(sun).normalize();
    const u = new Vector3().copy(sun).cross(r).normalize();
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const v = new Vector3(), o = this.group.position;
    root.traverse((c) => {
      const m = c as Mesh;
      if (!m.isMesh) return;
      const pos = m.geometry.getAttribute('position');
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld).sub(o);
        const a = [v.dot(r), v.dot(u), v.dot(sun)];
        for (let k = 0; k < 3; k++) { if (a[k] < lo[k]) lo[k] = a[k]; if (a[k] > hi[k]) hi[k] = a[k]; }
      }
    });
    if (!(lo[0] < hi[0])) return;
    for (let k = 0; k < 8; k++) {
      v.set(0, 0, 0).addScaledVector(r, k & 1 ? hi[0] : lo[0]).addScaledVector(u, k & 2 ? hi[1] : lo[1]).addScaledVector(sun, k & 4 ? hi[2] : lo[2]);
      this.lightBox.set([v.x, v.y, v.z], k * 3);
    }
    this.measured = true;
  }
  private measured = false;

  /** World-space corners of the sun-aligned bounds at the Citadel's current position, or null. */
  shadowCorners(): Float32Array | null {
    if (!this.measured) return null;
    const out = new Float32Array(24), p = this.group.position;
    for (let k = 0; k < 8; k++) { out[k * 3] = this.lightBox[k * 3] + p.x; out[k * 3 + 1] = this.lightBox[k * 3 + 1] + p.y; out[k * 3 + 2] = this.lightBox[k * 3 + 2] + p.z; }
    return out;
  }

  /** Endless mode: the Citadel hangs on the horizon and drifts at 0.985x. */
  follow(offsetZ: number) {
    this.group.position.set(this.basePos.x, this.basePos.y, this.basePos.z + offsetZ);
  }
}
