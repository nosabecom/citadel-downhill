// What the tyres throw: torn grass blades, petals, loam, stone dust, chips and sparks
// (effects palette, GAME_DESIGN §1.9: pale and cool, never a dark block).
// Two instanced draws. Wisps are opaque tapered slivers (blades, petals, crumbs, chips, sparks):
// a crossed pair of triangles, so a blade reads as a blade from any side, stretched along its
// flight while it is fast and tumbling once it slows. Puffs are soft translucent plumes (stone
// dust, loam dust) that swell and thin as they drift.
import {
  InstancedMesh, BufferGeometry, Float32BufferAttribute, IcosahedronGeometry, MeshBasicNodeMaterial, Object3D, Color, InstancedBufferAttribute,
  DynamicDrawUsage, DoubleSide, Vector3, Quaternion,
} from 'three/webgpu';
import { attribute, dot, float, mix, mrt, normalView, normalWorld, positionViewDirection, pow, saturate, uv, vec3, vec4 } from 'three/tsl';
import { FX } from '../../config/look';
import { GI } from '../../config/giLook';
import { tweak } from '../../debug/tweak';
import { sceneMrtFlags } from '../post/Pipeline';

export type ParticleKind = 'grass' | 'petal' | 'dust' | 'chip' | 'blade' | 'loam' | 'spark' | 'ember';

/** Spray colours (kept with the effect). */
const SPRAY = {
  blade: 0x86b53e, bladePale: 0xa9c85a, bladeDry: 0xc4c47a,
  /** Loam as dust in the air: a pale, slightly earthy haze. */
  loam: 0xb3ad9a,
  /** And the odd crumb of it. */
  crumb: 0x6a6453,
  spark: 0xf6f3ff, sparkHot: 0xfff1cf,
  /** A rail's grinding sparks: steel on stone. White-hot, the pale straw of the grind's chips (GAME_DESIGN 1.9), a few a shade deeper as they cool: pale, never orange. */
  emberWhite: 0xfff6d8, emberStraw: 0xffe9b8, emberGold: 0xffd98c,
};

/** How a wisp flies: 0 tumbles (blades, petals, chips), 1 streaks along its velocity (sparks). */
interface Wisp {
  x: number; y: number; z: number; vx: number; vy: number; vz: number;
  life: number; max: number; color: number; drag: number; grav: number;
  len: number; wid: number; streak: number; spin: number; ax: number; ay: number; az: number; phase: number;
  /** Petals and dry blades flutter sideways as they fall. */
  flutter: number;
  /** Brightness over its colour (1 = as painted): a hot spark is brighter than white and blooms, cooling as it dies. */
  glow: number;
}
interface Puff {
  x: number; y: number; z: number; vx: number; vy: number; vz: number;
  life: number; max: number; color: number; drag: number; grav: number;
  size: number; grow: number; alpha: number;
}

const UP = new Vector3(0, 1, 0);

function wispGeometry() {
  // two crossed slivers, each tapering from a 1-wide base at y = 0 to a point at y = 1, with a
  // slight belly so a blade is not a ruler-straight needle
  const g = new BufferGeometry();
  const pos: number[] = [], uvs: number[] = [];
  const quad = (ax: number, az: number) => {
    const b = 0.5, m = 0.36, bend = 0.06;
    // base, mid, tip
    const p = [
      [-b * ax, 0, -b * az], [b * ax, 0, b * az],
      [-m * ax + bend * az, 0.55, -m * az - bend * ax], [m * ax + bend * az, 0.55, m * az - bend * ax],
      [0, 1, 0],
    ];
    for (const i of [0, 1, 2, 1, 3, 2, 2, 3, 4]) { pos.push(...p[i]); uvs.push(0.5, p[i][1]); }
  };
  quad(1, 0); quad(0, 1);
  g.setAttribute('position', new Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new Float32BufferAttribute(uvs, 2));
  g.computeVertexNormals();
  return g;
}

export class Particles {
  /** The spray the rider is throwing right now (the rig feeds the wall ride's dust and sparks itself). */
  static active: Particles | null = null;

  /** Wisps; the puffs ride along as its child, so one object carries the whole effect. */
  readonly mesh: InstancedMesh;
  private puffs: InstancedMesh;
  private fade: InstancedBufferAttribute;
  private wisps: Wisp[] = [];
  private plumes: Puff[] = [];
  private dummy = new Object3D();
  private c = new Color();
  private q = new Quaternion();
  private dir = new Vector3();
  private axis = new Vector3();
  private maxW: number;
  private maxP: number;

  constructor(max = 900, msaa = 4) {
    this.maxW = max;
    this.maxP = Math.max(64, Math.round(max * 0.4));
    const wm = new MeshBasicNodeMaterial();
    wm.side = DoubleSide;
    // a little root-to-tip value, so a blade has a lit end
    wm.colorNode = vec3(1, 1, 1).mul(mix(float(0.78), float(1.12), uv().y));
    this.mesh = new InstancedMesh(wispGeometry(), wm, this.maxW);
    this.mesh.instanceColor = new InstancedBufferAttribute(new Float32Array(this.maxW * 3).fill(1), 3);
    this.mesh.instanceMatrix.setUsage(DynamicDrawUsage);
    this.mesh.count = 0;
    this.mesh.frustumCulled = false;
    this.mesh.name = 'particles';

    const pg = new IcosahedronGeometry(1, 2);
    this.fade = new InstancedBufferAttribute(new Float32Array(this.maxP), 1);
    this.fade.setUsage(DynamicDrawUsage);
    pg.setAttribute('puffFade', this.fade);
    const pm = new MeshBasicNodeMaterial();
    pm.transparent = true;
    pm.depthWrite = false;
    // a ball that is solid where it faces the eye and nothing at its limb reads as a soft plume
    pm.opacityNode = attribute('puffFade', 'float').mul(pow(saturate(dot(normalView, positionViewDirection)), 2));
    pm.colorNode = vec3(1, 1, 1).mul(mix(float(0.86), float(1.04), normalWorld.y.mul(0.5).add(0.5)));
    // haze has no surface: it leaves the position and normal buffers alone (alpha 0 under the
    // blend), or the AO pass would shade the ground behind it as if it were a faceted ball
    const { giOn, useMrt } = sceneMrtFlags(msaa);
    if (useMrt) {
      const none = vec4(0, 0, 0, 0);
      pm.mrtNode = giOn ? mrt({ gbuf: none, nrm: none }) : mrt({ gbuf: none });
    }
    void GI; void tweak;
    this.puffs = new InstancedMesh(pg, pm, this.maxP);
    this.puffs.instanceColor = new InstancedBufferAttribute(new Float32Array(this.maxP * 3).fill(1), 3);
    this.puffs.instanceMatrix.setUsage(DynamicDrawUsage);
    this.puffs.count = 0;
    this.puffs.frustumCulled = false;
    this.puffs.name = 'particle-puffs';
    this.puffs.renderOrder = 2;
    this.mesh.add(this.puffs);
    Particles.active = this;
  }

  private wisp(p: Wisp) {
    if (this.wisps.length >= this.maxW) this.wisps.shift();
    this.wisps.push(p);
  }

  private puff(p: Puff) {
    if (this.plumes.length >= this.maxP) this.plumes.shift();
    this.plumes.push(p);
  }

  /** One particle of `kind` at (x, y, z) moving at (vx, vy, vz). */
  private add(kind: ParticleKind, x: number, y: number, z: number, vx: number, vy: number, vz: number) {
    const R = Math.random;
    const spinAxis = () => { this.axis.set(R() - 0.5, R() - 0.5, R() - 0.5).normalize(); return this.axis; };
    const w = (color: number, len: number, wid: number, max: number, drag: number, grav: number, streak = 0, flutter = 0, spin = 6 + R() * 10, glow = 1) => {
      const a = spinAxis();
      this.wisp({ x, y, z, vx, vy, vz, life: 0, max, color, drag, grav, len, wid, streak, spin, ax: a.x, ay: a.y, az: a.z, phase: R() * 6.28, flutter, glow });
    };
    const p = (color: number, size: number, grow: number, max: number, alpha: number, drag: number, grav: number) => {
      this.puff({ x, y, z, vx, vy, vz, life: 0, max, color, drag, grav, size, grow, alpha });
    };
    switch (kind) {
      case 'blade': {
        const pick = R();
        w(pick < 0.5 ? SPRAY.blade : pick < 0.78 ? FX.grass : pick < 0.93 ? SPRAY.bladePale : SPRAY.bladeDry,
          0.06 + R() * 0.09, 0.006 + R() * 0.006, 0.55 + R() * 0.55, 2.2, 6.5, 0.7, 0.5);
        break;
      }
      case 'grass': w(R() < 0.6 ? FX.grass : SPRAY.blade, 0.06 + R() * 0.07, 0.008 + R() * 0.006, 0.6 + R() * 0.5, 1.6, 7, 0.4, 0.4); break;
      case 'petal': w(FX.petal, 0.022 + R() * 0.014, 0.02 + R() * 0.01, 0.9 + R() * 0.5, 2.4, 2.4, 0, 1.6, 4 + R() * 5); break;
      case 'chip': w(FX.chips, 0.018 + R() * 0.016, 0.014 + R() * 0.01, 0.45 + R() * 0.4, 1.1, 11, 0, 0, 10 + R() * 14); break;
      case 'spark': w(R() < 0.7 ? SPRAY.spark : SPRAY.sparkHot, 0.05 + R() * 0.06, 0.008 + R() * 0.005, 0.16 + R() * 0.24, 1.2, 8, 1, 0, 0); break;
      case 'ember': {
        // longer, hotter and longer-lived than a tyre's spark: they arc away and fall
        const pick = R();
        w(pick < 0.5 ? SPRAY.emberWhite : pick < 0.88 ? SPRAY.emberStraw : SPRAY.emberGold,
          0.07 + R() * 0.08, 0.009 + R() * 0.006, 0.22 + R() * 0.34, 0.9, 9.5, 1, 0, 0, 2.2 + R() * 1.6);
        break;
      }
      case 'loam':
        // mostly a thin haze of dust off the tyre, with a few crumbs of soil in it
        if (R() < 0.7) p(SPRAY.loam, 0.05 + R() * 0.05, 3.4 + R() * 2.2, 0.55 + R() * 0.5, 0.11 + R() * 0.09, 2.6, 0.5);
        else w(SPRAY.crumb, 0.014 + R() * 0.014, 0.012 + R() * 0.01, 0.4 + R() * 0.4, 0.9, 13, 0, 0, 9 + R() * 10);
        break;
      case 'dust': p(FX.stoneDust, 0.05 + R() * 0.05, 3 + R() * 2, 0.6 + R() * 0.5, 0.13 + R() * 0.09, 3, 0.35); break;
    }
  }

  emit(kind: 'grass' | 'petal' | 'dust' | 'chip', x: number, y: number, z: number, n: number, spread: number, vx = 0, vy = 0, vz = 0) {
    const r = () => (Math.random() - 0.5) * 2;
    for (let i = 0; i < n; i++) {
      this.add(kind, x + r() * spread, y + Math.random() * 0.3, z + r() * spread, vx + r() * 2.2, vy + 1.5 + Math.random() * 3, vz + r() * 2.2);
    }
  }

  /**
   * Directed spray (a slide's rooster tail, the wall ride's stream): `n` particles thrown along
   * (vx, vy, vz) with `jitter` m/s of scatter, from a patch `spread` m wide.
   */
  spray(kind: ParticleKind, x: number, y: number, z: number, n: number, vx: number, vy: number, vz: number, jitter: number, spread = 0.12) {
    const r = () => (Math.random() - 0.5) * 2;
    for (let i = 0; i < n; i++) {
      const k = 0.6 + Math.random() * 0.6;
      this.add(kind, x + r() * spread, y + Math.random() * 0.06, z + r() * spread, vx * k + r() * jitter, vy * k + Math.random() * jitter, vz * k + r() * jitter);
    }
  }

  update(dt: number) {
    const d = this.dummy;
    // ---- wisps
    let i = 0;
    for (let n = this.wisps.length - 1; n >= 0; n--) {
      const p = this.wisps[n];
      p.life += dt;
      if (p.life >= p.max) { this.wisps.splice(n, 1); continue; }
      const dr = Math.exp(-p.drag * dt);
      p.vx *= dr; p.vz *= dr; p.vy = p.vy * dr - p.grav * dt;
      if (p.flutter > 0) { const f = Math.sin(p.life * 9 + p.phase) * p.flutter * dt; p.vx += f; p.vz += f * 0.6; }
      p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
    }
    for (const p of this.wisps) {
      const t = p.life / p.max;
      const sp = Math.hypot(p.vx, p.vy, p.vz);
      // a fast wisp lies along its flight; as it slows it tumbles
      const along = p.streak >= 1 ? 1 : p.streak * Math.min(1, sp / 7);
      d.position.set(p.x, p.y, p.z);
      this.q.setFromAxisAngle(this.axis.set(p.ax, p.ay, p.az), p.phase + p.life * p.spin);
      if (along > 0 && sp > 0.05) {
        d.quaternion.setFromUnitVectors(UP, this.dir.set(p.vx / sp, p.vy / sp, p.vz / sp));
        if (along < 1) d.quaternion.slerp(this.q, 1 - along);
      } else d.quaternion.copy(this.q);
      const fade = t < 0.7 ? 1 : 1 - (t - 0.7) / 0.3;
      // sparks draw out with speed; everything thins away at the end of its life
      const len = p.len * (p.streak >= 1 ? 0.6 + sp * 0.11 : 1) * (0.35 + 0.65 * fade);
      const wid = p.wid * (0.3 + 0.7 * fade);
      d.scale.set(wid, len, wid);
      d.updateMatrix();
      this.mesh.setMatrixAt(i, d.matrix);
      this.c.setHex(p.color);
      // a hot spark cools toward its painted colour as it dies
      if (p.glow !== 1) this.c.multiplyScalar(1 + (p.glow - 1) * (1 - t * t));
      this.mesh.setColorAt(i, this.c);
      i++;
    }
    this.finish(this.mesh, i);

    // ---- puffs
    i = 0;
    for (let n = this.plumes.length - 1; n >= 0; n--) {
      const p = this.plumes[n];
      p.life += dt;
      if (p.life >= p.max) { this.plumes.splice(n, 1); continue; }
      const dr = Math.exp(-p.drag * dt);
      p.vx *= dr; p.vz *= dr; p.vy = p.vy * dr + p.grav * dt; // dust hangs and lifts a little
      p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt;
    }
    d.quaternion.identity();
    for (const p of this.plumes) {
      const t = p.life / p.max;
      const s = p.size * (1 + p.life * p.grow);
      d.position.set(p.x, p.y, p.z);
      d.scale.set(s, s * 0.82, s);
      d.updateMatrix();
      this.puffs.setMatrixAt(i, d.matrix);
      this.puffs.setColorAt(i, this.c.setHex(p.color));
      // in quickly (never a pop), out slowly
      this.fade.setX(i, p.alpha * Math.min(1, t * 9) * Math.pow(1 - t, 1.4));
      i++;
    }
    if (i === 0) this.fade.setX(0, 0);
    this.fade.needsUpdate = true;
    this.finish(this.puffs, i);
    // the wisp mesh carries the puffs: it stays in the scene while either has anything to draw
    this.mesh.visible = this.wisps.length + this.plumes.length > 0;
  }

  /** Upload a mesh's live instances. An empty one keeps a single collapsed instance so its draw stays valid. */
  private finish(m: InstancedMesh, count: number) {
    if (count === 0) {
      this.dummy.position.set(0, -1e4, 0);
      this.dummy.scale.set(0, 0, 0);
      this.dummy.updateMatrix();
      m.setMatrixAt(0, this.dummy.matrix);
      this.dummy.scale.set(1, 1, 1);
      count = 1;
    }
    m.count = count;
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
  }

  clear() { this.wisps.length = 0; this.plumes.length = 0; }
}
