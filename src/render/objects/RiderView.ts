// Hero rider & bike: binds the SPEC rig nodes and drives them procedurally every frame.
// The bike: wheels, cranks (the sim's phase pedalling, levelled coasting, the outside pedal dropped
// through a corner), bars, suspension travel, the slide's yaw and the rampart's bank.
// The rider is not bolted to the frame. One stance is blended from what the bike is doing (sat up
// tall at a standstill, seated spin, sprint, attack position, crouch, hips off the back under the
// brakes and down a chute, slide with a foot out, air, wall ride, tricks). In a corner the bike is
// leaned under the rider: the hips slide to the outside, the pelvis and the spine roll back toward
// upright (most at low speed, where the body's own lean also arrives a beat after the bike's), the
// shoulders turn with the bars, the inside knee opens and the outside elbow lifts. Then the chest
// comes down as far as the arms need to keep both hands on the grips, 2-bone IK takes legs to
// pedals and arms to grips, ankles stay flat and the head stays level, looking through the turn.
// A change of direction has weight (MOTION): the sim's lean is the tyres' line, and what is drawn
// follows it in stages through second-order springs. Eyes, shoulders and bars go first, the bike
// rolls over after them with its own inertia, the hips and the outside pedal arrive last, and the
// rider goes light across the top and settles into the new side.
// On a rail the bike tips with the sim's balance and the rider counter-balances it: chest and
// hips thrown the other way, the high-side elbow and knee out. A Smith pivots the frame on its
// rear tyre so the front wheel hangs off the coping and dips; a Feeble pivots on the front and
// hangs the rear. The tyres (and the crank, kicked over) throw sparks back off the stone.
import {
  Group, Object3D, Mesh, SkinnedMesh, Vector3, Quaternion, Matrix4, CircleGeometry, MeshBasicNodeMaterial, DoubleSide, Euler,
  type Material, type Texture,
} from 'three/webgpu';
import { uniform, vec4 } from 'three/tsl';
import type { GLTF } from 'three/addons/loaders/GLTFLoader.js';
import type { RiderSnapshot } from '../../sim/RiderState';
import { RIDER } from '../../config/look';
import { col } from '../tsl/palette';
import { riderMaterialFor, riderUniforms } from '../materials/RiderMaterial';
import { type SunMap, LAYER_CASTER } from '../tsl/sunVisibility';
import type { BackField, CapeDrive } from '../../sim/cape/ClothSim';
import { CAPE_SIM, DRIFT, GRIND, PHYS, WALL } from '../../config/tuning';
import { Particles } from './Particles';

const NODE_NAMES = [
  'BikeRoot', 'FrameGroup', 'ForkGroup', 'FrontWheel', 'RearWheel', 'CrankGroup', 'PedalLeft', 'PedalRight',
  'RiderRoot', 'Pelvis', 'Torso', 'Head', 'ThighL', 'ShinL', 'BootL', 'ThighR', 'ShinR', 'BootR',
  'UpperArmL', 'ForearmL', 'UpperArmR', 'ForearmR', 'CapeAnchorLeft', 'CapeAnchorCenter', 'CapeAnchorRight',
] as const;
type NodeName = (typeof NODE_NAMES)[number];

const STEER_AXIS = new Vector3(0, 0.95105654, 0.309017).normalize();
const ANKLE_FROM_SPINDLE = new Vector3(0, 0.081, 0.08);
const GRIP_IN_FORK_L = new Vector3(-0.277, 0.153, -0.078);
const GRIP_IN_FORK_R = new Vector3(0.277, 0.153, -0.078);
const GRIP_IN_FOREARM_L = new Vector3(0.00439379, -0.08236206, -0.2655265);
const GRIP_IN_FOREARM_R = new Vector3(-0.00439379, -0.08236206, -0.2655265);

const v1 = new Vector3(), v2 = new Vector3(), v3 = new Vector3(), v4 = new Vector3(), v5 = new Vector3(), v6 = new Vector3();
const v7 = new Vector3(), v8 = new Vector3(), v9 = new Vector3(), v10 = new Vector3(), v11 = new Vector3();
const q1 = new Quaternion(), q2 = new Quaternion(), q3 = new Quaternion(), q4 = new Quaternion(), q5 = new Quaternion(), q6 = new Quaternion();
const e1 = new Euler();
const m1 = new Matrix4();
const CAPE_ANCHOR_NAMES = ['CapeAnchorLeft', 'CapeAnchorCenter', 'CapeAnchorRight'] as const;
const X_AXIS = new Vector3(1, 0, 0);
/** The spine's own long axis in the Torso bone's frame (lumbar joint to the base of the neck): twisting about it turns the shoulders without swinging the chest sideways. */
const SPINE_AXIS = new Vector3(0, 0.26, -0.245).normalize();
/** Crank angles with the pedals level: left foot forward, right foot forward (see the rest pose's crank arm). */
const LEVEL_LEFT = -Math.atan2(0.164, 0.044), LEVEL_RIGHT = LEVEL_LEFT + Math.PI;
/** Suspension travel the eye sees at full compression (m). */
const TRAVEL = 0.065;
/** How far the neck will turn the head from where the body carries it (rad). */
const NECK = 0.8;
/**
 * The body in a corner (bike-body separation). Speeds in m/s, angles in radians, lengths in metres.
 * `sep` is the share of the bike's lean the rider stays out of: at 20 degrees of lean and walking
 * pace the bike is over 20 and the rider about 6.
 */
const BODY = {
  /** Share of the lean the rider stays out of, at `sepSpeed[0]` and below .. `sepSpeed[1]` and above. */
  sep: [0.72, 0.36] as const,
  sepSpeed: [4, 22] as const,
  /** Of that, how much is the pelvis rolling on the saddle; the rest is the spine bending sideways. */
  sepHips: 0.42,
  /** The spine's bend is measured at the lumbar joint, part-way up the hips-to-shoulders line: this much bend there moves that line by 1. */
  spineGain: 1.6,
  /** Hips slide to the outside of the turn by this much per unit sin(lean), slow .. fast. */
  hipOut: [0.1, 0.06] as const,
  /** Shoulders turn with the bars (share of the bar angle), and ahead of them with the steer command at low speed. */
  barTwist: 0.42,
  steerTwist: 0.1,
  /** The outside pedal drops through a corner: full by `pedalLean[1]` of lean, this far toward the bottom of the stroke. */
  pedalLean: [0.16, 0.5] as const,
  pedalDrop: 0.8,
  /** The arms stay this fraction of their full length at most; past it the chest comes down. */
  reach: 0.965,
};
/**
 * Weight in a change of direction. Each stage is a second-order spring (natural frequency in
 * rad/s, damping ratio) chasing the one before it, so nothing drawn ever changes its rate in a
 * step: a flick from one lean to the other is an S-curve at every joint. The lag a stage adds is
 * about 2 * zeta / omega seconds: eyes ~55 ms and shoulders ~60 ms behind the sim's lean, the bike
 * ~80 ms, the hips ~90 ms more (less at speed), a transfer of roughly 0.14 - 0.2 s end to end.
 */
const MOTION = {
  /** Eyes, and the shoulders' own lean: they go into the turn first. */
  look: [32, 0.9] as const,
  shoulder: [30, 0.9] as const,
  /** Shoulders turning with the hands. */
  twist: [28, 0.88] as const,
  /** The bars themselves. */
  bars: [44, 0.9] as const,
  /** The bike rolling over about the tyres' line: slightly underdamped, it arrives with a touch of overshoot. */
  roll: [19.5, 0.78] as const,
  /** Hips and lumbar spine following the bike, at `BODY.sepSpeed[0]` and below .. `[1]` and above; in the air they are quick. */
  hip: [17, 23] as const,
  hipZeta: 0.92,
  hipAir: 1.6,
  /** Air whip. */
  whip: [20, 0.85] as const,
  /** Roll rate (rad/s) at which the rider is half-way light, how far the hips rise going light (m) and sink settling in, and the chest's dip with it (rad). */
  lightRate: 2.8,
  light: 0.03,
  settle: 0.024,
  settlePitch: 0.05,
  /** A jump in position of more than this in one frame (m) is a respawn or a restart: nothing eases across it. */
  teleport: 9,
};
/** The rider on a rail. Lengths in metres, angles in radians. */
const RAIL = {
  /** The body leans against the bike's tip by this share of it (1 = stays upright, above 1 = past upright the other way). */
  counter: 1.4,
  hipOut: 0.13,
  /** Stance: hips down and back, chest forward, knees bent. */
  crouch: [0.055, 0.03, 0.17] as const,
  /** High-side elbow and knee out with the balance, the low side tucked. */
  elbowHigh: 0.6,
  elbowLow: 0.1,
  kneeHigh: 0.36,
  kneeLow: 0.05,
  /** Shoulders turned against the balance, and the chest held to the line while the frame is kicked across it (share of the kick). */
  twist: 0.2,
  square: 0.6,
  /** The wheel hung off the coping drops: the nose dips into a Smith, the tail into a Feeble (rad). */
  dip: 0.13,
  /** Rail switch: hop height, the frame's flick and nose-up (rad), the bars' tap. */
  hop: 0.24,
  flick: 0.3,
  hopPitch: 0.1,
  barTap: 1.0,
  /** Stone joints: the bike knocks over each one (m, rad) under hips the legs hold still. */
  knock: 0.011,
  knockPitch: 0.012,
  /** Sparks per second at rest and per m/s, and what the Smith, the tuck and the lock multiply them by. */
  sparks: [14, 1.5] as const,
  sparkSmith: 2.3,
  sparkTuck: 2.4,
  sparkLock: 0.3,
};
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
/** |x| with its corner rounded off over `e` (and still 1 at 1): a signed blend built on it has no kink through zero. */
const soft = (x: number, e = 0.35) => (Math.sqrt(x * x + e * e) - e) / (Math.sqrt(1 + e * e) - e);
/** x held inside -1..1 without a corner where it gets there (0.5 -> 0.49, 1 -> 0.84, 2 -> 0.98). */
const sat = (x: number) => x / Math.pow(1 + x * x * x * x, 0.25);
/** `hi * |x|` on the positive side of x, `lo * |x|` on the negative, smooth through zero. */
const sided = (x: number, hi: number, lo: number) => 0.5 * (hi + lo) * soft(x) + 0.5 * (hi - lo) * x;

/** A second-order spring: where it is, its rate, and the target it was last given. */
interface Spring { x: number; v: number; t: number }
const spring = (): Spring => ({ x: 0, v: 0, t: 0 });
/**
 * Advance `sp` toward `target` over `dt`. Sub-stepped at 4 ms with the target swept across the
 * frame, so the curve is the same at 40 fps as at 144; `dt` <= 0 with `hold` keeps it where it is
 * (a paused frame), without it the spring is put on its target (a posed still has no past).
 */
function springTo(sp: Spring, target: number, omega: number, zeta: number, dt: number, hold: boolean) {
  if (!(dt > 0)) {
    if (!hold) { sp.x = target; sp.v = 0; sp.t = target; }
    return sp.x;
  }
  const n = Math.max(1, Math.ceil(dt / 0.004));
  const h = dt / n, t0 = sp.t;
  for (let i = 1; i <= n; i++) {
    const tg = t0 + (target - t0) * (i / n);
    sp.v += ((tg - sp.x) * omega * omega - 2 * zeta * omega * sp.v) * h;
    sp.x += sp.v * h;
  }
  sp.t = target;
  return sp.x;
}
const wrap = (a: number) => { a = (a + Math.PI) % (Math.PI * 2); if (a < 0) a += Math.PI * 2; return a - Math.PI; };
const sm = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export interface RiderExtras {
  bail: number;
  glide: number;
  banner: number;
  time: number;
  verticalAccel: number;
}

export class RiderView {
  readonly root = new Group();
  readonly trickPivot = new Group();
  readonly ok: boolean;
  private n: Partial<Record<NodeName, Object3D>> = {};
  private rest = new Map<Object3D, { p: Vector3; q: Quaternion }>();
  private bob = 0;
  private bobV = 0;
  readonly spokeAlpha = uniform(0);
  private discs: Mesh[] = [];
  readonly meshes: Mesh[] = [];
  /** Dorsal surfaces of the torso and hips, sampled from the skinned kit in each bone's frame. */
  private backs: { bone: Object3D; field: BackField }[] = [];
  private headLocal = new Vector3(0, 0.15, -0.07);
  private headR = 0.13;
  /** Sole plates (they ride the pedals), and the boots' and head's rest orientation in the bike's frame. */
  private soles: { L: Object3D | null; R: Object3D | null } = { L: null, R: null };
  private bootRel = { L: new Quaternion(), R: new Quaternion() };
  private headRel = new Quaternion();
  /** Smoothed state: airborne, pedalling, sliding, manual (0..1). */
  private airK = 0;
  private pedK = 0;
  private driftK = 0;
  private manK = 0;
  /** The crank as drawn, and its offset from the sim's pedal phase. */
  private crank = LEVEL_LEFT;
  private crankOff = 0;
  /** Fractional wall-ride dust carried between frames. */
  private dust = 0;
  /** Smoothed tyre contact on the wall, and whether the tyres were on stone last frame. */
  private gripK = 1;
  private gripWas = 0;
  /** Smoothed: straight braking, a steep chute under the wheels. */
  private brakeK = 0;
  private chuteK = 0;
  /** A change of direction, in stages (MOTION): eyes, shoulders' lean and twist, bars, the bike's roll, the hips, the air whip. */
  private lookS = spring();
  private shoulderS = spring();
  private twistS = spring();
  private barS = spring();
  private rollS = spring();
  private hipS = spring();
  private whipS = spring();
  private lastPos = new Vector3();
  private posed = false;
  /** Paused live frames (dt 0) keep the springs and every smoothed value where they are, instead of snapping them to their targets as a posed still does. Verification captures set this. */
  hold = false;
  /** Rail: smoothed 0..1 on it, stone joints passed (fractional), sparks owed, and whether the last frame was mid-hop. */
  private grindK = 0;
  private joint = 0;
  private sparkAcc = 0;
  private hopWas = false;
  /** Shoulder-to-grip length of a straight arm (m), from the rig. */
  private armLen = 0.63;
  /** Where the axles are along the bike (m, + = back from the bike's origin), from the rig. */
  private axle = { rear: 0.52, front: -0.55 };
  /** Last pose, for verification: world roll of bike / hips / chest (rad, + = right), arm stretch (1 = straight), hips' offset in the bike. */
  readonly last = {
    bikeRoll: 0, hipRoll: 0, chestRoll: 0, chestPitch: 0, headRoll: 0, armL: 0, armR: 0, hipX: 0, hipY: 0, hipZ: 0, handGap: 0,
    /** The staged signals themselves (rad, + = right): eyes, shoulders, bars, the bike's roll, the hips; and the knees' opening L / R. */
    look: 0, shoulder: 0, twist: 0, bars: 0, roll: 0, hip: 0, kneeL: 0, kneeR: 0, elbowL: 0, elbowR: 0, light: 0,
    /** Rail: the frame's yaw across the coping (rad, + = nose right), the hop (m), sparks thrown this frame. */
    railYaw: 0, railHop: 0, sparks: 0,
  };

  constructor(gltf: GLTF | undefined, dyn: SunMap) {
    this.root.name = 'Rider';
    this.root.rotation.order = 'YXZ';
    this.root.add(this.trickPivot);
    this.trickPivot.position.y = 0.75;
    this.ok = !!gltf;
    if (!gltf) return;
    const scene = gltf.scene;
    scene.position.y = -0.75;
    this.trickPivot.add(scene);
    const mats = new Map<string, Material>();
    scene.traverse((o) => {
      if ((NODE_NAMES as readonly string[]).includes(o.name)) this.n[o.name as NodeName] = o;
      const m = o as Mesh;
      if (m.isMesh) {
        const mat = (Array.isArray(m.material) ? m.material[0] : m.material) as Material;
        const src = mat as unknown as { map?: Texture | null; normalMap?: Texture | null; normalScale?: { x: number } };
        const strands = mat.name === 'Rider_Hair' && !!m.geometry.getAttribute('tangent');
        const key = mat.name + (strands ? ':strands' : '');
        let shared = mats.get(key);
        if (!shared) {
          shared = riderMaterialFor(mat.name, dyn, false, { map: src.map ?? null, normalMap: src.normalMap ?? null, normalScale: src.normalScale?.x, strands });
          mats.set(key, shared);
        }
        m.material = shared;
        // only silhouette-relevant parts cast: pedals, cranks and trims are sub-texel at 3.5 cm, and
        // so are the eyes and brows; the strands would cast as noise, the cap under them carries the
        // head's shadow
        if (!m.geometry.boundingSphere) m.geometry.computeBoundingSphere();
        const small = (m.geometry.boundingSphere?.radius ?? 1) < 0.085;
        if (!/MetalAlloy|DarkTrim/.test(mat.name) && !strands && !small) m.layers.enable(LAYER_CASTER);
        m.frustumCulled = false;
        if (!shared.transparent) m.renderOrder = -9;
        this.meshes.push(m);
        if ((m as SkinnedMesh).isSkinnedMesh) (m as SkinnedMesh).frustumCulled = false;
      }
    });
    this.soles.L = scene.getObjectByName('BootLGeometry') ?? null;
    this.soles.R = scene.getObjectByName('BootRGeometry') ?? null;
    for (const o of [...Object.values(this.n), this.soles.L, this.soles.R]) if (o) this.rest.set(o, { p: o.position.clone(), q: o.quaternion.clone() });
    scene.updateMatrixWorld(true);
    // rest orientations relative to the bike (the bind pose: boots flat on the pedals, eyes ahead)
    const bikeInv = (this.n.BikeRoot ?? scene).getWorldQuaternion(new Quaternion()).invert();
    for (const side of ['L', 'R'] as const) this.n[`Boot${side}`]?.getWorldQuaternion(this.bootRel[side]).premultiply(bikeInv);
    this.n.Head?.getWorldQuaternion(this.headRel).premultiply(bikeInv);
    if (this.n.ForearmL) this.armLen = this.n.ForearmL.position.length() + GRIP_IN_FOREARM_L.length();
    // (the rig stands at the origin, unturned, while it is being bound)
    if (this.n.RearWheel && this.n.FrontWheel) { this.axle.rear = this.n.RearWheel.getWorldPosition(v1).z; this.axle.front = this.n.FrontWheel.getWorldPosition(v1).z; }
    this.buildBackFields(scene);
    // speed discs (spokes blur into a 20% disc above 12 m/s)
    const dm = new MeshBasicNodeMaterial();
    dm.colorNode = col(RIDER.metalLit);
    dm.opacityNode = this.spokeAlpha;
    dm.transparent = true;
    dm.depthWrite = false;
    dm.side = DoubleSide;
    for (const w of ['FrontWheel', 'RearWheel'] as const) {
      const wheel = this.n[w];
      if (!wheel) continue;
      const disc = new Mesh(new CircleGeometry(0.3, 32), dm);
      disc.rotation.y = Math.PI / 2;
      wheel.add(disc);
      this.discs.push(disc);
    }
    void vec4;
  }

  private reset() {
    for (const [o, r] of this.rest) { o.position.copy(r.p); o.quaternion.copy(r.q); }
  }

  /**
   * Sample the rider's real back. Every skinned vertex that mostly follows the torso (or the
   * pelvis) is binned by (lateral, up) in that bone's frame, keeping the furthest-back point per
   * cell: a height-field of the dorsal surface that moves with the bone, so the cape collides with
   * the shirt and seat the camera actually sees rather than with a guessed capsule.
   */
  private buildBackFields(scene: Object3D) {
    const cell = 0.04;
    for (const boneName of ['Torso', 'Pelvis'] as const) {
      const bone = this.n[boneName];
      if (!bone) continue;
      const pts: number[] = [];
      const v = new Vector3(), inv = new Matrix4();
      scene.traverse((o) => {
        const sm = o as SkinnedMesh;
        if (!sm.isSkinnedMesh) return;
        const bi = sm.skeleton.bones.indexOf(bone as never);
        if (bi < 0) return;
        const g = sm.geometry;
        const pos = g.getAttribute('position'), si = g.getAttribute('skinIndex'), sw = g.getAttribute('skinWeight');
        if (!pos || !si || !sw) return;
        inv.copy(sm.skeleton.boneInverses[bi]).multiply(sm.bindMatrix);
        for (let i = 0; i < pos.count; i++) {
          let w = 0;
          for (let c = 0; c < 4; c++) if (si.getComponent(i, c) === bi) w += sw.getComponent(i, c);
          if (w < 0.3) continue;
          v.fromBufferAttribute(pos, i).applyMatrix4(inv);
          pts.push(v.x, v.y, v.z);
        }
      });
      if (pts.length < 30) continue;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (let i = 0; i < pts.length; i += 3) { x0 = Math.min(x0, pts[i]); x1 = Math.max(x1, pts[i]); y0 = Math.min(y0, pts[i + 1]); y1 = Math.max(y1, pts[i + 1]); }
      const nx = Math.max(2, Math.ceil((x1 - x0) / cell) + 1), ny = Math.max(2, Math.ceil((y1 - y0) / cell) + 1);
      let z = new Float32Array(nx * ny).fill(-Infinity);
      for (let i = 0; i < pts.length; i += 3) {
        const k = Math.round((pts[i + 1] - y0) / cell) * nx + Math.round((pts[i] - x0) / cell);
        if (pts[i + 2] > z[k]) z[k] = pts[i + 2];
      }
      // dilate twice (3x3 max): fills empty cells and keeps the field conservative between samples
      for (let pass = 0; pass < 2; pass++) {
        const d = new Float32Array(z);
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
          let m = z[j * nx + i];
          for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
            const a = i + di, b = j + dj;
            if (a >= 0 && a < nx && b >= 0 && b < ny && z[b * nx + a] > m) m = z[b * nx + a];
          }
          d[j * nx + i] = m;
        }
        z = d;
      }
      let zMin = Infinity;
      for (let k = 0; k < z.length; k++) if (z[k] > -1e9 && z[k] < zMin) zMin = z[k];
      for (let k = 0; k < z.length; k++) if (!(z[k] > -1e9)) z[k] = zMin;
      this.backs.push({ bone, field: { o: [0, 0, 0], ax: [1, 0, 0], ay: [0, 1, 0], az: [0, 0, 1], x0, y0, cell, nx, ny, z } });
    }
    // head: a sphere around the hair, in the Head bone's frame
    const head = this.n.Head;
    if (head) {
      const lo = new Vector3(Infinity, Infinity, Infinity), hi = new Vector3(-Infinity, -Infinity, -Infinity);
      const hinv = new Matrix4().copy(head.matrixWorld).invert(), v = new Vector3();
      head.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh) return;
        const pos = m.geometry.getAttribute('position');
        for (let i = 0; i < pos.count; i += 3) { v.fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld).applyMatrix4(hinv); lo.min(v); hi.max(v); }
      });
      if (lo.x < hi.x) {
        this.headLocal.copy(lo).add(hi).multiplyScalar(0.5);
        this.headR = Math.max(hi.x - lo.x, hi.y - lo.y, hi.z - lo.z) * 0.5;
      }
    }
  }

  /**
   * Fill the cape drive with this frame's colliders (call after pose()): dorsal fields for torso
   * and hips, head, upper arms, saddle and rear wheel. Also seats the collar anchors just behind
   * and above the shoulder line and guarantees they start outside the back surface.
   */
  capeColliders(d: CapeDrive) {
    d.backs.length = 0;
    for (const b of this.backs) {
      const e = m1.copy(b.bone.matrixWorld).elements;
      const f = b.field;
      const lx = Math.hypot(e[0], e[1], e[2]) || 1;
      f.ax[0] = e[0] / lx; f.ax[1] = e[1] / lx; f.ax[2] = e[2] / lx;
      const ly = Math.hypot(e[4], e[5], e[6]) || 1;
      f.ay[0] = e[4] / ly; f.ay[1] = e[5] / ly; f.ay[2] = e[6] / ly;
      const lz = Math.hypot(e[8], e[9], e[10]) || 1;
      f.az[0] = e[8] / lz; f.az[1] = e[9] / lz; f.az[2] = e[10] / lz;
      f.o[0] = e[12]; f.o[1] = e[13]; f.o[2] = e[14];
      d.backs.push(f);
    }
    let nc = 0;
    const cap = (a: Vector3, b: Vector3, r: number) => {
      const o = nc * 7;
      if (o + 7 > d.capsules.length) return;
      d.capsules[o] = a.x; d.capsules[o + 1] = a.y; d.capsules[o + 2] = a.z;
      d.capsules[o + 3] = b.x; d.capsules[o + 4] = b.y; d.capsules[o + 5] = b.z;
      d.capsules[o + 6] = r;
      nc++;
    };
    const n = this.n;
    if (n.Head) { const c = n.Head.localToWorld(v1.copy(this.headLocal)); cap(c, c, this.headR); }
    if (n.UpperArmL && n.ForearmL) cap(n.UpperArmL.getWorldPosition(v1), n.ForearmL.getWorldPosition(v2), 0.055);
    if (n.UpperArmR && n.ForearmR) cap(n.UpperArmR.getWorldPosition(v1), n.ForearmR.getWorldPosition(v2), 0.055);
    if (n.FrameGroup) cap(n.FrameGroup.localToWorld(v1.set(0, 0.95, 0.2)), n.FrameGroup.localToWorld(v2.set(0, 0.95, 0.54)), 0.075);
    d.capsuleCount = nc;
    let ne = 0;
    if (n.RearWheel) {
      const e = m1.copy(n.RearWheel.matrixWorld).elements;
      const lx = Math.hypot(e[0], e[1], e[2]) || 1;
      // the wheel spins about its own X: only that axis matters, build the other two from the bike
      const ax = v3.set(e[0] / lx, e[1] / lx, e[2] / lx);
      const up = v4.set(0, 1, 0).applyQuaternion(this.root.quaternion);
      const fw = v5.copy(ax).cross(up).normalize();
      const u2 = v6.copy(fw).cross(ax).normalize();
      const el = d.ellipsoids;
      el[0] = e[12]; el[1] = e[13]; el[2] = e[14];
      el[3] = ax.x; el[4] = ax.y; el[5] = ax.z;
      el[6] = u2.x; el[7] = u2.y; el[8] = u2.z;
      el[9] = fw.x; el[10] = fw.y; el[11] = fw.z;
      el[12] = 0.07; el[13] = 0.37; el[14] = 0.37;
      ne = 1;
    }
    d.ellipsoidCount = ne;
    // collar: behind and above the shoulder line in the torso frame, and never inside the back
    const torso = n.Torso;
    for (let k = 0; k < 3; k++) {
      const p = this.anchor(CAPE_ANCHOR_NAMES[k], v1);
      if (torso) {
        const e = torso.matrixWorld.elements;
        p.x += e[8] * CAPE_SIM.collarBack + e[4] * CAPE_SIM.collarUp;
        p.y += e[9] * CAPE_SIM.collarBack + e[5] * CAPE_SIM.collarUp;
        p.z += e[10] * CAPE_SIM.collarBack + e[6] * CAPE_SIM.collarUp;
      }
      for (const f of d.backs) {
        const rx = p.x - f.o[0], ry = p.y - f.o[1], rz = p.z - f.o[2];
        const lx = rx * f.ax[0] + ry * f.ax[1] + rz * f.ax[2], ly = rx * f.ay[0] + ry * f.ay[1] + rz * f.ay[2], lz = rx * f.az[0] + ry * f.az[1] + rz * f.az[2];
        const gy = (ly - f.y0) / f.cell, gx = (lx - f.x0) / f.cell;
        if (gy < -1 || gy > f.ny || gx < -1 || gx > f.nx) continue;
        const ix = Math.min(f.nx - 1, Math.max(0, Math.round(gx))), iy = Math.min(f.ny - 1, Math.max(0, Math.round(gy)));
        const need = f.z[iy * f.nx + ix] + CAPE_SIM.skin * 0.5;
        if (lz < need) { p.x += f.az[0] * (need - lz); p.y += f.az[1] * (need - lz); p.z += f.az[2] * (need - lz); }
      }
      const out = k === 0 ? d.al : k === 1 ? d.ac : d.ar;
      out[0] = p.x; out[1] = p.y; out[2] = p.z;
    }
  }

  /** Rotate `o` by a world-space rotation `qw`. */
  private rotateWorld(o: Object3D, qw: Quaternion) {
    o.parent!.getWorldQuaternion(q2);
    o.getWorldQuaternion(q3);
    // new local = parent^-1 * qw * world
    q3.premultiply(qw);
    q2.invert();
    o.quaternion.copy(q2.multiply(q3));
    o.updateMatrixWorld(true);
  }

  private twoBone(upper: Object3D, lower: Object3D, effector: () => Vector3, target: Vector3, pole: Vector3) {
    const A = upper.getWorldPosition(v1);
    const B0 = lower.getWorldPosition(v2);
    const C0 = v11.copy(effector());
    const l1 = A.distanceTo(B0), l2 = B0.distanceTo(C0);
    const toT = v3.copy(target).sub(A);
    let d = toT.length();
    d = Math.min(Math.max(d, Math.abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3);
    const dir = toT.normalize();
    const a = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(l1 * l1 - a * a, 0));
    const pv = v4.copy(pole).sub(A);
    pv.addScaledVector(dir, -pv.dot(dir)).normalize();
    const K = v5.copy(A).addScaledVector(dir, a).addScaledVector(pv, h);
    q1.setFromUnitVectors(v6.copy(B0).sub(A).normalize(), v2.copy(K).sub(A).normalize());
    this.rotateWorld(upper, q1);
    const Bn = lower.getWorldPosition(v2);
    const Cn = effector();
    const Tn = v6.copy(A).addScaledVector(dir, d);
    q1.setFromUnitVectors(v4.copy(Cn).sub(Bn).normalize(), Tn.sub(Bn).normalize());
    this.rotateWorld(lower, q1);
  }

  /** Set `o`'s world orientation to `qw`. */
  private setWorldQuat(o: Object3D, qw: Quaternion) {
    o.parent!.getWorldQuaternion(q2).invert();
    o.quaternion.copy(q2.multiply(qw));
    o.updateMatrixWorld(true);
  }

  /**
   * The crank the eye sees. Pedalling, it is the sim's phase. Coasting, a rider levels the pedals
   * (the nearer foot forward); through a corner the outside pedal drops with the lean and carries
   * the weight, all the way down in a slide.
   */
  private crankAngle(s: RiderSnapshot, k: (rate: number) => number, carve: number) {
    if (s.pedal > 0.5) {
      this.crankOff += -this.crankOff * k(7);
      this.crank = s.pedalPhase + this.crankOff;
      return this.crank;
    }
    let target: number;
    if (s.drift > 0.5 && Math.abs(s.driftAngle) > 0.12) target = s.driftAngle > 0 ? 0 : Math.PI; // outside pedal down
    else {
      const a = wrap(LEVEL_LEFT - this.crank), b = wrap(LEVEL_RIGHT - this.crank);
      target = this.crank + (Math.abs(a) <= Math.abs(b) ? a : b);
      // (crank 0 is the left pedal at the bottom: the outside one in a right-hander)
      const drop = sm(BODY.pedalLean[0], BODY.pedalLean[1], Math.abs(carve)) * BODY.pedalDrop;
      if (drop > 0) target += wrap((carve > 0 ? 0 : Math.PI) - target) * drop;
    }
    this.crank += wrap(target - this.crank) * k(8);
    this.crankOff = wrap(this.crank - s.pedalPhase);
    return this.crank;
  }

  pose(s: RiderSnapshot, x: RiderExtras, dt: number) {
    const r = this.root;
    // a respawn or a restart: nothing eases across the jump
    if (this.posed && dt > 0 && this.lastPos.distanceToSquared(v1.set(s.x, s.y, s.z)) > MOTION.teleport * MOTION.teleport) dt = 0;
    this.lastPos.set(s.x, s.y, s.z);
    this.posed = true;
    const hold = this.hold;
    // a frozen still has no past to ease from: every smoothed value goes straight to its target
    // (a paused live frame, `hold`, keeps them all where they are)
    const k = (rate: number) => (dt > 0 ? 1 - Math.exp(-rate * dt) : hold ? 0 : 1);
    const speed = s.speed;
    this.grindK += (s.grind - this.grindK) * k(12);
    const grind = this.grindK;
    this.airK += (s.air - this.airK) * k(10);
    this.pedK += ((s.pedal > 0.5 ? 1 : 0) - this.pedK) * k(9);
    this.driftK += ((s.drift > 0.5 ? Math.min(1, Math.abs(s.driftAngle) / 0.32) : 0) - this.driftK) * k(10);
    this.manK += (s.manual - this.manK) * k(9);
    // wall bank: 0 upright .. 1 tyres on the stone (the sim's spring, so it overshoots a touch and settles)
    const bank = Math.max(0, s.wallRoll);
    const wall = Math.min(1, bank);
    // hard on the brakes at speed, or dropping down a chute: the weight goes back
    this.brakeK += (s.brake * sm(1.5, 7, speed) * (1 - s.air) - this.brakeK) * k(8);
    this.chuteK += (sm(0.17, 0.5, -s.pitch) * (1 - s.air) * (1 - wall) - this.chuteK) * k(6);
    // A change of direction, in stages. The sim's lean is where the tyres' line says the bike
    // should be; the eyes and shoulders go there first, the bike rolls over after them with its
    // own inertia, and the hips follow the bike.
    const fast = sm(BODY.sepSpeed[0], BODY.sepSpeed[1], speed);
    const lean = s.lean * (1 - wall);
    const lookLean = springTo(this.lookS, lean * 0.3 + s.steer * (0.22 * (1 - fast) + 0.06), MOTION.look[0], MOTION.look[1], dt, hold);
    const shoulder = springTo(this.shoulderS, lean, MOTION.shoulder[0], MOTION.shoulder[1], dt, hold);
    const roll = springTo(this.rollS, s.lean, MOTION.roll[0], MOTION.roll[1], dt, hold);
    const carve = roll * (1 - wall);
    const hipW = mix(MOTION.hip[0], MOTION.hip[1], fast) * (s.air > 0.5 ? MOTION.hipAir : 1);
    const hip = springTo(this.hipS, roll, hipW, MOTION.hipZeta, dt, hold) * (1 - wall);
    const bars = springTo(this.barS, s.steerAngle, MOTION.bars[0], MOTION.bars[1], dt, hold);
    // going light across the top of the roll, settling as the hips arrive on the new side
    const lightOf = (v: number) => (v * v) / (v * v + MOTION.lightRate * MOTION.lightRate);
    const light = lightOf(this.rollS.v) * (1 - wall), settle = lightOf(this.hipS.v) * (1 - wall);
    // tyres on stone, or unweighted in the air round a watch turret
    this.gripK += ((s.wallOn > 0.5 ? s.wallGrip : 1) - this.gripK) * k(14);
    const float = wall * (1 - this.gripK);
    // kick-out whip: 0 -> 1 -> 0 over the sim's kick time
    const kick = s.wallKick > 0 ? Math.sin(Math.PI * Math.min(1, (1 - s.wallKick) * 1.1)) : 0;
    const rot = Math.max(Math.abs(s.trickPitch), Math.abs(s.trickYaw), Math.abs(s.trickRoll) * 0.7);

    // ---- rail. A Smith (kick > 0) turns the frame nose-right about its rear tyre, which stays on
    // the coping: the front wheel swings off the stone and dips, and the crank comes down on the
    // edge. A Feeble (kick < 0) is the same turn about the front tyre: the rear hangs off the
    // other side and drops. The rail switch is a hop: up, the frame flicked round, down on the
    // other wheel. And the bike knocks over every stone joint.
    const cross = s.grindKick;
    const hop = s.grindHop, flick = s.grindWhip;
    const kickYaw = Math.abs(cross) * GRIND.smithYaw, kickZ = cross >= 0 ? this.axle.rear : this.axle.front;
    const dip = Math.abs(cross) * RAIL.dip;
    const railYaw = kickYaw + flick * RAIL.flick;
    if (dt > 0) this.joint += (speed * dt) / GRIND.jointPitch;
    const knockT = this.joint - Math.floor(this.joint);
    // (a knock: sharp up, eased down)
    const knock = grind * (1 - hop) * Math.exp(-knockT * 5) * Math.sin(Math.min(1, knockT * 6) * Math.PI);

    // power-slide: the body yaws off the travel direction by the slip angle about a point just ahead
    // of the bottom bracket, so the rear wheel swings out to the outside of the turn while the front
    // stays on the line. On the rampart the bike is also carried sideways onto the stone itself.
    const slip = s.heading - s.driftAngle + s.wallYaw;
    const yaw = slip - railYaw;
    const pf = DRIFT.pivotFwd;
    // (the kick's pivot wheel stays where it was: on the rail's line, at the rail's height)
    r.position.set(
      s.x - pf * Math.sin(s.heading) + pf * Math.sin(slip) + s.wallFace + kickZ * (Math.sin(slip) - Math.sin(slip - kickYaw)),
      s.y + hop * RAIL.hop + knock * RAIL.knock - Math.abs(kickZ) * Math.sin(dip),
      s.z - pf * Math.cos(s.heading) + pf * Math.cos(slip) + kickZ * (Math.cos(slip) - Math.cos(slip - kickYaw)),
    );
    // Roll about the tyres' contact line. Leaning into a turn tips the top of the bike toward the
    // inside; on the wall the tyres are on the stone (+X) and the rider is out over the meadow, so
    // the bank turns the other way: WALL.bank from upright, a little short of square to the face.
    r.rotation.set(
      s.pitch * (0.85 + 0.15 * wall) - cross * RAIL.dip + flick * RAIL.hopPitch + (knockT < 0.5 ? knock : -knock) * RAIL.knockPitch,
      yaw,
      -carve + bank * WALL.bank * (1 - 0.14 * float),
    );
    const whip = springTo(this.whipS, s.whip, MOTION.whip[0], MOTION.whip[1], dt, hold);
    this.trickPivot.rotation.set(
      s.trickPitch + kick * 0.1,
      s.trickYaw - whip * PHYS.whipYaw + kick * 0.55,
      -s.trickRoll - whip * PHYS.whipRoll,
      'YXZ',
    );
    if (x.bail > 0) this.trickPivot.rotation.set(x.bail * 7, x.bail * 2, x.bail * 5);
    this.spokeAlpha.value = Math.min(0.2, Math.max(0, (s.speed - 10) / 10) * 0.2);
    riderUniforms.speed.value = s.speed;
    for (const d of this.discs) d.visible = this.spokeAlpha.value > 0.002;
    const last = this.last;
    last.look = lookLean; last.shoulder = shoulder; last.bars = bars; last.roll = roll; last.hip = hip; last.light = light - settle;
    last.railYaw = railYaw; last.railHop = hop * RAIL.hop; last.sparks = 0;
    // the shoulders turn with the bars, and a touch ahead of them with the hands at low speed
    const groundK = (1 - this.airK) * (1 - wall) * (1 - this.driftK) * (1 - grind);
    const twistBars = springTo(this.twistS, (s.steerAngle * BODY.barTwist - s.steer * BODY.steerTwist * (1 - fast)) * groundK, MOTION.twist[0], MOTION.twist[1], dt, hold);
    last.twist = twistBars;
    // through a corner the inside knee opens toward the turn and the outside one tucks to the
    // frame, the outside elbow lifts and the inside arm pushes the bike down into it. The knees
    // go with the hips, the arms with the shoulders; on a rail both go to the high side.
    const kneeBy = sat(hip / 0.55) * groundK, armBy = sat(shoulder / 0.55) * groundK;
    const gb = s.grindBal * grind;
    const kneeOpen = (sg: number) => sided(sg * kneeBy, 0.34, -0.07) + sided(-sg * gb, RAIL.kneeHigh, RAIL.kneeLow);
    const elbowOpen = (sg: number) => sided(sg * armBy, -0.1, 0.3) + sided(-sg * gb, RAIL.elbowHigh, RAIL.elbowLow);
    last.kneeL = kneeOpen(-1); last.kneeR = kneeOpen(1); last.elbowL = elbowOpen(-1); last.elbowR = elbowOpen(1);
    if (!this.ok) { r.updateMatrixWorld(true); return; }
    this.reset();
    const n = this.n;

    // ---- bike
    // suspension: the frame sinks onto its wheels under a crouch or a landing and tops out in the air
    const sq = Math.max(-0.5, Math.min(1.25, s.squash));
    const drop = sq * TRAVEL;
    if (n.FrameGroup) n.FrameGroup.position.y -= drop;
    if (n.RearWheel) n.RearWheel.position.y += drop;
    if (n.FrontWheel) n.FrontWheel.position.y += drop * 1.15;
    n.FrontWheel?.rotateX(-s.wheelSpin);
    n.RearWheel?.rotateX(-s.wheelSpin);
    const crank = this.crankAngle(s, k, hip * (1 - this.airK) * (1 - grind));
    n.CrankGroup?.rotateX(-crank);
    n.PedalLeft?.rotateX(crank);
    n.PedalRight?.rotateX(crank);
    // steering (the sim's bars: path curvature, the shown steer command and the counter-steer flick)
    // + barspin / x-up; in a slide the fork counter-steers back toward the travel direction (a
    // positive turn about the steer axis points the front wheel left, toward +heading)
    const counter = s.driftAngle * DRIFT.forkFollow;
    // (and tap round and back through a rail switch)
    if (n.ForkGroup) n.ForkGroup.quaternion.multiply(q1.setFromAxisAngle(STEER_AXIS, bars + s.trickFork + counter - whip * 0.3 + hop * RAIL.barTap));
    // tailwhip: frame spins about the head tube (approximate about vertical through the fork)
    if (n.FrameGroup && Math.abs(s.trickFrame) > 1e-3) {
      const pivot = v1.set(0, 0.6, -0.35);
      n.FrameGroup.position.sub(pivot).applyAxisAngle(STEER_AXIS, s.trickFrame).add(pivot);
      n.FrameGroup.quaternion.premultiply(q1.setFromAxisAngle(STEER_AXIS, s.trickFrame));
      if (n.ForkGroup) n.ForkGroup.quaternion.premultiply(q1.setFromAxisAngle(STEER_AXIS, -s.trickFrame));
    }

    // ---- rider: one stance blended from what the bike is doing (offsets in the bike's frame:
    // +x right, +y up off the tyres, +z back)
    const tuck = s.tuck;
    const sprint = this.pedK * (1 - sm(7, 14, speed)); // out of the saddle, stamping off the line
    const stand = (1 - this.pedK) * (1 - this.manK); // coasting
    const air = this.airK * (1 - wall);
    const curl = s.trickCurl;
    const slide = this.driftK;
    const inside = Math.sign(s.driftAngle) || 1; // + = sliding through a right-hander
    const brake = this.brakeK * (1 - slide);
    const chute = this.chuteK * (1 - this.manK);
    // how athletic the neutral stance is: sat up tall at a standstill, the attack position at speed
    const go = Math.max(sm(3.5, 15, speed), tuck, chute, air, wall, slide, curl, grind);
    // the rider soaks vertical acceleration through knees and elbows
    const target = Math.max(-0.07, Math.min(0.05, -x.verticalAccel * 0.003));
    this.bobV += ((target - this.bob) * 90 - this.bobV * 14) * Math.min(dt, 0.05);
    this.bob += this.bobV * Math.min(dt, 0.05);
    // (the legs hold the hips still over a rail's stone joints while the bike knocks under them)
    let px = 0, py = this.bob - knock * RAIL.knock, pz = 0;
    // `torsoPitch` is a hinge at the hips (- = chest forward and down); `spine` bends the back
    // itself (+ = straightened and stacked up tall, - = rounded)
    let torsoPitch = 0, torsoRoll = 0, torsoYaw = 0, hipRoll = 0, spine = 0, twist = 0;
    // coasting slowly: on the saddle, back tall and easy, arms long
    torsoPitch += 0.13 * stand * (1 - go); spine += 0.1 * stand * (1 - go);
    // coasting at speed, the attack position: off the saddle, hips back, a flat back hinged forward
    // at the hips, elbows and knees ready
    py -= 0.005 * stand * go; pz += 0.07 * stand * go; torsoPitch -= 0.26 * stand * go;
    // pedalling hard in the saddle: hinged forward over the bars
    torsoPitch -= 0.1 * this.pedK * (1 - sprint) * sm(8, 20, speed);
    // spun out at speed (the legs still turning past where they can add anything): low over the
    // bars and a touch back, the same flat back as the attack position it replaces
    pz += 0.05 * this.pedK * sm(22, 30, speed); torsoPitch -= 0.15 * this.pedK * sm(22, 30, speed);
    // sprint: forward over the bars, the bike rocking under the stroke
    const rock = Math.sin(crank) * sprint;
    py += 0.06 * sprint; pz -= 0.08 * sprint; torsoPitch -= 0.18 * sprint; px += 0.035 * rock; hipRoll += 0.07 * rock;
    // crouch (attack stance, pump, preload): hips back and low, chest to the bars
    py -= 0.09 * tuck; pz += 0.1 * tuck; torsoPitch -= 0.3 * tuck;
    // the suspension's travel reaches the rider too
    py -= drop + 0.045 * Math.max(0, sq) - 0.03 * Math.min(0, sq);
    torsoPitch -= 0.08 * Math.max(0, sq - tuck * 0.6);
    // air: the bike floats up under the rider
    py -= 0.03 * air; pz += 0.04 * air; torsoPitch -= 0.06 * air;
    // spins and flips: curled in tight
    py -= 0.07 * curl; pz += 0.03 * curl; torsoPitch -= 0.25 * curl;
    // slide: weight back and low, shoulders squared to the line
    py -= 0.03 * slide; pz += 0.05 * slide; px -= 0.03 * inside * slide; torsoPitch -= 0.06 * slide;
    torsoYaw += s.driftAngle * 0.3;
    // manual: hips behind the saddle, arms long
    py -= 0.03 * this.manK; pz += 0.2 * this.manK; torsoPitch += 0.2 * this.manK;
    // hard on the brakes: hips off the back of the saddle and low, heels down, arms long; the chest
    // follows them down (the reach below), so the back stays flat
    py -= 0.085 * brake; pz += 0.25 * brake; torsoPitch -= 0.1 * brake;
    // a steep chute: the same shift, to stay over the pedals as the bike noses down
    py -= 0.04 * chute; pz += 0.19 * chute; torsoPitch += 0.06 * chute;
    // cornering: lean the bike, not the body. The hips slide to the outside and the pelvis rolls
    // back toward upright on the saddle, the spine bends the rest of the way, so the bike is seen
    // to lean under a rider who stays over the tyres. Most of it at low speed; a slide keeps the
    // old, tighter share (its own pose has the foot out).
    // On a rail the share is over 1: the bike tips with the balance and the rider goes past
    // upright the other way to hold it.
    const sep = mix(mix(BODY.sep[0], BODY.sep[1], fast), RAIL.counter, grind);
    // (the lean each takes in the bike's frame: how far it is rolled back from the bike's own.
    // The pelvis goes by the hips, which trail the bike; the chest's line by the shoulders, which
    // lead it, and the spine bends between the two)
    const stay = 1 - this.airK;
    const hipBack = (carve - hip * (1 - sep)) * stay * BODY.sepHips;
    const chestBack = (carve - shoulder * (1 - sep)) * stay;
    hipRoll += mix(hipBack, carve * 0.22, Math.max(slide, this.airK));
    torsoRoll += (chestBack - hipBack) * BODY.spineGain * (1 - slide);
    px -= Math.sin(hip) * mix(mix(mix(BODY.hipOut[0], BODY.hipOut[1], fast), RAIL.hipOut, grind), 0.05, Math.max(slide, this.airK));
    // light across the top of a change of direction, then down into the new side
    py += (MOTION.light * light - MOTION.settle * settle) * stay; torsoPitch -= MOTION.settlePitch * settle * stay;
    // the shoulders turn with the bars, and a touch ahead of them with the hands at low speed: the
    // outside shoulder comes forward and down into the turn
    const ground = (1 - this.airK) * (1 - wall) * (1 - slide) * (1 - grind);
    twist += twistBars;
    // rail: low over the bike, knees bent; the chest held to the line while the frame is kicked
    // across it, the shoulders turned against the balance
    py -= RAIL.crouch[0] * grind * (1 - 0.6 * tuck); pz += RAIL.crouch[1] * grind; torsoPitch -= RAIL.crouch[2] * grind * (1 - 0.5 * tuck);
    torsoYaw += railYaw * RAIL.square * grind;
    twist -= gb * RAIL.twist;
    // the hop of a rail switch: the bike comes up under the rider, who stretches out of it on the way down
    py -= 0.05 * hop * grind; torsoPitch += 0.07 * flick * grind;
    // air whip: the bike is thrown out sideways, the shoulders stay with the line
    torsoYaw += whip * PHYS.whipYaw * 0.55;
    hipRoll += whip * PHYS.whipRoll * 0.5;
    // wall ride: standing off the saddle on level pedals, hips shifted up the wall (+x is the sky
    // there), chest low over the bars, elbows out
    py += 0.09 * wall; px += 0.08 * wall; pz -= 0.06 * wall;
    torsoPitch -= 0.2 * wall; hipRoll -= 0.2 * wall; torsoRoll -= 0.12 * wall;
    // off the stone round a turret: legs long, the bike let run out from under the rider
    py += 0.05 * float; torsoPitch += 0.08 * float;
    // kick-out: the rider throws the bike off the face
    py += 0.05 * kick; torsoPitch += 0.12 * kick;
    // tabletop: the bike is laid flat, the rider stays over it
    hipRoll += s.trickRoll * 0.3;
    // high-speed buzz through the frame
    const buzz = sm(26, 46, speed) * (1 - 0.5 * tuck) * (1 - this.airK);
    py += Math.sin(x.time * 61) * 0.004 * buzz;

    // A forward lean is a hinge at the hips with the back held flat (most of it turns the pelvis);
    // sitting up is shared with the spine, which stacks up tall.
    const hinge = torsoPitch < 0 ? 0.78 : 0.5;
    if (n.RiderRoot) {
      n.RiderRoot.position.x += px; n.RiderRoot.position.y += py; n.RiderRoot.position.z += pz;
      n.RiderRoot.rotateZ(hipRoll);
      n.RiderRoot.rotateX(torsoPitch * hinge);
    }
    if (n.Torso) {
      // (the side bend first: it is a roll about the bike's own long axis, whatever the hinge)
      n.Torso.rotateZ(torsoRoll);
      n.Torso.rotateX(torsoPitch * (1 - hinge) + spine);
      n.Torso.rotateY(torsoYaw);
      n.Torso.rotateOnAxis(SPINE_AXIS, twist);
    }
    r.updateMatrixWorld(true);
    // reach: hands stay on the grips. Where the stance would pull an arm past straight (hips off
    // the back, the body upright over a leaned bike) the chest comes down at the hips until both
    // reach, which is what a rider does.
    let reachPitch = 0;
    const onBars = s.trickHands < 0.5 && x.banner < 0.5 && x.bail <= 0;
    if (onBars && n.RiderRoot && n.ForkGroup && n.UpperArmL && n.UpperArmR) {
      const max = this.armLen * BODY.reach;
      for (let it = 0; it < 4; it++) {
        const over = Math.max(
          n.UpperArmL.getWorldPosition(v1).distanceTo(n.ForkGroup.localToWorld(v2.copy(GRIP_IN_FORK_L))),
          n.UpperArmR.getWorldPosition(v1).distanceTo(n.ForkGroup.localToWorld(v2.copy(GRIP_IN_FORK_R))),
        ) - max;
        if (over <= 0.001) break;
        const step = Math.min(0.3, over * 2.6);
        n.RiderRoot.rotateX(-step);
        reachPitch -= step;
        n.RiderRoot.updateMatrixWorld(true);
      }
    }
    // the neck undoes most of the torso's pitch so the rider looks up the trail, not at the stem
    if (n.Head) { n.Head.rotateX(0.06 - (torsoPitch + spine + reachPitch) * 0.85); n.Head.updateMatrixWorld(true); }

    // ---- head: eyes level and down the line. The head is turned toward where an upright rider
    // looking along the travel direction (and through the turn) would hold it, as far as a neck goes.
    if (n.Head) {
      const look = s.heading - lookLean + Math.sin(x.time * 0.4) * 0.04;
      q4.setFromEuler(e1.set(0.05 * wall + s.pitch * 0.5, look, 0, 'YXZ')).multiply(this.headRel);
      n.Head.getWorldQuaternion(q5);
      const ang = q5.angleTo(q4);
      // (how hard the neck works to keep the eyes level: more in a corner. Through a change of
      // direction the tyres' line, the bike and the hips pass upright one after another, so the
      // largest of the three is used: on the bike's own lean alone the neck let go for a moment
      // across the top and the head nodded over with the chest)
      const cornering = Math.max(Math.abs(lean), Math.abs(carve), Math.abs(hip));
      const want = (0.5 + 0.3 * Math.max(wall, slide, grind, ground * sm(0.05, 0.3, cornering))) * (1 - sm(0.35, 1.1, rot)) * (1 - Math.min(1, x.bail * 4));
      if (ang > 1e-4 && want > 0) this.setWorldQuat(n.Head, q5.slerp(q4, want * Math.min(1, NECK / ang)));
    }

    // ---- legs to pedals. In a slide the inside foot comes off and skims the turf; in a tailwhip
    // both feet are pulled up clear of the frame.
    const bikeQ = n.BikeRoot ? n.BikeRoot.getWorldQuaternion(q6) : q6.copy(r.quaternion);
    const kneeOut = 0.12 + 0.16 * tuck + 0.2 * wall + 0.1 * stand * go + 0.12 * curl + 0.08 * Math.max(brake, chute) + 0.1 * grind;
    for (const side of ['L', 'R'] as const) {
      const sg = side === 'L' ? -1 : 1;
      const pedal = side === 'L' ? n.PedalLeft : n.PedalRight;
      const thigh = n[`Thigh${side}`], shin = n[`Shin${side}`], boot = n[`Boot${side}`];
      if (!pedal || !thigh || !shin || !boot) continue;
      const tgt = pedal.getWorldPosition(v7).add(v8.copy(ANKLE_FROM_SPINDLE).applyQuaternion(bikeQ));
      // foot out: forward and to the inside, a hand above the ground (which the lean brings up to meet it)
      const out = sg === inside ? sm(0.35, 0.8, slide) * (1 - this.airK) : 0;
      const off = Math.max(out, s.trickFeet);
      if (off > 0.001 && n.BikeRoot) {
        if (out >= s.trickFeet) v8.set(sg * 0.42, 0.1 + 0.4 * Math.tan(Math.min(0.9, Math.abs(s.lean))), -0.3);
        else v8.set(sg * 0.17, 0.62, 0.12);
        tgt.lerp(n.BikeRoot.localToWorld(v8), off);
      }
      const sole = this.soles[side];
      if (sole) {
        // the sole plate rides the pedal; off the pedal it goes with the boot
        if (off > 0.001) {
          pedal.worldToLocal(sole.position.copy(tgt).sub(v8.copy(ANKLE_FROM_SPINDLE).applyQuaternion(bikeQ)));
          pedal.getWorldQuaternion(q5).invert();
          sole.quaternion.copy(q5.multiply(bikeQ));
        }
        sole.updateMatrixWorld(true);
      }
      const open = kneeOpen(sg);
      const pole = thigh.getWorldPosition(v9).add(v8.set(sg * (kneeOut + 0.5 * out + open), 0.1, -1).applyQuaternion(bikeQ));
      this.twoBone(thigh, shin, () => boot.getWorldPosition(v10), tgt, pole);
      // ankle: the boot stays flat on the pedal whatever the shin is doing (toe down when it is off)
      q4.copy(bikeQ);
      if (off > 0.001) q4.multiply(q5.setFromAxisAngle(X_AXIS, -0.45 * off));
      this.setWorldQuat(boot, q4.multiply(this.bootRel[side]));
    }

    // ---- arms to grips (wide for the banner, off the bars while they spin)
    const elbowBase = 0.3 + 0.55 * tuck + 0.5 * wall + 0.3 * slide + 0.3 * sprint + 0.25 * Math.max(0, sq) + 0.22 * stand * go * (1 - brake) - 0.12 * stand * (1 - go) + 0.2 * grind;
    last.handGap = 0;
    for (const side of ['L', 'R'] as const) {
      const sg = side === 'L' ? -1 : 1;
      const up = n[`UpperArm${side}`], fa = n[`Forearm${side}`];
      if (!up || !fa || !n.ForkGroup) continue;
      const gripLocal = side === 'L' ? GRIP_IN_FORK_L : GRIP_IN_FORK_R;
      const effLocal = side === 'L' ? GRIP_IN_FOREARM_L : GRIP_IN_FOREARM_R;
      const tgt = n.ForkGroup.localToWorld(v7.copy(gripLocal));
      if (s.trickHands > 0.01 && n.Torso) tgt.lerp(n.Torso.localToWorld(v8.set(sg * 0.3, 0.02, -0.42)), s.trickHands);
      if (x.banner > 0.01 && n.Torso) tgt.lerp(n.Torso.localToWorld(v8.set(sg * 0.75, 0.25, 0.15)), x.banner);
      // the outside elbow lifts and the inside arm pushes the bike down into the turn
      const elbow = Math.max(0.1, Math.min(1.2, elbowBase + elbowOpen(sg)));
      const pole = up.getWorldPosition(v9).add(v8.set(sg * (0.5 + 0.7 * elbow), -0.45 + 0.5 * elbow, 0.5 - 0.15 * elbow).applyQuaternion(bikeQ));
      const stretch = up.getWorldPosition(v10).distanceTo(tgt) / this.armLen;
      if (side === 'L') last.armL = stretch; else last.armR = stretch;
      this.twoBone(up, fa, () => fa.localToWorld(v10.copy(effLocal)), tgt, pole);
      last.handGap = Math.max(last.handGap, fa.localToWorld(v10.copy(effLocal)).distanceTo(n.ForkGroup.localToWorld(v7.copy(gripLocal))));
    }
    r.updateMatrixWorld(true);
    // what was drawn (verification reads this): rolls in world, + = top to the right of travel
    const rollOf = (o: Object3D | undefined) => {
      if (!o) return 0;
      const e = o.matrixWorld.elements; // the node's own up axis, measured across the direction of travel
      return Math.atan2(e[4] * Math.cos(yaw) - e[6] * Math.sin(yaw), e[5]);
    };
    last.bikeRoll = rollOf(n.BikeRoot); last.hipRoll = rollOf(n.RiderRoot); last.headRoll = rollOf(n.Head);
    if (n.Torso && n.Pelvis && n.UpperArmL && n.UpperArmR) {
      // the chest's line: hips to the midpoint of the shoulders
      const hips = n.Pelvis.getWorldPosition(v7), sh = n.UpperArmL.getWorldPosition(v8).add(n.UpperArmR.getWorldPosition(v9)).multiplyScalar(0.5).sub(hips);
      const cx = Math.cos(yaw), sx = Math.sin(yaw);
      last.chestRoll = Math.atan2(sh.x * cx - sh.z * sx, sh.y);
      last.chestPitch = Math.atan2(-sh.x * sx - sh.z * cx, sh.y); // + = leaned forward
    }
    if (n.RiderRoot) { last.hipX = px; last.hipY = py; last.hipZ = pz; }

    const fx = Particles.active;
    // ---- the rail: sparks thrown back off the stone from where the bike is on it. Riding it
    // square, a thin stream off both tyres; kicked over for a Smith / Feeble the crank is down on
    // the coping and throws a heavy fan off the side it hangs over; the tuck loads the tyres and
    // showers them. Nothing in the air of a rail switch, and a burst where the bike comes back down.
    if (fx && dt > 0 && s.grind > 0.5 && n.RearWheel && n.FrontWheel) {
      const inHop = hop > 0.12;
      const smith = Math.abs(cross);
      this.sparkAcc += inHop ? 0 : dt * (RAIL.sparks[0] + RAIL.sparks[1] * speed) * (1 + (RAIL.sparkSmith - 1) * smith) * (1 + (RAIL.sparkTuck - 1) * tuck) * (1 + RAIL.sparkLock * s.grindLock);
      if (this.hopWas && !inHop) this.sparkAcc += 26;
      this.hopWas = inHop;
      const count = Math.floor(this.sparkAcc);
      this.sparkAcc -= count;
      if (count > 0) {
        last.sparks = count;
        // along the rail (the sim's heading), not along the kicked frame: the stream trails the line
        const fwx = -Math.sin(s.heading), fwz = -Math.cos(s.heading), rx = -fwz, rz = fwx;
        const down = v8.set(0, -0.345, 0).applyQuaternion(bikeQ);
        const rear = n.RearWheel.getWorldPosition(v7).add(down);
        const front = n.FrontWheel.getWorldPosition(v9).add(down);
        // thrown back at a share of the bike's speed and out to the side the bike is tipping off
        // (kicked over: the side the crank hangs to, right in a Smith, left in a Feeble), fanning up
        const side = smith > 0.2 ? Math.sign(cross) : Math.sign(s.grindBal) || 1;
        const along = speed * 0.42, out = 1.6 + 2.2 * Math.max(smith, tuck), up = 1.5 + 1.6 * Math.max(smith, tuck);
        const hot = s.grindLock > 1.2 || smith > 0.5;
        for (let i = 0; i < count; i++) {
          const pick = Math.random();
          // (kicked over, most of them come off the crank between the wheels, the rest off the
          // tyre still on the stone)
          const on = cross >= 0 ? rear : front;
          const at = smith > 0.2 ? (pick < 0.6 ? v10.copy(rear).lerp(front, 0.44 + Math.random() * 0.1) : on) : pick < 0.8 ? rear : front;
          fx.spray(hot && Math.random() < 0.75 ? 'ember' : 'spark', at.x, at.y + 0.01, at.z, 1,
            fwx * along + rx * side * out, up, fwz * along + rz * side * out, 1.1 + 1.2 * Math.max(smith, tuck), 0.025);
        }
        if (Math.random() < 0.25 + 0.5 * smith) fx.spray('dust', rear.x, rear.y, rear.z, 1, fwx * along * 0.5, 0.5, fwz * along * 0.5, 0.6, 0.05);
        if (Math.random() < 0.06 + 0.2 * smith) fx.spray('chip', rear.x, rear.y, rear.z, 1, fwx * along * 0.6 + rx * side, 1.6, fwz * along * 0.6 + rz * side, 1.2, 0.03);
      }
    } else if (s.grind < 0.5) { this.sparkAcc = 0; this.hopWas = false; }

    // ---- the tyres on the masonry: stone dust streaming off the rear, a lighter veil off the
    // front, and now and then a spark where a knob catches a joint
    if (fx && dt > 0 && s.wallOn > 0.5 && wall > 0.7 && n.RearWheel && n.FrontWheel) {
      // only where rubber meets stone; re-planting after a turret throws a burst
      const grip = s.wallGrip;
      this.dust += dt * (26 + speed * 3.2) * grip + (grip > 0.6 && this.gripWas < 0.4 ? 14 : 0);
      this.gripWas = grip > 0.6 ? 1 : grip < 0.4 ? 0 : this.gripWas;
      const count = Math.floor(this.dust);
      this.dust -= count;
      if (count > 0) {
        // contact points: the tyre's rim toward the wall (the bike's own down)
        const down = v8.set(0, -0.345, 0).applyQuaternion(bikeQ);
        const rear = n.RearWheel.getWorldPosition(v7).add(down);
        const back = speed * 0.22;
        fx.spray('dust', rear.x, rear.y, rear.z, count, -1.6, 0.5, back, 1.1, 0.07);
        if (Math.random() < 0.7) fx.spray('spark', rear.x, rear.y, rear.z, 1 + (Math.random() < 0.4 ? 1 : 0), -2.6, 0.5, back * 1.6 + 3, 2.8, 0.03);
        if (Math.random() < 0.12) fx.spray('chip', rear.x, rear.y, rear.z, 1, -1.8, 0.2, back * 0.6, 1.4, 0.03);
        const front = n.FrontWheel.getWorldPosition(v7).add(down);
        if (Math.random() < 0.45) fx.spray('dust', front.x, front.y, front.z, 1, -1.1, 0.3, back * 0.8, 0.8, 0.05);
      }
    } else if (s.wallOn < 0.5) this.dust = 0;
  }

  anchor(name: 'CapeAnchorLeft' | 'CapeAnchorCenter' | 'CapeAnchorRight', out: Vector3) {
    const o = this.n[name];
    if (o) return o.getWorldPosition(out);
    // fallback: shoulders above the rider position
    out.set(name === 'CapeAnchorLeft' ? -0.13 : name === 'CapeAnchorRight' ? 0.13 : 0, 1.38, -0.04);
    return this.root.localToWorld(out);
  }

  torso(a: Vector3, b: Vector3) {
    if (this.n.Pelvis && this.n.Head) {
      this.n.Pelvis.getWorldPosition(a);
      this.n.Head.getWorldPosition(b);
    } else {
      this.root.localToWorld(a.set(0, 0.95, 0.2));
      this.root.localToWorld(b.set(0, 1.45, -0.1));
    }
  }
}
