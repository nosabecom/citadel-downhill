// window.__telemetry for the verify harness (GAME_DESIGN §3.5).
export interface Telemetry {
  backend: string;
  ready: boolean;
  shotReady: boolean;
  frames: number;
  fps: number;
  frameMs: { avg: number; p95: number; max: number };
  cpuRenderMs: number;
  simTickMs: number;
  ticks: number;
  drawCalls: number;
  /** Most draw calls any one frame has made since the frame window was last reset (a wide-map refresh frame is the peak). */
  drawCallsPeak: number;
  /** Times the wide fortress sun map has been drawn: once per `SHADOW.wideStep` of camera travel, not per frame. */
  wideRenders: number;
  triangles: number;
  rider: { x: number; y: number; z: number; speed: number; mode: string; flow: number; tier: number; score: number; airT: number; distance: number };
  nanCount: number;
  events: { t: number; type: string }[];
  errors: string[];
  assetErrors: string[];
  state: string;
  renderScale: number;
  quality: string;
}

export const telemetry: Telemetry = {
  backend: 'unknown', ready: false, shotReady: false, frames: 0, fps: 0,
  frameMs: { avg: 0, p95: 0, max: 0 }, cpuRenderMs: 0, simTickMs: 0, ticks: 0, drawCalls: 0, drawCallsPeak: 0, wideRenders: 0, triangles: 0,
  rider: { x: 0, y: 0, z: 0, speed: 0, mode: '', flow: 0, tier: 0, score: 0, airT: 0, distance: 0 },
  nanCount: 0, events: [], errors: [], assetErrors: [], state: 'boot', renderScale: 1, quality: 'auto',
};

const WIN = 240;
const ring = new Float64Array(WIN);
const scratch = new Float64Array(WIN);
let ringLen = 0;
let ringHead = 0;
let ringSum = 0;
let sortTick = 0;

/** Drop the samples gathered so far (asset decode, shader compile) so fps reads the settled frame. */
export function resetFrameWindow() {
  ringLen = 0;
  ringHead = 0;
  ringSum = 0;
  sortTick = 0;
  telemetry.drawCallsPeak = 0;
}

export function recordFrame(ms: number) {
  telemetry.frames++;
  if (ringLen === WIN) {
    ringSum -= ring[ringHead];
  } else {
    ringLen++;
  }
  ring[ringHead] = ms;
  ringSum += ms;
  ringHead = (ringHead + 1) % WIN;
  const avg = ringSum / ringLen;
  telemetry.frameMs.avg = +avg.toFixed(2);
  telemetry.fps = avg > 0 ? +(1000 / avg).toFixed(1) : 0;
  // Recompute exact p95/max on a pre-allocated typed array without per-frame GC allocations
  sortTick++;
  if (ringLen <= 16 || (sortTick & 7) === 0) {
    for (let i = 0; i < ringLen; i++) scratch[i] = ring[i];
    scratch.subarray(0, ringLen).sort();
    telemetry.frameMs.p95 = +scratch[Math.min(ringLen - 1, Math.floor(ringLen * 0.95))].toFixed(2);
    telemetry.frameMs.max = +scratch[ringLen - 1].toFixed(2);
  }
}

(window as unknown as { __telemetry: Telemetry }).__telemetry = telemetry;
