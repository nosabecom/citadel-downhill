// Bests, splits, medals, ghosts and settings in localStorage (every access guarded).
const KEY = 'citadel-downhill:v1';

export type QualityPreset = 'auto' | 'ultra' | 'performance';

export interface SaveData {
  bestTime: number | null;
  bestSplits: number[];
  bestScore: number;
  bestEndless: number;
  ghost: string | null;
  settings: { classicCam: boolean; muted: boolean; pure: boolean; quality: QualityPreset; showFps: boolean };
  runs: number;
}

const blank = (): SaveData => ({
  bestTime: null, bestSplits: [], bestScore: 0, bestEndless: 0, ghost: null,
  settings: { classicCam: false, muted: false, pure: false, quality: 'auto', showFps: false }, runs: 0,
});

export function load(): SaveData {
  try {
    const s = localStorage.getItem(KEY);
    if (!s) return blank();
    const b = blank();
    const p = JSON.parse(s) as Partial<SaveData>;
    return { ...b, ...p, settings: { ...b.settings, ...(p.settings ?? {}) } };
  } catch {
    return blank();
  }
}

export function save(d: SaveData) {
  try { localStorage.setItem(KEY, JSON.stringify(d)); } catch { /* private mode */ }
}

/** Provisional medals (§2.9): Gold at 1.08x the best development run, Silver 1.2x, Bronze 1.4x. */
export const DEV_BEST = 142;
export function medalFor(time: number) {
  if (time <= DEV_BEST) return 'Citadel';
  if (time <= DEV_BEST * 1.08) return 'Gold';
  if (time <= DEV_BEST * 1.2) return 'Silver';
  if (time <= DEV_BEST * 1.4) return 'Bronze';
  return null;
}
