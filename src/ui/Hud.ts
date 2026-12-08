// Minimal DOM HUD (GAME_DESIGN §2.10): the upper 70% of the screen is never touched.
import './hud.css';
import type { GameEvent } from '../core/events';
import type { QualityPreset } from '../app/save';
import { InputViz } from './InputViz';

export type ModeId = 'timeAttack' | 'flowScore' | 'endless';
const MODE_LABELS: [ModeId, string][] = [
  ['timeAttack', 'Descent · Time Attack'],
  ['flowScore', 'Descent · Flow Score'],
  ['endless', 'Endless Alpine Flow'],
];

const fmt = (t: number) => {
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, '0')}`;
};

// ------------------------------------------------------------------ controls (config/controls.ts)

/** A key or pad glyph: `k` keyboard cap, `p` pad face button (round), `t` pad trigger / shoulder / stick. */
type Cap = string;
const cap = (c: Cap) => {
  const [kind, label] = [c[0], c.slice(2)];
  if (kind === '+') return '<i class="kc-plus">+</i>';
  return `<kbd class="kc kc-${kind}">${label}</kbd>`;
};
const caps = (list: Cap[]) => list.map(cap).join('');

/** Title card rows: keyboard caps, pad caps, what it does, and the small print. */
const CONTROLS: { k: Cap[]; p: Cap[]; what: string; sub?: string }[] = [
  { k: ['k:W'], p: ['t:RT'], what: 'pedal', sub: 'air · nose down' },
  { k: ['k:S'], p: ['t:LT'], what: 'brake', sub: 'air · nose up' },
  { k: ['k:A', 'k:D'], p: ['t:LS'], what: 'steer & carve', sub: 'on a rail · balance' },
  { k: ['k:S', '+', 'k:A/D'], p: ['t:LT', '+', 't:LS'], what: 'power-slide', sub: 'let go of S to boost' },
  { k: ['k:Space'], p: ['p:A'], what: 'hop', sub: 'tap pops · hold preloads · rail’s end: end pop' },
  { k: ['k:Shift'], p: ['t:LB'], what: 'crouch & pump', sub: 'air · dive · rail · tuck for speed' },
  { k: ['k:E'], p: ['p:X'], what: 'bike trick', sub: '+ ←→ barspin · W tailwhip · S tabletop<br>alone x-up · on the ground: manual · on a rail: smith' },
  { k: ['k:F'], p: ['p:Y'], what: 'spin & flip', sub: '+ ←→ 360 · S backflip · W frontflip<br>alone: banner · on a rail: switch' },
];
const UTILITY: [Cap, string][] = [['k:C', 'camera'], ['k:R', 'restart'], ['k:H', 'hide hud'], ['k:P', 'fps'], ['k:Tab', 'controls']];
const QUALITY_LABEL: Record<QualityPreset, string> = {
  auto: 'auto 120',
  ultra: 'ultra 8k',
  performance: 'performance',
};

/** The run-start strip: the eight things a new rider needs, one line. */
const STRIP_KEYS: [Cap[], string][] = [
  [['k:W'], 'pedal'], [['k:S'], 'brake'], [['k:A', 'k:D'], 'steer'], [['k:S', '+', 'k:A/D'], 'slide'],
  [['k:Space'], 'hop'], [['k:Shift'], 'pump'], [['k:E'], 'trick'], [['k:F'], 'spin / flip'], [['k:Tab'], 'controls'],
];
const STRIP_PAD: [Cap[], string][] = [
  [['t:RT'], 'pedal'], [['t:LT'], 'brake'], [['t:LS'], 'steer'], [['t:LT', '+', 't:LS'], 'slide'],
  [['p:A'], 'hop'], [['t:LB'], 'pump'], [['p:X'], 'trick'], [['p:Y'], 'spin / flip'],
];

/** Prompts that, while the strip is up, light the strip's own key instead. */
const PROMPT_CUE: Record<string, string> = { 'hold w to pedal': 'pedal', 'hold shift': 'pump' };

/** Seconds the run-start strip stays up at the least, and how long the rider must be moving. */
const KEYS_MIN = 7;

/** What a rail is for: shown under the balance line on the first few grinds. */
const RAIL_HINT: Record<'k' | 'p', [Cap[], string][]> = {
  k: [[['k:A', 'k:D'], 'balance'], [['k:E'], 'smith'], [['k:Shift'], 'tuck'], [['k:F'], 'switch'], [['k:Space'], 'pop']],
  p: [[['t:LS'], 'balance'], [['p:X'], 'smith'], [['t:LB'], 'tuck'], [['p:Y'], 'switch'], [['p:A'], 'pop']],
};
/** Grinds the hint is shown for. */
const RAIL_HINT_GRINDS = 3;
/** The stance on the rail, by RideFrame.grindMove. */
const GRIND_NAMES = ['50-50 GRIND', 'SMITH GRIND', 'FEEBLE GRIND', 'TUCK GRIND', 'RAIL SWITCH'];
/** Past this the balance is close to gone: the pip warms to crimson. */
const BALANCE_EDGE = 0.7;

// ------------------------------------------------------------------ trick & line indicator

/** What the rider is doing this frame, read from the sim by Game. */
export interface RideFrame {
  mode: 'ground' | 'air' | 'grind' | 'wall' | 'bail';
  airT: number;
  speed: number;
  /** In the air: the tricks in hand, already finished first, then the one being thrown. */
  chain: string[];
  /** Index in `chain` of the move being thrown right now, -1 if everything in it is finished. */
  live: number;
  manual: boolean;
  /** -1 not sliding, else the slide's charge 0..1. */
  drift: number;
  /** 0 building, 1 committed (a release pays a boost), 2 a super whip. */
  driftStage: number;
  lineOpen: boolean;
  mult: number;
  /** On a rail: the balance (-1 slipping off left .. +1 right), the stance (index into GRIND_NAMES), and the lock (0, 1 locked in, 2 perfect). */
  grindBal: number;
  grindMove: number;
  grindLock: number;
}

type Tone = 'butter' | 'clean' | 'heavy' | 'slam' | 'sketchy' | 'boost' | 'super' | 'crown' | 'bail' | 'lock' | 'perfect';
interface TrickView {
  chips: string[];
  live: number;
  /** Chips that were lost (a sketchy landing or a bail): struck through. */
  lost?: boolean;
  badge?: string;
  tone?: Tone;
  score?: string;
  mult?: number;
  /** Drift charge bar 0..1 and its stage. */
  bar?: number;
  /** A held ground state with no charge (wall ride, manual): the hairline shows, empty. */
  track?: boolean;
  stage?: number;
  /** A rail: the balance -1..1, shown as a pip on the hairline over its sweet-spot notch, and the lock (0, 1, 2). */
  balance?: number;
  lock?: number;
}

/** Callout texts the bottom indicator owns; Game keeps them out of the floating callouts. */
export const PILL_CALLOUTS = new Set([
  'BUTTER', 'BUTTER STOMP', 'SKETCHY', 'MANUAL', 'WALL RIDE', 'RAMPART CROWN', 'BAIL',
  'RAIL SWITCH', 'LOCKED IN', 'PERFECT', 'END POP', 'SLIPPED OFF',
]);

/** Seconds a landing / boost result holds before it fades. */
const RESULT_HOLD = 1.9;

export class Hud {
  readonly root: HTMLElement;
  /** Live controller, bottom-right (shown while a pad is connected). */
  readonly inputViz: InputViz;
  private run: HTMLElement;
  private clock: HTMLElement;
  private split: HTMLElement;
  private flowBar: HTMLElement;
  private line: HTMLElement;
  private lineVal: HTMLElement;
  private lineMult: HTMLElement;
  private callouts: HTMLElement;
  private prompt: HTMLElement;
  private keys: HTMLElement;
  private trick: HTMLElement;
  private pill: HTMLElement;
  private airHint: HTMLElement;
  private railHint: HTMLElement;
  private wipe: HTMLElement;
  private title: HTMLElement;
  private results: HTMLElement;
  private loading: HTMLElement;
  private perfEl: HTMLElement;
  private noticeEl: HTMLElement;
  private qualityBtn: HTMLButtonElement;
  private fpsBtn: HTMLButtonElement;
  private modeBtns: HTMLButtonElement[] = [];
  private active: { el: HTMLElement; t: number }[] = [];
  private splitT = 0;
  private lineFade = 0;
  // dirty-checked DOM values (zero redundant layout/text mutations at 120 Hz)
  private lastClock = '';
  private lastFlowW = -1;
  private lastLineVal = -1;
  private lastLineMult = '';
  private lastPerf = '';
  // run-start strip
  private keysT = -1;
  private keysPinned = false;
  private keysPad = false;
  private promptText: string | null = null;
  private cueEl: HTMLElement | null = null;
  // trick indicator
  private banked: { name: string; score: number }[] = [];
  private lastAirChain: string[] = [];
  private airMax = 0;
  private jumps = 0;
  private result: (TrickView & { t: number }) | null = null;
  private shownKey = '';
  private shownChips: string[] = [];
  private barEl: HTMLElement | null = null;
  // the rail's balance line
  private balEl: HTMLElement | null = null;
  private pipEl: HTMLElement | null = null;
  private balTone = '';
  private grinds = 0;
  private railPad = false;
  /** The rail hint is on screen: the one-line nudge keeps out of its way. */
  private railUp = false;
  /** What the last rail switch paid, shown beside its name while the hop lasts. */
  private switchScore = 0;
  selected = 0;
  /** Where moment callouts sit (screen fraction), set each frame from the rider's projected position. */
  readonly anchor = { x: 0.5, y: 0.72 };
  onStart: ((m: ModeId) => void) | null = null;
  onQualityCycle: (() => void) | null = null;
  onFpsToggle: (() => void) | null = null;
  visible = true;

  constructor(root: HTMLElement) {
    this.root = root;
    const rows = CONTROLS.map((c) => `
      <div class="cc-row">
        <span class="cc-k">${caps(c.k)}</span>
        <span class="cc-p">${caps(c.p)}</span>
        <span class="cc-what">${c.what}${c.sub ? `<small>${c.sub}</small>` : ''}</span>
      </div>`).join('');
    root.innerHTML = `
      <div class="hud-run">
        <div class="hud-clock"><span class="t">0:00.00</span><span class="hud-split"></span></div>
        <div class="hud-flow"><i></i><b style="left:30px"></b><b style="left:60px"></b><b style="left:90px"></b></div>
        <div class="hud-line"><span class="v">0</span><small class="m">×1</small></div>
        <div class="hud-callouts"></div>
        <div class="hud-trick"><div class="tk-pill"></div><div class="tk-hint">${cap('k:E')}<span>trick</span><i class="tk-dot"></i>${cap('k:F')}<span>spin / flip</span><i class="tk-dot"></i><span class="tk-dir">+ a direction</span></div><div class="tk-hint tk-rail"></div></div>
        <div class="hud-prompt"></div>
        <div class="hud-keys"></div>
        <div class="hud-inputviz"></div>
      </div>
      <div class="hud-perf"></div>
      <div class="hud-wipe"></div>
      <div class="screen title">
        <div class="title-card">
          <h1><span>CITADEL</span><span>DOWNHILL</span></h1>
          <div class="modes"></div>
          <div class="title-hint">enter to ride · ↑ ↓ to choose</div>
          <div class="title-prefs">
            <button type="button" class="pref-q">graphics · auto 120</button>
            <button type="button" class="pref-fps">fps · off</button>
          </div>
          <div class="controls-card">
            <div class="cc-head"><span>controls</span><span class="cc-head-p">keyboard · pad</span></div>
            ${rows}
            <div class="cc-util">${UTILITY.map(([k, w]) => `<span>${cap(k)}${w}</span>`).join('')}</div>
          </div>
        </div>
      </div>
      <div class="screen results off"><div class="results"></div></div>
      <div class="hud-notice off"></div>
      <div class="loading">loading the mountain…</div>`;
    const q = (s: string) => root.querySelector(s) as HTMLElement;
    this.run = q('.hud-run');
    this.clock = q('.hud-clock .t');
    this.split = q('.hud-split');
    this.flowBar = q('.hud-flow i');
    this.line = q('.hud-line');
    this.lineVal = q('.hud-line .v');
    this.lineMult = q('.hud-line .m');
    this.callouts = q('.hud-callouts');
    this.prompt = q('.hud-prompt');
    this.keys = q('.hud-keys');
    this.trick = q('.hud-trick');
    this.pill = q('.tk-pill');
    this.airHint = q('.tk-hint');
    this.railHint = q('.tk-rail');
    this.wipe = q('.hud-wipe');
    this.inputViz = new InputViz(q('.hud-inputviz'));
    this.title = q('.screen.title');
    this.results = q('.screen.results');
    this.loading = q('.loading');
    this.perfEl = q('.hud-perf');
    this.noticeEl = q('.hud-notice');
    this.qualityBtn = q('.pref-q') as HTMLButtonElement;
    this.fpsBtn = q('.pref-fps') as HTMLButtonElement;
    this.qualityBtn.onclick = () => this.onQualityCycle?.();
    this.fpsBtn.onclick = () => this.onFpsToggle?.();
    const modes = q('.modes');
    MODE_LABELS.forEach(([id, label], i) => {
      const b = document.createElement('button');
      b.textContent = label;
      b.onclick = () => { this.selected = i; this.refreshModes(); this.onStart?.(id); };
      // (the audio engine plays hover / click for every <button> itself)
      b.onpointerenter = () => { if (this.selected !== i) { this.selected = i; this.refreshModes(); } };
      modes.appendChild(b);
      this.modeBtns.push(b);
    });
    this.refreshModes();
    this.renderStrip(false);
    this.renderRailHint(false);
    this.run.style.opacity = '0';
  }

  private renderRailHint(pad: boolean) {
    this.railPad = pad;
    this.railHint.innerHTML = RAIL_HINT[pad ? 'p' : 'k'].map(([k, w]) => `${caps(k)}<span>${w}</span>`).join('<i class="tk-dot"></i>');
  }

  private refreshModes() { this.modeBtns.forEach((b, i) => b.classList.toggle('sel', i === this.selected)); }
  moveSelection(d: number) { this.selected = (this.selected + d + MODE_LABELS.length) % MODE_LABELS.length; this.refreshModes(); }
  get selectedMode(): ModeId { return MODE_LABELS[this.selected][0]; }

  setLoading(text: string | null) { this.loading.style.display = text ? 'block' : 'none'; if (text) this.loading.textContent = text; }
  setPrefs(quality: QualityPreset, showFps: boolean) {
    this.qualityBtn.textContent = `graphics · ${QUALITY_LABEL[quality]}`;
    this.fpsBtn.textContent = `fps · ${showFps ? 'on' : 'off'}`;
    this.perfEl.classList.toggle('show', showFps);
  }
  setPerf(fps: number, renderScale: number, quality: QualityPreset, drawW?: number, drawH?: number) {
    const res = drawW && drawH ? `${drawW}×${drawH}` : `${Math.round(renderScale * 100)}%`;
    const txt = `${Math.round(fps)} fps · ${res} · ${QUALITY_LABEL[quality]}`;
    if (txt !== this.lastPerf) { this.lastPerf = txt; this.perfEl.textContent = txt; }
  }
  showNotice(text: string | null, onReload?: () => void) {
    this.noticeEl.classList.toggle('off', !text);
    if (!text) return;
    this.noticeEl.innerHTML = `<div class="notice-msg">${text}</div>${onReload ? '<button type="button" class="notice-btn">resume ride</button>' : ''}`;
    if (onReload) {
      const btn = this.noticeEl.querySelector('.notice-btn') as HTMLButtonElement | null;
      if (btn) btn.onclick = onReload;
    }
  }
  showTitle(on: boolean) { this.title.classList.toggle('off', !on); this.run.style.opacity = on ? '0' : ''; }
  showResults(html: string | null) {
    this.results.classList.toggle('off', !html);
    if (html) (this.results.firstElementChild as HTMLElement).innerHTML = html;
  }
  toggle() { this.visible = !this.visible; this.root.classList.toggle('hidden', !this.visible); }
  flashWipe() { this.wipe.classList.remove('go'); void this.wipe.offsetWidth; this.wipe.classList.add('go'); }
  setClockVisible(v: boolean) { (this.clock.parentElement as HTMLElement).style.display = v ? '' : 'none'; }

  /**
   * The one-line nudge ("hold w to pedal"). While the controls strip is up the nudge lights its key
   * in the strip instead of stacking a second box on top of it.
   */
  setPrompt(text: string | null) {
    if (text === this.promptText) return;
    this.promptText = text;
    this.applyPrompt();
  }

  private applyPrompt() {
    const text = this.promptText;
    const stripUp = this.keys.classList.contains('show');
    const cue = text && stripUp ? PROMPT_CUE[text] : undefined;
    const el = cue ? (this.keys.querySelector(`.ks[data-w="${cue}"]`) as HTMLElement | null) : null;
    if (el !== this.cueEl) { this.cueEl?.classList.remove('cue'); el?.classList.add('cue'); this.cueEl = el; }
    const show = !!text && !el && !this.railUp;
    this.prompt.classList.toggle('show', show);
    if (text && show) this.prompt.textContent = text;
  }

  // ---------------------------------------------------------------- run-start controls strip

  private renderStrip(pad: boolean) {
    this.keysPad = pad;
    const list = pad ? STRIP_PAD : STRIP_KEYS;
    this.keys.innerHTML = list.map(([k, w]) => `<span class="ks" data-w="${w}">${caps(k)}<span>${w}</span></span>`).join('');
    this.cueEl = null;
    this.applyPrompt();
  }

  private padConnected() {
    try { return [...(navigator.getGamepads?.() ?? [])].some((p) => p?.connected); } catch { return false; }
  }

  /** A run begins: the strip shows for at least KEYS_MIN seconds, and until the rider is moving. */
  showKeys() {
    const pad = this.padConnected();
    if (pad !== this.keysPad) this.renderStrip(pad);
    this.keysT = 0;
    this.keys.classList.add('show');
    this.applyPrompt();
  }

  /** Tab / ?: pin the strip on, or put it away. */
  toggleKeys() {
    const on = this.keys.classList.contains('show');
    this.keysPinned = !on;
    this.keysT = -1;
    if (this.keysPinned) {
      const pad = this.padConnected();
      if (pad !== this.keysPad) this.renderStrip(pad);
    }
    this.keys.classList.toggle('show', this.keysPinned);
    this.applyPrompt();
  }

  /** A fresh run (start or restart): nothing carried over from the last one. */
  resetRide() {
    this.banked.length = 0;
    this.lastAirChain = [];
    this.airMax = 0;
    this.result = null;
  }

  // ---------------------------------------------------------------- callouts

  callout(text: string, x: number, y: number, value?: number, quiet = false) {
    while (this.active.length >= 2) { const o = this.active.shift()!; o.el.remove(); }
    const el = document.createElement('div');
    el.className = 'hud-callout';
    // a quiet callout whispers: smaller and fainter than a payout
    if (quiet) { el.style.fontSize = '13px'; el.style.filter = 'opacity(0.6)'; }
    el.textContent = value ? `${text} ${value}` : text;
    el.style.left = `${Math.round(x * 100)}%`;
    el.style.top = `${Math.round(Math.max(0.72, y) * 100)}%`;
    this.callouts.appendChild(el);
    this.active.push({ el, t: 0.9 });
  }

  private showResult(v: TrickView) {
    this.result = { ...v, t: RESULT_HOLD };
  }

  onEvent(e: GameEvent) {
    if (e.type === 'zone' && e.index > 0) {
      this.split.textContent = ` ${e.name.toLowerCase()} ${fmt(e.split)}`;
      this.split.classList.add('show');
      this.splitT = 2;
    }
    if (e.type === 'lineBank') this.lineFade = 1.5;
    switch (e.type) {
      case 'trick': this.banked.push({ name: e.name, score: e.score }); break;
      case 'land': {
        const air = this.airMax;
        this.airMax = 0;
        if (air > 0.45) this.jumps++;
        const chips = this.banked.map((b) => b.name.toUpperCase());
        const score = this.banked.reduce((a, b) => a + b.score, 0);
        const g = e.grade;
        if (g === 'sketchy' && this.lastAirChain.length) {
          this.showResult({ chips: this.lastAirChain, live: -1, lost: true, badge: 'sketchy', tone: 'sketchy' });
        } else if (chips.length || g === 'butter' || g === 'sketchy' || (air > 0.9 && g !== 'clean') || air > 1.4) {
          const badge = g === 'butter' && e.stomp ? 'butter stomp' : g;
          this.showResult({ chips, live: -1, badge, tone: g, score: score > 0 ? `+${Math.round(score)}` : undefined });
        }
        this.banked.length = 0;
        this.lastAirChain = [];
        break;
      }
      case 'bail':
        this.showResult({ chips: this.lastAirChain, live: -1, lost: true, badge: 'bail', tone: 'bail' });
        this.banked.length = 0;
        this.lastAirChain = [];
        this.airMax = 0;
        break;
      case 'driftBoost':
        this.showResult({
          chips: [], live: -1, badge: e.tier === 'super' ? 'super whip' : 'drift boost', tone: e.tier === 'super' ? 'super' : 'boost',
          score: `+${e.gain.toFixed(1)} m/s`,
        });
        break;
      case 'callout':
        if (e.text === 'RAMPART CROWN') this.showResult({ chips: [], live: -1, badge: 'rampart crown', tone: 'crown', score: e.value ? `+${e.value}` : undefined });
        else if (e.text === 'RAIL SWITCH') this.switchScore = e.value ?? 0;
        else if (e.text === 'END POP') this.showResult({ chips: [], live: -1, badge: 'end pop', tone: 'boost', score: e.value ? `+${e.value}` : undefined });
        else if (e.text === 'SLIPPED OFF') this.showResult({ chips: [], live: -1, badge: 'slipped off', tone: 'heavy' });
        break;
      case 'latch': {
        this.grinds++;
        const pad = this.padConnected();
        if (pad !== this.railPad) this.renderRailHint(pad);
        break;
      }
      case 'restart':
      case 'respawn':
        this.resetRide();
        break;
    }
  }

  // ---------------------------------------------------------------- per frame

  update(dt: number, s: { time: number; flow: number; lineOpen: boolean; lineTotal: number; mult: number; score: number; endless: boolean; distance: number }, ride?: RideFrame) {
    const clk = s.endless ? `${Math.round(s.distance)} m` : fmt(s.time);
    if (clk !== this.lastClock) { this.lastClock = clk; this.clock.textContent = clk; }
    const fw = Math.round(s.flow * 1.2);
    if (fw !== this.lastFlowW) { this.lastFlowW = fw; this.flowBar.style.width = `${fw}px`; }
    if (s.lineOpen) {
      this.line.classList.add('open');
      if (s.lineTotal !== this.lastLineVal) { this.lastLineVal = s.lineTotal; this.lineVal.textContent = String(s.lineTotal); }
      const lm = `line ×${s.mult.toFixed(1)}`;
      if (lm !== this.lastLineMult) { this.lastLineMult = lm; this.lineMult.textContent = lm; }
    } else {
      this.lineFade -= dt;
      if (this.lineFade <= 0) this.line.classList.remove('open');
    }
    if (this.splitT > 0) { this.splitT -= dt; if (this.splitT <= 0) this.split.classList.remove('show'); }
    for (let i = this.active.length - 1; i >= 0; i--) {
      this.active[i].t -= dt;
      if (this.active[i].t <= 0) { this.active[i].el.remove(); this.active.splice(i, 1); }
    }
    if (!ride) return;

    // run-start strip: up for KEYS_MIN s, and until the bike is rolling
    if (this.keysT >= 0 && !this.keysPinned) {
      this.keysT += dt;
      if (this.keysT >= KEYS_MIN && ride.speed > 4) { this.keysT = -1; this.keys.classList.remove('show'); this.applyPrompt(); }
    }

    // trick indicator
    const air = ride.mode === 'air';
    if (air) {
      this.airMax = Math.max(this.airMax, ride.airT);
      if (ride.chain.length) this.lastAirChain = ride.chain.slice();
    }
    if (this.result) this.result.t -= dt;
    const res = this.result && this.result.t > 0 ? this.result : null;
    let view: TrickView | null = null;
    if (air && ride.chain.length) view = { chips: ride.chain, live: ride.live, mult: ride.lineOpen ? ride.mult : undefined };
    else {
      let ground: TrickView | null = null;
      if (ride.mode === 'wall') ground = { chips: ['WALL RIDE'], live: 0, track: true };
      else if (ride.mode === 'grind') {
        // the stance's name over the balance line; locked in, the grade joins it
        const sw = ride.grindMove === 4;
        ground = {
          chips: [GRIND_NAMES[ride.grindMove] ?? GRIND_NAMES[0]], live: 0, balance: ride.grindBal, lock: ride.grindLock,
          badge: ride.grindLock >= 2 ? 'perfect' : ride.grindLock >= 1 ? 'locked in' : undefined, tone: ride.grindLock >= 2 ? 'perfect' : 'lock',
          score: sw && this.switchScore > 0 ? `+${this.switchScore}` : undefined,
        };
      }
      else if (ride.drift >= 0) ground = { chips: ['DRIFT'], live: 0, bar: ride.drift, stage: ride.driftStage };
      else if (ride.manual) ground = { chips: ['MANUAL'], live: 0, track: true };
      if (ground && ride.lineOpen) ground.mult = ride.mult;
      // a fresh result holds its moment; a slide or a wall ride started after it takes the slot
      view = res && (!ground || res.t > RESULT_HOLD - 0.7) ? res : ground;
      if (view === res && res) res.mult = ride.lineOpen ? ride.mult : undefined;
    }
    this.renderTrick(view);
    const hint = air && ride.airT > 0.15 && !view && (this.jumps < 2 || this.keysPinned);
    this.airHint.classList.toggle('show', hint);
    const railUp = ride.mode === 'grind' && (this.grinds <= RAIL_HINT_GRINDS || this.keysPinned);
    if (railUp !== this.railUp) { this.railUp = railUp; this.railHint.classList.toggle('show', railUp); this.applyPrompt(); }
  }

  private renderTrick(v: TrickView | null) {
    if (!v || (!v.chips.length && !v.badge)) {
      if (this.shownKey !== '') { this.shownKey = ''; this.pill.classList.remove('show'); }
      return;
    }
    const key = `${v.chips.join('|')}#${v.live}#${v.lost ? 1 : 0}#${v.badge ?? ''}#${v.score ?? ''}#${v.mult?.toFixed(1) ?? ''}#${v.stage ?? ''}#${v.balance !== undefined ? 'b' : ''}`;
    if (key !== this.shownKey) {
      // chips already on screen stay put; only the new ones pop in
      let same = 0;
      const wasShown = this.shownKey !== '';
      while (wasShown && same < v.chips.length && same < this.shownChips.length && v.chips[same] === this.shownChips[same]) same++;
      const parts: string[] = [];
      v.chips.forEach((c, i) => {
        if (i > 0) parts.push('<i class="tk-join">·</i>');
        const cls = ['tk-chip'];
        if (i === v.live) cls.push('live');
        if (v.lost) cls.push('lost');
        if (i >= same) cls.push('pop');
        const hasBar = (v.bar !== undefined || v.track) && i === 0;
        if (hasBar) cls.push(`s${v.stage ?? 0}`);
        let bar = hasBar ? `<b class="tk-bar s${v.stage ?? 0}"><b></b></b>` : '';
        // a rail: the same hairline, a sweet-spot notch at its centre and the balance pip riding it
        if (v.balance !== undefined && i === 0) { cls.push('bal'); bar = '<b class="tk-bar tk-bal"><i class="tk-sweet"></i><i class="tk-pip"></i></b>'; }
        parts.push(`<span class="${cls.join(' ')}">${c}${bar}</span>`);
      });
      if (v.badge) parts.push(`<span class="tk-badge t-${v.tone}${wasShown && this.shownKey.includes('#' + v.badge + '#') ? '' : ' pop'}">${v.badge}</span>`);
      if (v.score) parts.push(`<span class="tk-score">${v.score}</span>`);
      if (v.mult && v.mult > 1.001) parts.push(`<span class="tk-mult">line ×${v.mult.toFixed(1)}</span>`);
      this.pill.innerHTML = parts.join('');
      this.pill.classList.add('show');
      this.shownKey = key;
      this.shownChips = v.chips.slice();
      this.barEl = this.pill.querySelector('.tk-bar > b');
      this.balEl = this.pill.querySelector('.tk-bal');
      this.pipEl = this.pill.querySelector('.tk-pip');
      this.balTone = '';
    }
    if (this.barEl && v.bar !== undefined) this.barEl.style.width = `${Math.round(Math.min(1, Math.max(0, v.bar)) * 100)}%`;
    if (this.pipEl && this.balEl && v.balance !== undefined) {
      const b = Math.min(1, Math.max(-1, v.balance));
      this.pipEl.style.left = `${(50 + b * 50).toFixed(1)}%`;
      // white in hand, warm gold locked in, crimson-amber as it goes
      const tone = Math.abs(b) > BALANCE_EDGE ? 'edge' : (v.lock ?? 0) >= 2 ? 'perfect' : (v.lock ?? 0) >= 1 ? 'lock' : '';
      if (tone !== this.balTone) { this.balEl.className = `tk-bar tk-bal${tone ? ' ' + tone : ''}`; this.balTone = tone; }
    }
  }
}

export { fmt };
