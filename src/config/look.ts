// Every colour, the sun, haze and post constants. Hex values are sRGB display values.
// Nothing outside config/ may hold a literal colour (GAME_DESIGN §3.2 rule 5).

/**
 * Vector toward the sun, Three.js world space (SPEC §2): a low raking afternoon side-light, 28
 * degrees up, from the cliff side and a little behind the rider. It was 41 degrees
 * (0.60, 0.66, 0.45); at that height the wall's shadow was a 12 m strip and its masonry took
 * light the reference never gives it. At 28 the wall and turrets throw a 24-32 m shadow down the
 * right of the meadow, the wall's face is wholly in sky shadow, and only caps, crowns and the
 * turrets' shoulders catch the sun. Everything that casts or takes light reads this one vector.
 */
const SUN = [0.79, 0.47, 0.39] as const;
const n = 1 / Math.hypot(SUN[0], SUN[1], SUN[2]);
export const SUN_DIR = [SUN[0] * n, SUN[1] * n, SUN[2] * n] as const;
export const SUN_COLOR = 0xfff9ec;

/** Open sky over the valley, used to posterize fortress shadow faces. */
const k = 1 / Math.hypot(-0.5, 0.75, 0.35);
export const SKY_KEY = [-0.5 * k, 0.75 * k, 0.35 * k] as const;

/** Sky elevation stops (degrees, sRGB hex). Interpolated in sRGB, monotone cubic. */
export const SKY_STOPS: ReadonlyArray<readonly [number, number]> = [
  [-90, 0xcdc6fa],
  [0, 0xcdc6fa],
  [1.2, 0xc2cefe],
  [2.5, 0x98aef6],
  [4, 0x7aa5f6],
  [6, 0x5d96f1],
  [9, 0x4883ef],
  [13, 0x3e74ed],
  [18, 0x3361ea],
  [23, 0x2b52e8],
  [28, 0x2548e5],
  [40, 0x2445e3],
  [90, 0x2140de],
];

export const SKY = {
  lutSize: 256,
  cirrus: 0xe5e8ff,
  cirrusUnder: 0xd4c8f9,
  cirrusOpacity: 0.45,
  cirrusElev: [3, 11] as const,
  cirrusDrift: 0.002,
  /** Elevation (degrees below the horizon line) where the backdrop turns from sky to valley floor. */
  floorFoot: -1.75,
  /** Where the far meadow dissolves: grass never fogs to grey, it pales toward this. */
  farMeadow: 0x7da347,
  /** The near side of the valley floor, seen over a crest: plain sunlit meadow. */
  valleyFloor: 0x5c8a27,
};

export const CITADEL = {
  limestoneLit: 0xfffdf6,
  limestoneLitGain: 0.99,
  limestoneHalf: 0xdad8f2,
  domeLit: 0xfff9dc,
  domeLitGain: 1.15,
  domeHalf: 0xefe6d8,
  recess: 0x3155e8,
  shadowCore: 0x385ce6,
  shadowUp: 0x858ef1,
  shadowSkyMix: 0.6,
  shadowUpMix: 0.35,
  aoDeepen: 0.66,
  litAoStrength: 0.3,
  /** Creases only (stepped archivolts, flutes): baked AO below `creaseAo[0]` pulls sunlit stone toward the lilac half-tone. */
  creaseAo: [0.78, 0.36] as const,
  creaseLit: 0.42,
  creaseShade: 0.14,
  /**
   * Valley mist at the Citadel's foot: the foothill town dissolves into luminous lilac over the
   * meadow's far crest. E-folding height above the base (m), the camera distances it comes in over,
   * and its ceiling.
   */
  /**
   * The recessed cathedral spire: everything in this column of the model above `from` (model
   * units). The asset stands it 61 m east of the Mega-Arch's axis and 112 m behind its front. Seen
   * square on (the Citadel's old yaw) the right jamb hid it, and the vertex stage slid it 58 m onto
   * the axis; seen from the left, as CITADEL_PLACEMENT now turns the arch, the asset's own position
   * is the right of centre of the opening (frame 01), so `shift` is 0. The column is still flagged:
   * it stands in open sun behind the arch wherever the static shadow bake has it.
   */
  spire: { x: 146, z: -128, half: 14, from: 204, shift: 0 },
  /**
   * The Mega-Arch's throat, in model units: seven stepped orders narrowing from `outer` to `inner`
   * radius over 52 m of depth (`z`, front to back), springing at `spring` from jambs footed at
   * `base`, about the axis `x`. The sun comes in over the viewer's right shoulder, so the jamb the
   * meadow looks into (the right one) lies in the outer orders' cast shadow, and shade on the
   * Citadel is sky cobalt: seven rings the colour of the sky behind them. They are lit instead by
   * the opposite jamb, which stands in full sun a few tens of metres away: every face in the
   * throat that looks across at it takes `bounce` of the lilac half-tone. The long soffits face
   * straight across and read as pale bands; the step faces between them look out of the arch,
   * take none, and stay cobalt. That alternation is the rings (frame 01).
   */
  portal: { x: 85, base: 201, spring: 275, outer: 89.5, inner: 72, z: [-69, -15] as const, bounce: 0.9 },
  mist: 0xd2cefa,
  mistH: 62,
  mistDist: [420, 1300] as const,
  mistMax: 0.88,
  /** How much of the embedded Pass 5 ashlar / ribbed-dome maps shows: relief scale and tonal grain. */
  mapRelief: 0.72,
  mapGrain: 0.36,
};

export const FORTRESS = {
  trimLit: 0xf7f2ee,
  /** Sunlit limestone: one warm ivory, each block leaning a little cool or a little cream. */
  stoneLit: 0xf4eee8,
  stoneLitWarm: 0xf6ecd9,
  stoneLitCool: 0xe4e2ea,
  /**
   * Sky-hemisphere fill on shadow faces, deepest -> palest. A face reads its place on this ramp
   * continuously from how much open valley sky it sees (no steps). Three values make the wall, not
   * one average: joints and overhangs near black, the shaded courses a deep saturated cobalt-indigo
   * lit by the sky (`#1B2E78`-`#2E4BB8`), and ivory only where the sun lands. The wall is dark
   * because most of it is the first two, never because the blue was greyed.
   */
  fill: [0x0e1638, 0x1a2c76, 0x2a45b0, 0x3854c8] as const,
  /** Positions of those four on the sky-exposure ramp for the rampart: most courses sit at the deep end. */
  fillAt: [0.28, 0.6, 0.9, 1.06] as const,
  /** Where no sky reaches: mortar joints, deep AO, the foot of the wall. Velvet green-black. */
  crevice: [0x09140a, 0x122212] as const,
  /**
   * Chiaroscuro on the rampart (wall bays and turrets): below the crown a vertical face takes no
   * ivory sun at all, only `bodyLift` of it as a paler cobalt. Faces square to the sun blaze from
   * `crown[kind][0]` (m above the piece's foot, in its own frame) and fully by `crown[kind][1]`: on
   * a wall bay that is the merlons alone, on a turret the sunlit shoulder of the drum up into its
   * crown. Every upward face (merlon caps, ledges, the walk) takes the sun wherever it is.
   */
  crown: { wall: [11.5, 12.6], turretL: [3.5, 12.5], turretS: [3.5, 10.5] } as Record<'wall' | 'turretL' | 'turretS', readonly [number, number]>,
  bodyLift: 0.26,
  /**
   * A turret's sunlit shoulder is half painted, half traced: this much of the wall's own cast shadow
   * is ignored on a turret drum, so the round of it still catches some light beside the dark wall
   * (frame 01). It was 0.8 while only the bays round the rider had a shadow map; with the wide
   * fortress map every drum down the rampart has the wall's real shadow across it, and at 0.5 that
   * shadow shapes the drum (dark body, lit shoulder above the merlon line) instead of being painted out.
   */
  turretSun: 0.5,
  /** Under the machicolation arches and every other overhang: the shade drops to this fraction. */
  underside: 0.1,
  /**
   * Direct sun on the rampart's caps, cornice and turret shoulders. Set a touch cool: the sun's own
   * colour and the limestone's patina tint warm it on the way to the screen, where a merlon cap
   * measures cream-ivory (about #F7F2E6), neither the yellow cream it was nor chalk.
   */
  blaze: 0xfbfaff,
  /**
   * The merlons themselves (above this height, m, in each piece's frame) gleam all the way round:
   * from the meadow they are the bright dashed line that draws the whole wall (frame 01), which a
   * strictly traced sun from behind the wall would leave dark. `capLight` is how much sun they hold
   * on the faces turned from it.
   */
  cap: { wall: 12.85, turretL: 16.3, turretS: 12.75 } as Record<'wall' | 'turretL' | 'turretS', number>,
  capLight: 0.7,
  mortarLit: 0x8a8498,
  /** Rain runoff under merlon gaps and corbels (cyanobacteria): green-black, never neutral. */
  drip: 0x10190f,
  /** Old iron-rich discolouration bands in the lime (very low chroma, lit side only). */
  stain: 0xcbb99a,
  /**
   * How much a shadowed face converges on the sky with distance (the far wall turns to air, not to
   * neon). Gentle: at 300 m a shaded bay has given up under a tenth of its cobalt, so the rampart
   * stays a dark saturated line all the way down to the Citadel's foot instead of paling to grey.
   */
  skyConverge: 0.4,
  baseBounce: 0x1c2c2b,
  baseBounceMix: 0.12,
  /** Dielectric roughness: cut block faces, and the smoother dressed trim. */
  roughness: 0.82,
  trimRoughness: 0.72,
  /** Wall geometry the weathering model keys on (kit units, metres). */
  walkwayH: 12.69,
  merlonPitch: 1.5,
};

/** VISUAL_BIBLE §7: two-zone living cover. */
export const MOSS = {
  /** Pine-olive, reference-locked: `#15250B` damp base -> `#2C4A15` cushion -> `#446A1E` sunlit tips only. */
  core: [0x0f1b08, 0x15250b] as const,
  rim: [0x203a10, 0x2c4a15] as const,
  tip: [0x38591a, 0x446a1e] as const,
  /** The olive a cushion's edge takes where sun or sky grazes it. */
  graze: 0x2f4f17,
  /** Dry, sun-bleached cover and wet, shaded cover: the two ends of the world-space drift. */
  dry: 0x4a5a1c,
  wet: 0x15301a,
  /** Wick height (m) and solar thresholds from the growth model. */
  wickH: 1.4,
  wickTop: 2.6,
  sunDry: 0.25,
  sunDamp: 0.15,
  ledge: 0.35,
  survival: 2.2,
};

export const CLIFF = {
  /** Brooding green-black core, deepest fault chimney -> open rock. */
  dark: [0x0f1a0c, 0x132010, 0x192a17] as const,
  /**
   * The rock's continuous light ramp: how much valley sky a plane sees, 0..1, mapped through
   * green-black lichen and crevice shadow (nearly half the face), a short dark turn, and the rich
   * cobalt-indigo of planes the sky lights, to the palest ridge bevel. [position, colour].
   */
  ramp: [
    [0.0, 0x0f1a0c], [0.2, 0x132010], [0.36, 0x172610], [0.47, 0x1d2e1b], [0.56, 0x1a2a2c], [0.68, 0x1f3280], [0.87, 0x2942a8], [1.0, 0x3852c0],
  ] as ReadonlyArray<readonly [number, number]>,
  /** Shelf and drapery moss: pine-black in shade -> olive where a shelf sees the sun. Never bright. */
  shelfMoss: [0x15260d, 0x284615] as const,
  /** Exposure gain into the ramp, and how much of the far face converges on the sky with distance. */
  gain: 0.9,
  /** The escarpment stands this much taller than the authored monoliths, and a little deeper. */
  heightScale: 1.6,
  depthScale: 1.15,
  /** S-curve on the exposure: pushes the face apart into green-black and lit slate, with little in between. */
  contrast: 0.4,
  skyConverge: 0.1,
  roughness: 0.85,
};

/** The western range: rock in sun and in sky shadow, neve, and the lilac air it stands in. */
export const ALPINE = {
  rockLit: 0x8fa3ee,
  rockShade: 0x4f69d4,
  cavity: 0x3a55c4,
  snowLit: 0xf6f4ff,
  snowShade: 0xb4bff6,
  /** The air the range stands in: lilac pooled at the foot, cobalt-lavender higher up the faces. */
  haze: 0xcdc6fa,
  hazeHigh: 0xa9b7f6,
  /** Haze: e-folding height above the range foot (m), and the distance it thickens over (m). */
  hazeH: 190,
  hazeDist: 3600,
  /** Extra air per depth tier (near, middle, far massif). */
  tierAir: [0.0, 0.16, 0.34] as const,
  /** The near range stands this much taller than the authored mesh. */
  heightScale: 1.3,
  /**
   * The massifs behind it, drawn as further instances of the same mesh (one draw call): how far
   * west of the near range each stands, its slide along the valley, its (x, y, z) scale (negative z
   * mirrors it so no ridge line repeats), and the extra air in front of it.
   */
  back: [
    { west: 1500, along: -900, scale: [1.5, 2.1, 1.25], air: 0.2 },
    { west: 3500, along: -5700, scale: [2.2, 3.1, -1.6], air: 0.38 },
  ] as ReadonlyArray<{ west: number; along: number; scale: readonly [number, number, number]; air: number }>,
  /** World placement: range foot origin, and how far the foot follows the valley's fall per metre of -Z. */
  origin: [-2150, 150, 120] as const,
  fall: 0.08,
};

/** Spruce copses along the meadow rim and the valley floor (one instanced impostor draw). */
export const PINES = {
  count: 3000,
  /** Sunlit spruce: deep alpine emerald, well under the meadow's own green so the treeline reads dark against it. */
  lit: 0x33601f,
  shade: 0x122a0c,
  skyFill: 0x1f4a52,
  /** How far a distant copse pales into the far-meadow air (never to grey haze). */
  air: 0.42,
  /** Scatter window (m): west of the rideable meadow out to the range foot, tiled along the valley. */
  xNear: -215,
  xFar: -1900,
  tileZ: 4600,
  /** Copse scale, smallest to tallest. Neighbours share most of it (`standShare`): young stands and old ones, not a picket line. */
  scale: [0.65, 1.85] as const,
  standShare: 0.72,
  /** Clearings along the rim treeline: the share of its length left open, and their typical length (m). */
  clearing: 0.34,
  clearingLen: 190,
};

/**
 * The grass bank between the wall-walk and the cliff foot (frames 01 and 05). The cliff's shade
 * lies on its upper part with a hard edge; below it a sunlit ribbon runs along behind the merlons.
 * From the meadow the merlons hide the first 18 m of the bank, so the edge sits high enough that
 * the lower half of what shows over them is in sun. Distances are metres uphill of the wall face.
 */
export const EMBANK = {
  /** Mean distance at which the solid cliff shade begins, and how far its skyline edge wanders. */
  shadeFrom: 26,
  wander: 5,
  /** Spur shadows: narrow tongues of the same shade reaching this much further down the bank, on the sun's diagonal. */
  tongue: 11,
  /** Half-width of the shade's edge (m): hard, but not aliased. */
  feather: 0.3,
  /** The bank is lit as open meadow, lifted by this: it never takes the "turned from the sun" slope shade. */
  glow: 1.1,
  /**
   * Uphill of where a wall begins there is no bank, only the open hillside meeting the rock: the
   * cliff's shade lies on it at this fraction. At full depth it painted the shoulder the terrace
   * grows out of as a black mound beside the first turret.
   */
  openHill: 0.4,
};

export const AERIAL = {
  hazeH0Offset: -30, // relative to citadel base
  hazeHs: 60,
  hazeBeta: 1 / 900,
  hazeNear: 150,
  hazeFar: 600,
  hazeMinTransmit: 0.08,
  convergeDist: 1400,
};

export const MEADOW = {
  /**
   * Under the canopy: what the blades grow out of and what shows in the pockets between tufts.
   * Deep alpine forest emerald, trough -> lawn -> sunlit crest.
   */
  ground: [0x152c08, 0x1c390b, 0x23440e] as const,
  /** Blade mid-body, trough -> lawn, and the lift a sunlit crest gives it. */
  body: [0x5e8225, 0x6e962d] as const,
  bodyCrest: 0x86a930,
  /** Sunlit curved tips: restrained in the troughs, chartreuse on the lawn, chartreuse-gold on crests. */
  tip: [0x84a22c, 0x97b536, 0xafc647] as const,
  /**
   * Height inside the canopy, roots -> top of the stand: forest-black undergrowth, deep emerald,
   * the shaded body, then the body and tip colours above (`body`, `tip`). Light dies exponentially
   * into the sward, so the lower half of every column is dark.
   */
  depth: [0x1c340b, 0x2c4c12, 0x40661b] as const,
  /** Where in the column (0 roots .. 1 top) each stop sits: depth[0..2], body, tip. */
  depthAt: [0, 0.09, 0.21, 0.46, 0.9] as const,
  /** Trough -> lawn value of the whole canopy column. */
  depthTone: [0.95, 1.06] as const,
  /** Canopy-as-paint (no blade or shell drawn): height seen looking down into it, and skimming it. */
  paintDepth: [0.72, 1.0] as const,
  /** Painted canopy: the stands' light-and-shade contrast melts away between these distances (m). */
  paintFade: [110, 320] as const,
  /**
   * Stand domes (1.5-4.5 m clumps, baked in tsl/wind `clumpTexture`): light multiplier of the flank
   * turned away from the sun and the flank facing it; and what the crease between stands keeps.
   */
  dome: [0.82, 1.3] as const,
  crease: 0.82,
  /** Shell canopy: layers, height of the lowest and the highest shell above the ground (m). */
  shellLayers: 8,
  shellH: [0.035, 0.4] as const,
  /** How fast a skimming eye's view saturates in a layer (Beer-Lambert path scale). */
  shellExtinct: 0.8,
  /** How far the tyre's trench sinks the shell canopy (the blades carve the walls). */
  shellPress: 0.42,
  /** Fibre cell (m): one tapering strand per cell, about a thumb's width apart. */
  shellFiber: 0.034,
  /** The shells hand the canopy to terrain paint between these camera distances (m). */
  shellFade: [150, 205] as const,
  /** Upper shells fade in over these camera distances (m): nearer, the hero leaves are the canopy. */
  /** A leaf tuft's height in one (pocket, crown) where the lens skims the sward and the tuft relief is eased out. */
  tuftSkimH: [0.82, 1.08] as const,
  shellNear: [7, 18] as const,
  /** The canopy height (0..1) the floor layer is at least coloured as near the lens. */
  shellNearFloorS: 0.16,
  /** Height (m) added far off to a shell layer in the canopy's own-shade test: the distant sward is one lit surface. */
  shellFarVis: 0.14,
  /** Where (m) the meadow's shells give way to the terrain's painted canopy, and how much that depth wanders by patch (m). */
  shellGiveOut: [140, 200] as const,
  shellGiveOutJit: 40,
  /** The sunlit shells' brightness far off, in one, and where (m) it eases in: meets the terrain's painted canopy. */
  shellFarLift: 1.15,
  /** The canopy height (0..1) every shell layer is at least coloured as, far off. */
  shellFarS: 0.72,
  shellFarLiftAt: [30, 90] as const,
  /** How much farther out (m) the top shell layer comes in than `shellNear`. */
  shellNearTop: 0,
  /** The near and far edge of the shells' fibre detail (m): beyond it they are coverage alone. */
  fibreFar: [16, 40] as const,
  /** Field faces turned from the sun (the back of a swell) sit this much deeper. */
  slopeShade: 0.93,
  /** Travelling cloud-and-sun dapples: drift speed along the wind (m/s) for the two layers. */
  dappleDrift: [2.4, 4.2] as const,
  /** Wind swells: roller spacing along the wind and crest length across it (m). */
  swell: [24, 38] as const,
  /** Grazing sheen and the light a backlit blade lets through. */
  sheen: 0xc2d646,
  sheenMix: 0.16,
  backlit: 0.5,
  /** Sunlight through a thin leaf (dual-lobe), and how much of it the eye gets. */
  translucent: 0xcbe858,
  translucentGain: 0.34,
  gust: 0xcfe070,
  gustGain: 0.22,
  /** Blade rounded cross-section: each half of the leaf's normal is turned this far (deg) about its spine. */
  bladeRound: 35,
  /** How much a blade's own facing lights it against how much the stand's dome does. */
  bladeFace: 0.1,
  /** Cast shadow on grass, root -> tip: velvety forest-green-black, almost one value. */
  shadow: [0x141d05, 0x24300a] as const,
  /** Sky-lit variation inside a cast shadow (darkest, lightest multiplier): the shaded sward keeps its blades. */
  shadeVary: [0.5, 1.4] as const,
  /** The cool sky-lit mark a shaded tuft-top sometimes catches, and how far it goes. */
  shadowCool: 0x222e78,
  shadowCoolAmt: 0.25,
  /** A white flower in cast shadow, lit by the sky alone. */
  flowerShade: 0x443ed2,
  /** Noise cut of the blue pools under shaded flower patches (higher = fewer, smaller). */
  flowerShadePool: [0.6, 0.76] as const,
  /** How far a shaded drift pocket tints the canopy toward it. */
  // 0: the shells carry no blue. A tint lying in the layers stretched, on a steep bank or a skimmed
  // slope, into long paint-like bands; the cool accents in shade are the flower heads themselves.
  flowerShadePatch: 0.42,
  /** Share of a shaded flower head kept (opacity) at a patch's edge and at its heart. */
  flowerShadeKeep: [0.7, 1.0] as const,
  /** Brightness of a clump's outer heads against its heart. */
  flowerRimDim: 0.78,
  /** Share of tufts whose tips in shade catch the blue sky. */
  shadowCoolShare: 0.08,
  /** Contact shade where a wall or the bike meets the grass (multiplier depth, 0..1). */
  contactWall: 0.42,
  contactRider: 0.55,
  /** Parted tyre furrow: the shaded undergrowth the rear wheel exposes. */
  trail: 0x172a05,
  /** How dark the bare corridor floor goes (fraction of the way from the canopy colour to `trail`). */
  trailDark: 0.9,
  /** The parted channel's own shade (its walls stand over it), as a multiplier depth. */
  trenchShade: 0.92,
  /** How strongly the crease's lips are lit / shaded by the side they lean to (fraction). */
  lipLight: 0.05,
  /** The corridor's shoulders: how far they dip toward the groove, and their shade. */
  shoulderDip: 0.26,
  /** How much of the shoulder is laid flat (in bites), and the share of shoulder tufts leaning outward (the rest lean in across the cut). */
  shoulderLaid: 0.3,
  shoulderInward: 0.62,
  shoulderShade: 0.12,
  /** Middle-distance gold: the colour sunlit grass lifts toward, the distances (m) it rises over, and how far. */
  farGold: 0xa8bc3e,
  /** ...measured from the lawn it lifts (the gain is farGold / farGoldFrom, in linear light). */
  farGoldFrom: 0x6a8827,
  farGoldAt: [10, 40, 110, 240] as const,
  farGoldAmt: 0.25,
  /** ...and what is left of it looking down into the grass (see tsl/wind `skim`). */
  farGoldDown: 0.45,
  /** Skim: |cos| of view against the field normal at which the eye is fully skimming / fully looking down. */
  skimAt: [0.08, 0.3] as const,
  /** Pale patches: colour, how far they take the tops, noise cut (open field, inside a drift), fade-in distances (m). */
  patch: 0xdce08a,
  patchAmt: 0.32,
  /** Broad low-contrast strokes of the far sward: colour and strength. */
  farStroke: 0xb4cc48,
  farStrokeAmt: 0.22,
  /** The far sward's grain (tsl/wind `swardGrain`): strength, and the distances (m) it comes in over. */
  grainAmt: 0.3,
  grainFrom: [14, 40] as const,
  patchCut: [0.7, 0.62] as const,
  /** The broad field that gathers pale patches into groups: noise cut and scale (m). */
  patchGroup: [0.52, 0.7] as const,
  patchGroupScale: 11,
  patchNear: [26, 60] as const,
  /**
   * The trench the tyres carve: seconds until the grass has fully sprung back, half-width (m) of
   * the flattened corridor, and how far out the grass beside it is shouldered aside as the bike passes.
   */
  trailRecover: 2.9,
  trailCore: 0.148,
  trailShoulder: 0.46,
  /** Ragged edge of the furrow (m): how far a blade's own reading of the trail wanders. */
  trailRag: 0.17,
  /** Wildflowers: soft warm cream, and pale buttercup. */
  // (white, not cream: in the reference's least-blurred frame the heads are white; the cream of its
  // moving frames is that white smeared into the green by the motion blur, which ours does as well)
  daisy: 0xf0f6d2,
  /** The outer face of a sunlit head: the pale green of the tips round it; where on the head's radius it takes over; and how far the face thins out there. */
  flowerFace: 0xa9c868,
  flowerFaceAt: [0.25, 0.8] as const,
  flowerFaceThin: 0.45,
  /** How far the most tipped single head turns from face-up toward the lens (0..1). Low: heads lie flat, and read as broad low dabs. */
  flowerTilt: 0.52,
  /** The least any single head turns toward the lens: none lies so flat it shows as an edge-on sliver. */
  flowerTiltMin: 0.28,
  /** Value spread of shaded heads: most dim, the odd one a bright violet-blue centre. */
  flowerShadeVary: [0.6, 1.6] as const,
  /** Value spread of the heads (darkest, brightest). */
  flowerVary: [0.86, 1.0] as const,
  buttercup: 0xefe48c,
  daisyCenter: 0xe8cf52,
  /** The occasional cream-gold fleck (and the pump-face line hint): muted, never a yellow drift. */
  fleck: 0xe6d98a,
  /** Share of heads that are buttercups. */
  buttercupShare: 0.22,
  /** The drift mask: noise cut (lo, hi). Raising lo shrinks the drifts. */
  driftCut: [0.33, 0.47] as const,
  /** How much a drift tints the far canopy cream where the heads are too small to draw. */
  driftTint: 0.36,
  /** ...and how much of it reaches the tips right by the lens, where the heads are drawn too. */
  driftNear: 0.34,
  /** The warm pale light the canopy between a drift's heads catches. */
  driftGlow: 0xc2d658,
  /** How far a drift warms the tops: beside the lens, and once its heads are too small to resolve; and over which distances (m). */
  driftPatch: [0.03, 0.22] as const,
  /** A patch's cream heart: how far the canopy goes to the heads' colour there, and the distances (m) it comes in over. */
  driftHeart: 0.26,
  /** How much of the drift's warmth the leaves' tips take, and how dark the grass under a patch's heart goes. */
  leafGlow: 0.3,
  heartPocket: 0.96,
  driftHeartAt: [3, 9] as const,
  /** Flower-site density at a patch's edge and at its heart (multiplier). */
  heartDensity: [0.45, 2.0] as const,
  /** How much fuller the floret knots stand at a patch's heart. */
  heartKnot: 1.4,
  /** Head size and gathering at a patch's heart (near field). */
  heartHead: 1.25,
  heartPull: 0.15,
  /** At distance, how much a heart's heads grow and how far they spread from their cluster (negative = outward). */
  heartFarHead: 1.5,
  /** Brightness of a far head against a near, nestled one. */
  farHeadBright: 1.1,
  /** Where above a patch's edge (noise units) its heart begins and is full: lower = more, larger hearts. */
  heartCut: [0.02, 0.09] as const,
  /** Which patches carry a heart: noise cut and scale (m) of the broader field that gates them. */
  heartGate: [0.46, 0.62] as const,
  heartGateScale: 5.3,
  /** A heart eases back to ordinary heads between these distances (m). */
  heartFarEase: [30, 56] as const,
  /** Far heads thin out, one by one, between these camera distances (m). */
  flowerFarThin: [34, 74] as const,
  /** Share of a heart's canopy tint that stays far off, as a yellow-green lift. */
  driftHeartFar: 0.32,
  heartFarSpread: -0.9,
  /** Far heads: pixel-radius floor for the smallest and the largest of a cluster's leading heads, and how far they gather to its centre. */
  farHeadPx: [2.4, 4.4] as const,
  farHeadPull: 0.62,
  /** Weight of the old stippled-disc knot (0: plain overlapping heads). */
  cushionStipple: 0,
  driftPatchAt: [5, 24] as const,
  /** Far pockets between drifts (share of a drift's), and how far the far tint goes to the heads' cream. */
  driftFarFloor: 0.45,
  /** Noise cut for a far patch between drifts and inside one (higher = less of the ground in bloom). */
  driftPocketCut: [0.61, 0.56] as const,
  driftFarCream: 0.45,
  /** Far patches thin away between these distances (m). */
  driftPatchThin: [9, 24] as const,
  /** Flower head radius (m), and the floor (pixels) below which a head fades instead of shrinking. */
  flowerR: [0.032, 0.052] as const,
  /** Share of a cluster's heads kept. */
  flowerKeep: 0.17,
  flowerMinPx: 0.9,
  /** Flowers per cluster, and a cluster's radius (m). */
  flowerCluster: 20,
  clusterR: [0.09, 0.32] as const,
  /** Share of flower sites kept outside the drifts... */
  flowerScatter: 0.44,
  /** Flower islands: distances (m) over which a cluster turns into one island, how much its heads swell and gather, and its colour. */
  flowerIsland: [5, 18] as const,
  flowerIslandGrow: 2.4,
  flowerIslandCover: 0.9,
  /** The cushion a cluster becomes past arm's reach: its radius against the cluster's, florets across it, and the opacity of the warm light between them. */
  cushionScale: 0.8,
  /** How far a knot turns to face the lens (0 flat on the canopy .. 1 a billboard). */
  cushionTilt: 0.36,
  cushionFlorets: 8,
  cushionGlow: 0.18,
  /** Where the cushion's uneven highlights begin and are solid (noise cut): lower = more of the cushion in bloom. */
  cushionKnots: [0.36, 0.56] as const,
  /** How many of a cluster's heads become its knots past arm's reach. */
  cushionKnotCount: 3,
  /** Knots a cluster keeps at its patch's edge, and the share of knots kept far off. */
  cushionKnotEdge: 1.4,
  cushionFarKeep: 0.72,
  /** A knot's opacity in cast shadow. */
  cushionShadeCover: 0.8,
  /** How far a shaded head at a patch's edge goes to the sky-lit blue (a heart's goes 0.82). */
  flowerShadeEdge: 0.76,
  /** ...growing this much between these camera distances (m). */
  cushionFarGrow: 2.0,
  cushionFarAt: [18, 50] as const,
  flowerIslandPull: 0.25,
  flowerIslandCol: 0xe9eec4,
  /** ...and inside a drift. */
  flowerDrift: 0.6,
  /** Blade height (m, before the stand's height) and half-width at the root (m). */
  bladeH: [0.2, 0.42] as const,
  /** Seed stalks: share of near tufts that send up stems, their height and width in one (of a tuft's), their lean in one, and how pale their heads go. */
  /** Where a flower head stands in its stand's height (lowest, highest; 1 = the tips). */
  flowerStand: [0.8, 1.25] as const,
  /** Share of tufts on the tyre's line that are not crushed, and how much of the furrow's dark their tips escape. */
  trailStragglers: 0.22,
  /** How much darker the tyre's line is than the grass round it inside a cast shadow. */
  trailShadeDark: 0.4,
  /** Fine lateral wander (m) of the shell bed's reading of the trail: the corridor's bitten edge. */
  trailBite: 0.22,
  trailTipLit: 0.18,
  /** A tuft's fan: leaf heights in one of the leader's (shortest, tallest), how wide it opens (narrowest, widest, in one), how far off-centre it can sit (share of its leaves), each leaf's bend in one (least, most), and the tip's taper exponent (broad, needle). */
  fanH: [0.42, 0.98] as const,
  fanOpen: [0.4, 1.3] as const,
  fanSkew: 0.3,
  fanBend: [0.7, 2.1] as const,
  fanTip: [0.35, 0.7] as const,
  /** Lean groups: size (m) of a stretch of sward that leans together, a tuft's lean (upright, laid over), and its value (upright, laid over: the laid-over show their lit faces). */
  leanGroup: 0.55,
  leanRange: [0.1, 0.66] as const,
  leanLit: [0.78, 1.24] as const,
  /** A leaf's value by which way it splays in its tuft (away from the sun, toward it). */
  tuftFlank: [0.95, 1.04] as const,
  /** Size (m) of the clumps bitten out of the furrow's shoulder. */
  shoulderBite: 0.3,
  /** Where far leaves and ridge tussocks give out varies by this much (m) over patches this size (m). */
  fadePatch: 30,
  ridgeFadeJit: 90,
  farFadeJit: 50,
  /** A flower head's size within arm's reach of the lens (in one), how far its tilt wanders from the lens direction, and a single head's opacity in cast shadow. */
  flowerNearSize: 0.8,
  /** Distance (m) from the lens within which flower heads thin away. */
  flowerLensClear: [1.6, 4.2] as const,
  flowerTiltSpread: 1.6,
  /** Flowering patches (tsl/wind `bloomIn`): size (m), how hard the share of ground maps to the noise cut, share of sites flowering inside one, and how much of the patch light its grass takes. */
  bloomScale: 1.9,
  bloomSpread: 0.5,
  bloomFill: 0.95,
  bloomLit: 0.85,
  /** Skews: how many heads sit low among the leaves (higher = more), and how few are tipped up to face the lens (higher = fewer). */
  flowerStandSkew: 1.6,
  /** The same skew at a patch's heart (below one: most heads high), and how much of the flowers' light the tips there take. */
  flowerStandHeart: 0.55,
  heartGlow: 0.8,
  /** The warm lift (r, g, b) the grass of a flowering patch takes, and the drift value over which the patch round a heart shares it. */
  patchLift: [1.18, 1.1, 0.9] as const,
  /** The least a flowering patch's grass is lit (colour, and how far toward it). */
  patchFloor: 0x98aa3c,
  patchFloorAmt: 1.0,
  patchFloorAt: [7, 30] as const,
  patchLitDrift: [0.62, 0.9] as const,
  patchLitRound: 0.25,
  flowerTiltSkew: 1.3,
  /** Far masses (tsl/wind `farMass`): size (m), noise cut, where they come in (m), and the colour multiplier inside one. */
  /** Far bloom (tsl/wind `farBloom`): colour, strength, blob size (m), noise cut (open field, in a drift), and where it comes in (m). */
  farBloom: 0xd4de78,
  farBloomAmt: 0.5,
  /** Size (m) of the pieces a bloom patch breaks into, and the noise cut between piece and gap. */
  farBloomPiece: 1.6,
  farBloomBreak: [0.48, 0.6] as const,
  farBloomScale: 6.5,
  farBloomCut: [0.56, 0.46] as const,
  farBloomAt: [38, 80] as const,
  farBloomEase: [120, 220] as const,
  farMassScale: 13,
  farMassCut: [0.38, 0.6] as const,
  farMassAt: [75, 130] as const,
  farMassTint: [0.78, 0.88, 0.8] as const,
  headShadeCover: 0.72,
  stalkShare: 0.03,
  stalkTall: 1.75,
  stalkW: 0.7,
  stalkLean: 0.8,
  stalkPale: 0.85,
  bladeW: [0.012, 0.021] as const,
  /** Leaf, tuft value spreads (darkest, brightest multiplier). */
  leafVary: [0.92, 1.06] as const,
  /** Near leaves: value spread, and the pale sun-catching ones (colour, share of leaves, strength). */
  leafVaryNear: [0.9, 1.06] as const,
  /** The near sward's body: value of a leaf below its lit tip (and of the shell bed), where on the leaf's height the tip's light takes over, and where (m) it eases out. */
  nearBody: 0.58,
  /** The same within arm's reach of the lens, and where (m) it gives way to `nearBody`: the grass at the lens's feet is seen from above, into its lit leaves; the body colour belongs to the stretch beyond, where patches of flowering grass must stand lighter than their surroundings. */
  nearBodyClose: 0.72,
  nearBodyCloseAt: [3, 10] as const,
  /** Value of a near leaf's tip (in one). */
  nearTip: 0.48,
  /** The body's hue shift (r, g, b multipliers): greener, less olive. */
  nearBodyTint: [0.84, 1.02, 0.92] as const,
  /** Patch-scale light and dark of the near sward (tsl/wind `nearMottle`): darkest and lightest multiplier, patch size (m), where it eases out (m). */
  mottle: [0.84, 1.3] as const,
  mottleScale: 1.5,
  mottleFar: [30, 110] as const,
  nearBodyTip: [0.5, 0.95] as const,
  nearBodyAt: [8, 100] as const,
  glint: 0xd3e68a,
  glintShare: 0.025,
  glintAmt: 0.35,
  tuftVary: [0.93, 1.07] as const,
  /** A tuft's own shade and lit crown (multiplier), by which side of the tuft a leaf stands on. */
  tuftShade: [0.86, 1.08] as const,
  /** The lowest point of the canopy colour column a drawn leaf takes (0 roots .. 1 tip). */
  leafFloor: 0.1,
  /** The same floor for the far leaves: they stand in for the lit top of a sward too far off to see into. With the near floor they were drawn root-dark, a dull band across the meadow 25-50 m out. */
  farLeafFloor: 0.5,
  /** Root spread of a tuft's leaves (m). */
  tuftRoot: 0.05,
  /** Hollows (tsl/wind `hollowAt`): size (m), noise cut (higher = fewer), where they fade (m); leaf height and shade in one, lip height, and the shell bed's height in one. */
  hollowScale: 1.55,
  /** How far (m) a tuft's reading of the hollow wanders from its root, and how far the lip's leaves lean over the pocket. */
  hollowRag: 0.55,
  hollowLean: 0.5,
  hollowCut: 0.64,
  hollowFar: [24, 44] as const,
  hollowHeight: 0.88,
  hollowShade: 0.8,
  hollowLip: 1.5,
  /** How far behind a hollow (m, away from the lens) its lip of taller grass stands. */
  hollowLipReach: 0.32,
  hollowBed: 0.85,
  /** Share of tufts in a hollow that stand through it. */
  hollowStray: 0.4,
  /** How far up the canopy colour column a drawn leaf's tip reaches (1 = the full sunlit top). */
  leafTop: 0.84,
  /** Tuft-scale relief (tsl/wind `tuftField`): stand height in a pocket and on a crown, a pocket's shade, and where it melts (m). */
  tuftPocket: [0.4, 1.2] as const,
  /** Curve on the tuft field for leaf height (>1: narrower crowns, wider pockets). */
  tuftCurve: 1.1,
  /** The shell bed seen in the gaps between tufts when skimmed: its tuft-field value and sun term (both low = dark interior), and where it returns to the canopy mean (m). */
  bedGap: [0.42, 0.36] as const,
  bedGapFar: [20, 36] as const,
  tuftPocketShade: 0.74,
  /** How much of the tufts' height relief the shell canopy takes (pocket, crown). */
  shellTuft: [0.66, 1.03] as const,
  /** |cos| of view against the field normal below which the shells show no tuft pattern, and above which all of it. */
  shellTuftSee: [0.16, 0.42] as const,
  /** Layer-height jitter, in layer spacings, and the cells per metre it is hashed on. */
  shellJitter: 0,
  shellJitterCells: 55,
  /** A tuft's shaded flank and its sun-facing flank (multiplier); the step (m) toward the sun and the field slope that separate them; and how much crest colour the lit flank gains. */
  tuftLit: [0.56, 1.3] as const,
  tuftLitStep: 0.14,
  tuftLitSlope: 0.16,
  tuftLitCrest: 0.7,
  tuftFieldFar: [10, 26] as const,
  /** Height of the grass in the creases between stands (fraction): groups with spaces between. */
  creaseHeight: 0.84,
  /** Height of the lowest part of a stand, in one of its tallest. */
  standLow: 0.62,
  /** Domain warp of the stand cells (m). */
  clumpWarp: 2.2,
  /**
   * Hero sward: dense five-segment silk leaves packed round the lens and the bike (patch side and
   * how far ahead of the camera its centre sits, m), thinning smoothly into the mid sward.
   */
  heroBlades: 5,
  heroCount: 190_000,
  heroPatch: 20,
  heroAhead: 6,
  /** Mid sward: tufts of `tuftBlades` four-segment leaves. */
  tuftBlades: 4,
  bladeCount: 340_000,
  bladePatch: 66,
  bladeAhead: 24,
  /** The mid sward hands off to the shells between these camera distances (m). */
  bladeFade: [30, 46] as const,
  /** How much (m) the depth at which the tall blades give out wanders by patch. */
  bladeFadeJit: 22,
  /** Leaves per far tuft. */
  farBlades: 3,
  /** Far strokes: single leaves carrying blade texture over the shells out to ~150 m. */
  /** Ridge ring: tussocks of `ridgeBlades` leaves, their height (m), the patch they wrap in and its lead (m), and their fade (in from, full by, out from, gone by; m). */
  ridgeCount: 900_000,
  /** Value spread of the ridge tussocks (darkest, brightest): wide, so they read against the canopy behind. */
  ridgeVary: [0.88, 1.07] as const,
  /** A ridge tussock's shaded body (multiplier), its seed-head colour and how far the tip goes to it, and the noise cut of the stands it grows in. */
  ridgeBody: 1.0,
  ridgeTip: 0xc2d85c,
  ridgeTipAmt: 0.12,
  ridgeStand: [0.4, 0.54] as const,
  /** Size (m) of a stand of ridge tussocks, and a tussock's value on the stand's lee side and its sun side. */
  ridgeStandSize: 6.5,
  ridgeStandLit: [0.76, 1.03] as const,
  ridgeBlades: 7,
  ridgeH: [0.45, 0.95] as const,
  ridgePatch: 460,
  ridgeAhead: 170,
  ridgeFade: [30, 90, 120, 230] as const,
  /** Where (m) a ridge tussock eases to the plain lit sward's value, and that value. */
  ridgeFarAt: [55, 110] as const,
  ridgeFarV: 0.98,
  ridgeFarFloor: 0.65,
  /** Share of ridge tussocks standing once fully in. */
  ridgeDensity: 0.8,
  /** The lowest point of the canopy colour column a ridge leaf takes: body green, never the dark roots. */
  ridgeFloor: 0.58,
  /** A ridge leaf's minimum half-width in pixels: far off a tussock must stay a visible mark. */
  ridgeMinPx: 1.0,
  /** How far a ridge leaf bends, in one (of a near tuft's bend), and its half-width (m). */
  ridgeBend: 0.8,
  ridgeW: [0.07, 0.13] as const,
  tuftCount: 800_000,
  /** Far strokes are gone between these camera distances (m). */
  farFade: [50, 105] as const,
  tuftPatch: 170,
  tuftAhead: 66,
  flowerCount: 1_000_000,
  flowerPatch: 130,
  flowerAhead: 52,
  windDir: [-0.35, -0.94] as const,
  windSpeed: 5.5,
  /** Stone deck / path colour for course-map surface 1 (alabaster causeway). */
  pathStone: 0xe9e3dc,
};

export const RIDER = {
  suitLit: 0xf4f5f8,
  suitHalf: 0xc5cff0,
  /** The cloth's shadow side: luminous cobalt-periwinkle, never grey. */
  suitShade: 0x6b82d4,
  suitShadeSkyMix: 0.22,
  suitFold: 0x5d77cf,
  /** How far a baked fold pulls sun off the cloth, and where in the AO a fold begins / is deepest. */
  suitFoldDepth: 0.86,
  suitFoldAo: [0.99, 0.66] as const,
  /** Where on the sun term the cloth passes shade -> lilac half-tone -> lit: a broad painted half-tone band. */
  suitHalfBand: [0.1, 0.2, 0.34] as const,
  /**
   * The white kit's own key light: the sun swung this many degrees round toward the rider's
   * right-front (about the vertical). The true sun stands right-rear, which lights the back the
   * chase camera looks at and leaves the suit one flat pale value; turned, the back and trousers
   * fall into the cobalt-periwinkle shade and the right shoulder, sleeve and hip take the white
   * (frame 05). Cast shadows on the cloth still come from the true sun.
   */
  suitKeyTurn: 10,
  /** Sun the kit keeps under the rider's own and the cape's shadow in open sun (the cape is a single layer of silk). */
  suitUnderCape: 0.75,
  /** Hair fibre: melanin gradient root -> tip, and the Marschner lobe set (Karis form). */
  hairRoot: 0x3c2210,
  hairTip: 0xc08a3e,
  hairRoughness: 0.44,
  /** Cuticle tilt (rad): R shifts 2x toward the root, TRT 4x toward the tip. */
  hairShift: 0.035,
  hairScatter: 0.62,
  hairR: 1.5,
  hairTRT: 2.4,
  hairTT: 1.4,
  /** Strands are widened in the vertex stage to at least this many pixels (root; tips taper to 30%). */
  hairMinPx: 0.8,
  skinLit: 0xe8b48c,
  skinShade: 0x9a6a55,
  hairLit: 0x8c6232,
  hairShade: 0x4a3114,
  bootLit: 0x3a2e22,
  bootShade: 0x2a2118,
  frame: 0x2957d8,
  frameShade: 0x1d3a99,
  frameEdge: 0xd8e6ff,
  tireGumLit: 0xc98a32,
  tireGumShade: 0x8a5a1e,
  tread: 0x2c2822,
  metalLit: 0xc8d0e6,
  metalShade: 0x5c6aa8,
  trim: 0x2a2a30,
  trimShade: 0x1c2c2b,
};

export const CAPE = {
  fold: 0xa83a08,
  /** A fold seen against the light: two or three layers of silk, deep crimson. */
  foldDeep: 0x8a1f0a,
  mid: 0xd94a14,
  lit: 0xef5622,
  under: 0x7a3206,
  /** Sunlight through a single layer: orange-crimson. */
  trans: 0xff6a2c,
  transGain: 0.62,
  sheen: 0.22,
  hem: 0xff8a4a,
  laneTint: 0xc23f12,
  laneDim: 0.78,
};

export const FX = {
  windLine: 0xeaf0ff,
  /** Whisper-thin: a hint of moving air, never a UI circle. */
  ringOpacity: 0.2,
  /** A ring dissolves as it nears the camera (m): a clean circle ahead, never a loop scribbled across the frame. */
  ringFade: [16, 34] as const,
  /**
   * And with distance: a ring comes in between `ringFar[1]` and `ringFar[0]` m, about two seconds
   * of riding out. Any further and it is seen against the meadow rather than the sky, where a
   * hairline loop reads as a grey circle drawn on the grass (the one in the wide still stood 54 m off).
   */
  ringFar: [38, 62] as const,
  ringTube: 0.012,
  stoneDust: 0xdad8f2,
  chips: 0xfff6d8,
  petal: 0xf5f6d8,
  grass: 0x6f9a2c,
  chalk: 0xeaf0ff,
  bird: 0xf7f8ff,
  /** Flocks roosting on the battlements and cliff ledges take off when the rider comes this close (m). */
  birdFlush: 60,
  birdShade: 0xaab4e8,
  ghost: 0xcdc6fa,
  ghostBody: 0xf4f2ff,
};

export const HUD_COLORS = {
  text: '#ffffff',
  shadow: '#2E3B91',
  hairline: '#ffffff',
  hairlineTrack: 'rgba(255,255,255,0.28)',
  accentLilac: '#CDC6FA',
};

export const SHADOW = {
  dynamicSize: 4096,
  dynamicWidth: 72,
  dynamicDepth: 300,
  citadelSize: 4096,
  /** Penumbra radius on the light plane (m): the dynamic map near the rider, the static Citadel bake. */
  penumbra: 0.08,
  /** Vogel-disk PCF taps: surfaces, and the (far more numerous, far thinner) grass blade fragments. */
  taps: 12,
  /** Grass uses a fixed disk of bilinear taps (no per-pixel rotation): a smooth, noise-free edge. */
  groundTaps: 5,
  bladeTaps: 3,
  citadelPenumbra: 0.45,
  /** Grass shadow tone blend distance (dynamic -> ceiling). */
  blendStart: 40,
  blendEnd: 48,
  normalBias: 0.036,
  depthBias: 0.03,
  /**
   * The wide fortress map: a strip of the rampart `wideWidth` m long on the light plane and
   * `wideHeight` up the sun's slope (at 4096 px: 13.7 cm x 6.8 cm a texel). It is fitted to the
   * wall `wideAhead` m down-course of the camera and redrawn only after `wideStep` m of travel.
   */
  wideSize: 4096,
  wideWidth: 560,
  wideHeight: 280,
  wideDepth: 680,
  wideAhead: 220,
  wideStep: 40,
  /** Border fade of the map itself, as |uv - 0.5|: a safety net behind the camera-distance fade. */
  wideEdge: [0.44, 0.5] as const,
  /**
   * Receivers take the wide map out to `wideFade[0]` m from the camera and have let go of it by
   * `wideFade[1]`. Both sit inside what the strip still covers when a refit is due, so the refit
   * never shows; past it the far rampart is lit by its form alone, as it always was.
   */
  wideFade: [400, 455] as const,
  wideTaps: 6,
  widePenumbra: 0.28,
  /** Receiver offsets in texels (the texel is `wideWidth / wideSize`). */
  wideNormalBias: 1.25,
  wideDepthBias: 1.5,
};

export const POST = {
  kneeStart: 0.9,
  grain: 0.006,
  /** Contrast-Adaptive Sharpening (AMD FidelityFX CAS) strength in the display pass (0 = off, 1 = max). */
  sharpen: 0.42,
  bloomThreshold: 1.0,
  bloomStrength: 0.2,
  bloomRadius: 0.32,
  blurSpeedLo: 15,
  blurSpeedHi: 34,
  blurMaxFrac: 0.05,
  blurRiderRadius: 0.18,
  /** The blur lives in the periphery: nothing inside `blurInner` of the rider (frame heights), full by `blurOuter`. */
  blurInner: 0.4,
  blurOuter: 0.9,
  msaa: 4,
};

/**
 * Citadel transform in world space (tuned against frame_01 and blender/citadel/review_compare).
 * The meadow's lines see the Mega-Arch from 13 to 18 degrees left of straight up the valley. Yawed
 * +11, its axis points 24 to 29 degrees to their right, and the throat is seen from the left, as
 * frame 01 has it: the seven stepped orders are 52 m deep for 17 m of radius, so from there the
 * near (left) jamb closes to one sunlit rim and the far (right) jamb opens into seven separate
 * rings across a quarter of the arch's width. (At -12 the view was square on and the rings showed
 * only as hairlines on the left; past +20 the far jamb starts to close the opening.) The inner
 * spire stands where the asset has it, 61 m east of the axis: from the left that is the right of
 * centre of the opening. The escarpment swings in to the arch's right pier
 * (world/course/descent `cliffLine`).
 */
export const CITADEL_PLACEMENT = {
  pos: [90, 20, -3720] as const,
  rotY: (11 * Math.PI) / 180,
  scale: 2.3,
};
