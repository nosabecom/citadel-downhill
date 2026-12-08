// The far horizon: the western alpine range and the spruce forest on the valley floor.
// Hex values are sRGB display values (config rule: no literal colour outside config/).
// Split out of look.ts so the horizon can be tuned without touching the shared look file.

/**
 * The western range (frames 11 and 14): sunlit neve slashed against saturated cobalt rock, and the
 * lilac air pooled in the troughs between the tiers rather than laid evenly over the whole massif.
 */
export const ALPINE = {
  /**
   * Rock: sunlit face, sky-shadow flank, and the gullies. One cobalt-lilac family, never grey, and
   * set where the air would have it at 2 km: the nearest massif is the first step of the same
   * gradient the ranges behind it finish, not a saturated cut-out in front of them.
   */
  rockLit: 0x6a82e8,
  rockShade: 0x4560d4,
  cavity: 0x334bc0,
  /**
   * Neve in sun and in sky shadow. Sunlit snow is a lilac-white, a full step under paper white:
   * against this sky pure white reads as a hole in the picture. Its shade is the rock's own blue,
   * paler, so a snowfield turns from light to shade through one family.
   */
  snowLit: 0xe9ebff,
  snowShade: 0xa8b6f6,
  /** Light modelling inside a sunlit snowfield, from a plane turned off the sun -> square to it. */
  snowBody: [0.8, 1.03] as const,
  /** Half-width of the snowline's turn, in snow-field units: a feathered painted edge, never a cut-out. */
  snowSoft: 0.035,
  /** The air the range stands in: lilac pooled at the foot, periwinkle higher up the faces. */
  haze: 0xcfc9fa,
  hazeHigh: 0xa4b4f6,
  /** Mist: e-folding height above the range foot (m), and the distance the air thickens over (m). */
  hazeH: 95,
  hazeDist: 5200,
  /** How much the far-distance term veils the upper faces (the low mist is separate). */
  hazeUpper: 0.1,
  /** Extra air per depth tier inside one massif (front ridge, middle, back peaks). */
  tierAir: [0.0, 0.12, 0.26] as const,
  /** Air in front of the near massif itself: it stands 2 km off, already a little into the lilac. */
  nearAir: 0.16,
  /** Air in front of the mirrored far end of the near range (4 km further down the valley). */
  farEndAir: 0.3,
  /** How hard a receding tier's value range closes before the air takes it (0..1). */
  recedeFlatten: 0.8,
  /**
   * Procedural relief laid over the baked 2K maps so the range holds detail past its texel size:
   * wavelengths (m) of the strata bands and the erosion fbm, and the bump strength. Octaves fade
   * out once their wavelength drops under `fadePx` pixels, so nothing shimmers.
   */
  strataLen: 26,
  reliefLen: 140,
  relief: 1.5,
  fadePx: 2.8,
  /** Snow edge noise: wavelengths (m) of the three octaves that break the snowline into ragged ribs. */
  snowNoise: [210, 62, 19] as const,
  /** Snow load: wavelength (m) of the face-to-face variation in how much snow lies, and its strength. */
  snowLoadLen: 520,
  snowLoad: 0.55,
  /** Terminator: wrapped-sun softness. Small = a hard painterly light/shade edge between planes. */
  terminator: [0.1, 0.3] as const,
  /** How much the terminator follows the broad mesh normal (1) rather than the chiselled one (0): whole planes turn. */
  planeBias: 0.6,
  /** Lee aprons: the horizontal facing (x, z) that holds a connected snowfield, and how much snow it adds. */
  leeDir: [0.2, 0.98] as const,
  leeSnow: 0.26,
  /** The near range stands this much taller than the authored mesh. */
  heightScale: 1.3,
  /**
   * The massifs behind it, drawn as further instances of the same mesh (one draw call): how far
   * west of the near range each stands, its slide along the valley, its (x, y, z) scale (negative z
   * mirrors it so no ridge line repeats), and the extra air in front of it.
   */
  back: [
    { west: 1500, along: -900, scale: [1.5, 2.1, 1.25], air: 0.38 },
    { west: 3500, along: -5700, scale: [2.2, 3.1, -1.6], air: 0.6 },
  ] as ReadonlyArray<{ west: number; along: number; scale: readonly [number, number, number]; air: number }>,
  /** World placement: range foot origin, and how far the foot follows the valley's fall per metre of -Z. */
  origin: [-2150, 150, 120] as const,
  fall: 0.08,
};

/** Spruce copses along the meadow rim and the valley floor (one instanced impostor draw). */
export const PINES = {
  count: 3000,
  /** Sunlit bough tops: alpine emerald. */
  lit: 0x2e5a17,
  /** Sun-catching crown shoulder highlight (only on the sun side of each crown). */
  rim: 0x4c8022,
  /** Shadow flank and the forest skirt: near pine-black. */
  shade: 0x091806,
  skyFill: 0x1f4a52,
  /** Per-copse value/hue spread (0 = every copse the same). */
  vary: 0.22,
  /** How far a distant copse pales into the far-meadow air (never to grey haze). */
  air: 0.32,
  /** Mip bias for the atlas (negative = sharper; the gutter is padded to level 3). */
  lodBias: -1.3,
  /** Bough clusters across a copse card, and how deep their light/shade breakup goes. */
  clusters: 11,
  clusterDepth: 0.26,
  /** Crown width spread copse to copse (+-). */
  widthVary: 0.2,
  /** How strongly the meadow-rim belt fills in (higher = a closed hedge). */
  rimDensity: 0.95,
  /** Scatter window (m): west of the rideable meadow out to the range foot, tiled along the valley. */
  xNear: -215,
  xFar: -1900,
  tileZ: 4600,
  /** Copse scale, smallest to tallest. Neighbours share most of it (`standShare`): young stands and old ones, not a picket line. */
  scale: [0.5, 1.8] as const,
  standShare: 0.5,
  /** Clearings along the rim treeline: the share of its length left open, and their typical length (m). */
  clearing: 0.5,
  clearingLen: 150,
  /** Glades inside the stands: share of ground left open, and their size (m). */
  glade: 0.22,
  gladeLen: 38,
};
