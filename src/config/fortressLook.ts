// Fortress masonry and its living cover: every constant `makeFortressStone` and `makeMoss` light by.
// Hex values are sRGB display values (the post knee is identity below 0.9, so they land on screen
// nearly as written).
//
// There is no height band and no painted cap in here. A face is sunlit when its own normal turns to
// SUN_DIR and the dual shadow cascade (near dynamic map + the rampart's wide 480 m map) says the sun
// reaches it; otherwise it is lit by the sky it sees, through a cobalt ramp, and the baked 64-ray AO
// (COLOR_0.r) and block mask (COLOR_0.g) pull joints, embrasures and machicolation arches to black.

export const FORTRESS_SUN = {
  /**
   * Direct sun on masonry: a wrapped lobe on the geometric normal, rolled from shade into full light
   * between `roll[0]` and `roll[1]` so a drum turns from cobalt to cream across its shoulder. The roll
   * is kept wide on purpose: the two triangles of a slightly pillowed block face differ by a few
   * degrees, and a steep roll flips them apart at the terminator (a lit / dark diagonal in every
   * stone). The crisp edges come from the cast shadow, not from here. `wrap` lets the terminator sit
   * a touch past 90 degrees.
   */
  wrap: 0.25,
  roll: [0.04, 0.5] as const,
  /**
   * How much the relief (tangent-normal) normal shades a sunlit stone: a block face tilted to the sun
   * is full cream, one tilted away keeps `reliefFloor` of it, so every course reads stone by stone.
   */
  reliefFloor: 0.8,
  reliefGain: 1.1,
  /**
   * Beyond the wide map (SHADOW.wideFade) a far bay has no traced shadow; there the shoulder of a
   * turret drum below the wall's walk would be lit its whole height. A turret face below this height
   * (m, piece frame) that looks up-course into the wall it stands on is taken as in that wall's
   * shadow, but only where the traced map has let go.
   */
  farWallShadowH: { wall: 0, turretL: 12.7, turretS: 12.7 } as Record<'wall' | 'turretL' | 'turretS', number>,
};

export const FORTRESS_LIT = {
  /** Sunlit limestone, block by block: warm cream -> the palest ivory. */
  stone: [0xfff3e0, 0xfffcf4] as const,
  /** Dressed trim (merlons, cornice, crown course): cleaner and a shade brighter than the coursed stone. */
  trim: 0xfff8ec,
  /** A lit mortar joint: a warm shadowed grey that still draws the course line in full sun. */
  mortar: 0x5e5450,
  /** Old iron-rich discolouration bands in the lime (lit side only, coursed stone only). */
  stain: 0xd8c7a6,
  /** How much the albedo map's own hue and value tint lit stone. */
  tint: 0.7,
  /** GGX sheen gain on sunlit stone (rough limestone: a soft warm graze, never a gloss). */
  spec: 1.4,
};

export const FORTRESS_SHADE = {
  /**
   * Open stone in shade is lit only by the sky. Its exposure E (the sky its relief normal sees, plus
   * block, albedo and weathering variation) runs through this ramp: an underside / downward-tilted
   * deep indigo, the bulk of the courses a saturated cobalt, and sky-facing bevels and chipped tops
   * up into a bright sky blue. [E, colour].
   */
  ramp: [
    [0.0, 0x0e1540], [0.24, 0x18246f], [0.48, 0x223294], [0.7, 0x2f43ae], [0.88, 0x4256c8], [1.04, 0x5a6cde],
  ] as ReadonlyArray<readonly [number, number]>,
  /** Sky term -> E: what a vertical face sees maps near the middle of the ramp. */
  skyAt: [0.3, 0.84] as const,
  /** Up-tilt of the relief normal (vs the geometric face), in E per unit of normal.y. */
  relief: 1.0,
  /** Per-block lean, albedo-luminance lean, bay-sized damp provinces, and a little lift with height. */
  block: 0.5,
  albedo: 0.6,
  province: 0.6,
  height: 0.1,
  /** Trim (kitMat 1) sits this much higher on the ramp: dressed, paler stone. */
  trim: 0.14,
  /** How much the albedo map tints shaded stone (kept low: its grey-brown would mud the cobalt). */
  tint: 0.18,
  /**
   * Crevices: mortar joints (COLOR_0.g = 0) and baked AO below `aoBlack` plunge to velvet green-black;
   * open faces are fully the cobalt from `aoOpen`. Between, AO deepens the stone continuously.
   */
  crevice: [0x060d08, 0x0d1a0f] as const,
  aoBlack: 0.16,
  aoOpen: 0.62,
  /** Under corbels, machicolation arches and every other overhang: the shade falls to this fraction. */
  underside: 0.12,
  /** Ground contact: below `contactH` m the courses sink into the meadow's own shade. */
  contact: 0x0a1709,
  contactH: 2.5,
  contactMix: 0.85,
  /**
   * Rain runoff under merlon gaps (cyanobacteria): a damp near-black stain, not a painted green
   * (the green that pours from the cornice is the hanging moss itself).
   */
  drip: 0x0b1416,
  dripMix: 0.5,
  /** Grazing sky rim on shaded stone. */
  rim: 0.22,
  /**
   * How much a shaded face converges on the sky with distance. Low: at 300 m the rampart is still a
   * dark saturated cobalt line under ivory teeth, not a pale grey ribbon.
   */
  skyConverge: 0.22,
  /** Dielectric roughness: cut block faces, and the smoother dressed trim. */
  roughness: 0.82,
  trimRoughness: 0.7,
};

/** Wall geometry the weathering model keys on (kit units, metres). */
export const FORTRESS_GEOM = {
  walkwayH: 12.69,
  merlonPitch: 1.5,
};

/** VISUAL_BIBLE §7: two-zone living cover on the kit (procedural on masonry, and the Fortress_Moss mesh). */
export const FORTRESS_MOSS = {
  /** Moody pine-olive: green-black damp core -> grazed cushion rim -> sunlit tips only. Never lime. */
  core: [0x0b1606, 0x12220b] as const,
  rim: [0x1a300f, 0x264214] as const,
  tip: [0x2f4c16, 0x3a5a1a] as const,
  graze: 0x2a4716,
  dry: 0x3e4c1a,
  wet: 0x112418,
  /** Wick height (m) and solar thresholds from the growth model. */
  wickH: 1.4,
  wickTop: 2.6,
  sunDry: 0.25,
  sunDamp: 0.15,
  survival: 2.2,
  /** Threshold on the growth field where masonry turns to cover. */
  onset: [0.36, 0.62] as const,
  /**
   * How much of that painted cover still lands on the stone. The thick growth is real geometry now
   * (WallMoss); the film keeps only the fine green-black in the joints and the creeping margins.
   */
  film: 0.5,
};

/**
 * World-space moisture provinces (VISUAL_BIBLE §7), shared bit for bit by the CPU placement of the
 * volumetric moss (WallMoss) and the damp contact bed the stone shader lays under it. A sum of
 * incommensurate sines over (along, y), along = z + 0.37 x: no hash, so float32 on the GPU and
 * float64 on the CPU agree, and no period short enough to read as a repeat down the rampart.
 * [amplitude, k_along, k_y, phase]; the sum is centred on 0.5 and stretched by `contrast`.
 */
export const MOSS_PROVINCE = {
  terms: [
    [0.24, 0.0613, 0, 1.7],
    [0.16, 0.1491, 0, 4.1],
    [0.1, 0.377, 0.21, 2.3],
    [0.07, -0.11, 0.55, 0.6],
    [0.05, 0.83, 0.13, 5.2],
  ] as ReadonlyArray<readonly [number, number, number, number]>,
  /** Bare <- contrast[0] .. contrast[1] -> fully damp. */
  contrast: [0.14, 0.68] as const,
};

/**
 * Volumetric wall moss (WallMoss): instanced bryophyte cushions, hanging moss curtains and ledge
 * sedge, placed on the real kit surfaces. Sizes in metres.
 */
export const WALL_MOSS = {
  /** Candidate surface samples per square metre of meadow-facing masonry. */
  sampleDensity: 15,
  /** Samples per square metre over the soil bank (grass tufts and the moss creeping off it). */
  turfDensity: 4.6,
  /** Capillary base surge: height above the meadow it wicks up (e-fold), and where it stops. */
  wickH: 1.25,
  wickTop: 3.4,
  /** Tongues: vertical mortar channels carry it this much higher (e-fold, m). */
  tongueH: 2.6,
  /** Cornice drip zone (piece frame, m). */
  corniceBand: [10.2, 12.5] as const,
  /** Wall-to-turret seam: reach (m) from the junction, and its e-fold up the wall. */
  seamReach: 2.6,
  seamH: 7,
  /** Acceptance gains per zone (probability per candidate before the colony mask). */
  gain: { base: 0.62, tongue: 0.3, cornice: 0.34, seam: 0.4, flank: 0.07, ledge: 0.5 },
  /** Colony mask: metre-scale clustering so cushions merge into colonies and leave bare stone between. */
  colonyScale: [1.9, 1.35] as const,
  colonyEdge: [0.36, 0.64] as const,
  /** Cushion footprint radius (m) and dome relief (m). */
  cushionR: [0.035, 0.13] as const,
  cushionRelief: [0.012, 0.06] as const,
  /** Pushed into the masonry so it reads grown in, never stuck on (m). */
  embed: 0.012,
  /** Hanging curtains: cornice drapes, turret machicolation drapes, runoff plumes (length m). */
  drapeLen: { cornice: [0.1, 1.2], turret: [0.12, 1.3], plume: [0.15, 0.5] } as Record<string, readonly [number, number]>,
  drapeWidth: [0.1, 0.34] as const,
  drapeStep: 0.42,
  /**
   * The settled sediment bank against the foot (m): crest height at the stone, how far it wanders
   * along the wall, the extra a bay's middle carries on wallB, its run out into the meadow (a drum's
   * bank runs `drumRun` as far), and the power of its concave fall (1: a straight ramp).
   */
  /**
   * The sediment bank against the foot (world/wallBank, rasterised into the meadow): crest height
   * above the piece's base line, run out from the stone, its wander, and how much longer than the
   * authored grade the run is kept where the meadow lies below the base line (`meadowRun`).
   */
  bank: { crest: 2.0, wander: 0.32, lift: 0.28, run: 3.4, drumRun: 0.85, curve: 1.6, meadowRun: 1.3 },
  /** Ledge / foot tufts: blade height (m). */
  tuftH: [0.16, 0.46] as const,
  /** Wind sway at a tip (m per m of reach). */
  sway: { drape: 0.09, tuft: 0.16 },
  /** Past this camera distance the instances flatten into the masonry and fade to its damp bed. */
  fade: [260, 420] as const,
  /**
   * Camera window (m, along the course): only instances this close to the eye are uploaded and drawn.
   * Past it a cushion is under two pixels and the stone's damp bed carries the colour.
   */
  window: { cushion: 340, drape: 460, tuft: 240 } as Record<'cushion' | 'drape' | 'tuft', number>,
  /** The window is re-cut after the eye has moved this far (m). */
  windowStep: 14,
  /** Beyond the window a piece's growth is kept this much further (m) before it is freed. */
  windowKeep: 160,
  /** Pieces nearer the eye than this (m) draw their colony hearts' clump lobes; beyond, the main lobes alone, widened. */
  nearLod: 78,
  /** Growing new pieces at the window's leading edge may take this long per frame (ms). */
  growBudgetMs: 3,
  /** Samples grown between budget checks. */
  growSlice: 400,
  /** Starting instance capacity per form (grown on demand). */
  initialCap: { near: 120000, far: 180000, sprig: 12000 } as Record<'near' | 'far' | 'sprig', number>,
  /** Lobe tessellation (rings, segments): fine within `nearLod`, coarse beyond where a lobe is a few pixels. */
  lobeNear: [4, 16] as const,
  lobeFar: [3, 10] as const,
  /** Distance (m) over which a cushion's footprint widens by up to `hold` (coverage held as it nears a pixel). */
  holdFrom: [18, 110] as const,
  hold: 1.1,
  /** Extra widening (fraction) for far lobes that stand in for their dropped clumps. */
  holdFar: 0.3,
};

/** Volumetric moss palette (sRGB). Deep moody alpine pine-olive; never lime. */
export const WALL_MOSS_LOOK = {
  /** Pitch-dark damp humus: roots, undersides, crevices between pillows. */
  humus: [0x071206, 0x0d1e09] as const,
  /** Brooding forest-pine cushion body. */
  core: [0x14270d, 0x1f3a12] as const,
  /** Velvety grazed olive-emerald frond rim. */
  rim: [0x335819, 0x4d7822] as const,
  /** Warm dry-moss olive: only sunlit upper tips. */
  dry: 0x5c7824,
  /** Cool damp bias where the province is wettest (sky in the water film). */
  wet: 0x0f2418,
  /** Velvet sheen: the scatter of thousands of leaflets at grazing view. */
  velvet: 0x3d6a1e,
  velvetGain: 0.26,
  /** Sun wrap through the cushion (moss scatters, it never shows a hard terminator). */
  wrap: 0.55,
  /** Thin curtains and blades glow olive when the sun is behind them. */
  translucency: 0x56801f,
  translucencyGain: 0.5,
  /** Bryophyte micro-relief: bump strength near, faded out by `bumpFade` m. */
  bump: 0.68,
  bumpFade: [12, 62] as const,
  /** Aerial convergence of shaded / sunlit moss. */
  skyConverge: [0.2, 0.07] as const,
  /** Stone under and around the cover: damp, darker, a touch green (contact bed). */
  bed: 0x0a140c,
  bedShade: 0.55,
  bedLit: 0.3,
};

/**
 * The sediment bank (the kit's Fortress_Moss soil mantle on the curtain bays and drums): meadow turf
 * that has built up against the wall foot, read as the same grass as the meadow it rises out of.
 */
export const WALL_TURF = {
  /** In shade: the meadow's own shaded green (sampled off the live meadow at the wall foot), roots to tops. */
  shade: [0x0c1d06, 0x132a08, 0x1a360b, 0x22420e] as const,
  /** In sun: the meadow body greens. */
  lit: [0x46661a, 0x5a7e22, 0x6c9229] as const,
  /** Blade strokes: across the slope (along the wall) and down it, per metre. */
  strokeK: [15, 3.4] as const,
  /**
   * The bank is grass: piled-up sediment the meadow has grown over. Only a hand's breadth of damp
   * moss survives right in the contact crease (lowest baked AO) where the bank tucks into the stone.
   */
  mossAo: [0.05, 0.2] as const,
  mossMix: 0.3,
};

/**
 * Far-field calm on the rampart. Beyond `calm[0]` m the chisel relief and the stone-by-stone value
 * spread fade out (gone by `calm[1]`): under a pixel they are noise, and on the thin crown course
 * and merlons that noise read as a crawling speckle along the crest. The light itself is untouched:
 * a merlon is still ivory only where the sun lands and cobalt where it does not.
 */
export const FORTRESS_FAR = {
  calm: [130, 340] as const,
};

/**
 * Course props lit as the Citadel (gates, aqueduct spans, launch ramps): the Citadel's own three
 * values (blazing alabaster, lilac half-tone, sky cobalt shade) taken on the form, with the traced
 * cast shadow multiplied in. The Citadel is seen through two kilometres of air; a gate is ridden
 * through. So near the eye the shade is the Citadel's cobalt before the air has paled it, and it
 * closes on the Citadel's own value over `far` m, where prop and Citadel stand in one picture.
 */
export const CITADEL_KIT = {
  /**
   * Shade, near: a face turned down or inward -> one open to the valley sky (the form still turns
   * in shade), then deep recess (baked AO) -> the deepest cavities. Saturated cobalt, never grey.
   */
  shadeDeep: 0x2038c0,
  shade: 0x3a5aea,
  recess: 0x2440cc,
  cavity: 0x162a94,
  /** Share of the sky behind in near shade; it rises to CITADEL.shadowSkyMix over `far` m. */
  skyMix: 0.1,
  far: [220, 1300] as const,
  /**
   * Baked AO on these pieces runs very dark (half the carved faces bake under 0.4): it is read
   * through this window, so only real recesses deepen.
   */
  ao: [0.02, 0.5] as const,
  /** Sunlit stone in a crease leans to the lilac half-tone by this much; it never greys. */
  creaseLit: 0.5,
  /** Shade a face takes from the sunlit stone and meadow round it (fraction of the lilac half-tone). */
  bounce: 0.08,
  /** Underside of arches and decks: the meadow's green light, a trace of it, in the cobalt. */
  meadowBounce: 0x3f8a52,
  meadowMix: 0.1,
  /** Ground contact (footed pieces): height (m) the plinth sinks into the grass's shade over. */
  contactH: 1.1,
  contact: 0.3,
  /** Polished limestone sheen in the sun. */
  spec: 0.5,
  roughness: 0.5,
  /**
   * Palette swatches in the props' shared "Cut stone and bronze" map, by u: the brass of the bell
   * and finial from `goldU`, and the dome cream between `domeU`.
   */
  goldU: 0.925,
  domeU: [0.49, 0.745] as const,
  /** Bell bronze: gilt in the sun, deep bronze in shade, the F0 its reflections are tinted by. */
  gold: 0xffcb52,
  goldShade: 0x8a5214,
  goldF0: 0xffd070,
  goldRoughness: 0.28,
  /** The metal's own body colour under its reflections (a true metal has none; a painted one has some). */
  goldBody: 0.55,
  /** How much sky and meadow the bell mirrors, and its sun glint. */
  goldEnv: 0.85,
  goldSpec: 3.2,
  /** Share of the sun glint the bell keeps in shade: the bright stone of its own belfry, mirrored. */
  goldShadeGlint: 0.3,
  /** How far its mirror of the high sky stays cobalt (the rest is the pale stone and haze round it). */
  goldSky: 0.6,
  /**
   * The gleam: a polished bell mirrors the bright horizon and the sunlit stone round it as one pale
   * band where its reflection runs level. Colour, and how tight the band is (higher = narrower).
   */
  goldGlow: 0xfff0cf,
  goldBand: 9,
  /** The meadow as the bell's underside mirrors it. */
  goldGround: 0x54782a,
};

/**
 * The escarpment (Cliff_Basalt). It stands in its own shadow, so its whole read is the sky: every
 * fracture plane takes one of three values from where it faces, as a painter blocks in rock.
 *   deep : planes turned down or into the wall, a deep indigo-ultramarine
 *   mass : the face itself, luminous ultramarine-cobalt
 *   lit  : planes tilted up to the zenith or out to the open valley, cool slate-cerulean
 * with a pale catch-light on convex bevels, navy occlusion in the joints between columns, the sun
 * itself on the crest, and lilac-blue air thickening up the face. Moss is pine-emerald and lives
 * only where water does: ledge tops, and thin streaks down the joints below them.
 */
export const CLIFF_LOOK = {
  /** The painter's key: up and out over the valley, and a little up-course (the sun's side). */
  key: [-0.36, 0.78, 0.52] as const,
  /** Relief of the baked fracture normal. */
  relief: 0.95,
  /** Exposure thresholds: deep | mass below `deepAt`, mass | lit at `litAt`; `edge` is the half-width of each turn. */
  deepAt: 0.5,
  litAt: 0.76,
  edge: 0.04,
  /** [turned furthest away, toward the threshold] for each value. */
  deep: [0x060828, 0x0c1048] as const,
  mass: [0x121868, 0x1b2694] as const,
  lit: [0x2c40c2, 0x4f6cde] as const,
  /** Convex bevels and fracture edges turned to the key. */
  bevel: 0x7d98ee,
  bevelMix: 0.6,
  /**
   * The sun itself. The face looks away from it, but a fracture plane turned hard up-course and
   * open to the sky (baked AO above `sunAo`) does catch the low afternoon sun: a crisp slate-cerulean
   * plane, the brightest thing on the rock. `sunAt` is the terminator on dot(N, sun).
   */
  sun: 0xa9bef4,
  sunAt: [0.04, 0.16] as const,
  sunAo: [0.62, 0.9] as const,
  sunMix: 0.9,
  /** Joints between columns (baked AO under `ao[0]`): navy, deepest fault -> open joint. */
  crevice: [0x030416, 0x080b30] as const,
  ao: [0.44, 0.86] as const,
  /** Soft occlusion on open rock: what the value keeps at the AO window's floor. */
  aoSoft: 0.42,
  /** How much the baked pigment's sky-lit planes, the mesh's bend, and bay-sized provinces move the exposure. */
  pigment: 0.2,
  bend: 0.16,
  province: 0.24,
  /** Palette-knife strokes (tall, a metre or two wide): a quiet value drift, never a stripe. */
  stroke: 0.2,
  /** Crack lines drawn through the planes by the bake: the value they keep. */
  crack: 0.78,
  /** The crest catches the sun: from this fraction of a piece's height, on faces that turn to it. */
  crest: [0.8, 0.97] as const,
  crestLit: 0xdfe5ff,
  crestMix: 0.85,
  /**
   * Moss. It is a growth on the rock, not a tint laid over it: it starts where water sits (the tops
   * of ledges, the joints between columns), spreads from there in colonies across the damp bays,
   * and hangs a few metres below a ledge in torn tongues. Each colony is a bank of cushions with
   * real relief, so its upper edges catch the sky, its folds go pine-black, and the rock under its
   * lower edge takes a contact shadow.
   *   mossAt    : growth needed before rock turns to cover (lower = more of the face is green)
   *   mossEdge  : half-width of that turn (a crisp, ragged edge)
   *   grow      : what each source adds: ledge tops, joints, the colonies' own spread, the tongues
   *   dampAt    : how much of the face the damp bays cover at all
   */
  mossAt: 0.5,
  mossEdge: 0.04,
  grow: { ledge: 0.95, joint: 0.75, colony: 2.0, tongue: 0.7 },
  jointAo: [0.5, 0.86] as const,
  dampAt: [0.34, 0.56] as const,
  /** Colony sizes (m): the damp bays, the colonies in them, their lobes; a tongue is `tongue` m wide and tall. */
  dampLen: 46,
  colonyLen: [11, 3.4] as const,
  tongue: [2.6, 8] as const,
  /** Cushions: their size (m), thickness (m, for the relief and the contact shadow), and fine nap. */
  cushion: 1.5,
  thick: 0.55,
  nap: 0.25,
  /** Fold -> body -> sky-lit crown -> the few crowns the sun reaches. Pine-emerald; never olive, never lime. */
  mossFold: 0x05160a,
  moss: [0x0b2c10, 0x195a20] as const,
  mossTop: 0x2f7e2c,
  mossSun: 0x74ac38,
  /** Contact shadow the cover lays on the rock round its edge. */
  mossContact: 0.4,
  /** How much of the lilac air the moss takes (rock takes all of it): keeps the green green at distance. */
  mossAir: 0.5,
  /** Where rock meets the terrace the sky is cut off: e-fold height (m) and depth. */
  footH: 4,
  foot: 0.38,
  /** Lilac-blue air: over distance (e-fold m, ceiling), and up the face above the eye (m, ceiling). */
  air: 0x6474da,
  airDist: 1300,
  airMax: 0.3,
  airRise: 420,
  airHigh: 0.06,
  skyConverge: 0.1,
  roughness: 0.85,
};
