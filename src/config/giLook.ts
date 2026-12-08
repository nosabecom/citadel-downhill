// Screen-space ambient occlusion + one-bounce indirect light (render/post/Pipeline.ts).
//
// A half-resolution horizon pass (GTAO's cosine-weighted slice integral) reads the scene pass's
// camera-relative positions and facet normals, and gathers the colour of every surface that raises
// a horizon as bounce light. Its radius follows view distance (a fraction of the distance to the
// shaded point) but is capped in pixels, so every step lands a few pixels from the last and the
// result holds still as the camera moves. It is a supporting layer: the wall and turrets carry
// their own baked occlusion (COLOR_0.r), so this adds soft contact and broad crevice depth only.
// Every value can be tried in the running game with `?debug=1&t.gi_<key>=<value>`;
// `t.gi=0` drops the whole effect (and its normal attachment); `t.giDebug=` 1 AO, 2 bounce, 3 both split,
// 4 the tinted occlusion multiplier, 5 masks (red: sunlit white, green: blue, blue: AO strength).
export const GI = {
  /** 0 builds the post chain without the effect or its normal attachment. */
  enabled: 1,
  /**
   * Horizon directions per pixel and steps per side (compile-time). The per-pixel slice rotation
   * and step offset cycle through a 4x4 tile that the denoiser sums exactly, so each output pixel
   * effectively integrates slices x 16 directions.
   */
  slices: 3,
  steps: 8,
  /** World radius = distance x radiusFrac, clamped to [radiusMin, radiusMax] metres. */
  radiusFrac: 0.06,
  radiusMin: 0.25,
  radiusMax: 16,
  /**
   * The same radius in full-resolution pixels is held inside [pxMin, pxMax]. pxMax keeps the
   * steps dense: 8 quadratic steps over 56 px land at most ~13 px apart. (At 260 px they were
   * 50 px apart and jumped from brick to brick as the wall slid past: the flicker.)
   */
  pxMin: 6,
  pxMax: 56,
  /** No two steps closer than this (full-res px): the gbuffer's half-float positions are quantised to most of a pixel. */
  pxStepMin: 2.5,
  /** A sample must rise this far (in cosine) above the horizon to count: flat faces stay unoccluded. */
  horizonBias: 0.06,

  /** How much of the occlusion reaches the picture (1 = all of it), and a contrast power on it. */
  aoStrength: 0.88,
  aoPower: 1.32,
  /** No crevice goes below this much of its light: deep pockets stay coloured, never dead black. */
  aoMin: 0.45,
  /**
   * Grass and the embankment's turf (gbuf.w = 1): its share, and normals bent toward the canopy's up.
   * 0: the meadow carries its own depth (shell canopy colour-by-height, per-tuft crown and base, the
   * stands' domes), and screen-space AO on top of it turned the gaps between sunlit blades near-black
   * (chase: 8% of the near canopy under luma 40 with it, 0% without; the reference has none).
   */
  groundAOStrength: 0,
  groundCanopyUp: 0.55,
  /**
   * Sunlit alabaster takes no occlusion or bounce at all: a pixel is "sunlit white" by luminance
   * (linear) rising through whiteLumLo..Hi while its saturation stays under whiteSatLo..Hi. The
   * Citadel's lit faces and ledges stay blazing; its blue shade still deepens.
   */
  whiteLumLo: 0.3,
  whiteLumHi: 0.6,
  whiteSatLo: 0.22,
  whiteSatHi: 0.45,
  /**
   * Blue-dominant pixels (stone and the Citadel in shade, the cliff's lit faces) lose red and green
   * faster than blue as they're occluded, so their crevices deepen toward this cobalt instead of grey.
   * cobaltPush scales how much faster (0 = neutral occlusion).
   */
  cobaltTint: '#2344D0',
  cobaltPush: 1.0,
  /**
   * Multi-bounce: a surface's own hue (pixel colour normalised to its brightest channel, times
   * albedoLevel) decides how much light its crevices still return, so cliff and Citadel crevices
   * deepen toward cobalt and grass pockets toward green instead of grey.
   */
  albedoLevel: 0.62,
  /** Bright pixels of any colour (sunlit turf) keep most of their value: occlusion and bounce belong in the ambient. */
  highlightLo: 0.35,
  highlightHi: 1.1,
  highlightAOKeep: 0.45,
  highlightGIKeep: 0.15,

  /** Bounce light added = gathered colour x giGain x mix(white, own hue, giAlbedoMix). */
  giGain: 1.35,
  giAlbedoMix: 0.9,
  /** Gathered radiance is clamped per sample so a sun glint can't become a firefly. */
  giSampleMax: 2,
  /**
   * Turf lit by something that is not turf (the rider, the wall) takes this share: screen space
   * only sees their camera-facing, sunlit side and would paint a glow on the grass round them.
   */
  giCrossGround: 0.2,
  /**
   * The other way round, stone (or the rider) lit by turf: none. Sunlit grass is the brightest and
   * busiest thing in the frame (blades, flowers), and a dark cliff or wall foot standing behind it
   * gathered it as a lumpy green halo that boiled as the camera moved (+11 levels on average, +34
   * at worst, in the 25 px above the meadow's edge). The reference keeps a wall's foot in clean shade.
   */
  giFromGround: 0,
  /**
   * The denoise and the upsample never carry a value across the line between turf and anything else
   * (this share leaks, so a texel with no neighbour of its own kind still gets a value): the two
   * take different occlusion and different bounce, and at a wall or cliff foot both lie within the
   * depth tolerance of each other.
   */
  classLeak: 0.02,

  /** Aerial perspective owns the far field: the effect fades out between these distances (m). */
  fadeStart: 1400,
  fadeEnd: 4200,
};

/**
 * Speed blur (render/post/Pipeline.ts): the ground streaks along its true screen velocity, as in the
 * reference frames, while the rider, the cape, the bike and the Citadel stay sharp.
 *
 * Each pixel's velocity comes from reprojecting its world position into a camera displaced by the
 * rider's velocity (GameView.render builds that matrix; rotation is left out on purpose, so turning
 * the camera never smears the frame). It is physical: grass under the lens streaks a seventh of the
 * frame while the meadow 30 m on moves a few pixels and the Citadel not at all. Two 8-tap passes, the
 * second filling the gaps of the first, make a 64-tap box along the streak: no noise, no jitter.
 * Try any value live with `?debug=1&t.mb_<key>=<value>`; `t.mb=0` removes the effect.
 */
export const MOTION_BLUR = {
  enabled: 1,
  /** Seconds of travel the renderer's reprojection matrix stands for (GameView.render's `shutter`). */
  sourceShutter: 1 / 22,
  /**
   * Exposure the streaks are drawn for (s), reached at full strength. It was 1/19: at that length the
   * meadow's tufts, hollows and flower groups smeared into one sheet. A blind read of five lengths
   * against the reference frames put half that closest (streaks of 30-35 px in the lower foreground,
   * ~11 px beside the rider; the reference shows 20-60 px and 5-20 px), with a third a close second.
   */
  shutter: 1 / 44,
  /** Turf streaks fade in between these speeds (m/s): a slow climb stays blade-sharp. */
  speedLo: 8,
  speedHi: 24,
  /**
   * Longest streak, as a fraction of frame height; approached smoothly, never clipped to. The
   * reference's longest followable streaks are about 80 px at 1080p (0.074); at 0.15 live riding sat
   * near the cap whatever the shutter, and the foreground was one long smear.
   */
  maxFrac: 0.09,
  /** Taps per pass (compile-time). Two passes: taps^2 samples along the streak (64-tap box). */
  taps: 8,
  /**
   * The rider's keep: turf within `riderInner` metres of the rider (measured in the picture, at the
   * rider's distance) is untouched, full blur from `riderOuter`, and only where it also lies within
   * `riderDepthInner`..`riderDepthOuter` metres of the rider's distance from the lens: the grass at the
   * wheels stays crisp, the meadow far under a jump does not. The rider's own pixels are never
   * blurred or sampled whatever these say: they are not turf.
   */
  riderInner: 0.55,
  riderOuter: 2.0,
  riderDepthInner: 1.6,
  riderDepthOuter: 4.5,
  /**
   * Edge of vision: everything that is not turf or sky (wall, turrets, gates, cliff) takes a share
   * of its own velocity, from nothing at `periInner` of the way from the centre to the corner to
   * `periGain` in the corner, fading in between `periLo` and `periHi` m/s.
   */
  periGain: 0.55,
  periInner: 0.5,
  periOuter: 1.0,
  periLo: 14,
  periHi: 36,
  /** Stone and the rider are kept further apart than turf is (m at the rider's distance): the cape flies wide. */
  periRiderInner: 1.7,
  periRiderOuter: 3.0,
  /** Stone only streaks with stone at a similar depth (fraction of its own), so a near turret never drags the far wall. */
  periDepth: 0.3,
  /** Streaks shorter than this many pixels are skipped outright (the pixel keeps its exact colour). */
  minPx: 0.75,
};
