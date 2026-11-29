// Display-only styling for Room and PNG exports. None of these values reach
// the optical model, so a look can change while the glass is being shaped.
export interface ShowcaseLook {
  // Multiplies the light scattered in the air.
  haze: number
  // Bloom strength around bright light, in the final image.
  glow: number
  // Floating dust motes, visible only inside the beams.
  dust: number
  // Blends the beams toward a rainbow that sweeps across the frame.
  prism: number
  // Hue rotation of the beams, in turns per second.
  cycle: number
  // Slow breathing of the lamp, as a fraction of its brightness.
  pulse: number
  // Vignette and a warm-highlight, cool-shadow split tone.
  grade: number
  // Horizontal light streaks from the brightest spots, as through an anamorphic lens.
  flare: number
  // Film grain and slight colour fringing toward the corners.
  film: number
}

export const plainLook: Readonly<ShowcaseLook> = {
  haze: 1, glow: 0, dust: 0, prism: 0, cycle: 0, pulse: 0, grade: 0, flare: 0, film: 0,
}

export const lookPresets = {
  clean: plainLook,
  cinematic: { haze: 1.6, glow: 0.7, dust: 0.45, prism: 0, cycle: 0, pulse: 0, grade: 0.8, flare: 0.35, film: 0.5 },
  neon: { haze: 2.2, glow: 1.3, dust: 0.5, prism: 0, cycle: 0.12, pulse: 0.45, grade: 0.5, flare: 0.6, film: 0 },
  prism: { haze: 1.8, glow: 1, dust: 0.35, prism: 1, cycle: 0.04, pulse: 0, grade: 0.5, flare: 0.3, film: 0 },
  dream: { haze: 2.6, glow: 1.1, dust: 1, prism: 0.3, cycle: 0.02, pulse: 0.25, grade: 0.6, flare: 0.2, film: 0.3 },
} satisfies Record<string, Readonly<ShowcaseLook>>

export type LookPreset = keyof typeof lookPresets

// Anything that changes over time needs a new frame on every display refresh.
export function isAnimated(look: Readonly<ShowcaseLook>) {
  return look.dust > 0 || look.prism > 0 || look.cycle > 0 || look.pulse > 0 || look.film > 0
}

// Glow, streaks and film all run in one pass over the finished picture.
export function hasLensFinish(look: Readonly<ShowcaseLook>) {
  return look.glow > 0 || look.flare > 0 || look.film > 0
}

// Wrap the clock so float32 shader time keeps millisecond precision.
export function lookTime(now = performance.now()) {
  return (now / 1000) % 3600
}
