// Bloom on the finished image: threshold, a chain of half-size blurs, then
// add the blurred light back. Works on display images, so Room and exports match.
struct Glow {
  strength: f32,
  threshold: f32,
  knee: f32,
  radius: f32,
  // Horizontal streaks from bright light, film grain with colour fringing, seconds.
  flare: f32,
  film: f32,
  time: f32,
  unused: f32,
}

@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var blur: sampler;
@group(0) @binding(2) var<uniform> glow: Glow;
@group(0) @binding(3) var original: texture_2d<f32>;

// Unorm canvases hold manually encoded sRGB; *-srgb formats convert in hardware.
override decodeSource: bool = true;
override encodeTarget: bool = true;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn glowVS(@builtin(vertex_index) index: u32) -> Varyings {
  let corners = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  let p = corners[index];
  return Varyings(vec4f(p, 0, 1), vec2f(0.5 * p.x + 0.5, 0.5 - 0.5 * p.y));
}

fn toLinear(c: vec3f) -> vec3f {
  if (!decodeSource) { return c; }
  return select(c / 12.92, pow((c + 0.055) / 1.055, vec3f(2.4)), c > vec3f(0.04045));
}

fn toDisplay(c: vec3f) -> vec3f {
  if (!encodeTarget) { return c; }
  return select(12.92 * c, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c > vec3f(0.0031308));
}

fn tap(uv: vec2f, offset: vec2f, decode: bool) -> vec3f {
  let texel = 1.0 / vec2f(textureDimensions(image));
  let c = textureSampleLevel(image, blur, uv + offset * texel, 0.0).rgb;
  return select(c, toLinear(c), decode);
}

// 13 taps: a centre box and four overlapping corner boxes. Keeps small
// highlights from flickering as the camera moves.
fn downsample(uv: vec2f, decode: bool) -> vec3f {
  let a = tap(uv, vec2f(-2, -2), decode); let b = tap(uv, vec2f(0, -2), decode); let c = tap(uv, vec2f(2, -2), decode);
  let d = tap(uv, vec2f(-1, -1), decode); let e = tap(uv, vec2f(1, -1), decode);
  let f = tap(uv, vec2f(-2, 0), decode); let g = tap(uv, vec2f(0, 0), decode); let h = tap(uv, vec2f(2, 0), decode);
  let i = tap(uv, vec2f(-1, 1), decode); let j = tap(uv, vec2f(1, 1), decode);
  let k = tap(uv, vec2f(-2, 2), decode); let l = tap(uv, vec2f(0, 2), decode); let m = tap(uv, vec2f(2, 2), decode);
  return 0.125 * (d + e + i + j) + 0.03125 * (a + c + k + m) + 0.0625 * (b + f + h + l) + 0.125 * g;
}

fn upsample(uv: vec2f) -> vec3f {
  let r = glow.radius;
  var sum = 4.0 * tap(uv, vec2f(0), false);
  sum += 2.0 * (tap(uv, vec2f(-r, 0), false) + tap(uv, vec2f(r, 0), false) +
                tap(uv, vec2f(0, -r), false) + tap(uv, vec2f(0, r), false));
  sum += tap(uv, vec2f(-r, -r), false) + tap(uv, vec2f(r, -r), false) +
         tap(uv, vec2f(-r, r), false) + tap(uv, vec2f(r, r), false);
  return sum / 16.0;
}

@fragment
fn prefilterFS(in: Varyings) -> @location(0) vec4f {
  let c = downsample(in.uv, true);
  // Soft knee: light just above the threshold fades in instead of popping.
  let peak = max(c.r, max(c.g, c.b));
  var soft = clamp(peak - glow.threshold + glow.knee, 0.0, 2.0 * glow.knee);
  soft = soft * soft / (4.0 * glow.knee + 1e-5);
  let keep = max(soft, peak - glow.threshold) / max(peak, 1e-5);
  return vec4f(c * keep, 1);
}

@fragment
fn downFS(in: Varyings) -> @location(0) vec4f {
  return vec4f(downsample(in.uv, false), 1);
}

@fragment
fn upFS(in: Varyings) -> @location(0) vec4f {
  return vec4f(upsample(in.uv), 1);
}

// Anamorphic streaks: a wide horizontal blur of the glow, tinted slightly cool.
fn streak(uv: vec2f) -> vec3f {
  var sum = vec3f(0);
  var weights = 0.0;
  for (var i = 1; i <= 16; i++) {
    let w = exp(-0.18 * f32(i));
    let x = 3.0 * f32(i);
    sum += w * (tap(uv, vec2f(x, 0), false) + tap(uv, vec2f(-x, 0), false));
    weights += 2.0 * w;
  }
  return 3.0 * (sum / weights) * vec3f(0.85, 0.95, 1.15);
}

fn grain(pixel: vec2f) -> f32 {
  let p = pixel + fract(glow.time * 13.0) * vec2f(417.0, 233.0);
  return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
}

@fragment
fn combineFS(in: Varyings) -> @location(0) vec4f {
  var base = toLinear(textureSampleLevel(original, blur, in.uv, 0.0).rgb);
  if (glow.film > 0.0) {
    // Lens fringing grows toward the corners, as in a real wide lens.
    let shift = (in.uv - 0.5) * 0.004 * glow.film;
    base.r = toLinear(textureSampleLevel(original, blur, in.uv + shift, 0.0).rgb).r;
    base.b = toLinear(textureSampleLevel(original, blur, in.uv - shift, 0.0).rgb).b;
  }
  var light = glow.strength * upsample(in.uv);
  if (glow.flare > 0.0) { light += glow.flare * streak(in.uv); }
  // Screen-style add keeps highlights from hard clipping into flat white.
  var color = base + light * (vec3f(1) - 0.5 * min(base, vec3f(1)));
  if (glow.film > 0.0) {
    // Grain is strongest in the mid-tones, where film shows it most.
    let level = dot(color, vec3f(0.2126, 0.7152, 0.0722));
    color += 0.09 * glow.film * grain(in.position.xy) * sqrt(clamp(level, 0.0, 1.0)) * (1.0 - level);
  }
  return vec4f(toDisplay(clamp(color, vec3f(0), vec3f(1))), 1);
}
