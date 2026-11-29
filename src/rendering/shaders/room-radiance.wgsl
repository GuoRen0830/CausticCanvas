@vertex
fn fullscreenVS(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let corners = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(corners[index], 0, 1);
}

override materialLighting: bool = false;
override encodeCanvas: bool = false;

// Near-white lamp with a neutral hemispheric fill configured independently of the lamp.
const lampColor = vec3f(1.0, 0.97, 0.92);

fn decodeNormal(pixel: vec2i) -> vec3f {
  return textureLoad(normalAndFloor, pixel, 0).xyz * (255.0 / 127.0) - 128.0 / 127.0;
}

// Filmic curve (Narkowicz ACES fit): bright light rolls off instead of clipping.
fn filmic(radiance: vec3f) -> vec3f {
  // Even a saturated half-float caustic must roll off to white, including on
  // devices without float32 blending. The fitted curve already clips above 8.
  let x = min(radiance, vec3f(16.0));
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0), vec3f(1));
}

fn present(linear: vec3f) -> vec4f {
  if (!encodeCanvas) { return vec4f(linear, 1); }
  let srgb = select(12.92 * linear, 1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055, linear > vec3f(0.0031308));
  return vec4f(srgb, 1);
}

fn unpackEmission(word: u32) -> vec3f {
  return unpack4x8unorm(word).rgb * exp2(f32(word >> 24u) - 128.0);
}

fn backdrop(uv: vec2f) -> f32 {
  return mix(0.018, 0.004, uv.y);
}

// The existing backdrop is authored in display-linear space. Invert its
// filmic curve before adding scene-linear glass and scattered light.
fn backdropRadiance(tone: f32) -> f32 {
  let a = 2.51 - 2.43 * tone;
  let b = 0.03 - 0.59 * tone;
  return (sqrt(b * b + 0.56 * a * tone) - b) / (1.8 * a);
}

fn environmentPbr(base: vec3f, n: vec3f, v: vec3f, roughness: f32, metallic: f32, occlusion: f32) -> vec3f {
  let f0 = mix(vec3f(0.04), base, metallic);
  let nv = clamp(dot(n,v), 0.0, 1.0);
  // Reflect the existing adjustable hemispheric fill into the material.
  // Broader lobes approach the hemisphere average, including on metal.
  let sky = clamp(0.5 - 0.5*n.z, 0.0, 1.0);
  let reflectedSky = clamp(0.5 - 0.5*reflect(-v,n).z, 0.0, 1.0);
  let envF = f0 + (max(vec3f(1.0-roughness),f0)-f0) * pow(1.0-nv, 5.0);
  return frame.environmentLight * occlusion * ((1.0-metallic)*(vec3f(1)-envF)*base*mix(0.35,1.0,sky)
    + envF * mix(0.35,1.0,mix(reflectedSky,0.5,roughness*roughness)));
}

// Rotate a colour about the grey axis; white light stays white.
fn hueTurn(color: vec3f, turns: f32) -> vec3f {
  let angle = 6.2831853 * turns;
  let k = vec3f(0.57735027);
  let c = cos(angle);
  return color * c + cross(k, color) * sin(angle) + k * dot(k, color) * (1.0 - c);
}

fn rainbow(t: f32) -> vec3f {
  return clamp(abs(fract(t + vec3f(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0, vec3f(0), vec3f(1));
}

fn lookPulse() -> f32 {
  return 1.0 + 0.5 * frame.lookMotion.y * sin(1.7 * frame.look.w);
}

// Styled air light. With the plain look this returns its input unchanged.
fn styleAir(air: vec3f, uv: vec2f) -> vec3f {
  var light = air * (frame.look.x * lookPulse());
  if (frame.look.z != 0.0) { light = max(hueTurn(light, frame.look.z * frame.look.w), vec3f(0)); }
  let prism = frame.lookMotion.x;
  if (prism > 0.0) {
    let level = dot(light, vec3f(0.2126, 0.7152, 0.0722));
    let sweep = rainbow(2.4 * uv.x + 0.9 * uv.y - 0.08 * frame.look.w);
    light = mix(light, 1.8 * level * sweep, prism);
  }
  return light;
}

fn hash22(p: vec2f) -> vec2f {
  var q = fract(p * vec2f(0.1031, 0.1030));
  q += dot(q, q.yx + 33.33);
  return fract((q.xx + q.yx) * q.yx);
}

// Dust drifting through the beams. Motes are placed on a grid measured in
// image heights, so a large export shows the same motes as the window.
fn dustMotes(uv: vec2f, aspect: f32, air: vec3f) -> vec3f {
  let amount = frame.look.y;
  let peak = max(air.r, max(air.g, air.b));
  if (amount <= 0.0 || peak <= 1e-5) { return vec3f(0); }
  let t = frame.look.w;
  var sum = 0.0;
  for (var layer = 0; layer < 3; layer++) {
    let depth = f32(layer);
    let cells = 60.0 + 38.0 * depth;
    var p = vec2f(uv.x * aspect, uv.y) * cells;
    p.y += t * (0.35 + 0.2 * depth);
    p.x += 0.4 * sin(0.3 * t + depth);
    let cell = floor(p);
    let h = hash22(cell + 19.7 * depth);
    if (fract(h.x * 7.13 + h.y * 3.71) < 0.5) { continue; }
    let wander = 0.18 * vec2f(sin(0.8 * t + 6.3 * h.x), cos(0.6 * t + 6.3 * h.y));
    let d = length(p - (cell + 0.25 + 0.5 * h + wander));
    let radius = 0.05 + 0.07 * h.y;
    let twinkle = 0.55 + 0.45 * sin(t * (1.3 + 2.2 * h.y) + 40.0 * h.x);
    sum += twinkle * (1.0 - smoothstep(0.35 * radius, radius, d));
  }
  return amount * sum * (air / peak) * min(8.0 * peak, 1.6);
}

fn withLightPaths(base: vec3f, fog: vec3f, overlay: vec4f, uv: vec2f, aspect: f32) -> vec3f {
  // Roll off the concentrated airborne light independently of the surface.
  let peak = max(fog.r, max(fog.g, fog.b));
  let air = styleAir(fog / (1.0 + peak / 0.34), uv);
  return (base + lampColor * (air + dustMotes(uv, aspect, air))) * (1.0 - overlay.a) + overlay.rgb;
}

// Display-space finish: vignette, slight contrast and a split tone.
fn gradeColor(color: vec3f, uv: vec2f) -> vec3f {
  let amount = frame.lookMotion.z;
  if (amount <= 0.0) { return color; }
  let d = uv - 0.5;
  let vignette = 1.0 - 0.75 * smoothstep(0.25, 0.85, dot(d, d) * 2.2);
  let level = dot(color, vec3f(0.2126, 0.7152, 0.0722));
  let toned = mix(color * vec3f(0.92, 1.0, 1.08), color * vec3f(1.06, 1.0, 0.9), smoothstep(0.1, 0.6, level));
  let contrast = clamp(mix(vec3f(level), toned, 1.12) * 1.04, vec3f(0), vec3f(1));
  return mix(color, contrast * vignette, amount);
}

// Spatial dither within one sRGB code value, stable in final-image coordinates.
fn airDither(pixel: vec2f, peak: f32) -> f32 {
  let noise = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715)))) - 0.5;
  return noise * smoothstep(0.0, 0.002, peak) / 255.0;
}
