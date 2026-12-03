struct Lens {
  depthOffset: f32,
  focusScale: f32,
  maxRadius: f32,
  encodedSRGB: f32,
}
@group(0) @binding(0) var<uniform> lens: Lens;
@group(0) @binding(1) var roomColor: texture_2d<f32>;
@group(0) @binding(2) var cameraDepth: texture_depth_2d;
@group(0) @binding(3) var linearSampler: sampler;

@vertex
fn fullscreen(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
  let vertices = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
  return vec4f(vertices[id], 0, 1);
}

// Signed circle of confusion in output pixels. Positive is in front of
// focus, negative is behind. A cleared depth sample represents the backdrop.
fn circle(pixel: vec2f, size: vec2i, depthScale: vec2i) -> f32 {
  let at = clamp(vec2i(floor(pixel)), vec2i(0), size - 1) * depthScale;
  var z = textureLoad(cameraDepth, at, 0);
  if (depthScale.x == 2 && depthScale.y == 2) {
    z = min(z, textureLoad(cameraDepth, at + vec2i(1, 0), 0));
    z = min(z, textureLoad(cameraDepth, at + vec2i(0, 1), 0));
    z = min(z, textureLoad(cameraDepth, at + vec2i(1, 1), 0));
  }
  let focusRatio = select(lens.focusScale * (lens.depthOffset - z), 0.0, z >= 1.0);
  return lens.maxRadius * clamp(focusRatio - 1.0, -1.0, 1.0);
}

struct RayHit {
  pixel: vec2f,
  circle: f32,
  error: f32,
}

// Reproject a surface into an off-axis aperture view. Crossing a silhouette
// can land the first probe on a different surface. Test that surface at its
// own parallax before deciding whether it is visible on this ray.
fn traceLayer(pixel: vec2f, aperture: vec2f, apertureLength: f32, start: f32, size: vec2i, scale: vec2i) -> RayHit {
  let source = pixel + aperture * start;
  let c = circle(source, size, scale);
  let error = abs(c - start) * apertureLength;
  if (error < 0.65) { return RayHit(source, c, error); }
  let corrected = pixel + aperture * c;
  let actual = circle(corrected, size, scale);
  let correctedError = abs(actual - c) * apertureLength;
  if (correctedError < 0.65 || actual < c) { return RayHit(corrected, actual, correctedError); }
  return RayHit(source, c, error);
}

fn visible(first: RayHit, next: RayHit) -> RayHit {
  let a = first.error < 1.25;
  let b = next.error < 1.25;
  // Two valid surfaces can overlap from a displaced viewpoint. The nearest
  // wins. In a disocclusion the pinhole image has no hidden radiance; extend
  // the background sample, so a foreground highlight does not fill the hole.
  if ((b && (!a || next.circle > first.circle)) || (!a && !b && next.circle < first.circle)) { return next; }
  return first;
}

fn readColor(pixel: vec2f, invSize: vec2f) -> vec3f {
  let c = textureSampleLevel(roomColor, linearSampler, pixel * invSize, 0).rgb;
  if (lens.encodedSRGB == 0) { return c; }
  return select(c / 12.92, pow((c + 0.055) / 1.055, vec3f(2.4)), c > vec3f(0.04045));
}

@fragment
fn focus(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let pixel = position.xy;
  if (lens.maxRadius <= 0.0) { return textureLoad(roomColor, vec2i(pixel), 0); }
  let size = vec2i(textureDimensions(roomColor));
  let invSize = 1.0 / vec2f(size);
  let depthScale = vec2i(textureDimensions(cameraDepth)) / size;
  let center = circle(pixel, size, depthScale);
  var nearest = center;
  var farthest = center;
  // Find nearby depth layers even when the center pixel is perfectly sharp:
  // a defocused foreground object also covers pixels outside its silhouette.
  let octagon = array(vec2f(1,0), vec2f(0.707,0.707), vec2f(0,1), vec2f(-0.707,0.707),
                      vec2f(-1,0), vec2f(-0.707,-0.707), vec2f(0,-1), vec2f(0.707,-0.707));
  for (var i = 0u; i < 8u; i++) {
    let extent = octagon[i] * lens.maxRadius;
    let middle = circle(pixel + 0.32 * extent, size, depthScale);
    let rim = circle(pixel + 0.85 * extent, size, depthScale);
    nearest = max(nearest, max(middle, rim));
    farthest = min(farthest, min(middle, rim));
  }
  if (max(abs(center), nearest) < 0.3) { return textureLoad(roomColor, vec2i(pixel), 0); }

  var sum = vec3f(0);
  var direction = vec2f(1, 0);
  // An equal-area golden-angle disc is continuous across export tiles and
  // stable while the camera moves. Each aperture ray contributes once.
  const samples = 49u;
  for (var i = 0u; i < samples; i++) {
    let r = sqrt((f32(i) + 0.5) / f32(samples));
    let aperture = r * direction;
    var hit = traceLayer(pixel, aperture, r, nearest, size, depthScale);
    if (hit.error > 1.25 || center > hit.circle + 1.25) {
      hit = visible(hit, traceLayer(pixel, aperture, r, center, size, depthScale));
    }
    if (hit.error > 1.25) {
      hit = visible(hit, traceLayer(pixel, aperture, r, farthest, size, depthScale));
    }
    sum += readColor(hit.pixel, invSize);
    direction = vec2f(-0.7373689 * direction.x - 0.6754903 * direction.y,
                       0.6754903 * direction.x - 0.7373689 * direction.y);
  }
  var color = sum / f32(samples);
  if (lens.encodedSRGB != 0) {
    color = select(12.92 * color, 1.055 * pow(color, vec3f(1.0 / 2.4)) - 0.055, color > vec3f(0.0031308));
  }
  return vec4f(color, 1);
}
