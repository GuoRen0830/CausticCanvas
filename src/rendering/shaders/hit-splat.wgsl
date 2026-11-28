@group(2) @binding(0) var<storage, read> triangles: array<Triangle>;
@group(2) @binding(3) var<storage, read> cachedHits: array<Hit>;

struct Splat {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) a: vec2f,
  @location(1) @interpolate(flat) b: vec2f,
  @location(2) @interpolate(flat) c: vec2f,
  @location(3) @interpolate(flat) plane: vec4f,
  @location(4) @interpolate(flat) irradiance: vec3f,
  @location(5) @interpolate(flat) objectId: u32,
  @location(6) @interpolate(flat) tinyArea: f32,
  @location(7) @interpolate(flat) d: vec2f,
}

// A grazing beam can be a thin diagonal across the whole viewport. Bound
// large slivers with a sheared strip so only pixels near the polygon run the
// coverage shader. Expand the strip by the support of a unit square pixel
// along its normal; this includes even a fractional hit at a pixel corner.
fn candidateVertex(a: vec2f, b: vec2f, c: vec2f, d: vec2f, lo: vec2f, hi: vec2f, vertex: u32) -> vec2f {
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u));
  let span = hi - lo;
  let box = mix(floor(lo), ceil(hi), corner);
  if (min(span.x, span.y) < 8.0 || span.x * span.y < 256.0) { return box; }
  let swap = span.y > span.x;
  let p = array(select(a,a.yx,swap), select(b,b.yx,swap), select(c,c.yx,swap), select(d,d.yx,swap));
  var start = p[0];
  var end = p[0];
  for (var i = 1u; i < 4u; i++) {
    start = select(start, p[i], p[i].x < start.x);
    end = select(end, p[i], p[i].x > end.x);
  }
  let slope = (end.y - start.y) / (end.x - start.x);
  let normal = vec2f(-slope, 1.0);
  let residual = vec4f(dot(p[0] - start, normal), dot(p[1] - start, normal),
                       dot(p[2] - start, normal), dot(p[3] - start, normal));
  let low = min(min(residual.x,residual.y),min(residual.z,residual.w));
  let high = max(max(residual.x,residual.y),max(residual.z,residual.w));
  // Include raster subpixel rounding and cancellation for off-screen vertices.
  let magnitude = max(max(abs(lo.x),abs(lo.y)), max(abs(hi.x),abs(hi.y)));
  let margin = 0.5 * (1.0 + abs(slope)) + 0.01 + 2e-6 * magnitude;
  if (high - low + 2.0*margin >= 0.5*min(span.x,span.y)) { return box; }
  let uv = select(corner,corner.yx,swap);
  let major = mix(floor(start.x),ceil(end.x),uv.x);
  let minor = start.y + (major-start.x)*slope + mix(low-margin,high+margin,uv.y);
  return select(vec2f(major,minor),vec2f(minor,major),swap);
}

@vertex
fn splatVS(@builtin(vertex_index) vertex: u32, @builtin(instance_index) face: u32) -> Splat {
  var out: Splat;
  out.position = vec4f(2, 2, 0, 1);
  let hit = cachedHits[face];
  if (hit.trianglePlusOne == 0u) { return out; }
  let tri = triangles[hit.trianglePlusOne - 1u];
  let ray = beams[face];
  let n = receivingNormal(tri, ray.xyz);
  let incidence = -dot(n, ray.xyz);
  if (!(incidence > 1e-7)) { return out; }
  let ids = sourceIds(face);
  let source = array(sourceVertex(ids.x), sourceVertex(ids.y), sourceVertex(ids.z));
  let origin = (source[0] + source[1] + source[2]) / 3.0;
  var transmission = vec3f(1);
  if (hasApertureColor() && frame.mode == 0u) {
    let texel = apertureTexel(origin.xy, frame.aperture, textureDimensions(apertureFilter));
    transmission = textureLoad(apertureFilter, texel, 0).rgb;
    if (all(transmission == vec3f(0))) { return out; }
  }
  out.objectId = tri.objectId;
  out.plane = vec4f(n, -dot(n, tri.a));

  let center = origin + hit.t * ray.xyz;
  let perpArea = 0.5 * abs(dot(cross(source[1]-source[0], source[2]-source[0]), ray.xyz));
  if (!(perpArea > 0.0)) { return out; }
  out.irradiance = (ray.w * incidence / perpArea) * transmission;
  var points: array<vec3f, 3>;
  for (var j = 0u; j < 3u; j++) {
    let t = dot(n, source[j] - center) / incidence;
    points[j] = source[j] + t * ray.xyz;
  }
  let projected = array(frame.localVP * vec4f(points[0], 1), frame.localVP * vec4f(points[1], 1),
                        frame.localVP * vec4f(points[2], 1));
  // Clip against the WebGPU near plane before dividing by w. A straddling
  // triangle produces at most four vertices, integrated as a pair of triangles.
  var clipped = array(projected[0], projected[1], projected[2], projected[2]);
  var count = 3u;
  if (any(vec3f(projected[0].z, projected[1].z, projected[2].z) < vec3f(0))) {
    count = 0u;
    var prev = projected[2];
    for (var j = 0u; j < 3u; j++) {
      let curr = projected[j];
      if ((prev.z < 0.0) != (curr.z < 0.0)) {
        clipped[count] = mix(prev, curr, prev.z / (prev.z - curr.z));
        count++;
      }
      if (curr.z >= 0.0) { clipped[count] = curr; count++; }
      prev = curr;
    }
    if (count < 3u) { return out; }
    if (count == 3u) { clipped[3] = clipped[2]; }
  }
  // One four-vertex draw bounds the clipped polygon. A repeated last point
  // tells the fragment shader that the footprint is still a triangle.
  out.a = hitScreen(clipped[0]); out.b = hitScreen(clipped[1]);
  out.c = hitScreen(clipped[2]); out.d = hitScreen(clipped[3]);
  let lo = min(min(out.a, out.b), min(out.c, out.d));
  let hi = max(max(out.a, out.b), max(out.c, out.d));
  // Subpixel triangles inside one pixel have analytically known coverage.
  if (count == 3u && all(floor(lo) == floor(hi))) {
    out.tinyArea = 0.5 * abs(cross2(out.b-out.a, out.c-out.a));
  } else if ((hi.x-lo.x)*(hi.y-lo.y) >= 64.0) {
    out.tinyArea = -1.0;
  }
  let uv = candidateVertex(out.a,out.b,out.c,out.d,lo,hi,vertex) / frame.targetSize;
  out.position = vec4f(uv * vec2f(2,-2) + vec2f(-1,1), 0, 1);
  return out;
}

fn hitScreen(clip: vec4f) -> vec2f {
  return (clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5) * frame.targetSize;
}

// Test the extrema of each oriented edge function over a square pixel.
// Interior cells of a wide footprint have coverage 1, and cells entirely
// beyond one edge have coverage 0. Only the boundary needs polygon clipping.
fn coarseCoverage(a: vec2f, b: vec2f, c: vec2f, d: vec2f, pixel: vec2f) -> f32 {
  let polygon = array(a,b,c,d);
  let winding = select(-1.0, 1.0, cross2(b-a,c-a) + cross2(c-a,d-a) >= 0.0);
  let count = select(3u, 4u, any(d != c));
  var inside = true;
  var previous = polygon[count-1u];
  for (var i=0u; i<count; i++) {
    let edge = polygon[i] - previous;
    let q = pixel - previous;
    let value = winding * cross2(edge, q);
    let halfSpan = 0.5 * (abs(edge.x) + abs(edge.y));
    let roundoff = 2e-6 * (abs(edge.x*q.y) + abs(edge.y*q.x) + halfSpan);
    if (value < -halfSpan-roundoff) { return 0.0; }
    inside = inside && value >= halfSpan+roundoff;
    previous = polygon[i];
  }
  return select(-1.0, 1.0, inside);
}

@fragment
fn splatFS(input: Splat) -> @location(0) vec4f {
  if (frame.mode == 1u) { return vec4f(0,0,0,1); }
  var coverage = input.tinyArea;
  if (coverage < 0.0) {
    coverage = coarseCoverage(input.a,input.b,input.c,input.d,input.position.xy);
    if (coverage == 0.0) { discard; }
  }
  let pixel = vec2i(input.position.xy);
  let visible = textureLoad(sceneObject, pixel, 0);
  if (visible.r != input.objectId) { discard; }
  let geometric = unpack4x8snorm(visible.g).xyz;
  if (dot(geometric, input.plane.xyz) < 0.85) { discard; }
  let ndc = input.position.xy / frame.targetSize * vec2f(2,-2) + vec2f(-1,1);
  let h = frame.inverseLocalVP * vec4f(ndc, textureLoad(sceneDepth, pixel, 0), 1);
  let p = h.xyz / h.w;
  // Allow depth quantization and gentle curvature within a screen pixel.
  let pixelStep = 2.0 / frame.targetSize;
  let hx = h + frame.inverseLocalVP[0] * pixelStep.x;
  let hy = h + frame.inverseLocalVP[1] * pixelStep.y;
  let pixelMeters = max(length(hx.xyz/hx.w - p), length(hy.xyz/hy.w - p));
  if (abs(dot(input.plane, vec4f(p,1))) > 2e-5 + 0.25 * pixelMeters) { discard; }
  if (coverage <= 0.0) {
    let origin = floor(input.position.xy);
    coverage = pixelCoverage(input.a-origin, input.b-origin, input.c-origin);
    if (any(input.d != input.c)) {
      coverage += pixelCoverage(input.a-origin, input.c-origin, input.d-origin);
    }
  }
  return vec4f(input.irradiance * coverage, 1);
}
