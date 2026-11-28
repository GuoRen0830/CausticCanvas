struct CornerGeometry { grid: vec2u, aperture: vec2f, eta: f32, hasScene: u32 }
@group(1) @binding(0) var<uniform> firstRow: u32;
@group(0) @binding(0) var<uniform> geometry: CornerGeometry;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<vec2f>;
@group(0) @binding(3) var projection: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(5) var<storage, read> nodes: array<Node>;

fn cornerPosition(grid: vec2u) -> vec3f {
  let i = grid.x + grid.y * geometry.grid.x;
  let xy = (vec2f(grid) / vec2f(geometry.grid - 1u) - 0.5) * geometry.aperture + offsets[i];
  return vec3f(xy, heights[i]);
}

// For the solver's (a,b,c), (b,d,c) split the six neighbours run CCW.
// The sum of their unnormalized face normals is the slope averaged by actual
// projected XY area, including the optimizer's per-vertex XY displacements.
const ring = array<vec2i, 6>(vec2i(1,0), vec2i(0,1), vec2i(-1,1),
  vec2i(-1,0), vec2i(0,-1), vec2i(1,-1));

fn perimeterTangent(p: vec2i, center: vec3f, axis: vec2i, coordinate: u32, count: u32) -> vec3f {
  if (coordinate > 0u && coordinate + 1u < count) {
    return cornerPosition(vec2u(p + axis)) - cornerPosition(vec2u(p - axis));
  }
  let side = select(-1, 1, coordinate == 0u);
  let inward = side * axis;
  let p1 = cornerPosition(vec2u(p + inward));
  let first = p1 - center;
  if (count < 3u) { return f32(side) * first; }
  let p2 = cornerPosition(vec2u(p + 2*inward));
  // One-sided, second-order derivative in grid coordinates. Differentiate all
  // of XYZ so that a nonuniform, laterally displaced aperture remains valid.
  let second = p2 - p1;
  let tangent = 3.0*first - second;
  let aligned = dot(first,second) > 0.9238795*sqrt(dot(first,first)*dot(second,second));
  return f32(side) * select(first, tangent, aligned && dot(first,tangent) > 0.0);
}

fn cornerDirection(coord: vec2u, origin: vec3f) -> vec3f {
  var edges: array<vec3f, 6>;
  var present = 0u;
  for (var i = 0u; i < 6u; i++) {
    let neighbour = vec2i(coord) + ring[i];
    if (all(neighbour >= vec2i(0)) && all(neighbour < vec2i(geometry.grid))) {
      edges[i] = cornerPosition(vec2u(neighbour)) - origin;
      present |= 1u << i;
    }
  }
  var sum = vec3f(0);
  var normals: array<vec3f, 6>;
  var faces = 0u;
  let eta = geometry.eta;
  for (var i = 0u; i < 6u; i++) {
    let j = (i + 1u) % 6u;
    let pair = (1u << i) | (1u << j);
    if ((present & pair) != pair) { continue; }
    let area = cross(edges[i], edges[j]);
    if (!(area.z > 0.0)) { return vec3f(0); } // Inverted or degenerate face.
    let normal = normalize(area);
    if (!(1.0 - eta*eta + eta*eta*normal.z*normal.z > 1e-8)) { return vec3f(0); }
    normals[faces] = normal;
    faces++;
    sum += area;
  }
  // Keep a real fold sharp. A one-sided face average also estimates the slope
  // inside the aperture, rather than at its edge; that would compress the last
  // row of footprints and leave a bright rim on an otherwise smooth flood.
  if (faces == 0u) { return vec3f(0); }
  var n = normalize(sum);
  for (var i = 0u; i < faces; i++) {
    if (dot(normals[i], n) < 0.9238795) { return vec3f(0); } // cos(22.5°)
  }
  if (any(coord == vec2u(0)) || any(coord + 1u == geometry.grid)) {
    let u = perimeterTangent(vec2i(coord), origin, vec2i(1,0), coord.x, geometry.grid.x);
    let v = perimeterTangent(vec2i(coord), origin, vec2i(0,1), coord.y, geometry.grid.y);
    let area = cross(u,v);
    if (area.z > 0.0) {
      let edgeNormal = normalize(area);
      if (dot(edgeNormal,n) >= 0.9238795) { n = edgeNormal; }
    }
  }
  let k = 1.0 - eta*eta + eta*eta*n.z*n.z;
  if (!(k > 1e-8)) { return vec3f(0); }
  if (eta == 1.0) { return vec3f(0,0,1); }
  let direction = vec3f(0,0,eta) + (sqrt(k) - eta*n.z) * n;
  return select(vec3f(0), direction, direction.z > 1e-6);
}

@compute @workgroup_size(8, 8)
fn traceCorners(@builtin(global_invocation_id) id3: vec3u) {
  let texel = id3.xy + vec2u(0, firstRow);
  let size = textureDimensions(projection);
  if (any(texel >= size)) { return; }
  let id = texel.x + texel.y * size.x;
  if (id >= geometry.grid.x * geometry.grid.y) { return; }
  let coord = vec2u(id % geometry.grid.x, id / geometry.grid.x);
  let origin = cornerPosition(coord);
  let direction = cornerDirection(coord, origin);
  var packed = vec4u(bitcast<vec3u>(direction), 0u);
  if (direction.z > 0.0 && geometry.hasScene != 0u) {
    let hit = closestHit(origin, direction);
    if (hit.trianglePlusOne != 0u) {
      let landing = origin + hit.t * direction;
      let scale = max(abs(origin), abs(landing));
      // A nearly coincident endpoint cannot resolve the direction in f32.
      // Keep those faces on their original ray/visibility path.
      let safeDistance = (256.0 * 1.1920929e-7) * max(scale.x, max(scale.y, scale.z));
      packed = vec4u(0);
      if (hit.t > safeDistance && landing.z > origin.z) {
        packed = vec4u(bitcast<vec3u>(landing), hit.trianglePlusOne);
      }
    }
  }
  textureStore(projection, texel, packed);
}
