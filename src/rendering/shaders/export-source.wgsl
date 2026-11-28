// Each child carries one quarter of the source triangle's flux.
// Index 4 is the original triangle, used when all children have the same receiver.
fn subdividePatch(p: array<vec3f, 3>, child: u32) -> array<vec3f, 3> {
  let a = p[0];
  let b = p[1];
  let c = p[2];
  if (child >= 4u) { return p; }
  let ab = 0.5 * (a + b);
  let ac = 0.5 * (a + c);
  let bc = 0.5 * (b + c);
  switch child {
    case 0u: { return array(a, ab, ac); }
    case 1u: { return array(ab, b, bc); }
    case 2u: { return array(ac, bc, c); }
    case 3u: { return array(ab, bc, ac); }
    default: { return array(a, b, c); }
  }
}

fn parentSource(face: u32) -> array<vec3f, 3> {
  let ids = sourceIds(face);
  return array(sourceVertex(ids.x), sourceVertex(ids.y), sourceVertex(ids.z));
}

fn perpendicularArea(vertices: array<vec3f, 3>, direction: vec3f) -> f32 {
  return 0.5 * abs(dot(cross(vertices[1] - vertices[0], vertices[2] - vertices[0]), direction));
}

struct ExportCorners {
  slopes: array<vec3f,3>,
  ids: vec3u,
  mapped: u32,
}

fn parallelCorners(d: vec3f) -> ExportCorners {
  return ExportCorners(array(d,d,d), vec3u(0), 0u);
}

fn patchDirection(corners: ExportCorners, child: u32) -> vec3f {
  if (corners.mapped == 0u) { return corners.slopes[0]; }
  let slopes = subdividePatch(corners.slopes, child);
  return normalize(slopes[0] + slopes[1] + slopes[2]);
}

struct ReceiverPatch {
  points: array<vec3f, 3>,
  area: f32,
  mapped: u32,
}

fn projectPatch(parent: array<vec3f,3>, corners: ExportCorners, child: u32,
                direction: vec3f, tri: Triangle, n: vec3f) -> ReceiverPatch {
  var p: ReceiverPatch;
  if (corners.mapped != 0u) {
    var valid = true;
    var endpoints: array<vec3f, 3>;
    for (var i = 0u; i < 3u; i++) {
      // The unnormalised corner slope has the same line of flight as its ray.
      let d = corners.slopes[i];
      let incidence = -dot(n, d);
      if (incidence <= 1e-6) { valid = false; break; }
      let t = dot(n, parent[i]-tri.a) / incidence;
      if (!(t > 0.0)) { valid = false; break; }
      endpoints[i] = parent[i] + t*d;
    }
    if (valid) {
      // Subdivide the mapped triangle itself. Four colour/visibility quarters
      // then tile a coplanar receiver exactly, including across a mesh seam.
      p.points = subdividePatch(endpoints, child);
      p.area = perpendicularArea(p.points, n);
      let sourceArea = perpendicularArea(subdividePatch(parent, child), vec3f(0,0,1));
      if (p.area > 1e-7 * sourceArea) { p.mapped = 1u; return p; }
    }
  }
  // Grazing, singular or invalid smooth mappings use the finite local beam.
  let start = subdividePatch(parent, child);
  let incidence = -dot(n, direction);
  for (var i = 0u; i < 3u; i++) {
    p.points[i] = start[i] + direction * (dot(n, start[i] - tri.a) / incidence);
  }
  p.area = perpendicularArea(start, direction);
  return p;
}
