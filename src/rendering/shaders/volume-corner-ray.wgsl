@group(0) @binding(10) var volumeCorners: texture_2d<u32>;

fn volumeCornerDirection(id: u32, origin: vec3f) -> vec3f {
  let width = textureDimensions(volumeCorners).x;
  return decodeCornerRay(textureLoad(volumeCorners, vec2u(id % width, id / width), 0), origin).direction;
}

fn volumeSampleDirection(ids: vec3u, source: array<vec3f,3>, bary: vec3f, direction: vec3f) -> vec3f {
  let a = volumeCornerDirection(ids.x, source[0]);
  let b = volumeCornerDirection(ids.y, source[1]);
  let c = volumeCornerDirection(ids.z, source[2]);
  if (min(a.z, min(b.z, c.z)) <= 1e-6) { return direction; }
  // Interpolate transverse slopes so a horizontal cross section follows the
  // triangle of corner rays, including its expansion away from the aperture.
  let slope = bary.x * a.xy / a.z + bary.y * b.xy / b.z + bary.z * c.xy / c.z;
  return normalize(vec3f(slope, 1.0));
}
