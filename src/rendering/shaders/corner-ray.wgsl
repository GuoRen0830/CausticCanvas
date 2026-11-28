// For hits the cache stores the optical-space landing point and triangle ID+1.
// Misses retain their unit ray direction; all zero means use the face model.
struct CornerRay { direction: vec3f, hit: u32, distance: f32 }

fn decodeCornerRay(packed: vec4u, origin: vec3f) -> CornerRay {
  let xyz = bitcast<vec3f>(packed.xyz);
  if (packed.w == 0u) { return CornerRay(xyz, 0u, 0.0); }
  let delta = xyz - origin;
  let t = length(delta);
  if (!(t > 0.0 && delta.z > 0.0)) { return CornerRay(); }
  return CornerRay(delta / t, packed.w, t);
}
