fn exportCorners(face: u32, fallbackDirection: vec3f) -> ExportCorners {
  let ids = sourceIds(face);
  var result: ExportCorners;
  for (var i = 0u; i < 3u; i++) {
    let ray = cornerRay(ids[i]);
    if (!(ray.direction.z > 1e-6)) { return parallelCorners(fallbackDirection); }
    result.slopes[i] = ray.direction / ray.direction.z;
    result.ids[i] = ray.hit;
  }
  result.mapped = 1u;
  return result;
}
