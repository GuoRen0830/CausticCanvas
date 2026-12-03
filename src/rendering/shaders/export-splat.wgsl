override materialLighting: bool = true;
@group(0) @binding(7) var visibleReceiver: texture_2d<u32>;

struct ExportSplat {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) a: vec2f,
  @location(1) @interpolate(flat) b: vec2f,
  @location(2) @interpolate(flat) c: vec2f,
  @location(3) @interpolate(flat) d: vec2f,
  @location(4) @interpolate(flat) hitPlane: vec4f,
  @location(5) @interpolate(flat) sourcePlane: vec4f,
  @location(6) @interpolate(flat) directionAndTinyArea: vec4f,
  @location(7) @interpolate(flat) fluxDensity: vec3f,
  @location(8) @interpolate(flat) receiver: vec2u,
  @location(9) @interpolate(flat) receiverOriginAndMapped: vec4f,
  @location(10) @interpolate(flat) baryU: vec3f,
  @location(11) @interpolate(flat) baryV: vec3f,
  @location(12) @interpolate(flat) sourceOrigin: vec3f,
  @location(13) @interpolate(flat) sourceU: vec3f,
  @location(14) @interpolate(flat) sourceV: vec3f,
}

@vertex
fn exportVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> ExportSplat {
  var out: ExportSplat;
  out.position = vec4f(2, 2, 0, 1);
  let face = instance / 4u;
  let child = instance % 4u;
  let hits = hitIds[face];
  let merged = (hits.x & 0x80000000u) != 0u;
  if (merged && child != 0u) { return out; }
  let hitId = hits[child] & 0x7fffffffu;
  if (hitId == 0u) { return out; }

  let ray = beams[face];
  let parent = parentSource(face);
  let corners = exportCorners(face, ray.xyz);
  let part = select(child, 4u, merged);
  let source = subdividePatch(parent, part);
  let direction = patchDirection(corners, part);
  var transmission = vec3f(1);
  if (hasApertureColor()) {
    let center = (source[0] + source[1] + source[2]) / 3.0;
    let texel = apertureTexel(center.xy, frame.aperture, textureDimensions(apertureFilter));
    transmission = textureLoad(apertureFilter, texel, 0).rgb;
    if (all(transmission <= vec3f(0))) { return out; }
  }
  let tri = triangles[hitId - 1u];
  let n = receivingNormal(tri, direction);
  let incidence = -dot(n, direction);
  if (!(incidence > 1e-7)) { return out; }
  let footprint = projectPatch(parent, corners, part, direction, tri, n);
  if (footprint.mapped != 0u) {
    // Incoming watts per unit receiver area, independent of the lens motion's
    // local magnification. Convert to directional density at the shading point.
    out.fluxDensity = transmission * (ray.w * select(0.25, 1.0, merged) / footprint.area);
    let u = footprint.points[1]-footprint.points[0];
    let v = footprint.points[2]-footprint.points[0];
    let orientedArea = cross(u,v);
    let inverseArea = orientedArea / dot(orientedArea, orientedArea);
    out.baryU = cross(v, inverseArea);
    out.baryV = cross(inverseArea, u);
    out.receiverOriginAndMapped = vec4f(footprint.points[0], 1);
    out.sourceOrigin = source[0];
    out.sourceU = source[1]-source[0];
    out.sourceV = source[2]-source[0];
  } else {
    let area = perpendicularArea(parent, direction);
    if (!(area > 0.0)) { return out; }
    out.fluxDensity = transmission * (ray.w / area);
  }
  out.receiver = vec2u(tri.objectId, hitId - 1u);
  out.hitPlane = vec4f(n, -dot(n, tri.a));
  let sourceNormal = normalize(cross(parent[1]-parent[0], parent[2]-parent[0]));
  out.sourcePlane = vec4f(sourceNormal, -dot(sourceNormal, parent[0]));
  out.directionAndTinyArea = vec4f(direction, 0.0);
  var projected: array<vec4f, 3>;
  for (var i = 0u; i < 3u; i++) {
    projected[i] = frame.localVP * vec4f(footprint.points[i], 1.0);
  }

  // Clip before dividing by w, including beams seen from inside their volume.
  var clipped: array<vec4f, 4>;
  var count = 0u;
  var prev = projected[2];
  for (var i = 0u; i < 3u; i++) {
    let p = projected[i];
    if ((prev.z < 0.0) != (p.z < 0.0)) {
      clipped[count] = mix(prev, p, prev.z / (prev.z - p.z));
      count++;
    }
    if (p.z >= 0.0) { clipped[count] = p; count++; }
    prev = p;
  }
  if (count < 3u) { return out; }
  var screen: array<vec2f, 4>;
  var lo = vec2f(1e30);
  var hi = -lo;
  for (var i = 0u; i < count; i++) {
    let p = clipped[i];
    screen[i] = (p.xy / p.w * vec2f(0.5,-0.5) + 0.5) * frame.targetSize;
    lo = min(lo, screen[i]);
    hi = max(hi, screen[i]);
  }
  out.a = screen[0];
  out.b = screen[1];
  out.c = screen[2];
  out.d = select(screen[2], screen[3], count == 4u);
  if (count == 3u && all(floor(lo) == floor(hi))) {
    out.directionAndTinyArea.w = 0.5 * abs(cross2(out.b - out.a, out.c - out.a));
  }
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u));
  let uv = mix(floor(lo), ceil(hi), corner) / frame.targetSize;
  out.position = vec4f(uv * vec2f(2,-2) + vec2f(-1,1), 0, 1);
  return out;
}

// Integrate both coverage and its first moment. The shadow segment should
// start on the illuminated part of a pixel, even for a sliver at its edge.
fn coveredSample(input: ExportSplat) -> vec3f {
  let origin = floor(input.position.xy);
  if (input.directionAndTinyArea.w > 0.0) {
    return vec3f(((input.a - origin) + (input.b - origin) + (input.c - origin)) / 3.0,
                 input.directionAndTinyArea.w);
  }
  var poly: Polygon;
  poly.points[0] = input.a - origin;
  poly.points[1] = input.b - origin;
  poly.points[2] = input.c - origin;
  poly.points[3] = input.d - origin;
  poly.count = select(3u, 4u, any(input.c != input.d));
  poly = clipEdge(poly, 0u, 0.0, true);
  poly = clipEdge(poly, 0u, 1.0, false);
  poly = clipEdge(poly, 1u, 0.0, true);
  poly = clipEdge(poly, 1u, 1.0, false);
  var twiceArea = 0.0;
  var moment = vec2f(0);
  let a = poly.points[0];
  for (var i = 1u; i + 1u < poly.count; i++) {
    let b = poly.points[i];
    let c = poly.points[i+1u];
    let weight = abs(cross2(b-a, c-a));
    twiceArea += weight;
    moment += weight * (a + b + c);
  }
  if (!(twiceArea > 0.0)) { return vec3f(0); }
  return vec3f(moment / (3.0 * twiceArea), min(1.0, 0.5 * twiceArea));
}

fn shadowed(p: vec3f, l: vec3f, distanceToLens: f32, receiver: u32) -> bool {
  // Roundoff is proportional to coordinate magnitude. Skip the receiver
  // itself and use a finite upper bound so objects behind the lens never mask it.
  let magnitude = max(max(abs(p.x), abs(p.y)), max(abs(p.z), distanceToLens));
  let bias = max(1e-7, 8.0 * 1.192093e-7 * magnitude);
  let limit = distanceToLens - bias;
  let axes = rayAxes(l);
  var id = 0u;
  loop {
    if (id >= arrayLength(&nodes)) { break; }
    let node = nodes[id];
    if (!intersectsNode(node, p, l, limit)) { id = node.escape; continue; }
    for (var j = node.first; j < node.first + node.count; j++) {
      if (j == receiver) { continue; }
      let t = triangleDistance(triangles[j], p, axes, true);
      if (t > bias && t < limit) { return true; }
    }
    id++;
  }
  return false;
}

// Intersect the camera ray with the rasterized triangle's plane, relative to
// a vertex on that plane. Using the two screen coordinates avoids inverting
// quantized camera depth when the near plane is close or the view is grazing.
fn pointOnReceiver(ndc: vec2f, tri: Triangle, n: vec3f, fallback: vec3f) -> vec3f {
  let m = frame.localVP;
  let w = vec3f(m[0].w, m[1].w, m[2].w);
  let x = vec3f(m[0].x, m[1].x, m[2].x) - ndc.x * w;
  let y = vec3f(m[0].y, m[1].y, m[2].y) - ndc.y * w;
  let yn = cross(y,n);
  let det = dot(x,yn);
  if (abs(det) <= 1e-7 * length(cross(x,y))) { return fallback; }
  let a = m * vec4f(tri.a,1);
  let rhs = ndc * a.w - a.xy;
  return tri.a + (rhs.x * yn + rhs.y * cross(n,x)) / det;
}

fn directBrdf(base: vec3f, n: vec3f, l: vec3f, v: vec3f, roughness: f32, metallic: f32) -> vec3f {
  let nv = clamp(dot(n, v), 0.0, 1.0);
  let nl = clamp(dot(n, l), 0.0, 1.0);
  if (nl <= 0.0) { return vec3f(0); }
  let h = normalize(l + v);
  let nh = clamp(dot(n, h), 0.0, 1.0);
  let vh = clamp(dot(v, h), 0.0, 1.0);
  let f0 = mix(vec3f(0.04), base, metallic);
  let fresnel = f0 + (vec3f(1)-f0) * pow(1.0-vh, 5.0);
  // Integrate the actual angular distribution one beam at a time. The
  // numerical floor keeps a perfectly polished microfacet peak representable.
  let alpha = max(roughness*roughness, 0.002);
  let a2 = alpha*alpha;
  let denom = (1.0 - nh*nh) + nh*nh*a2;
  let distribution = a2 / (3.14159265 * denom * denom);
  let lambdaV = nl * sqrt(nv*nv*(1.0-a2) + a2);
  let lambdaL = nv * sqrt(nl*nl*(1.0-a2) + a2);
  let visibility = 0.5 / max(lambdaV + lambdaL, 1e-10);
  let diffuse = (1.0-metallic) * (vec3f(1)-fresnel) * base / 3.14159265;
  return nl * (diffuse + fresnel * distribution * visibility * specularViewWeight(nv));
}

fn onReceiverPlane(point: vec3f, plane: vec4f) -> bool {
  let scale = dot(abs(point),abs(plane.xyz)) + abs(plane.w);
  return abs(dot(point,plane.xyz) + plane.w) <= max(1e-7, 8.0 * 1.192093e-7 * scale);
}

struct ExportLight {
  @location(0) direct: vec4f,
  @location(1) irradiance: vec4f,
}

fn exportRadiance(input: ExportSplat) -> ExportLight {
  let pixel = vec2i(input.position.xy);
  let visible = textureLoad(sceneObject, pixel, 0);
  if (visible.r == 0u) { discard; }
  let actual = textureLoad(visibleReceiver, pixel, 0).r;
  if (visible.r != input.receiver.x) {
    // One continuous receiver may be authored as multiple objects. Let the
    // footprint cross their boundary only if the visible face shares its plane.
    if (actual == 0u) { discard; }
    let tri = triangles[actual - 1u];
    if (!(onReceiverPlane(tri.a, input.hitPlane) && onReceiverPlane(tri.b, input.hitPlane) &&
          onReceiverPlane(tri.c, input.hitPlane))) { discard; }
  }
  var ng = normalize(unpack4x8snorm(visible.g).xyz);
  let covered = coveredSample(input);
  if (!(covered.z > 0.0)) { discard; }

  let inverse = frame.inverseLocalVP;
  let pixelToNdc = vec2f(2,-2) / frame.targetSize;
  let ndc = input.position.xy * pixelToNdc + vec2f(-1,1);
  let h = inverse * vec4f(ndc, textureLoad(sceneDepth, pixel, 0), 1.0);
  let depthPoint = h.xyz/h.w;
  let hx = h + inverse[0] * pixelToNdc.x;
  let hy = h + inverse[1] * pixelToNdc.y;
  let pixelMeters = max(length(hx.xyz/hx.w-depthPoint), length(hy.xyz/hy.w-depthPoint));

  // Intersect the ray through the coverage centroid with the G-buffer
  // surface's tangent plane. This works for off-axis and orthographic tiles.
  let sampleNdc = ndc + (covered.xy - 0.5) * pixelToNdc;
  let near = inverse * vec4f(sampleNdc, 0, 1);
  let depthColumn = inverse[2];
  let v = normalize(near.xyz * depthColumn.w - depthColumn.xyz * near.w);
  let delta = (covered.xy - 0.5) * pixelToNdc;
  let hc = h + delta.x * inverse[0] + delta.y * inverse[1];
  let q = hc.xyz / hc.w;
  let nv = dot(ng, v);
  var samplePoint = depthPoint;
  if (abs(nv) > 1e-5) { samplePoint = q + v * (dot(ng,depthPoint-q) / nv); }
  var receiver = input.receiver.y;
  if (actual != 0u) {
    receiver = actual - 1u;
    let tri = triangles[receiver];
    let geometric = normalize(cross(tri.b-tri.a, tri.c-tri.a));
    ng = select(geometric, -geometric, dot(geometric,ng) < 0.0);
    samplePoint = pointOnReceiver(sampleNdc, tri, ng, samplePoint);
  }
  if (dot(ng,input.hitPlane.xyz) < 0.85) { discard; }
  if (receiver != input.receiver.y || actual == 0u) {
    if (abs(dot(input.hitPlane, vec4f(samplePoint,1))) > 2e-5 + 0.25 * pixelMeters) { discard; }
  }
  var l = -input.directionAndTinyArea.xyz;
  var distanceToLens: f32;
  var fluxDensity = input.fluxDensity;
  if (input.receiverOriginAndMapped.w > 0.0) {
    let deltaP = samplePoint - input.receiverOriginAndMapped.xyz;
    let atLens = input.sourceOrigin + input.sourceU*dot(input.baryU, deltaP) +
      input.sourceV*dot(input.baryV, deltaP);
    let segment = atLens - samplePoint;
    distanceToLens = length(segment);
    if (!(distanceToLens > 0.0)) { discard; }
    l = segment / distanceToLens;
    let cosine = dot(input.hitPlane.xyz, l);
    if (!(cosine > 1e-7)) { discard; }
    fluxDensity /= cosine;
  } else {
    distanceToLens = -dot(input.sourcePlane, vec4f(samplePoint,1)) / dot(input.sourcePlane.xyz,l);
  }
  let ngl = dot(ng,l);
  if (!(ngl > 0.0)) { discard; }
  if (!(distanceToLens > 0.0)) { discard; }
  if (shadowed(samplePoint, l, distanceToLens, receiver)) { discard; }

  let base = litBaseColor(textureLoad(albedo, pixel, 0).rgb, materialLighting);
  let physical = unpack4x8unorm(textureLoad(sceneMaterial, pixel, 0).r);
  var response = base * (ngl / 3.14159265);
  if (physical.b > 0.5) {
    let n = normalize((textureLoad(normalAndFloor, pixel, 0).xyz * 255.0 - 128.0) / 127.0);
    response = directBrdf(base, n, l, v, physical.r, physical.g);
  }
  var light: ExportLight;
  light.direct = vec4f(covered.z * fluxDensity * vec3f(1.0,0.97,0.92) * response, 0.0);
  if (collectIrradiance) {
    // Unit-albedo Lambertian response isolates the incident light from the material.
    light.irradiance = vec4f(covered.z * fluxDensity * ngl / 3.14159265, 0.0);
  }
  return light;
}
