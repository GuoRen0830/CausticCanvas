struct FilterParams {
  size: vec2u,
  axis: vec2u,
  depthOffset: f32,
  perspective: u32,
  finalSweep: u32,
}

struct Surface {
  power: f32,
  chroma: u32,
  object: u32,
  normal: u32,
  depth: f32,
}

@group(0) @binding(0) var<uniform> params: FilterParams;
@group(0) @binding(1) var<storage, read_write> surfaces: array<Surface>;
@group(0) @binding(2) var<storage, read_write> edgeStops: array<f32>;
@group(0) @binding(3) var incident: texture_2d<f32>;
@group(0) @binding(4) var objects: texture_2d<u32>;
@group(0) @binding(5) var cameraDepth: texture_depth_2d;
@group(0) @binding(6) var previous: texture_2d<f32>;
@group(0) @binding(7) var result: texture_storage_2d<r32float, write>;

fn indexOf(p: vec2u) -> u32 { return p.y * params.size.x + p.x; }

@compute @workgroup_size(8,8)
fn readIrradiance(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.size)) { return; }
  let corner = vec2i(id.xy * 2u);
  let geometry = textureLoad(objects, corner, 0).rg;
  var object = geometry.x;
  var rgb = vec3f(0);
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      let at = corner + vec2i(x,y);
      rgb += textureLoad(incident, at, 0).rgb * 0.25;
      // A mixed-coverage pixel at a silhouette keeps its original independently shaded samples.
      if (textureLoad(objects, at, 0).r != geometry.x) { object = 0u; }
    }
  }
  let power = dot(rgb, vec3f(0.2126,0.7152,0.0722));
  let chroma = rgb / max(dot(rgb,vec3f(1)), 1e-20);
  let z = textureLoad(cameraDepth, corner, 0);
  let depth = select(z, log2(max(params.depthOffset - z, 1e-12)), params.perspective != 0u);
  surfaces[indexOf(id.xy)] = Surface(power, pack4x8unorm(vec4f(chroma,0)), object, geometry.y, depth);
  textureStore(result, id.xy, vec4f(power));
}

@compute @workgroup_size(8,8)
fn prepareGuide(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.size)) { return; }
  // Median stops distinguish a sustained jump in illumination from a thin bright filament.
  var samples: array<f32,9>;
  var count = 0u;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let p = clamp(vec2i(id.xy) + vec2i(x,y), vec2i(0), vec2i(params.size) - 1);
      let value = surfaces[indexOf(vec2u(p))].power;
      var j = count;
      while (j > 0u) {
        if (samples[j-1u] <= value) { break; }
        samples[j] = samples[j-1u];
        j--;
      }
      samples[j] = value;
      count++;
    }
  }
  edgeStops[indexOf(id.xy)] = log2(max(samples[4], 1e-20));
}

@compute @workgroup_size(8,8)
fn exchangeLight(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= params.size)) { return; }
  let index = indexOf(id.xy);
  let center = surfaces[index];
  let before = textureLoad(previous, id.xy, 0).r;
  var value = before;
  if (center.object != 0u) {
    let normal = unpack4x8snorm(center.normal).xyz;
    let chroma = unpack4x8unorm(center.chroma).rgb;
    let stops = edgeStops[index];
    let stride = f32(max(params.axis.x,params.axis.y));
    let depthScale = select(0.25, 1.0, params.perspective != 0u);
    let near = (0.032 + 0.0015 * stride) * depthScale;
    let far = (0.115 + 0.004 * stride) * depthScale;
    for (var i = -2; i <= 2; i++) {
      let q = vec2i(id.xy) + vec2i(params.axis) * i;
      if (i == 0 || any(q < vec2i(0)) || any(q >= vec2i(params.size))) { continue; }
      let neighborIndex = indexOf(vec2u(q));
      let other = surfaces[neighborIndex];
      if (other.object != center.object) { continue; }
      let deltaChroma = dot(abs(chroma-unpack4x8unorm(other.chroma).rgb),vec3f(1));
      var weight = 1.0 - smoothstep(1.8,3.6,abs(stops-edgeStops[neighborIndex]));
      weight *= 1.0 - smoothstep(0.10,0.38,deltaChroma);
      weight *= 1.0 - smoothstep(near,far,abs(center.depth-other.depth));
      weight *= smoothstep(0.60,0.85,dot(normal,unpack4x8snorm(other.normal).xyz));
      // Symmetric exchanges preserve total power. Rejected pairs contribute zero to both pixels.
      weight *= select(0.0625,0.25,abs(i) == 1);
      value += weight * (textureLoad(previous,q,0).r - before);
    }
  }
  if (params.finalSweep != 0u) {
    // A fully dark sample carries no directional material response to rescale.
    value = select(1.0, clamp(value / max(center.power,1e-20), 0.06, 5.0), center.power > 1e-20);
  }
  textureStore(result,id.xy,vec4f(value));
}
