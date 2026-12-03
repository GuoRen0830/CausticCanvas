struct SpreadParams {
  sigma: vec2f,
  receiverMagnification: vec2f,
  invIncident: f32,
}

@group(0) @binding(0) var<uniform> spreadParams: SpreadParams;
@group(0) @binding(1) var sourceField: texture_3d<f32>;
@group(0) @binding(2) var spreadField: texture_storage_3d<rgba16float, write>;
override horizontal: bool;

const tileWidth = 64u;
// Covers the entire transverse resolution, including very narrow receivers.
const maxRadius = 144u;
var<workgroup> lightTile: array<vec3f, tileWidth + 2u * maxRadius>;
var<workgroup> kernel: array<f32, maxRadius + 1u>;

@compute @workgroup_size(64)
fn spread(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let dims = textureDimensions(sourceField);
  let rowLength = select(dims.y, dims.x, horizontal);
  let rowCount = select(dims.x, dims.y, horizontal);
  if (group.y >= rowCount || group.z >= dims.z) { return; }

  let z = (f32(group.z) + 0.5) / f32(dims.z);
  let sigma = max(0.25, select(spreadParams.sigma.y, spreadParams.sigma.x, horizontal)
    * mix(0.22, 1.0, sqrt(z)));
  let radius = min(maxRadius, u32(ceil(2.8 * sigma)));
  let tileStart = group.x * tileWidth;

  // Classify each input texel once per tile, before mixing neighbouring shafts.
  // Black halo samples retain their kernel weight so the field ends in darkness.
  for (var i = lane; i < tileWidth + 2u * radius; i += tileWidth) {
    let along = i32(tileStart + i) - i32(radius);
    var radiance = vec3f(0);
    if (along >= 0 && along < i32(rowLength)) {
      let xy = select(vec2i(i32(group.y), along), vec2i(along, i32(group.y)), horizontal);
      let field = textureLoad(sourceField, vec3i(xy, i32(group.z)), 0);
      radiance = field.rgb;
      if (horizontal) {
        radiance = scatteredFluence(field, spreadParams.receiverMagnification, z, spreadParams.invIncident);
      }
    }
    lightTile[i] = radiance;
  }
  for (var i = lane; i <= radius; i += tileWidth) {
    kernel[i] = exp(-0.5 * f32(i * i) / (sigma * sigma));
  }
  workgroupBarrier();

  let along = tileStart + lane;
  if (along >= rowLength) { return; }
  let center = lane + radius;
  var sum = lightTile[center];
  var normalization = 1.0;
  for (var i = 1u; i <= radius; i++) {
    let w = kernel[i];
    sum += w * (lightTile[center - i] + lightTile[center + i]);
    normalization += 2.0 * w;
  }
  let xy = select(vec2u(group.y, along), vec2u(along, group.y), horizontal);
  textureStore(spreadField, vec3i(vec3u(xy, group.z)), vec4f(min(sum / normalization, vec3f(65504.0)), 1.0));
}
