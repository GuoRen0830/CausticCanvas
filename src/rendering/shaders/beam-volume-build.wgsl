struct VolumeParams {
  grid: vec2u, strata: vec2u,
  aperture: vec2f, hasHits: u32, hasColor: u32,
  lower: vec3f, wholeUnit: f32,
  cellSize: vec3f, pad2: f32,
  resolution: vec3u, pad3: u32,
}
@group(0) @binding(0) var<uniform> volume: VolumeParams;
@group(0) @binding(1) var<storage, read> heights: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<vec2f>;
@group(0) @binding(3) var<storage, read> beams: array<vec4f>;
@group(0) @binding(5) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(6) var<storage, read_write> field: array<atomic<u32>>;
@group(0) @binding(7) var lightVolume: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var apertureColor: texture_2d<f32>;
@group(1) @binding(2) var<uniform> firstSample: u32;
override traceSampleHits: bool = false;

fn vertex(id: u32) -> vec3f {
  let xy = vec2f(vec2u(id % volume.grid.x, id / volume.grid.x)) / vec2f(volume.grid - 1u);
  return vec3f((xy - 0.5) * volume.aperture + offsets[id], heights[id]);
}

fn jitter(seed: u32) -> f32 {
  var n = seed ^ (seed >> 16u);
  n *= 0x7feb352du;
  n ^= n >> 15u;
  n *= 0x846ca68bu;
  return f32((n ^ (n >> 16u)) >> 8u) * (1.0 / 16777216.0);
}

fn flatIndex(cell: vec3u, size: vec3u) -> u32 {
  return (cell.z * size.y + cell.y) * size.x + cell.x;
}

fn voxelCount() -> u32 {
  return volume.resolution.x * volume.resolution.y * volume.resolution.z;
}

fn overflowWord(index: u32) -> u32 {
  return 6u * voxelCount() + (index >> 5u);
}

fn addFluence(index: u32, amount: f32) {
  if (!(amount > 0.0)) { return; }
  // Native integer adds have bounded work even when thousands of caustic
  // samples meet in one cell. Two words preserve faint and bright shafts.
  let scaled = min(amount, 65504.0) / volume.wholeUnit;
  var whole = u32(scaled);
  let fraction = u32(round(fract(scaled) * 4294967296.0));
  if (fraction != 0u) {
    let old = atomicAdd(&field[2u*index], fraction);
    whole += u32(old > 0xffffffffu - fraction);
  }
  if (whole != 0u) {
    let old = atomicAdd(&field[2u*index + 1u], whole);
    if (old > 0xffffffffu - whole) {
      // A wrapped 64-bit total already exceeds the rgba16float range.
      atomicOr(&field[overflowWord(index)], 1u << (index & 31u));
    }
  }
}

fn deposit(cell: vec3i, amount: f32, tint: vec3f) {
  if (any(cell < vec3i(0)) || any(cell >= vec3i(volume.resolution)) || !(amount > 0.0)) { return; }
  let index = flatIndex(vec3u(cell), volume.resolution);
  addFluence(index, amount * tint.r);
  if (volume.hasColor != 0u) {
    let stride = voxelCount();
    addFluence(index + stride, amount * tint.g);
    addFluence(index + 2u * stride, amount * tint.b);
  }
}

@compute @workgroup_size(64)
fn inject(@builtin(global_invocation_id) invocation: vec3u) {
  let seed = invocation.x + firstSample;
  if (seed >= volume.strata.x * volume.strata.y) { return; }
  let id = vec2u(seed % volume.strata.x, seed / volume.strata.x);
  // Sampling in undeformed aperture UV gives each source triangle the same
  // probability. Its actual displaced area is already included in beam.w.
  let uv = (vec2f(id.xy) + vec2f(jitter(2u * seed), jitter(2u * seed + 1u))) / vec2f(volume.strata);
  let cells = volume.grid - 1u;
  let position = uv * vec2f(cells);
  let cell = min(vec2u(position), cells - 1u);
  let local = position - vec2f(cell);
  let second = local.x + local.y > 1.0;
  let face = 2u * (cell.y * cells.x + cell.x) + u32(second);
  let ray = beams[face];
  if (!(ray.w > 0.0)) { return; }
  let i = cell.y * volume.grid.x + cell.x;
  let ids = vec3u(select(i, i + 1u, second), select(i + 1u, i + volume.grid.x + 1u, second), i + volume.grid.x);
  let a = vertex(ids.x);
  let b = vertex(ids.y);
  let c = vertex(ids.z);
  let centroid = (a + b + c) / 3.0;
  let bary = select(vec3f(1.0 - local.x - local.y, local.x, local.y),
                    vec3f(1.0 - local.y, local.x + local.y - 1.0, 1.0 - local.x), second);
  let origin = a * bary.x + b * bary.y + c * bary.z;
  let direction = volumeSampleDirection(ids, array(a,b,c), bary, ray.xyz);
  var tint = vec3f(1.0);
  if (volume.hasColor != 0u) {
    let texel = apertureTexel(select(centroid.xy, origin.xy, traceSampleHits),
      volume.aperture, textureDimensions(apertureColor));
    tint = textureLoad(apertureColor, texel, 0).rgb;
    if (all(tint == vec3f(0))) { return; }
  }
  var end = 1e20;
  if (volume.hasHits != 0u) {
    end = volumeHitDistance(origin, direction, centroid, face);
  }
  let start = (origin - volume.lower) / volume.cellSize;
  let velocity = direction / volume.cellSize;
  var enter = 0.0;
  for (var k = 0u; k < 3u; k++) {
    if (abs(velocity[k]) < 1e-12) {
      if (start[k] < 0.0 || start[k] >= f32(volume.resolution[k])) { return; }
    } else {
      let near = -start[k] / velocity[k];
      let far = (f32(volume.resolution[k]) - start[k]) / velocity[k];
      enter = max(enter, min(near, far));
      end = min(end, max(near, far));
    }
  }
  if (!(end > enter)) { return; }

  // Slice perpendicular to the dominant voxel-space direction. This also
  // covers very oblique rays without skipping cells along their long axis.
  let speed = abs(velocity);
  var k = select(0u, 1u, speed.y > speed.x);
  k = select(k, 2u, speed.z >= speed[k]);
  let u = (k + 1u) % 3u;
  let v = (k + 2u) % 3u;
  let p0 = start[k] + enter * velocity[k];
  let p1 = start[k] + end * velocity[k];
  let first = max(0, i32(floor(min(p0, p1))));
  let last = min(i32(volume.resolution[k]) - 1, i32(floor(max(p0, p1))));
  let inverseProbability = 2.0 * f32(cells.x) * f32(cells.y) / f32(volume.strata.x * volume.strata.y);
  let voxelVolume = volume.cellSize.x * volume.cellSize.y * volume.cellSize.z;
  let fluxPerVolume = ray.w * inverseProbability / voxelVolume;
  let stepT = 1.0 / velocity[k];
  for (var layer = first; layer <= last; layer++) {
    let left = (f32(layer) - start[k]) * stepT;
    let right = left + stepT;
    let t0 = max(enter, min(left, right));
    let t1 = min(end, max(left, right));
    if (t1 <= t0) { continue; }
    let center = start + (0.5 * (t0 + t1)) * velocity - 0.5;
    let across = vec2f(center[u], center[v]);
    let lower = vec2i(floor(across));
    let f = fract(across);
    // Track length times power divided by voxel volume gives W/m².
    let fluenceRate = (t1 - t0) * fluxPerVolume;
    var index = vec3i(0);
    index[k] = layer;
    index[u] = lower.x;
    index[v] = lower.y;
    deposit(index, fluenceRate * (1.0 - f.x) * (1.0 - f.y), tint);
    index[u] += 1;
    deposit(index, fluenceRate * f.x * (1.0 - f.y), tint);
    index[v] += 1;
    deposit(index, fluenceRate * f.x * f.y, tint);
    index[u] -= 1;
    deposit(index, fluenceRate * (1.0 - f.x) * f.y, tint);
  }
}

// After all deposits, keep a float in the low word. The horizontal filter
// can then reuse the high word for its output without overwriting neighbours.
@compute @workgroup_size(16, 16)
fn unpackFluence(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= volume.resolution)) { return; }
  let cell = flatIndex(id, volume.resolution);
  for (var channel = 0u; channel < select(1u, 3u, volume.hasColor != 0u); channel++) {
    let i = cell + channel * voxelCount();
    let low = atomicLoad(&field[2u*i]);
    let high = atomicLoad(&field[2u*i + 1u]);
    let capped = (atomicLoad(&field[overflowWord(i)]) & (1u << (i & 31u))) != 0u;
    let value = volume.wholeUnit * (f32(high) + f32(low) * (1.0/4294967296.0));
    atomicStore(&field[2u*i], bitcast<u32>(select(min(65504.0, value), 65504.0, capped)));
  }
}

fn rowSample(id: vec3u, dx: i32) -> vec3f {
  let x = i32(id.x) + dx;
  if (x < 0 || x >= i32(volume.resolution.x)) { return vec3f(0); }
  let index = flatIndex(vec3u(u32(x), id.yz), volume.resolution);
  let r = bitcast<f32>(atomicLoad(&field[2u*index]));
  if (volume.hasColor == 0u) { return vec3f(r); }
  let stride = voxelCount();
  return vec3f(r, bitcast<f32>(atomicLoad(&field[2u*(index + stride)])),
    bitcast<f32>(atomicLoad(&field[2u*(index + 2u * stride)])));
}

// One common contrast reference preserves the hue of a narrow coloured shaft.
fn peak(rgb: vec3f) -> f32 {
  return max(rgb.r, max(rgb.g, rgb.b));
}

// Two separable transverse filters in one pair of passes: a one-voxel tent
// for fluence and a broader binomial kernel for its local contrast reference.
// Neither filter spans depth layers, so it cannot extend a terminated ray in Z.
@compute @workgroup_size(16, 16)
fn filterRows(@builtin(global_invocation_id) id: vec3u) {
  if (any(id >= volume.resolution)) { return; }
  let center = rowSample(id, 0);
  let narrow = (rowSample(id, -1) + 2.0 * center + rowSample(id, 1)) * 0.25;
  let broad = (peak(rowSample(id, -6)) + peak(rowSample(id, 6))
    + 4.0 * (peak(rowSample(id, -3)) + peak(rowSample(id, 3))) + 6.0 * peak(center)) / 16.0;
  let index = flatIndex(id, volume.resolution);
  atomicStore(&field[2u*index + 1u], pack2x16float(vec2f(narrow.r, broad)));
  if (volume.hasColor != 0u) {
    atomicStore(&field[2u*(index + voxelCount()) + 1u], pack2x16float(narrow.gb));
  }
}

fn columnSample(id: vec3u, dy: i32, size: vec3u, plane: u32) -> vec2f {
  let y = i32(id.y) + dy;
  if (y < 0 || y >= i32(size.y)) { return vec2f(0); }
  let index = plane + flatIndex(vec3u(id.x, u32(y), id.z), size);
  return unpack2x16float(atomicLoad(&field[2u*index + 1u]));
}

@compute @workgroup_size(16, 16)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(lightVolume);
  if (any(id >= size)) { return; }
  let center = columnSample(id, 0, size, 0u);
  let narrow = (columnSample(id, -1, size, 0u).x + 2.0 * center.x + columnSample(id, 1, size, 0u).x) * 0.25;
  let broad = (columnSample(id, -6, size, 0u).y + columnSample(id, 6, size, 0u).y
    + 4.0 * (columnSample(id, -3, size, 0u).y + columnSample(id, 3, size, 0u).y) + 6.0 * center.y) / 16.0;
  var rgb = vec3f(narrow);
  if (volume.hasColor != 0u) {
    let plane = voxelCount();
    let gb = (columnSample(id, -1, size, plane) + 2.0 * columnSample(id, 0, size, plane)
      + columnSample(id, 1, size, plane)) * 0.25;
    rgb = vec3f(narrow, gb);
  }
  textureStore(lightVolume, id, vec4f(rgb, broad));
}
