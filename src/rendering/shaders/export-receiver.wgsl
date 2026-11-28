@group(0) @binding(0) var<uniform> localVP: mat4x4f;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var objects: texture_2d<u32>;

struct ReceiverVertex {
  @invariant @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) id: u32,
  @location(1) @interpolate(flat) objectId: u32,
  @location(2) @interpolate(flat) doubleSided: u32,
}

@vertex
fn receiverVertex(@builtin(vertex_index) corner: u32, @builtin(instance_index) id: u32) -> ReceiverVertex {
  let tri = triangles[id];
  var point = tri.a;
  if (corner == 1u) { point = tri.b; }
  if (corner == 2u) { point = tri.c; }
  return ReceiverVertex(localVP * vec4f(point, 1.0), id + 1u, tri.objectId, tri.doubleSided);
}

@fragment
fn receiverId(input: ReceiverVertex, @builtin(front_facing) front: bool) -> @location(0) u32 {
  if (!front && input.doubleSided == 0u) { discard; }
  if (textureLoad(objects, vec2i(input.position.xy), 0).r != input.objectId) { discard; }
  return input.id;
}
