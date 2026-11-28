@group(1) @binding(6) var cornerProjection: texture_2d<u32>;

fn cornerSample(id: u32) -> vec4u {
  let width = textureDimensions(cornerProjection).x;
  return textureLoad(cornerProjection, vec2u(id % width, id / width), 0);
}

fn cornerRay(id: u32) -> CornerRay {
  return decodeCornerRay(cornerSample(id), sourceVertex(id));
}
