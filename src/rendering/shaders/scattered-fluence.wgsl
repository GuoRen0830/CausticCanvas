const diffuseWeight = 0.075;

// RGB carries local fluence, alpha its broader contrast reference. Bright folds
// scatter more light than a smooth fan at the same depth.
fn scatteredFluence(field: vec4f, magnification: vec2f, z: f32, invIncident: f32) -> vec3f {
  let span = mix(vec2f(1.0), magnification, z);
  let relative = vec2f(max(field.r, max(field.g, field.b)), field.a) * (span.x * span.y * invIncident);
  let prominence = (relative.x - relative.y) / (relative.x + relative.y + 0.5);
  let ridge = smoothstep(0.04, 0.38, prominence);
  let focus = smoothstep(1.45, 5.75, relative.x);
  return field.rgb * (diffuseWeight + focus * (0.5 + 1.7 * ridge));
}
