export interface LensState {
  // Vertex counts along each axis, including boundaries.
  columns: number
  rows: number

  // Centered XY aperture in meters; uniformly spaced vertices.
  // Columns run from -sizeX/2 to +sizeX/2; rows from -sizeY/2 to +sizeY/2.
  sizeX: number
  sizeY: number

  // Exit-surface z in meters; the entry plane is z = 0.
  // Row-major f32 values, starting at byte offset 0.
  // All shared height buffers require STORAGE | COPY_SRC | COPY_DST.
  heightBuffer: GPUBuffer
  // Initial flat exit height in metres, used when seeding a fresh design.
  flatThickness?: number

  // Optional XY displacement of each vertex from its uniform grid position, in
  // meters: row-major vec2<f32> (x, y) per vertex, starting at byte offset 0.
  // Missing means every vertex sits on the grid. Boundary vertices only slide
  // along the aperture edge, so the aperture itself never changes.
  // Same usage flags as the height buffer.
  offsetBuffer?: GPUBuffer
}

export interface OpticalConfig {
  // Ideal lossless refraction; omit absorption and Fresnel reflection.
  // The optimizer must keep the surface within the valid refraction domain.
  // Refractive indices of the lens and surrounding medium.
  lensIOR: number
  outsideIOR: number

  // Uniform parallel light travels along +Z.
  // Irradiance just before the entry plane, in W/m^2.
  incidentIrradiance: number
}

export interface TriangleBeamField {
  // Snapshot of the lens metadata and buffer handle used to generate the beams.
  // GPU readers must use the matching height data, before either buffer is reused.
  readonly lens: Readonly<LensState>

  // One uniform parallel beam per triangle in row-major cell order.
  // For cell corners a, b on the first row and c, d on the next,
  // the triangles are (a, b, c) and (b, d, c).
  // Count: 2 * (lens.columns - 1) * (lens.rows - 1); no compaction.
  // STORAGE array<vec4<f32>>, byte offset 0, 16-byte stride.
  // xyz: unit propagation direction in lens-local coordinates.
  // w: total transmitted radiant flux in W, finite and nonnegative.
  // For valid lossless beams: incidentIrradiance * triangle XY area, using the
  // displaced vertex positions when the lens has offsets.
  // Inactive beams use (0, 0, 1, 0); consumers skip zero flux.
  // Consumers borrow both buffers; resource owners manage their lifetime.
  readonly buffer: GPUBuffer
}

export interface TargetImage {
  width: number
  height: number
  // Changes when the coverage changes. The lens optimizer keys its run to this value.
  version: number

  // Linear shape weights in [0, 1]; no gamma decoding.
  // Row-major, starting at optical -Y (the top row of the drawing pad).
  values: Float32Array
  // Optional unpremultiplied, linear RGB transmission, three floats per pixel
  // in the same row order. Omitted for white light. Coverage stays in values.
  colors?: Float32Array
  // Optional linear light multiplier per pixel, independent of pigment and coverage.
  // One is neutral. Both pigment and gain edits advance colorVersion.
  gains?: Float32Array
  colorVersion?: number
}

export interface ReceiverPlane {
  // Centered on the optical Z axis and parallel to the XY plane.
  // Absolute z in meters, measured from the lens entry plane.
  z: number

  // Physical dimensions in meters.
  sizeX: number
  sizeY: number

  // Image resolution; row 0 corresponds to the optical -Y edge.
  width: number
  height: number
}

export type CausticImage = {
  // Linear irradiance in W/m^2; no exposure or tone mapping.
  readonly width: number
  readonly height: number

  // Row 0 maps to the receiver's optical -Y edge.
} & (
  | {
      readonly kind: 'buffer'

      // Row-major f32 values, starting at byte offset 0.
      readonly buffer: GPUBuffer
    }
  | {
      readonly kind: 'texture'

      // A single-mip, single-layer r32float 2D view.
      readonly view: GPUTextureView
    }
)

export interface ForwardInput {
  // Borrowed inputs; the forward model must not modify them.
  readonly lens: Readonly<LensState>
  readonly optics: Readonly<OpticalConfig>
  readonly receiver: Readonly<ReceiverPlane>
}

export interface ForwardResult {
  // Beams and image belong to the same evaluation.
  readonly beams: TriangleBeamField

  // Snapshot of the receiver used for this evaluation.
  readonly receiver: Readonly<ReceiverPlane>

  // Optional BVH first hits for this exact mesh and beam evaluation.
  readonly firstHits?: { readonly mesh: object; readonly buffer: GPUBuffer; readonly triangles: GPUBuffer; readonly nodes?: GPUBuffer }

  // Light-view scene irradiance, or unobstructed plane irradiance in plane mode, generated from these beams, at the receiver resolution.
  // Each call replaces prior values; no accumulation across evaluations.
  // Export buffers with STORAGE usage, or textures with TEXTURE_BINDING usage.
  readonly caustic: CausticImage

  // GPU outputs are borrowed, reusable storage, not persistent copies.
  // Record dependent reads before the next encode or input-height overwrite.
  // Submit command buffers in that same order and keep resources alive.
}

export interface ForwardModel {
  // Fixed physical area (m^2) per design pixel, zero for background.
  // Models without a scene use the uniform pixel area of the reference plane.
  readonly targetSurfaceAreas?: Float32Array
  // Optional z of the first surface hit per design pixel, zero for background.
  readonly targetDepths?: Float32Array

  // Keep the caustic image kind stable for this model instance.
  // Pipelines must be ready; all resources must use the encoder's device.
  // Call between passes; record a full evaluation and close all opened passes.
  // Never finish or submit the encoder; the caller controls submission.
  // Return GPU handles without waiting for execution or reading data back.
  // Multiple calls may share an encoder; preserve each call's parameter values.
  encode(encoder: GPUCommandEncoder, input: ForwardInput): ForwardResult

  // A/B gradient protocol (see 03 and the A-to-B handoff).
  // Record the vector-Jacobian product of the latest encode for this input:
  // heightGradient[v] = sum_j pixelGradient[j] * dE[j] / dh[v].
  // pixelGradient: borrowed STORAGE row-major f32 dL/dE per receiver pixel,
  // starting at optical -Y, in loss units per (W/m^2).
  // heightGradient: borrowed STORAGE row-major f32 dL/dh per lens vertex,
  // in loss units per meter. Overwrite every entry; never accumulate.
  // Pass the exact result of that encode, before its outputs or heights are reused.
  // The same recording rules as encode apply: no finish, submit, or readback.
  // offsetGradient, when given: borrowed STORAGE row-major vec2<f32> dL/d(x, y)
  // per lens vertex, in loss units per meter, overwritten like heightGradient.
  encodeBackward?(
    encoder: GPUCommandEncoder,
    input: ForwardInput,
    result: ForwardResult,
    pixelGradient: GPUBuffer,
    heightGradient: GPUBuffer,
    offsetGradient?: GPUBuffer,
  ): void

  // Release owned resources only; never destroy the borrowed lens heights.
  destroy(): void
}

export interface OptimizationStepResult {
  readonly lens: LensState

  // Stop scheduling this target after submitting the current batch.
  // A CPU-known decision, not a GPU-completion or readback signal.
  readonly done: boolean

  // Optional forward evaluation the step already encoded, of the heights
  // before its update. A caller may display it instead of encoding another
  // forward pass; it lags the returned heights by one step.
  readonly preview?: ForwardResult
}

export interface LensOptimizer {
  // Call before encoding a batch, after submitting any previous batch.
  // Upload new target versions once; never modify the caller's values.
  // A new version starts a new run; unchanged versions preserve progress.
  // Normalize weights to P = incidentIrradiance * lens.sizeX * lens.sizeY.
  // For pixel area dA, target E[i] = P * weight[i] / sum(weight[j] * dA[j]).
  // Do not normalize by the current received power or display exposure.
  // Null or all-zero targets disable updates without resetting the lens.
  setTarget(target: Readonly<TargetImage> | null): void

  // Encode one update using the forward model captured during creation.
  // Nonempty target dimensions must match input.receiver.
  // Preserve grid and aperture metadata; height storage may be reused.
  // Consume old forward and gradient data before overwriting source heights.
  // Missing or empty targets return { lens: input.lens, done: true }.
  // A completed run stays done until setTarget receives a new version.
  // Report done using a step limit or already available convergence information;
  // never wait for GPU results here. The last call may still update the lens.
  // Pipelines must be ready and all resources must use the same device.
  // Call between passes; close all opened passes, never finish or submit.
  // Multiple steps may share an encoder; preserve each step's parameters.
  // Return without waiting for GPU execution or reading data back.
  encodeStep(
    encoder: GPUCommandEncoder,
    input: ForwardInput,
  ): OptimizationStepResult

  // Release owned resources only; keep the shared forward model and borrowed heights.
  destroy(): void
}

export interface AppState {
  // Latest drawing snapshot, including an empty target.
  target: TargetImage | null

  // Current lens geometry used by the optical simulation.
  lens: LensState

  // Optical inputs shared by the forward model and optimizer.
  optics: OpticalConfig

  // Reference plane and XY extent of the fixed design view.
  receiver: ReceiverPlane
}
