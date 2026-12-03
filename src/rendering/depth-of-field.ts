import shader from './shaders/depth-of-field.wgsl?raw'

export interface FocusSettings {
  /** Positive camera-forward distance (clip.w) to the focus plane. */
  focusDistance: number
  /** Aperture, from pinhole (0) to fully open (1). */
  strength: number
}

interface DepthOfFieldParams extends FocusSettings {
  viewProjection: ArrayLike<number>
  /** Full composition height in output pixels, including when rendering a tile. */
  imageHeight: number
  /** The input and output are both manually encoded sRGB in non-sRGB textures. */
  encodedSRGB?: boolean
}

function radius(imageHeight: number, strength: number) {
  return Math.max(0, imageHeight) * 0.04 * Math.max(0, Math.min(1, strength))
}

/** Extra final-resolution pixels needed on every side of an export tile. */
export function depthOfFieldPadding(imageHeight: number, strength: number) {
  const r = radius(imageHeight, strength)
  return r > 0 ? Math.ceil(r) + 1 : 0
}

export function createDepthOfField(device: GPUDevice, outputFormat: GPUTextureFormat) {
  const module = device.createShaderModule({ label: 'Camera depth of field', code: shader })
  const pipeline = device.createRenderPipeline({
    label: 'Camera depth of field', layout: 'auto',
    vertex: { module, entryPoint: 'fullscreen' },
    fragment: { module, entryPoint: 'focus', targets: [{ format: outputFormat }] },
  })
  const uniforms = device.createBuffer({ label: 'Focus plane and aperture', size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' })
  let lastColor: GPUTextureView | undefined, lastDepth: GPUTextureView | undefined, group: GPUBindGroup
  return {
    render(encoder: GPUCommandEncoder, color: GPUTextureView, depth: GPUTextureView, output: GPUTextureView,
      { viewProjection: m, focusDistance, strength, imageHeight, encodedSRGB = false }: DepthOfFieldParams) {
      // For a perspective camera, clip.z = A * clip.w + B regardless of
      // the camera pose or XY tile transform. Hardware depth = A + B / clip.w.
      const a = (m[2] * m[3] + m[6] * m[7] + m[10] * m[11]) / (m[3] ** 2 + m[7] ** 2 + m[11] ** 2)
      const b = m[14] - a * m[15]
      const valid = b < 0 && Number.isFinite(a) && Number.isFinite(focusDistance) && focusDistance > 0
      device.queue.writeBuffer(uniforms, 0, Float32Array.of(a, valid ? focusDistance / -b : 0,
        valid ? radius(imageHeight, strength) : 0, Number(encodedSRGB)))
      if (color !== lastColor || depth !== lastDepth) {
        group = device.createBindGroup({ label: 'Focus inputs', layout: pipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uniforms } }, { binding: 1, resource: color },
          { binding: 2, resource: depth }, { binding: 3, resource: sampler },
        ] })
        lastColor = color
        lastDepth = depth
      }
      const pass = encoder.beginRenderPass({ label: 'Focus Room', colorAttachments: [
        { view: output, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] },
      ] })
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.draw(3)
      pass.end()
    },
    destroy() { uniforms.destroy() },
  }
}
