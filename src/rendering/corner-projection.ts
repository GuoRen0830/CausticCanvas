import type { TriangleBeamField } from '../contracts'
import hitTypes from './shaders/scene-hit.wgsl?raw'
import query from './shaders/bvh-query.wgsl?raw'
import shader from './shaders/corner-projection.wgsl?raw'

// The export owns this field for the lifetime of one PNG and shares it
// between all its tiles and the beam volume. Lens buffers are read-only.
export function createCornerProjection(device: GPUDevice) {
  const module = device.createShaderModule({ label: 'Shared corner refraction', code: [hitTypes, query, shader].join('\n') })
  const pipeline = device.createComputePipeline({ label: 'Refract and trace lens corners', layout: 'auto',
    compute: { module, entryPoint: 'traceCorners' } })
  const params = device.createBuffer({ label: 'Corner projection parameters', size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const unused = device.createBuffer({ label: 'Unused corner visibility', size: 48, usage: GPUBufferUsage.STORAGE })
  const data = new Float32Array(8), words = new Uint32Array(data.buffer)
  let texture: GPUTexture | undefined
  let view: GPUTextureView
  let group: GPUBindGroup | undefined
  let bound: GPUBuffer[] = []
  let bandBuffer: GPUBuffer | undefined
  let bands: GPUBindGroup[] = []
  let rowsPerBand = 0

  return {
    encode(encoder: GPUCommandEncoder, field: TriangleBeamField, offsets: GPUBuffer, relativeIOR: number,
      triangles?: GPUBuffer, nodes?: GPUBuffer): GPUTextureView {
      const { lens } = field
      const limit = device.limits.maxTextureDimension2D
      // Usually the texels follow the lens grid exactly. Very long or narrow
      // rectangular apertures can be packed into a different texture shape.
      const width = lens.columns <= limit && lens.rows <= limit ? lens.columns : limit
      const height = Math.ceil(lens.columns * lens.rows / width)
      if (height > limit) throw new Error('The lens exceeds the GPU texture size for continuous projection.')
      if (!texture || texture.width !== width || texture.height !== height) {
        texture?.destroy()
        bandBuffer?.destroy()
        texture = device.createTexture({ label: 'Refracted lens corner directions and hits',
          size: [width, height], format: 'rgba32uint', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING })
        view = texture.createView()
        group = undefined
        // A dense trained lens can send millions of rays through the scene
        // BVH. Give the driver scheduling points even when every corner hits.
        const groupsX = Math.ceil(width / 8)
        rowsPerBand = 8 * Math.max(1, Math.floor(2048 / groupsX))
        const count = Math.ceil(height / rowsPerBand)
        const stride = device.limits.minUniformBufferOffsetAlignment
        bandBuffer = device.createBuffer({ label: 'Corner trace row offsets', size: count * stride,
          usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true })
        const values = new Uint32Array(bandBuffer.getMappedRange())
        for (let i = 0; i < count; i++) values[i * stride / 4] = i * rowsPerBand
        bandBuffer.unmap()
        bands = Array.from({ length: count }, (_, i) => device.createBindGroup({
          layout: pipeline.getBindGroupLayout(1), entries: [{ binding: 0,
            resource: { buffer: bandBuffer!, offset: i * stride, size: 4 } }],
        }))
      }
      words.set([lens.columns, lens.rows], 0)
      data.set([lens.sizeX, lens.sizeY, relativeIOR], 2)
      words[5] = triangles && nodes ? 1 : 0
      device.queue.writeBuffer(params, 0, data)
      const buffers = [params, lens.heightBuffer, offsets, triangles ?? unused, nodes ?? unused]
      if (!group || buffers.some((b,i) => b !== bound[i])) {
        group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: params } },
          { binding: 1, resource: { buffer: lens.heightBuffer } },
          { binding: 2, resource: { buffer: offsets } },
          { binding: 3, resource: view },
          { binding: 4, resource: { buffer: buffers[3] } },
          { binding: 5, resource: { buffer: buffers[4] } },
        ] })
        bound = buffers
      }
      const pass = encoder.beginComputePass({ label: 'Lens corner refraction and first hits' })
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      for (let i = 0; i < bands.length; i++) {
        pass.setBindGroup(1, bands[i])
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(Math.min(rowsPerBand, height - i * rowsPerBand) / 8))
      }
      pass.end()
      return view
    },
    destroy() {
      texture?.destroy()
      bandBuffer?.destroy()
      params.destroy()
      unused.destroy()
    },
  }
}
