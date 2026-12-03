import scatteredFluence from './shaders/scattered-fluence.wgsl?raw'
import spreadShader from './shaders/beam-volume-spread.wgsl?raw'

// At full width the Gaussian standard deviation reaches this fraction of
// the optical volume's horizontal span at the receiver.
export const maxSpreadFraction = 0.038

export function createBeamSpread(device: GPUDevice, source: GPUTextureView, size: [number, number, number]) {
  const module = device.createShaderModule({
    label: 'Transverse beam spread', code: scatteredFluence + '\n' + spreadShader,
  })
  const uniform = device.createBuffer({
    label: 'Beam spread parameters', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  function createStage(horizontal: boolean, input: GPUTextureView) {
    const label = horizontal ? 'Spread beam rows' : 'Spread beam columns'
    const texture = device.createTexture({ label, dimension: '3d', size, format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING })
    const view = texture.createView()
    const pipeline = device.createComputePipeline({ label, layout: 'auto',
      compute: { module, entryPoint: 'spread', constants: { horizontal: Number(horizontal) } } })
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: input }, { binding: 2, resource: view },
    ] })
    return { view, texture, pipeline, group }
  }
  const rows = createStage(true, source)
  const columns = createStage(false, rows.view)
  const [width, height, depth] = size
  const data = new Float32Array(8)
  return {
    view: columns.view,
    filter(encoder: GPUCommandEncoder, sigmaX: number, sigmaY: number, magnificationX: number,
      magnificationY: number, incidentIrradiance: number) {
      data.set([sigmaX, sigmaY, magnificationX, magnificationY,
        incidentIrradiance > 0 ? 1 / Math.max(1e-12, incidentIrradiance) : 0])
      device.queue.writeBuffer(uniform, 0, data)
      const pass = encoder.beginComputePass({ label: 'Spread light across optical slices' })
      pass.setPipeline(rows.pipeline)
      pass.setBindGroup(0, rows.group)
      pass.dispatchWorkgroups(Math.ceil(width / 64), height, depth)
      pass.setPipeline(columns.pipeline)
      pass.setBindGroup(0, columns.group)
      pass.dispatchWorkgroups(Math.ceil(height / 64), width, depth)
      pass.end()
    },
    destroy() {
      rows.texture.destroy()
      columns.texture.destroy()
      uniform.destroy()
    },
  }
}
