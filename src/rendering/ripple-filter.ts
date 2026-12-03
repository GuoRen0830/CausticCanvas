import shader from './shaders/ripple-filter.wgsl?raw'

function rippleStrides(imageLongEdge: number) {
  const strides: number[] = []
  for (let s = Math.max(1, Math.min(32, Math.round(imageLongEdge / 128))); s >= 1; s = Math.floor(s / 2)) {
    strides.unshift(s)
  }
  return strides
}

/** A sweep reaches two strides in either direction. The median guide needs one extra pixel. */
export function rippleFilterPadding(imageLongEdge: number) {
  return 1 + 2 * rippleStrides(imageLongEdge).reduce((sum, stride) => sum + stride, 0)
}

interface RippleInputs {
  /** Supersampled, linear incident RGB, independent of the material response. */
  irradiance: GPUTextureView
  object: GPUTextureView
  depth: GPUTextureView
}

export function createRippleFilter(device: GPUDevice, width: number, height: number, imageLongEdge: number,
  vp: ArrayLike<number>, inputs: RippleInputs) {
  const module = device.createShaderModule({ label: 'Surface-guided caustic detail', code: shader })
  const pipeline = (entryPoint: string) => device.createComputePipeline({ label: entryPoint, layout: 'auto',
    compute: { module, entryPoint } })
  const seed = pipeline('readIrradiance'), median = pipeline('prepareGuide'), sweep = pipeline('exchangeLight')
  const offsets = rippleStrides(imageLongEdge).flatMap(s => [[s, 0], [0, s]])
  const uniformAlignment = device.limits.minUniformBufferOffsetAlignment
  const alignment = Math.ceil(32 / uniformAlignment) * uniformAlignment
  const params = device.createBuffer({ label: 'Ripple sweep parameters', size: alignment * (offsets.length + 1),
    usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true })
  const values = params.getMappedRange()
  // For perspective projection, (depthOffset - hardwareDepth) is proportional to 1/z.
  // The ratio between depths is independent of scene scale and the off-axis tile projection.
  const perspective = vp[3] ** 2 + vp[7] ** 2 + vp[11] ** 2
  const depthOffset = perspective ? (vp[2]*vp[3] + vp[6]*vp[7] + vp[10]*vp[11]) / perspective : 0
  for (const [i, offset] of [[0, 0], ...offsets].entries()) {
    const at = i * alignment
    new Uint32Array(values, at, 4).set([width, height, offset[0], offset[1]])
    new Float32Array(values, at + 16, 1)[0] = depthOffset
    new Uint32Array(values, at + 20, 2).set([Number(perspective > 0), Number(i === offsets.length)])
  }
  params.unmap()
  const pixels = width * height
  const guides = device.createBuffer({ label: 'Ripple surface guides', size: pixels * 20, usage: GPUBufferUsage.STORAGE })
  const edges = device.createBuffer({ label: 'Ripple illumination edges', size: pixels * 4, usage: GPUBufferUsage.STORAGE })
  const textures = [0, 1].map(() => device.createTexture({ label: 'Filtered caustic irradiance', size: [width, height],
    format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }))
  const views = textures.map(t => t.createView())
  const uniform = (i: number) => ({ binding: 0, resource: { buffer: params, offset: i * alignment, size: 32 } })
  const surface = { binding: 1, resource: { buffer: guides } }, edge = { binding: 2, resource: { buffer: edges } }
  const group = (p: GPUComputePipeline, entries: GPUBindGroupEntry[]) =>
    device.createBindGroup({ layout: p.getBindGroupLayout(0), entries })
  const read = group(seed, [uniform(0), surface, { binding: 3, resource: inputs.irradiance },
    { binding: 4, resource: inputs.object }, { binding: 5, resource: inputs.depth }, { binding: 7, resource: views[0] }])
  const guide = group(median, [uniform(0), surface, edge])
  const sweeps = offsets.map((_, i) => group(sweep, [uniform(i + 1), surface, edge,
    { binding: 6, resource: views[i % 2] }, { binding: 7, resource: views[(i + 1) % 2] }]))
  return {
    gain: views[offsets.length % 2],
    encode(encoder: GPUCommandEncoder) {
      const pass = encoder.beginComputePass({ label: 'Filter caustic irradiance' })
      function dispatch(p: GPUComputePipeline, g: GPUBindGroup) {
        pass.setPipeline(p)
        pass.setBindGroup(0, g)
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8))
      }
      dispatch(seed, read)
      dispatch(median, guide)
      for (const g of sweeps) dispatch(sweep, g)
      pass.end()
    },
    destroy() { for (const resource of [params, guides, edges, ...textures]) resource.destroy() },
  }
}
