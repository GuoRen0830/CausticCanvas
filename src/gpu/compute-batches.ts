// Each 64-lane kernel reads its first item at group 1, binding 2. Immutable
// offsets allow multiple passes and training steps to share a command encoder.
export function createComputeBatches(device: GPUDevice, maximumCount: number,
  allocate: (label: string, size: number, usage: GPUBufferUsageFlags) => GPUBuffer, maxGroupsPerBatch = 4096) {
  const workgroupSize = 64
  const itemsPerBatch = workgroupSize * Math.min(maxGroupsPerBatch, device.limits.maxComputeWorkgroupsPerDimension)
  const stride = device.limits.minUniformBufferOffsetAlignment
  const batchCount = Math.ceil(maximumCount / itemsPerBatch)
  const data = new Uint32Array((batchCount - 1) * (stride / 4) + 1)
  for (let batch = 0; batch < batchCount; batch++) data[batch * stride / 4] = batch * itemsPerBatch
  const offsets = allocate('Compute dispatch offsets', data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
  device.queue.writeBuffer(offsets, 0, data)
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
  ] })
  const groups = new WeakMap<GPUComputePipeline, GPUBindGroup[]>()
  return {
    layout,
    dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, count: number) {
      let ranges = groups.get(pipeline)
      if (!ranges) {
        const bindLayout = pipeline.getBindGroupLayout(1)
        ranges = Array.from({ length: batchCount }, (_, batch) => device.createBindGroup({
          layout: bindLayout, entries: [{ binding: 2, resource: { buffer: offsets, offset: batch * stride, size: 4 } }],
        }))
        groups.set(pipeline, ranges)
      }
      for (let first = 0, batch = 0; first < count; first += itemsPerBatch, batch++) {
        pass.setBindGroup(1, ranges[batch])
        pass.dispatchWorkgroups(Math.ceil(Math.min(count - first, itemsPerBatch) / workgroupSize))
      }
    },
  }
}
