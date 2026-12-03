import type { ForwardResult } from '../contracts'
import { createComputeBatches } from '../gpu/compute-batches'
import { createBeamSpread, maxSpreadFraction } from './beam-spread'
import apertureUV from './shaders/aperture-uv.wgsl?raw'
import hitTypes from './shaders/scene-hit.wgsl?raw'
import bvhQuery from './shaders/bvh-query.wgsl?raw'
import cachedHitPlane from './shaders/volume-hit-plane.wgsl?raw'
import exportVolumeHit from './shaders/export-volume-hit.wgsl?raw'
import volumeShader from './shaders/beam-volume-build.wgsl?raw'
import cornerRay from './shaders/corner-ray.wgsl?raw'
import volumeCornerShader from './shaders/volume-corner-ray.wgsl?raw'

const resolution = [144, 144, 96] as const
// Stable lens-space strata. Leave headroom for the optimizer during training,
// then oversample the last evaluation to resolve the narrowest folds.
const samplesPerSide = 192
const exportSamplesPerSide = 240
const trainingSamplesPerSide = 160
type Point = [number, number, number]

// The short axis retains a little space around narrow receivers for stray rays.
// The incident column, above optical z = 0, is rendered separately.
export function beamVolumeBounds(result: ForwardResult, receiverZ: number): { min: Point; max: Point } {
  const { lens } = result.beams
  const width = Math.max(lens.sizeX, result.receiver.sizeX)
  const height = Math.max(lens.sizeY, result.receiver.sizeY)
  const margin = 0.10 * Math.max(width, height)
  const x = 0.5 * width + margin, y = 0.5 * height + margin
  return { min: [-x, -y, 0], max: [x, y, receiverZ] }
}

export function createBeamVolume(device: GPUDevice, traceSampleHits = false) {
  const [width, height, depth] = resolution
  const texture = device.createTexture({
    label: 'Refracted light in the medium', dimension: '3d', size: [width, height, depth],
    format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  })
  const textureView = texture.createView()
  const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' })
  const whiteFilter = device.createTexture({
    label: 'White beam filter', size: [1, 1], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  })
  device.queue.writeTexture({ texture: whiteFilter }, new Uint8Array([255, 255, 255, 255]), {}, [1, 1])
  const whiteView = whiteFilter.createView()
  const planeBytes = 4 * width * height * depth
  const sumBytes = 6 * planeBytes // one 64-bit fixed-point sum per RGB component
  const overflowBytes = 4 * Math.ceil(3 * width * height * depth / 32)
  const accumulator = device.createBuffer({
    label: 'Volume RGB fluence-rate accumulator', size: sumBytes + overflowBytes,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  })
  const params = device.createBuffer({
    label: 'Beam volume parameters', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  // Plane-only forward models omit BVH records. Their rays reach the volume boundary.
  const emptyHits = device.createBuffer({ label: 'Unused volume hit data', size: 48, usage: GPUBufferUsage.STORAGE })
  const faceDirection = `fn volumeSampleDirection(ids: vec3u, source: array<vec3f,3>, bary: vec3f,
    direction: vec3f) -> vec3f { return direction; }`
  function volumeModule(smooth: boolean) {
    const distance = traceSampleHits || smooth ? bvhQuery + '\n' + exportVolumeHit : cachedHitPlane
    return device.createShaderModule({ label: 'Refracted beam volume', code: [apertureUV, hitTypes,
      distance, smooth ? cornerRay + '\n' + volumeCornerShader : faceDirection, volumeShader].join('\n') })
  }
  const module = volumeModule(false)
  // Aspect scaling and rounding can increase the total by at most two rows.
  // Limit each dispatch to 4096 long, intersecting ray paths.
  const maxStrata = Math.max(samplesPerSide, exportSamplesPerSide, trainingSamplesPerSide)
  let batchOffsets: GPUBuffer
  const batches = createComputeBatches(device, (maxStrata + 2) ** 2,
    (label, size, usage) => (batchOffsets = device.createBuffer({ label, size, usage })), 64)
  function injection(shader: GPUShaderModule, perSample: boolean) {
    return device.createComputePipeline({ label: 'Deposit refracted beams', layout: 'auto', compute: {
      module: shader, entryPoint: 'inject', constants: { traceSampleHits: Number(perSample) } } })
  }
  const faceInject = injection(module, traceSampleHits)
  let smoothInject: typeof faceInject | undefined
  const unpack = device.createComputePipeline({
    label: 'Unpack volume fluence', layout: 'auto', compute: { module, entryPoint: 'unpackFluence' },
  })
  const filterRows = device.createComputePipeline({
    label: 'Filter refracted beam rows', layout: 'auto', compute: { module, entryPoint: 'filterRows' },
  })
  const resolve = device.createComputePipeline({
    label: 'Resolve refracted beam volume', layout: 'auto', compute: { module, entryPoint: 'resolve' },
  })
  const fluenceEntries = [
    { binding: 0, resource: { buffer: params } }, { binding: 6, resource: { buffer: accumulator } },
  ]
  const unpackGroup = device.createBindGroup({ layout: unpack.getBindGroupLayout(0), entries: fluenceEntries })
  const rowGroup = device.createBindGroup({ layout: filterRows.getBindGroupLayout(0), entries: fluenceEntries })
  const resolveGroup = device.createBindGroup({
    layout: resolve.getBindGroupLayout(0), entries: [...fluenceEntries, { binding: 7, resource: textureView }],
  })
  const data = new ArrayBuffer(80)
  const floats = new Float32Array(data), words = new Uint32Array(data)
  words.set(resolution, 16)
  let boundBuffers: GPUBuffer[] = []
  let boundFilter: GPUTextureView | undefined
  let boundCorners: GPUTextureView | undefined
  let injectGroup: GPUBindGroup
  let spread: ReturnType<typeof createBeamSpread> | undefined
  let sampledResult: ForwardResult | undefined
  let sampledIrradiance = 0
  let filteredWidth = -1

  return {
    textureView, sampler,
    update(encoder: GPUCommandEncoder, result: ForwardResult, offsets: GPUBuffer, receiverZ: number,
      training = false, colorFilter?: GPUTextureView, cornerView?: GPUTextureView, incidentIrradiance = 1) {
      const { lens, buffer: rays } = result.beams
      // A changed direction needs its own first hit. Older plane-only fixtures
      // with face hits but no BVH can still use their recorded termination.
      const corners = result.firstHits && !result.firstHits.nodes ? undefined : cornerView
      const hitBuffer = traceSampleHits || corners ? result.firstHits?.nodes : result.firstHits?.buffer
      if (corners && !smoothInject) smoothInject = injection(volumeModule(true), true)
      const inject = corners ? smoothInject! : faceInject
      const triangles = result.firstHits?.triangles ?? emptyHits
      const buffers = [params, lens.heightBuffer, offsets, rays, hitBuffer ?? emptyHits, triangles, accumulator]
      const filter = colorFilter ?? whiteView
      if (boundFilter !== filter || boundCorners !== corners || buffers.some((buffer, index) => buffer !== boundBuffers[index])) {
        boundFilter = filter
        boundCorners = corners
        boundBuffers = buffers
        injectGroup = device.createBindGroup({
          layout: inject.getBindGroupLayout(0),
          entries: [...buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
            { binding: 9, resource: filter }, ...(corners ? [{ binding: 10, resource: corners }] : [])],
        })
      }

      // Fixed strata give a stationary image when the camera or the lens moves.
      // Keep enough samples on the narrow axis for thin, textured footprints.
      const aspect = Math.min(2, Math.max(0.5, Math.sqrt(lens.sizeX / lens.sizeY)))
      const strata = traceSampleHits ? exportSamplesPerSide : training ? trainingSamplesPerSide : samplesPerSide
      const nx = Math.round(strata * aspect), ny = Math.round(strata / aspect)
      const { min, max } = beamVolumeBounds(result, receiverZ)
      words.set([lens.columns, lens.rows, nx, ny], 0)
      floats.set([lens.sizeX, lens.sizeY], 4)
      words[6] = Number(!!hitBuffer)
      words[7] = Number(!!colorFilter)
      floats.set(min, 8)
      // Exact power-of-two scaling preserves dim artwork. At the minimum unit
      // 65504 W/m² fits a single deposit; an overflowed sum always saturates.
      floats[11] = 2 ** Math.max(-16, Math.min(0, Math.floor(Math.log2(incidentIrradiance))))
      floats.set(max.map((upper, axis) => (upper - min[axis]) / resolution[axis]), 12)
      device.queue.writeBuffer(params, 0, data)
      encoder.clearBuffer(accumulator, 0, (colorFilter ? 6 : 2) * planeBytes)
      encoder.clearBuffer(accumulator, sumBytes, 4 * Math.ceil((colorFilter ? 3 : 1) * width * height * depth / 32))
      const pass = encoder.beginComputePass({ label: 'Build refracted light field' })
      pass.setPipeline(inject)
      pass.setBindGroup(0, injectGroup)
      batches.dispatch(pass, inject, nx * ny)
      pass.setPipeline(unpack)
      pass.setBindGroup(0, unpackGroup)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), depth)
      pass.setPipeline(filterRows)
      pass.setBindGroup(0, rowGroup)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), depth)
      pass.setPipeline(resolve)
      pass.setBindGroup(0, resolveGroup)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), depth)
      pass.end()
      sampledResult = result
      sampledIrradiance = incidentIrradiance
      filteredWidth = -1
    },
    viewForWidth(encoder: GPUCommandEncoder, amount: number) {
      if (!(amount > 0) || !sampledResult) return textureView
      spread ??= createBeamSpread(device, textureView, [width, height, depth])
      if (filteredWidth !== amount) {
        const { receiver, beams: { lens } } = sampledResult
        const sigmaX = amount * maxSpreadFraction * width
        // Convert the same physical radius using the two different voxel pitches.
        spread.filter(encoder, sigmaX, sigmaX * floats[12] / floats[13],
          receiver.sizeX / lens.sizeX, receiver.sizeY / lens.sizeY, sampledIrradiance)
        filteredWidth = amount
      }
      return spread.view
    },
    destroy() {
      spread?.destroy()
      params.destroy()
      emptyHits.destroy()
      whiteFilter.destroy()
      accumulator.destroy()
      batchOffsets.destroy()
      texture.destroy()
    },
  }
}
