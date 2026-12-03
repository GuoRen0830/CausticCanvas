import { mat4, type Mat4 } from 'wgpu-matrix'
import type { ForwardResult } from '../contracts'
import { createBeamFrame, type EnvironmentColor } from './beam-frame'
import { createDepthOfField, depthOfFieldPadding, type FocusSettings } from './depth-of-field'
import { createExportTransport } from './export-transport'
import { createRippleFilter, rippleFilterPadding } from './ripple-filter'
import { createRoomLightPaths, defaultBeamAppearance, type BeamAppearance } from './room-light-paths'
import { sceneAlbedoFormat, type SceneGeometry } from './scene-mesh'
import type { createSceneRenderer } from './scene-renderer'
import frameShader from './shaders/beam-common.wgsl?raw'
import roomRadiance from './shaders/room-radiance.wgsl?raw'
import exportResolve from './shaders/export-resolve.wgsl?raw'

export type ProjectionMode = 'face' | 'continuous'

interface ExportRoom {
  geometry: SceneGeometry
  opticalToWorld: Mat4
  result: ForwardResult
  scene: Pick<Awaited<ReturnType<typeof createSceneRenderer>>, 'draw' | 'update'>
  exposure: number
  environmentLight: number
  environmentColor?: EnvironmentColor
  incidentIrradiance: number
  relativeIOR: number
  colorFilter?: GPUTextureView
  lightPathsVisible: boolean
  beamAppearance?: BeamAppearance
  materialsEnabled?: boolean
}

interface ExportRequest {
  width: number
  height: number
  viewProjection: Mat4
  signal: AbortSignal
  projectionMode?: ProjectionMode
  ripples?: number
  depthOfField?: FocusSettings
  onProgress?: (fraction: number, stage?: string) => void
  tileSize?: number
}

function cleared(view: GPUTextureView): GPURenderPassColorAttachment {
  return { view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }
}

export async function renderRoomExport(device: GPUDevice, room: ExportRoom, request: ExportRequest): Promise<ImageData> {
  const { width, height, signal, onProgress } = request
  const baseColorOnly = room.materialsEnabled === false
  signal.throwIfAborted()
  const edge = request.tileSize ?? 768
  if (![width, height, edge].every(v => Number.isSafeInteger(v) && v > 0)) {
    throw new Error('Export dimensions must be positive integers.')
  }
  const { lens } = room.result.beams
  const hits = room.result.firstHits
  if (!hits || hits.mesh !== room.geometry.mesh || !hits.nodes) {
    throw new Error('Export requires ray-tracing geometry for the current Room.')
  }
  // GPU allocations depend on just one tile, including for portrait and 4K images.
  const focus = request.depthOfField
  const useFocus = focus && Number.isFinite(focus.focusDistance) && focus.focusDistance > 0 && focus.strength > 0
  const projectionMode = request.projectionMode ?? 'continuous'
  const requestedRipples = request.ripples ?? 1
  const ripples = Number.isFinite(requestedRipples) ? Math.max(0, Math.min(1, requestedRipples)) : 1
  const filterRipples = projectionMode === 'continuous' && ripples < 1
  const imageEdge = Math.max(width, height)
  // Focus gathers the already ripple-adjusted image, so the two supports add.
  const padding = (useFocus ? depthOfFieldPadding(height, focus.strength) : 0) +
    (filterRipples ? rippleFilterPadding(imageEdge) : 0)
  const maxTextureEdge = Math.min(768, Math.floor(device.limits.maxTextureDimension2D / 2))
  // Distribute remainder pixels across tiles. Only the last row/column can
  // contain padding, even when the image is just one pixel wider than a tile.
  const tileSpan = (length: number) => {
    const available = length <= maxTextureEdge ? maxTextureEdge : Math.max(1, maxTextureEdge - 2 * padding)
    return Math.ceil(length / Math.ceil(length / Math.min(edge, available)))
  }
  const tw = tileSpan(width), th = tileSpan(height)
  // The extra resolved pixels provide the full blur kernel across tile boundaries.
  const renderWidth = Math.min(width, tw + 2 * padding)
  const renderHeight = Math.min(height, th + 2 * padding)
  const highWidth = 2 * renderWidth, highHeight = 2 * renderHeight
  const pitch = Math.ceil(tw * 4 / 256) * 256
  const image = new ImageData(width, height)
  const cameraVP = mat4.copy(request.viewProjection)
  const resources: { destroy(): void }[] = []
  function own<T extends { destroy(): void }>(item: T): T {
    resources.push(item)
    return item
  }
  function buffer(label: string, size: number, usage: GPUBufferUsageFlags) {
    return own(device.createBuffer({ label, size, usage }))
  }
  function target(label: string, format: GPUTextureFormat) {
    return own(device.createTexture({ label, size: [highWidth, highHeight], format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }))
  }

  // The session holds the evaluated lens and material bindings for this job.
  // Surface, transport, volume and readback resources below belong to the export.
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  async function checkGpu(continueRendering: boolean) {
    const checks = [device.popErrorScope(), device.popErrorScope()]
    if (continueRendering) {
      device.pushErrorScope('out-of-memory')
      device.pushErrorScope('validation')
    }
    const [invalid, outOfMemory] = await Promise.all(checks)
    const error = invalid ?? outOfMemory
    if (error && !signal.aborted) throw new Error(error.message)
  }
  try {
    onProgress?.(0, 'Preparing light transport')
    const transport = own(await createExportTransport(device, room.result.beams, hits.triangles, hits.nodes,
      room.colorFilter, signal, fraction => onProgress?.(0.2 * fraction, 'Preparing light transport'),
      { projectionMode, relativeIOR: room.relativeIOR, collectIrradiance: filterRipples }))
    signal.throwIfAborted()
    const materialLighting = !!room.geometry.materials?.size
    const frame = own(createBeamFrame(device, room.opticalToWorld, 'Export beam frame', room.geometry.referenceFromOptical))
    const tile = buffer('Export image coordinates', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const readback = buffer('Export tile readback', pitch * th, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const color = target('Export albedo and occupancy', sceneAlbedoFormat(room.geometry.materials))
    const targets = {
      width: highWidth, height: highHeight,
      albedo: color.createView(),
      normal: target('Export shading normal', 'rgba8unorm').createView(),
      object: target('Export surface identity', 'rg32uint').createView(),
      material: target('Export materials', 'rg32uint').createView(),
      depth: target('Export camera depth', 'depth24plus').createView(),
      direct: target('Export direct radiance', transport.format).createView(),
      irradiance: filterRipples ? target('Export incident irradiance', transport.format).createView() : undefined,
    }
    const rippleFilter = targets.irradiance ? own(createRippleFilter(device, renderWidth, renderHeight,
      imageEdge, cameraVP, { irradiance: targets.irradiance, object: targets.object, depth: targets.depth })) : undefined
    const resolved = own(device.createTexture({ label: 'Resolved sRGB export tile', size: [renderWidth, renderHeight],
      format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC |
        (useFocus ? GPUTextureUsage.TEXTURE_BINDING : 0) }))
    const resolvedView = resolved.createView()
    const focusPass = useFocus ? own(createDepthOfField(device, 'rgba8unorm')) : undefined
    const focused = useFocus ? own(device.createTexture({ label: 'Focused sRGB export tile',
      size: [renderWidth, renderHeight], format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })) : undefined
    const focusedView = focused?.createView()
    const module = device.createShaderModule({ label: 'Resolve export samples',
      code: [frameShader, roomRadiance, exportResolve].join('\n') })
    const visibility = GPUShaderStage.FRAGMENT
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility, buffer: {} }, { binding: 7, visibility, buffer: {} },
      { binding: 2, visibility, texture: {} }, { binding: 3, visibility, texture: {} },
      { binding: 4, visibility, texture: { sampleType: 'unfilterable-float' } },
      { binding: 6, visibility, texture: { sampleType: 'uint' } },
      ...(rippleFilter ? [{ binding: 8, visibility, texture: { sampleType: 'unfilterable-float' as const } }] : []),
    ] })
    const pathLayout = device.createBindGroupLayout({ entries: [3, 4].map(binding => ({
      binding, visibility, texture: {},
    })) })
    const pipeline = await device.createRenderPipelineAsync({
      label: 'Resolve four HDR samples to sRGB', layout: device.createPipelineLayout({ bindGroupLayouts: [layout, pathLayout] }),
      vertex: { module, entryPoint: 'fullscreenVS' },
      fragment: { module, entryPoint: rippleFilter ? 'resolveWithRipples' : 'resolveExport', targets: [{ format: 'rgba8unorm' }], constants: {
        materialLighting: Number(materialLighting), encodeCanvas: 1, showPaths: Number(room.lightPathsVisible),
        ...(rippleFilter ? { rippleStrength: ripples } : {}),
      } },
    })
    const group = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: frame.uniform } }, { binding: 7, resource: { buffer: tile } },
      { binding: 2, resource: targets.normal }, { binding: 3, resource: targets.albedo },
      { binding: 4, resource: targets.direct }, { binding: 6, resource: targets.material },
      ...(rippleFilter ? [{ binding: 8, resource: rippleFilter.gain }] : []),
    ] })
    const paths = room.lightPathsVisible ? own(createRoomLightPaths(device, pathLayout, frame.referenceRotation, true)) : undefined
    // WebGPU requires bindings even when the no-paths specialization skips both reads.
    const noPaths = paths ? undefined : device.createBindGroup({ layout: pathLayout, entries: [
      { binding: 3, resource: targets.normal }, { binding: 4, resource: targets.normal },
    ] })
    await checkGpu(true)
    const clip = mat4.identity(), tileVP = mat4.identity()
    clip[0] = width / renderWidth
    clip[5] = height / renderHeight
    const tileCount = Math.ceil(width / tw) * Math.ceil(height / th)
    let completed = 0
    for (let y = 0; y < height; y += th) {
      for (let x = 0; x < width; x += tw) {
        signal.throwIfAborted()
        const stage = `Rendering tile ${completed + 1} of ${tileCount}`
        onProgress?.(0.2 + 0.8 * completed / tileCount, stage)
        // Remap this rectangle of the complete image to clip space. A padded
        // edge tile has the same projection scale and texel footprint as its neighbours.
        // Anchor the outermost gutters at the image boundary so the focus
        // pass clamps to the actual image, even on a short final row or column.
        const renderX = padding ? Math.max(0, Math.min(x - padding, width - renderWidth)) : x
        const renderY = padding ? Math.max(0, Math.min(y - padding, height - renderHeight)) : y
        clip[12] = (width - renderWidth - 2 * renderX) / renderWidth
        clip[13] = (2 * renderY + renderHeight - height) / renderHeight
        mat4.multiply(clip, cameraVP, tileVP)
        frame.update(tileVP, lens, highWidth, highHeight, 0, room)
        device.queue.writeBuffer(tile, 0, Float32Array.of(renderX, renderY, width, height))
        const geometry = device.createCommandEncoder({ label: 'Export tile geometry' })
        const gbuffer = geometry.beginRenderPass({
          colorAttachments: [targets.albedo, targets.normal, targets.object, targets.material].map(cleared),
          depthStencilAttachment: { view: targets.depth, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' },
        })
        room.scene.draw(gbuffer, baseColorOnly ? 'base-color' : 'material', tileVP)
        gbuffer.end()
        device.queue.submit([geometry.finish()])
        await transport.render(frame.uniform, targets, frame.localVP, materialLighting, signal,
          fraction => onProgress?.(0.2 + 0.8 * (completed + fraction * 0.9) / tileCount, stage))
        signal.throwIfAborted()
        const resolve = device.createCommandEncoder({ label: 'Export tile resolve' })
        rippleFilter?.encode(resolve)
        const pathGroup = paths ? paths.prepare(resolve, color, targets.depth, frame.localVP, frame.inverseLocalVP,
          room.result, transport.offsets, room.incidentIrradiance, room.relativeIOR, false,
          room.beamAppearance ?? defaultBeamAppearance, room.colorFilter, 0, transport.cornerView) : noPaths!
        const pass = resolve.beginRenderPass({ colorAttachments: [cleared(resolvedView)] })
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, group)
        pass.setBindGroup(1, pathGroup)
        pass.draw(3)
        pass.end()
        if (focusPass && focusedView && focus) {
          focusPass.render(resolve, resolvedView, targets.depth, focusedView, {
            ...focus, viewProjection: cameraVP, imageHeight: height, encodedSRGB: true,
          })
        }
        const validWidth = Math.min(tw, width - x), validHeight = Math.min(th, height - y)
        resolve.copyTextureToBuffer({ texture: focused ?? resolved, origin: [x - renderX, y - renderY] },
          { buffer: readback, bytesPerRow: pitch }, [validWidth, validHeight])
        device.queue.submit([resolve.finish()])
        await readback.mapAsync(GPUMapMode.READ)
        try {
          signal.throwIfAborted()
          const pixels = new Uint8Array(readback.getMappedRange())
          for (let row = 0; row < validHeight; row++) {
            image.data.set(pixels.subarray(row * pitch, row * pitch + validWidth * 4), ((y + row) * width + x) * 4)
          }
        } finally {
          readback.unmap()
        }
        await checkGpu(true)
        completed++
        onProgress?.(0.2 + 0.8 * completed / tileCount, stage)
      }
    }
    signal.throwIfAborted()
    return image
  } finally {
    for (const resource of resources.reverse()) resource.destroy()
    await checkGpu(false)
  }
}
