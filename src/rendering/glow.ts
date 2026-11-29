import glowShader from './shaders/glow.wgsl?raw'
import type { ShowcaseLook } from './showcase-look'

export type LensFinish = Pick<ShowcaseLook, 'glow' | 'flare' | 'film'>

const levelFormat: GPUTextureFormat = 'rgba16float'
// Each level halves the image; six levels reach roughly 1/64 of the height.
const maxLevels = 6

// Bloom over a finished display image. The level chain depends only on the
// image size, so Room and an export of the same framing glow alike.
export function createGlow(device: GPUDevice, sourceFormat: GPUTextureFormat, targetFormat: GPUTextureFormat) {
  const module = device.createShaderModule({ label: 'Glow', code: glowShader })
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: {} },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} },
  ] })
  const constants = {
    decodeSource: Number(!sourceFormat.endsWith('-srgb')),
    encodeTarget: Number(!targetFormat.endsWith('-srgb')),
  }
  const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one', operation: 'add' }
  function pipeline(entryPoint: string, format: GPUTextureFormat, blend?: GPUBlendState) {
    return device.createRenderPipeline({
      label: `Glow ${entryPoint}`, layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint: 'glowVS' },
      fragment: { module, entryPoint, targets: [{ format, blend }], constants },
    })
  }
  const prefilter = pipeline('prefilterFS', levelFormat)
  const down = pipeline('downFS', levelFormat)
  const up = pipeline('upFS', levelFormat, { color: add, alpha: add })
  const combine = pipeline('combineFS', targetFormat)
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })
  const params = device.createBuffer({ label: 'Glow settings', size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })

  let levels: { width: number; height: number; textures: GPUTexture[]; views: GPUTextureView[] } | undefined
  function levelsFor(width: number, height: number) {
    if (levels?.width === width && levels.height === height) return levels
    for (const texture of levels?.textures ?? []) texture.destroy()
    const textures: GPUTexture[] = []
    let w = width, h = height
    while (textures.length < maxLevels && Math.min(w, h) >= 8) {
      w = Math.max(1, w >> 1)
      h = Math.max(1, h >> 1)
      textures.push(device.createTexture({
        label: `Glow level ${textures.length}`, size: [w, h], format: levelFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }))
    }
    levels = { width, height, textures, views: textures.map(t => t.createView()) }
    return levels
  }

  function draw(encoder: GPUCommandEncoder, target: GPUTextureView, load: GPULoadOp,
    pass: GPURenderPipeline, image: GPUTextureView, original = image) {
    const group = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: image }, { binding: 1, resource: sampler },
      { binding: 2, resource: { buffer: params } }, { binding: 3, resource: original },
    ] })
    const render = encoder.beginRenderPass({ label: pass.label, colorAttachments: [{
      view: target, loadOp: load, storeOp: 'store', clearValue: [0, 0, 0, 0],
    }] })
    render.setPipeline(pass)
    render.setBindGroup(0, group)
    render.draw(3)
    render.end()
  }

  return {
    // Writes source plus its glow to target; both have the source's size.
    apply(encoder: GPUCommandEncoder, source: GPUTexture, sourceView: GPUTextureView,
      target: GPUTextureView, finish: LensFinish, time: number) {
      const { views } = levelsFor(source.width, source.height)
      device.queue.writeBuffer(params, 0, Float32Array.of(finish.glow, 0.55, 0.3, 1, finish.flare, finish.film, time, 0))
      if (!views.length) {
        draw(encoder, target, 'clear', combine, sourceView, sourceView)
        return
      }
      draw(encoder, views[0], 'clear', prefilter, sourceView)
      for (let i = 1; i < views.length; i++) draw(encoder, views[i], 'clear', down, views[i - 1])
      for (let i = views.length - 1; i > 0; i--) draw(encoder, views[i - 1], 'load', up, views[i])
      draw(encoder, target, 'clear', combine, views[0], sourceView)
    },
    destroy() {
      for (const texture of levels?.textures ?? []) texture.destroy()
      params.destroy()
    },
  }
}

// Adds glow to a finished export. Runs over the whole picture after the
// tiles are assembled, so the halo crosses tile seams.
export async function glowImage(device: GPUDevice, image: ImageData, finish: LensFinish, time: number,
  signal: AbortSignal) {
  const { width, height } = image
  const glow = createGlow(device, 'rgba8unorm', 'rgba8unorm')
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT
  const source = device.createTexture({ label: 'Export before glow', size: [width, height], format: 'rgba8unorm',
    usage: usage | GPUTextureUsage.COPY_DST })
  const result = device.createTexture({ label: 'Export with glow', size: [width, height], format: 'rgba8unorm',
    usage: usage | GPUTextureUsage.COPY_SRC })
  const pitch = Math.ceil(width * 4 / 256) * 256
  const readback = device.createBuffer({ label: 'Export glow readback', size: pitch * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  try {
    device.queue.writeTexture({ texture: source }, image.data, { bytesPerRow: width * 4 }, [width, height])
    const encoder = device.createCommandEncoder({ label: 'Export glow' })
    glow.apply(encoder, source, source.createView(), result.createView(), finish, time)
    encoder.copyTextureToBuffer({ texture: result }, { buffer: readback, bytesPerRow: pitch }, [width, height])
    device.queue.submit([encoder.finish()])
    await readback.mapAsync(GPUMapMode.READ)
    signal.throwIfAborted()
    const pixels = new Uint8Array(readback.getMappedRange())
    const output = new ImageData(width, height)
    for (let row = 0; row < height; row++) {
      output.data.set(pixels.subarray(row * pitch, row * pitch + width * 4), row * width * 4)
    }
    readback.unmap()
    return output
  } finally {
    glow.destroy()
    source.destroy()
    result.destroy()
    readback.destroy()
  }
}
