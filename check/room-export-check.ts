import { mat4 } from 'wgpu-matrix'
import { createFlatLens } from '../src/geometry/lens-mesh'
import { buildDesignView } from '../src/optics/design-view'
import { createForwardModel } from '../src/optics/forward-model'
import { createBeamRenderer } from '../src/rendering/beam-renderer'
import { renderRoomExport } from '../src/rendering/room-export'
import { createSceneRenderer } from '../src/rendering/scene-renderer'
import type { SceneGeometry } from '../src/rendering/scene-mesh'
import { encodeExportPng } from '../src/ui/image-export'
import { checkGrazingExport } from './grazing-export-check'

// A flat lens supplies parallel rays to a polished planar plate. Seen through
// an orthographic camera, its direct specular response must be uniform across
// the plate, including far from the center of the lens.
export async function checkRoomExport(device: GPUDevice, report: (line: string) => void) {
  const receiver = { width: 24, height: 16, sizeX: 0.16, sizeY: 0.12, z: 0.07 }
  const lens = createFlatLens(device, { ...receiver, columns: 9, rows: 9, thickness: 0.004 })
  const mesh = {
    vertices: Float32Array.from([[-0.08,0.06],[0.08,0.06],[0.08,-0.06],[-0.08,-0.06]].flatMap(
      ([x,y]) => [x, y, receiver.z, 0, 0, -1, 1, 1, 1, 0, 2])),
    indices: Uint32Array.of(0,1,2, 0,2,3),
    draws: [{ firstIndex: 0, indexCount: 6, material: 'metal' }],
  }
  const geometry: SceneGeometry = { mesh, materials: new Map([['metal', {
    color: [0.6,0.6,0.6], roughness: 0.35, metallic: 1,
  }]]) }
  const design = buildDesignView(mesh, receiver)
  // A finite air path needs several output codes of signal above the export
  // dither. Scale surface exposure inversely so the metal test stays unsaturated.
  const optics = { lensIOR: 1.5, outsideIOR: 1, incidentIrradiance: 12 }
  const input = { lens, receiver, optics }
  const forward = await createForwardModel(device, input, { designView: design })
  const scene = await createSceneRenderer(device, mesh, mat4.identity(), geometry.materials)
  const filter = device.createTexture({ size: [2,2], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST })
  // Top row: red, green. Bottom row: blue, white. Row zero of the artist's
  // filter is at optical -Y, also the top edge of this particular projection.
  device.queue.writeTexture({ texture: filter }, Uint8Array.of(
    255,0,0,255, 0,255,0,255, 0,0,255,255, 255,255,255,255), { bytesPerRow: 8 }, [2,2])

  const capture = async (buffer: GPUBuffer) => {
    const read = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    try {
      const e = device.createCommandEncoder()
      e.copyBufferToBuffer(buffer, 0, read, 0, buffer.size)
      device.queue.submit([e.finish()])
      await read.mapAsync(GPUMapMode.READ)
      return new Uint8Array(read.getMappedRange().slice(0))
    } finally { read.destroy() }
  }
  device.pushErrorScope('validation')
  try {
    const e = device.createCommandEncoder()
    const result = forward.encode(e, input)
    device.queue.submit([e.finish()])
    if (!result.firstHits || result.caustic.kind !== 'buffer') throw Error('Export check requires scene optical output.')
    const borrowed = [lens.heightBuffer, result.beams.buffer, result.firstHits.buffer, result.caustic.buffer]
    const before = await Promise.all(borrowed.map(capture))
    const source = { geometry, opticalToWorld: mat4.identity(), result, scene,
      exposure: 0.15 / optics.incidentIrradiance, environmentLight: 0,
      incidentIrradiance: optics.incidentIrradiance, relativeIOR: 1.5, lightPathsVisible: false }
    const vp = mat4.scaling([2/receiver.sizeX, -2/receiver.sizeY, 1])
    const signal = new AbortController().signal
    const request = { width: 73, height: 49, viewProjection: vp, signal, projectionMode: 'face' as const }
    const white = await renderRoomExport(device, source, request)
    const pixel = (image: ImageData, x: number, y: number, channel: number) =>
      image.data[(y * image.width + x) * 4 + channel]
    const middle = pixel(white, 37, 23, 0)
    if (middle < 32 || Math.abs(middle - pixel(white, 13, 23, 0)) > 3 ||
        Math.abs(middle - pixel(white, 58, 23, 0)) > 3) {
      throw Error('Collimated light on the polished plate acquired a lens-center highlight or disappeared.')
    }

    // Keep the same optical camera and plate. When the whole rig is viewed
    // sideways in the room, the plate sees the dimmer horizon instead of the sky.
    const sideGeometry = { ...geometry, referenceFromOptical: mat4.rotationY(Math.PI / 2) }
    for (const materialsEnabled of [true, false]) {
      const ambient = { ...source, exposure: 0, environmentLight: 0.3, materialsEnabled }
      const top = await renderRoomExport(device, ambient, request)
      const side = await renderRoomExport(device, { ...ambient, geometry: sideGeometry }, request)
      if (pixel(top, 37, 23, 0) < pixel(side, 37, 23, 0) + 4) {
        throw Error('Tilting the projector rotated the exported environment fill with it.')
      }
    }

    // Keep geometry and light fixed. The rasterized normal tilts 45 degrees;
    // orbiting just past its horizon must retain the illuminated dielectric.
    const vertices = mesh.vertices.slice()
    for (let i = 0; i < vertices.length; i += 11) vertices.set([Math.SQRT1_2, 0, -Math.SQRT1_2], i+3)
    const matte = new Map([['metal', { color: [0.65,0.65,0.65] as [number,number,number], roughness: 0.6 }]])
    const slab = await createSceneRenderer(device, { ...mesh, vertices,
      draws: mesh.draws.map(draw => ({ ...draw, doubleSided: true })) }, mat4.identity(), matte)
    const room = { ...source, geometry: { ...geometry, materials: matte }, scene: slab, exposure: 1 / optics.incidentIrradiance }
    const renderer = createBeamRenderer(device, 'rgba8unorm', room.opticalToWorld, room.exposure, room.geometry)
    const screen = device.createTexture({ size: [33,33], format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })
    const centerPixel = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    renderer.setLightPathsVisible(false)
    renderer.setEnvironmentLight(0)
    renderer.setReferenceIrradiance(room.incidentIrradiance)
    async function horizonSample(shear: number, fromBehind = false) {
      const camera = mat4.copy(vp)
      camera[8] = shear*vp[0]
      camera[12] = -camera[8]*receiver.z
      if (fromBehind) {
        // Look at the unlit underside; keep the projected plate centered at the same depth.
        camera[0] *= -1
        camera[10] = -1
        camera[14] = 2*receiver.z
      }
      slab.update(camera)
      const draw = device.createCommandEncoder()
      renderer.render(draw, screen, camera, 'lit', result, slab.draw)
      draw.copyTextureToBuffer({ texture: screen, origin: [16,16] }, { buffer: centerPixel }, [1,1])
      device.queue.submit([draw.finish()])
      await centerPixel.mapAsync(GPUMapMode.READ)
      const preview = new Uint8Array(centerPixel.getMappedRange())[0]
      centerPixel.unmap()
      const image = await renderRoomExport(device, room, { width: 33, height: 33, viewProjection: camera, signal })
      return [preview, pixel(image,16,16,0)]
    }
    try {
      const lit = await horizonSample(-0.94), tangent = await horizonSample(-1), grazing = await horizonSample(-1.06)
      if (lit.some((v,i) => Math.min(v,tangent[i],grazing[i]) < 55 || Math.abs(v-grazing[i]) > 8)) {
        throw Error(`Grazing diffuse in [Room, export] jumped or vanished: ${lit}; ${tangent}; ${grazing}.`)
      }
      const underside = await horizonSample(0, true)
      if (underside.some(v => v > 1)) throw Error('A geometrically backlit underside received direct light.')
      await slab.replaceMaterials(geometry.materials!, signal)
      const hiddenSpecular = await horizonSample(-1.06)
      if (hiddenSpecular.some(v => v > 1)) throw Error('A conductor emitted a direct highlight behind its shading horizon.')
      report(`PASS lit dielectric across the view horizon [Room, export]: ${lit} to ${grazing}. Occluded microfacet highlight: ${hiddenSpecular}.`)
    } finally {
      centerPixel.destroy(); screen.destroy(); renderer.destroy(); slab.destroy()
    }

    const colored = { ...source, colorFilter: filter.createView() }
    const tiled = await renderRoomExport(device, colored, { ...request, tileSize: 24 })
    const single = await renderRoomExport(device, colored, request)
    const base = await renderRoomExport(device, { ...colored, materialsEnabled: false }, request)
    const bareRed = pixel(base, 18, 12, 0)
    if (bareRed < 5 || bareRed + 8 >= pixel(single, 18, 12, 0) ||
        pixel(base, 18, 12, 1) > 3 || pixel(base, 18, 12, 2) > 3) {
      throw Error('The base-color export should keep red painted illumination and remove the polished highlight.')
    }
    // On a red-lit patch, blue fill adds blue without changing direct red.
    for (const materialsEnabled of [true, false]) {
      const unfilled = materialsEnabled ? single : base
      const blue = await renderRoomExport(device, {
        ...colored, materialsEnabled, environmentLight: 0.3, environmentColor: [0, 0, 1],
      }, request)
      if (pixel(blue, 18, 12, 2) - pixel(unfilled, 18, 12, 2) < 10 ||
          [0, 1].some(c => Math.abs(pixel(blue, 18, 12, c) - pixel(unfilled, 18, 12, c)) > 1)) {
        throw Error('Blue environment fill must affect only blue surface radiance in either material mode.')
      }
    }
    if (tiled.width !== 73 || tiled.height !== 49 || tiled.data.length !== 73*49*4 ||
        tiled.data.some((v,i) => i % 4 === 3 ? v !== 255 : Math.abs(v-single.data[i]) > 2)) {
      throw Error('Tiled export changed the image, inserted row padding or lost edge pixels.')
    }
    for (const [x,y,dominant] of [[18,12,0],[55,12,1],[18,37,2]]) {
      for (const c of [0,1,2]) {
        const value = pixel(tiled, x, y, c)
        if (c === dominant ? value < 32 : value > 3) throw Error('Aperture colors or exported row orientation changed.')
      }
    }
    const png = await encodeExportPng(tiled, signal)
    const bitmap = await createImageBitmap(png)
    try {
      if (png.type !== 'image/png' || bitmap.width !== tiled.width || bitmap.height !== tiled.height) {
        throw Error('Invalid PNG format or size.')
      }
      const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d')!
      ctx.drawImage(bitmap, 0, 0)
      const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data
      if (rgba.some((v,i) => Math.abs(v-tiled.data[i]) > 1)) throw Error('PNG encoding changed the Room colors.')
    } finally { bitmap.close() }

    // Alternating flux on a single receiver isolates the ripple filter from
    // geometry, solver changes, and the purely red/green paint boundary.
    const stripeMap = device.createTexture({ size: [16, 2], format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST })
    try {
      const texels = new Uint8Array(16 * 2 * 4)
      for (let y = 0; y < 2; y++) {
        for (let x = 0; x < 16; x++) {
          const i = (16 * y + x) * 4
          texels[i + y] = x % 2 ? 255 : 144
          texels[i + 3] = 255
        }
      }
      device.queue.writeTexture({ texture: stripeMap }, texels, { bytesPerRow: 64 }, [16, 2])
      const stripes = { ...source, colorFilter: stripeMap.createView() }
      const smooth = { ...request, projectionMode: 'continuous' as const }
      const original = await renderRoomExport(device, stripes, smooth)
      const full = await renderRoomExport(device, stripes, { ...smooth, ripples: 1 })
      const half = await renderRoomExport(device, stripes, { ...smooth, ripples: 0.5 })
      const reduced = await renderRoomExport(device, stripes, { ...smooth, ripples: 0 })
      const chunks = await renderRoomExport(device, stripes, { ...smooth, ripples: 0, tileSize: 19 })
      const ignored = await renderRoomExport(device, colored, { ...request, ripples: 0 })
      if (full.data.some((v,i) => v !== original.data[i]) || ignored.data.some((v,i) => v !== single.data[i])) {
        throw Error('Ripples changed the default smooth export or the original face projection.')
      }
      if (chunks.data.some((v,i) => Math.abs(v - reduced.data[i]) > 2)) {
        throw Error('Ripple reduction changed across export tile boundaries.')
      }
      function stripeContrast(image: ImageData) {
        let squared = 0
        for (const [y, channel] of [[12, 0], [37, 1]]) {
          for (let x = 4; x < image.width - 4; x++) {
            if (pixel(image, x, y, 1 - channel) > 1) throw Error('Ripple control changed the painted color.')
            squared += (pixel(image, x, y, channel) - pixel(image, x-1, y, channel)) ** 2
          }
        }
        return squared
      }
      const high = stripeContrast(original), mid = stripeContrast(half), low = stripeContrast(reduced)
      if (!(high > 100 && mid < 0.98 * high && low < 0.98 * mid)) {
        throw Error(`Ripple slider did not progressively reduce fine detail: ${high}, ${mid}, ${low}.`)
      }
      report('PASS ripple contrast, painted colors, tile boundaries, and full-strength/face bypass')
    } finally { stripeMap.destroy() }

    // From this angle the plate is edge-on. Row 9 crosses the prism and
    // row 24 crosses only the colored air between the prism and the plate.
    const side = mat4.create(10,0,0,0, 0,0,3,0, 0,-18,0,0, 0,0.65,0.5,1)
    const sideRequest = { ...request, viewProjection: side }
    const dark = await renderRoomExport(device, colored, sideRequest)
    const paths = { ...colored, lightPathsVisible: true }
    const visible = await renderRoomExport(device, paths, sideRequest)
    const tinted = await renderRoomExport(device, {
      ...paths, environmentLight: 0.8, environmentColor: [0, 0, 1],
    }, sideRequest)
    const visibleTiled = await renderRoomExport(device, paths, { ...sideRequest, tileSize: 24 })
    // Flat glass has a single physical ray direction for both reconstructions.
    // A colored, oblique, tiled frame exercises the shared-corner volume path.
    const smoothTiled = await renderRoomExport(device, paths,
      { ...sideRequest, projectionMode: 'continuous', tileSize: 24 })
    function rowDiffers(a: ImageData, b: ImageData, y: number) {
      const start = y * a.width * 4
      return a.data.subarray(start, start + a.width * 4).some((v,i) => Math.abs(v - b.data[start+i]) > 1)
    }
    if (!rowDiffers(visible, dark, 9) || !rowDiffers(visible, dark, 24)) {
      throw Error('The enabled prism or refracted light was missing from the export.')
    }
    if ([0, 9, 24].some(y => rowDiffers(visible, tinted, y))) {
      throw Error('Environment fill changed the backdrop, glass or airborne light on an empty sightline.')
    }
    if (visible.data.some((v,i) => Math.abs(v - visibleTiled.data[i]) > 2)) {
      throw Error('Splitting the volume integration into tiles introduced a seam.')
    }
    if (visible.data.some((v,i) => Math.abs(v - smoothTiled.data[i]) > 2)) {
      throw Error('Continuous projection changed the colored light volume of a flat lens.')
    }

    const glassOnly = await renderRoomExport(device, { ...paths, beamAppearance: { width: 1, density: 0 } }, sideRequest)
    if (!rowDiffers(glassOnly, dark, 9) || rowDiffers(glassOnly, dark, 24)) {
      throw Error('Zero density must remove airborne light while retaining the prism.')
    }
    const dense = await renderRoomExport(device, { ...paths, beamAppearance: { width: 0, density: 3 } }, sideRequest)
    const broadPaths = { ...paths, beamAppearance: { width: 1, density: 3 } }
    const broad = await renderRoomExport(device, broadPaths, sideRequest)
    const broadTiled = await renderRoomExport(device, broadPaths, { ...sideRequest, tileSize: 24 })
    if (!rowDiffers(dense, visible, 24) || !rowDiffers(broad, dense, 24)) {
      throw Error('Exported airborne light did not respond to both density and width.')
    }
    if (broad.data.some((v,i) => Math.abs(v - broadTiled.data[i]) > 2)) {
      throw Error('Wide beams changed when exporting the same view in several tiles.')
    }
    report('PASS Room export: independent beam width and density, visible prism at zero density and seamless wide beams')

    const stop = new AbortController()
    try {
      await renderRoomExport(device, colored, { ...request, tileSize: 24, signal: stop.signal,
        onProgress: (fraction, stage) => {
          if (fraction > 0.2 && fraction < 1 && stage?.startsWith('Rendering tile')) stop.abort()
        } })
      throw Error('Export published an image after cancellation.')
    } catch (error) {
      if (!(error instanceof DOMException) || error.name !== 'AbortError') throw error
    }
    const after = await Promise.all(borrowed.map(capture))
    if (before.some((bytes,b) => bytes.some((v,i) => v !== after[b][i]))) {
      throw Error('Export or cancellation altered a borrowed optical buffer.')
    }
    report('PASS Room export: parallel-ray highlight, painted RGB, prism and volume, odd-sized tile seams, PNG round trip, cancellation and optical state')
  } finally {
    filter.destroy()
    scene.destroy()
    forward.destroy()
    lens.heightBuffer.destroy()
    const error = await device.popErrorScope()
    if (error) throw Error(error.message)
  }
  await checkGrazingExport(device, report)
}
