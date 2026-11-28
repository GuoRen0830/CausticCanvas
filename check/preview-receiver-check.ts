import { mat4 } from 'wgpu-matrix'
import { createFlatLens } from '../src/geometry/lens-mesh'
import { buildDesignView } from '../src/optics/design-view'
import { createForwardModel } from '../src/optics/forward-model'
import { createBeamRenderer } from '../src/rendering/beam-renderer'
import { buildSceneGeometry, sceneVertexStride } from '../src/rendering/scene-mesh'
import { createSceneRenderer } from '../src/rendering/scene-renderer'

// The aperture stops at x=.04 (pixel 32). Only the left half receives rays.
// On the right are a recessed face of the same object, another coplanar
// object, and a continuous sloped surface across which filtering is wanted.
export async function checkPreviewReceivers(device: GPUDevice, report: (line: string) => void) {
  const vertices: number[] = [], indices: number[] = []
  function panel(x0: number, x1: number, y0: number, y1: number, offset: number, id: number) {
    const first = vertices.length / sceneVertexStride
    for (const [x,y] of [[x0,y1], [x1,y1], [x1,y0], [x0,y0]]) {
      vertices.push(x, y, 0.25 + x + offset, Math.SQRT1_2, 0, -Math.SQRT1_2, 1, 1, 1, 0, id)
    }
    indices.push(first, first+1, first+2, first, first+2, first+3)
  }
  panel(-0.04, 0.04, -0.04, 0.04, 0, 2)
  panel(0.04, 0.12, -0.04, -0.016, 0.06, 2)
  panel(0.04, 0.12, -0.016, 0.016, 0, 3)
  panel(0.04, 0.12, 0.016, 0.04, 0, 2)
  const receiver = { width: 64, height: 64, sizeX: 0.24, sizeY: 0.12, z: 0.5 }
  const lens = createFlatLens(device, { columns: 17, rows: 17, sizeX: 0.08, sizeY: 0.08, thickness: 0.01 })
  const mesh = { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) }
  const geometry = buildSceneGeometry(receiver, { mesh, receiverFloor: false })
  const input = { lens, receiver, optics: { lensIOR: 1.5, outsideIOR: 1, incidentIrradiance: 2 } }
  const forward = await createForwardModel(device, input, { designView: buildDesignView(mesh, receiver) })
  const scene = await createSceneRenderer(device, mesh, mat4.identity())
  const beam = createBeamRenderer(device, 'rgba8unorm', mat4.identity(), 1, geometry)
  const output = device.createTexture({ size: [64, 64], format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })
  const read = device.createBuffer({ size: 64 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  try {
    const setup = device.createCommandEncoder()
    const result = forward.encode(setup, input)
    device.queue.submit([setup.finish()])
    const camera = mat4.scaling([20, -20, 1])
    camera[12] = -0.8
    scene.update(camera)
    beam.setLightPathsVisible(false)
    for (const materials of [true, false]) {
      const encoder = device.createCommandEncoder()
      beam.render(encoder, output, camera, 'lit', result, scene.draw, false, materials)
      encoder.copyTextureToBuffer({ texture: output }, { buffer: read, bytesPerRow: 256 }, [64,64])
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const bytes = new Uint8Array(read.getMappedRange())
      const red = (x: number, y: number) => bytes[4 * (y * 64 + x)]
      const [lit, recessed, separate, continuous] = [red(28,13), red(32,13), red(32,32), red(32,51)]
      read.unmap()
      if (lit < 64 || recessed > 1 || separate > 1 || continuous < 16) {
        throw Error(`Preview filter (materials=${materials}) lit/recessed/separate/continuous bytes: ${[lit,recessed,separate,continuous]}`)
      }
    }
    report('PASS preview irradiance respects depth and object boundaries and still smooths a sloped receiver')
  } finally {
    output.destroy(); read.destroy(); beam.destroy(); scene.destroy(); forward.destroy(); lens.heightBuffer.destroy()
  }
}
