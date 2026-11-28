import { mat4, vec4 } from 'wgpu-matrix'
import { createFlatLens } from '../src/geometry/lens-mesh'
import { buildDesignView } from '../src/optics/design-view'
import { createForwardModel } from '../src/optics/forward-model'
import { renderRoomExport } from '../src/rendering/room-export'
import { createSceneRenderer } from '../src/rendering/scene-renderer'

// Each source footprint crosses several receiver triangles. The camera sees
// the same surfaces while its near plane changes the precision of camera depth.
export async function checkGrazingExport(device: GPUDevice, report: (line: string) => void) {
  const receiver = { width: 24, height: 24, sizeX: 0.2, sizeY: 0.2, z: 0.07 }
  const lens = createFlatLens(device, { ...receiver, columns: 13, rows: 13, thickness: 0.003 })
  const vertices: number[] = [], indices: number[] = []
  const surfaceZ = (x: number, y: number) => receiver.z + 0.00004 * Math.sin(134 * x + 62 * y)
  const cells = 48
  for (let j = 0; j <= cells; j++) for (let i = 0; i <= cells; i++) {
    const x = 0.2 * (i / cells - 0.5), y = 0.2 * (j / cells - 0.5)
    vertices.push(x, y, surfaceZ(x,y), 0,0,-1, 1,1,1, 0,2)
    if (i < cells && j < cells) {
      const a = j * (cells + 1) + i, b = a + cells + 1
      indices.push(a,b,a+1, a+1,b,b+1)
    }
  }
  // The strip falls between the sub-beam centers, so its shadow comes from
  // sample visibility. It shares the receiver's object ID and sits above the camera.
  const start = vertices.length / 11
  for (const [x,y] of [[-0.010,-0.045],[-0.010,0.045],[-0.0067,0.045],[-0.0067,-0.045]]) {
    vertices.push(x,y,0.047, 0,0,-1, 1,1,1, 0,2)
  }
  indices.push(start,start+1,start+2, start,start+2,start+3)
  const mesh = { vertices: Float32Array.from(vertices), indices: Uint32Array.from(indices) }
  const optics = { lensIOR: 1.5, outsideIOR: 1, incidentIrradiance: 1 }
  const input = { lens, receiver, optics }
  const forward = await createForwardModel(device, input, { designView: buildDesignView(mesh, receiver) })
  const scene = await createSceneRenderer(device, mesh, mat4.identity())
  try {
    const encoder = device.createCommandEncoder()
    const result = forward.encode(encoder, input)
    device.queue.submit([encoder.finish()])
    const width = 160, height = 96
    const view = mat4.lookAt([0,0.096,0.06], [0,0,receiver.z], [0,0,-1])
    const vp = (near: number) => mat4.multiply(mat4.perspective(Math.PI/4, width/height, near, 0.55), view)
    const room = { geometry: { mesh }, opticalToWorld: mat4.identity(), result, scene,
      exposure: 1, environmentLight: 0, incidentIrradiance: 1, relativeIOR: 1.5, lightPathsVisible: false }
    const signal = new AbortController().signal
    const render = (near: number) => renderRoomExport(device, room, {
      viewProjection: vp(near), width, height, signal, projectionMode: 'continuous',
    })
    const reference = await render(0.02), close = await render(0.00005)
    const camera = vp(0.02)
    const imagePoint = (x: number,y: number) => {
      const c = vec4.transformMat4([x,y,surfaceZ(x,y),1], camera)
      return [(0.5 + 0.5*c[0]/c[3])*width, (0.5 - 0.5*c[1]/c[3])*height]
    }
    const red = (image: ImageData, x: number, y: number) => image.data[4*(Math.floor(y)*width + Math.floor(x))]
    const [shadowX,shadowY] = imagePoint(-0.0083, 0.013)
    if (red(close,shadowX,shadowY) > 5 || red(reference,shadowX,shadowY) > 5) {
      throw Error('A raised piece of the same mesh lost its shadow on the grazing receiver.')
    }
    let compared = 0, dim = 0, error = 0
    for (let y = 46; y < 65; y++) for (let x = 84; x < 112; x++) {
      const fine = red(reference,x,y), moved = red(close,x,y)
      if (fine < 100) continue
      compared++
      if (moved < 0.75 * fine) dim++
      error += Math.abs(moved-fine)
    }
    report(`Grazing smooth export: ${dim}/${compared} artificially dark pixels, mean sRGB difference ${(error/compared).toFixed(2)}.`)
    if (compared < 300 || dim > 2 || error / compared > 2) {
      throw Error('Changing only camera near depth imprinted the receiver triangulation on smooth light.')
    }
  } finally { scene.destroy(); forward.destroy(); lens.heightBuffer.destroy() }
}
