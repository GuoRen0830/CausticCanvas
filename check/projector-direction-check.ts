import { mat4 } from 'wgpu-matrix'
import { config } from '../src/config'
import { parseObjMesh } from '../src/geometry/obj-mesh'
import { placeObjOnReceiver } from '../src/geometry/place-obj'
import { createProjectorRig, paintedPivot } from '../src/geometry/projector-rig'
import { buildDesignView } from '../src/optics/design-view'
import { buildSceneGeometry } from '../src/rendering/scene-mesh'
import { createDrawingPad } from '../src/ui/drawing-pad'
import { createProjectorArtwork } from '../src/ui/projector-artwork'

export function checkProjectorDirection(report: (line: string) => void) {
  // A horizontal tabletop and its right-hand wall share an edge.
  const mesh = parseObjMesh(`v -1 1 -1
v -1 1 1
v 1 1 1
v 1 1 -1
v 1 0 -1
v 1 0 1
f 1 2 3
f 1 3 4
f 4 3 6
f 4 6 5`)
  const { receiver } = placeObjOnReceiver(mesh, config.lens, { ...config.receiver, width: 64, height: 64 })
  const geometry = buildSceneGeometry(receiver, { mesh, receiverFloor: false })
  const topMatrix = mat4.multiply(mat4.translation([0, receiver.z, 0]), mat4.rotationX(Math.PI / 2))
  const rig = createProjectorRig(geometry, receiver, topMatrix)
  const artwork = createProjectorArtwork()
  const canvas = document.createElement('canvas')
  canvas.getBoundingClientRect = () => new DOMRect(0, 0, canvas.width, canvas.height)
  canvas.setPointerCapture = () => {}
  let pad: ReturnType<typeof createDrawingPad> | undefined
  let undoAvailable = false
  let published: boolean[] = []

  function open(x: number, clearOnOpen = false) {
    pad?.destroy()
    const pose = rig.pose({ x, y: 0 })
    const view = buildDesignView(rig.geometryFor(pose).mesh, pose.receiver)
    published = []
    pad = createDrawingPad(canvas, pose.receiver, target => { published.push(target.values.some(value => value > 0)) },
      view, available => { undoAvailable = available }, undefined, { artwork, opticalToWorld: pose.opticalToWorld, clearOnOpen })
    pad.setBrush(0.2)
    return view
  }
  function dab(x = canvas.width * 0.5, y = canvas.height * 0.5) {
    for (const type of ['pointerdown', 'pointerup']) canvas.dispatchEvent(new PointerEvent(type, {
      pointerId: 7, isPrimary: true, button: 0, clientX: x, clientY: y,
    }))
  }
  function alpha() {
    return pad!.snapshot().strokes.data.some((value, i) => i % 4 === 3 && value > 0)
  }
  try {
    const topView = open(0)
    const top = rig.pose({ x: 0, y: 0 }, [1, 2, 3])
    if (top.opticalToWorld !== topMatrix || rig.geometryFor(top) !== geometry || top.receiver !== receiver) {
      throw new Error('Returning overhead must restore the original optical frame and mesh.')
    }
    for (const tilt of [10, 32, 70, 90]) {
      const radians = tilt * Math.PI / 180
      for (let azimuth = 0; azimuth < 360; azimuth += 15) {
        const angle = azimuth * Math.PI / 180, radius = Math.sin(radians)
        const x = radius * Math.cos(angle), y = radius * Math.sin(angle)
        const matrix = rig.pose({ x, y }).opticalToWorld
        // A rising feature in world space must move straight toward row zero on both canvases.
        if (Math.abs(matrix[1]) > 1e-5 || Math.abs(matrix[5] + radius) > 1e-5) {
          throw new Error(`A vertical feature tilts or points down at ${tilt}° tilt, ${azimuth}° azimuth.`)
        }
        if (Math.abs(matrix[8] + x) > 1e-5 || Math.abs(matrix[10] + y) > 1e-5 ||
            Math.abs(matrix[9] + Math.cos(radians)) > 1e-5 || matrix[9] > 1e-6) {
          throw new Error('Keeping the frame upright changed the requested beam direction.')
        }
      }
    }
    const pastRim = rig.pose({ x: 3, y: -4 }).opticalToWorld
    if (Math.abs(pastRim[9]) > 1e-5 || Math.abs(pastRim[8] + .6) > 1e-5 ||
        Math.abs(pastRim[10] - .8) > 1e-5) throw new Error('Dragging past the rim must stop at the horizon.')
    report('The lamp view stays upright through all azimuths, including horizontal side lighting.')
    pad!.setColor('#efad55')
    dab()
    pad!.setRelight(true)
    pad!.setExposure(-1)
    dab()
    const topLayer = pad!.snapshot()
    const coverage = Float32Array.from({ length: canvas.width * canvas.height }, (_, i) => topLayer.strokes.data[4 * i + 3] / 255)
    if (!paintedPivot(topView, topMatrix, coverage) || !topLayer.gains?.some(g => g < 1)) {
      throw new Error('The tabletop must carry a lit mark and surface aim point.')
    }
    open(0.53)
    if (!alpha()) throw new Error('A partially tilted projector lost the tabletop mark.')
    const tilted = pad!.snapshot().strokes
    const solid = tilted.data.findIndex((value, i) => i % 4 === 3 && value === 255) >> 2
    if (solid < 0) throw new Error('The tilted view must retain an opaque part of the tabletop mark.')
    const x = solid % tilted.width + 0.5, y = Math.floor(solid / tilted.width) + 0.5
    pad!.setColor('#2255ff')
    pad!.setRecolor(true)
    dab(x, y)
    pad!.setRelight(true)
    pad!.setExposure(1)
    dab(x, y)
    open(0)
    const edited = pad!.snapshot()
    if (edited.strokes.data.some((v, i) => i % 4 === 3 && v !== topLayer.strokes.data[i]) ||
        !edited.strokes.data.some((v, i) => i % 4 === 2 && v > topLayer.strokes.data[i]) ||
        !edited.gains?.some(g => g > 1)) {
      throw new Error('Angled recolor and relight must edit the original tabletop while preserving exact coverage.')
    }
    pad!.undo()
    pad!.undo()
    open(1)
    if (alpha()) throw new Error('Side lighting projected hidden tabletop paint onto the wall.')
    pad!.clear()
    if (!undoAvailable) throw new Error('Clearing only hidden marks must remain undoable.')
    open(0)
    if (alpha()) throw new Error('Clearing from the wall retained hidden tabletop paint.')
    pad!.undo()
    open(1)
    pad!.setColor('#297dff')
    dab()
    if (!alpha()) throw new Error('The vertical wall must accept a new stroke at horizontal incidence.')
    open(0)
    const restored = pad!.snapshot()
    if (restored.strokes.data.some((v, i) => v !== topLayer.strokes.data[i]) ||
        !restored.gains || restored.gains.some((v, i) => v !== topLayer.gains![i])) {
      throw new Error('Painting a wall changed tabletop colors, coverage or exposure upon return.')
    }
    pad!.undo()
    open(1)
    if (alpha()) throw new Error('Undo from overhead must remove the last edit on the hidden wall.')
    open(0.53, true)
    if (alpha() || !undoAvailable || published.length !== 1 || published[0]) {
      throw new Error('A new direction must publish only the empty target and let the artist undo Clear.')
    }
    open(0, true)
    if (alpha()) throw new Error('Returning overhead after clearing must keep the canvas empty.')
    pad!.undo()
    const recovered = pad!.snapshot()
    if (recovered.strokes.data.some((value, i) => value !== topLayer.strokes.data[i]) ||
      !recovered.gains || recovered.gains.some((value, i) => value !== topLayer.gains![i])) {
      throw new Error('Undo after rotating an empty canvas must restore the original paint and exposure in one step.')
    }
    report('A direction change opens a blank canvas. Undo recovers the surface art and local exposure.')
  } finally { pad?.destroy() }
}
