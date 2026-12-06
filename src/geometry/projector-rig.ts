import { mat4, type Mat4 } from 'wgpu-matrix'
import { config, sceneThrowPerRadius } from '../config'
import type { ReceiverPlane } from '../contracts'
import type { DesignView } from '../optics/design-view'
import { sceneVertexStride, type SceneGeometry } from '../rendering/scene-mesh'

type Point = [number, number, number]

export interface ProjectorPose {
  opticalToWorld: Mat4
  receiver: ReceiverPlane
}

function point(matrix: Mat4, x: number, y: number, z: number): Point {
  return [
    matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
    matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
    matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
  ]
}

// The drawing stores projected samples. Weight by the surface area behind each
// sample so a tilted wall contributes its painted area in the same units as the floor.
export function paintedPivot(view: DesignView, opticalToWorld: Mat4, coverage?: Float32Array): Point | undefined {
  if (!coverage) return
  const { samples, width, height, sizeX, sizeY, surfaceAreas } = view
  const depths = new Float32Array(samples.buffer, samples.byteOffset, samples.length)
  let mass = 0, x = 0, y = 0, z = 0
  for (let i = 0; i < width * height; i++) {
    if (!samples[2 * i] || !(coverage[i] > 0)) continue
    const weight = coverage[i] * surfaceAreas[i]
    mass += weight
    x += weight * ((i % width + 0.5) / width - 0.5) * sizeX
    y += weight * ((Math.floor(i / width) + 0.5) / height - 0.5) * sizeY
    z += weight * depths[2 * i + 1]
  }
  if (mass > 0) return point(opticalToWorld, x / mass, y / mass, z / mass)
}

function transformStream(stream: Float32Array, stride: number, offset: number, m: Mat4, position: boolean) {
  const tx = position ? m[12] : 0, ty = position ? m[13] : 0, tz = position ? m[14] : 0
  for (let i = offset; i < stream.length; i += stride) {
    const x = stream[i], y = stream[i + 1], z = stream[i + 2]
    stream[i] = m[0] * x + m[4] * y + m[8] * z + tx
    stream[i + 1] = m[1] * x + m[5] * y + m[9] * z + ty
    stream[i + 2] = m[2] * x + m[6] * y + m[10] * z + tz
  }
}

export function createProjectorRig(geometry: SceneGeometry, receiver: ReceiverPlane, opticalToWorld: Mat4,
  framingMesh = geometry.mesh) {
  const top: ProjectorPose = { opticalToWorld, receiver }
  const worldToTop = mat4.inverse(opticalToWorld)
  const { mesh } = geometry
  const v = framingMesh.vertices
  const resolution = Math.max(receiver.width, receiver.height)
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  const throwRatio = sceneThrowPerRadius()
  const thickness = config.sceneApertureFraction * config.lens.thickness
  let initialDeficit = 0
  // A distant surround can receive light without guiding the framing of the projector.
  for (let i = 0; i < v.length; i += sceneVertexStride) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], v[i + k])
      hi[k] = Math.max(hi[k], v[i + k])
    }
    initialDeficit = Math.max(initialDeficit, thickness + throwRatio * Math.hypot(v[i], v[i + 1]) - v[i + 2])
  }
  const center = point(opticalToWorld, (hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2, (hi[2] + lo[2]) / 2)
  const corners: Point[] = []
  for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) {
    corners.push([x, y, z])
  }

  // x and y are the world X/Z components of the unit vector toward the lamp.
  // The original top view can have off-center artwork. Ease its optical axis
  // onto the artwork over the first ten degrees, then aim through it all the
  // way to the horizon, where even an edge mark and the lamp are at equal height.
  function pose(direction: { x: number; y: number }, pivot: ArrayLike<number> = center): ProjectorPose {
    const radius = Math.hypot(direction.x, direction.y)
    if (!radius) return top
    const tilt = radius >= 1 - 1e-12 ? Math.PI / 2 : Math.asin(radius)
    const rotation = mat4.axisRotation([direction.y / radius, 0, -direction.x / radius], tilt)
    const aimed = mat4.multiply(rotation, opticalToWorld)
    const pivotInTop = point(worldToTop, pivot[0], pivot[1], pivot[2])
    const t = Math.min(1, tilt / (Math.PI / 18))
    const centering = t * t * (3 - 2 * t)
    for (let i = 0; i < 3; i++) {
      const offset = pivotInTop[0] * aimed[i] + pivotInTop[1] * aimed[4 + i]
      aimed[12 + i] = pivot[i] - pivotInTop[2] * aimed[8 + i] - (1 - centering) * offset
    }
    // In this image +X is right and +Y is down. Roll around the beam so the
    // world's up vector projects straight up in both the drawing and the result.
    // At the zenith world up has no image direction; the top pose keeps its original axes.
    if (Math.hypot(aimed[1], aimed[5]) > 1e-6) {
      mat4.rotateZ(aimed, Math.atan2(aimed[1], -aimed[5]), aimed)
    }
    const topToAimed = mat4.multiply(mat4.inverse(aimed), opticalToWorld)
    let halfX = 0, halfY = 0, far = -Infinity, extraThrow = 0, orbitRadius = 0
    for (const corner of corners) {
      const [x, y, z] = point(topToAimed, ...corner)
      halfX = Math.max(halfX, Math.abs(x))
      halfY = Math.max(halfY, Math.abs(y))
      far = Math.max(far, z)
      extraThrow = Math.max(extraThrow, thickness + throwRatio * Math.hypot(x, y) - z)
      orbitRadius = Math.max(orbitRadius,
        Math.hypot(corner[0] - pivotInTop[0], corner[1] - pivotInTop[1], corner[2] - pivotInTop[2]))
    }
    // An empty corner of the bounding box can demand more throw than the real mesh.
    // Bound the change in a real vertex's throw by the axis recentering plus
    // its rotation chord. This keeps the fitted lamp close for small drags.
    const maxTravel = 2 * orbitRadius * Math.sin(tilt / 2)
    const recentered = centering * throwRatio * Math.hypot(pivotInTop[0], pivotInTop[1])
    extraThrow = Math.min(extraThrow, initialDeficit + recentered + maxTravel * Math.hypot(throwRatio, 1))
    mat4.translate(aimed, [0, 0, -extraThrow], aimed)
    const spanX = 2 * halfX, spanY = 2 * halfY
    const pixel = Math.max(spanX, spanY) / resolution
    return { opticalToWorld: aimed, receiver: {
      sizeX: Math.max(spanX, pixel), sizeY: Math.max(spanY, pixel),
      width: Math.max(1, Math.round(spanX / pixel)), height: Math.max(1, Math.round(spanY / pixel)),
      z: far + extraThrow,
    } }
  }

  // Re-express the canonical scene only when committing a direction. Reusing all
  // index and material streams preserves triangle identity for artwork reprojection.
  function geometryFor(current: ProjectorPose): SceneGeometry {
    if (current === top) return geometry
    const referenceFromOptical = mat4.multiply(worldToTop, current.opticalToWorld)
    const transform = mat4.inverse(referenceFromOptical)
    const vertices = mesh.vertices.slice()
    transformStream(vertices, sceneVertexStride, 0, transform, true)
    transformStream(vertices, sceneVertexStride, 3, transform, false)
    const tangents = mesh.tangents?.slice()
    if (tangents) transformStream(tangents, 4, 0, transform, false)
    return { ...geometry, referenceFromOptical, mesh: { ...mesh, vertices, tangents } }
  }
  return { center, pose, geometryFor }
}
