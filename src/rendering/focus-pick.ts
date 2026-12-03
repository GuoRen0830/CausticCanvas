import { mat4d, vec3d, type Mat4 } from 'wgpu-matrix'
import type { DesignView } from '../optics/design-view'

type Point = [number, number, number]

// A camera-facing focus plane has constant clip W, including off-center projections.
export function focusClipW(vp: Mat4, point: ArrayLike<number>): number {
  return vp[3] * point[0] + vp[7] * point[1] + vp[11] * point[2] + vp[15]
}

// u and v are relative to the full canvas, with (0, 0) at its top left.
export function pickFocusPoint(bvh: DesignView['bvh'], opticalToWorld: Mat4, viewProjection: Mat4,
  u: number, v: number): Point | undefined {
  if (!(u >= 0 && u <= 1 && v >= 0 && v <= 1)) return
  const clipToOptical = mat4d.inverse(mat4d.multiply(viewProjection, opticalToWorld))
  const x = 2 * u - 1, y = 1 - 2 * v
  const near = vec3d.transformMat4([x, y, 0], clipToOptical)
  const far = vec3d.transformMat4([x, y, 1], clipToOptical)
  const direction = vec3d.subtract(far, near)
  if (!near.every(Number.isFinite) || !direction.every(Number.isFinite)) return
  const { nodes, triangles } = bvh
  const bounds = new Float32Array(nodes.buffer, nodes.byteOffset, nodes.length)
  const vertices = new Float32Array(triangles.buffer, triangles.byteOffset, triangles.length)
  let closest = 1 // Parameterize the visible segment from near to far.
  function intersectsNode(base: number) {
    let enter = 0, leave = closest
    for (let axis = 0; axis < 3; axis++) {
      const low = bounds[base + axis], high = bounds[base + 4 + axis]
      const delta = direction[axis], origin = near[axis]
      if (delta === 0) {
        if (origin < low || origin > high) return false
      } else {
        const a = (low - origin) / delta, b = (high - origin) / delta
        enter = Math.max(enter, Math.min(a, b))
        leave = Math.min(leave, Math.max(a, b))
        if (enter > leave) return false
      }
    }
    return true
  }

  // Match the renderer's shared-edge test by shearing the ray onto its dominant axis.
  const magnitude = direction.map(Math.abs)
  const axial = magnitude.indexOf(Math.max(...magnitude))
  if (!magnitude[axial]) return
  const horizontal = (axial + 1) % 3, vertical = (axial + 2) % 3
  const shearX = direction[horizontal] / direction[axial], shearY = direction[vertical] / direction[axial]
  function rayVertex(base: number): Point {
    const z = vertices[base + axial] - near[axial]
    return [vertices[base + horizontal] - near[horizontal] - shearX * z,
      vertices[base + vertical] - near[vertical] - shearY * z, z / direction[axial]]
  }
  for (let node = 0; node < nodes.length / 12;) {
    const base = 12 * node
    if (!intersectsNode(base)) {
      node = nodes[base + 8] // Preorder escape index skips the entire subtree.
      continue
    }
    const first = nodes[base + 3], end = first + nodes[base + 7]
    for (let face = first; face < end; face++) {
      const k = 12 * face, a = rayVertex(k), b = rayVertex(k + 4), c = rayVertex(k + 8)
      const wa = b[0] * c[1] - b[1] * c[0]
      const wb = c[0] * a[1] - c[1] * a[0]
      const wc = a[0] * b[1] - a[1] * b[0]
      if (Math.min(wa, wb, wc) < 0 && Math.max(wa, wb, wc) > 0) continue
      const area = wa + wb + wc
      const frontFacing = (area < 0) !== (direction[axial] < 0)
      if (area === 0 || (!frontFacing && !triangles[k + 11])) continue
      const t = (wa * a[2] + wb * b[2] + wc * c[2]) / area
      if (t >= 0 && t < closest) closest = t
    }
    node++
  }
  if (closest === 1) return
  const hit = vec3d.transformMat4(vec3d.lerp(near, far, closest), opticalToWorld)
  return [hit[0], hit[1], hit[2]]
}
