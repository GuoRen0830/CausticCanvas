import { mat4, type Mat4 } from 'wgpu-matrix'
import type { DesignView } from '../optics/design-view'
import type { DrawingLayer, DrawingSnapshot } from './drawing-pad'

// Keep only the sampled surface, not an entire rotated mesh and BVH, with a painted view.
function captureSurface(view: DesignView, opticalToWorld: Mat4) {
  const { width, height, sizeX, sizeY } = view
  const count = width * height, words = view.bvh.triangles
  const vertices = new Float32Array(words.buffer, words.byteOffset, words.length)
  const samples = new Float32Array(view.samples.buffer, view.samples.byteOffset, view.samples.length)
  const object = new Uint32Array(count), face = new Uint32Array(count)
  const depth = new Float32Array(count), slope = new Float32Array(2 * count)
  for (let i = 0; i < count; i++) {
    const hit = view.samples[2 * i]
    if (!hit) continue
    const k = 12 * (hit - 1)
    object[i] = words[k + 3]
    face[i] = words[k + 7] + 1 // Original index before the BVH reordered the faces.
    depth[i] = samples[2 * i + 1]
    const ax = vertices[k + 4] - vertices[k], ay = vertices[k + 5] - vertices[k + 1], az = vertices[k + 6] - vertices[k + 2]
    const bx = vertices[k + 8] - vertices[k], by = vertices[k + 9] - vertices[k + 1], bz = vertices[k + 10] - vertices[k + 2]
    const nz = ax * by - ay * bx
    // Height derivatives per source texel, evaluated on the actual hit triangle.
    slope[2 * i] = (az * by - ay * bz) / nz * sizeX / width
    slope[2 * i + 1] = (ax * bz - az * bx) / nz * sizeY / height
  }
  return { width, height, sizeX, sizeY, opticalToWorld: mat4.copy(opticalToWorld), object, face, depth, slope }
}

type Surface = ReturnType<typeof captureSurface>
const coverage = 1, pigment = 2, exposure = 4
type PaintedView = DrawingLayer & { surface: Surface; channels: Uint8Array }
const blank = (s: Surface): DrawingLayer => ({ strokes: new ImageData(s.width, s.height) })

function sameView(a: Surface, b: Surface) {
  return a === b || (a.width === b.width && a.height === b.height && a.sizeX === b.sizeX && a.sizeY === b.sizeY &&
    a.opticalToWorld.every((v, i) => v === b.opticalToWorld[i]))
}

// Read each stroke in its authored coordinate frame. Returning to a source view
// therefore incurs no repeated image resampling. RGB and gain edits have independent
// masks so recoloring from a second angle cannot change the original silhouette.
function project(layers: PaintedView[], to: Surface): DrawingLayer {
  if (layers.length === 1 && sameView(layers[0].surface, to)) {
    return { strokes: layers[0].strokes, gains: layers[0].gains }
  }
  const result = blank(to), out = result.strokes.data
  for (const layer of layers) {
    const from = layer.surface, src = layer.strokes.data, direct = sameView(from, to)
    const transform = mat4.multiply(mat4.inverse(from.opticalToWorld), to.opticalToWorld)
    const xPitch = to.sizeX / to.width, yPitch = to.sizeY / to.height
    const normalX = transform[2] / xPitch, normalY = transform[6] / yPitch
    const tolerance = 0.08 * Math.max(from.sizeX / from.width, from.sizeY / from.height)
    for (let i = 0; i < to.face.length; i++) {
      if (!to.face[i]) continue
      const p = 4 * i
      if (direct) {
        const mask = layer.channels[i]
        if (mask & coverage) out[p + 3] = src[p + 3]
        if (!out[p + 3]) continue
        if (mask & pigment) { out[p] = src[p]; out[p + 1] = src[p + 1]; out[p + 2] = src[p + 2] }
        if (mask & exposure) {
          result.gains ??= new Float32Array(to.face.length).fill(1)
          result.gains[i] = layer.gains?.[i] ?? 1
        }
        continue
      }
      // A thin, double-sided sheet has identical positions and face IDs on both
      // sides. Its visible normal must also face the projector that authored the mark.
      if (normalX * to.slope[2 * i] + normalY * to.slope[2 * i + 1] >= transform[10]) continue
      const x = (i % to.width + 0.5) * xPitch - to.sizeX * 0.5
      const y = (Math.floor(i / to.width) + 0.5) * yPitch - to.sizeY * 0.5
      const z = to.depth[i]
      const sx = ((transform[0] * x + transform[4] * y + transform[8] * z + transform[12]) / from.sizeX + 0.5) * from.width - 0.5
      const sy = ((transform[1] * x + transform[5] * y + transform[9] * z + transform[13]) / from.sizeY + 0.5) * from.height - 0.5
      const sz = transform[2] * x + transform[6] * y + transform[10] * z + transform[14]
      const ix = Math.floor(sx), iy = Math.floor(sy)
      if (ix < -1 || iy < -1 || ix >= from.width || iy >= from.height) continue
      let alphaWeight = 0, alphaSum = 0, rgbWeight = 0, rgbArea = 0, red = 0, green = 0, blue = 0
      let gainWeight = 0, gainArea = 0, gainSum = 0
      for (let j = 0; j < 4; j++) {
        const tx = ix + (j & 1), ty = iy + (j >> 1)
        if (tx < 0 || ty < 0 || tx >= from.width || ty >= from.height) continue
        const k = ty * from.width + tx, mask = layer.channels[k]
        if (!mask || from.object[k] !== to.object[i]) continue
        // Neighbouring triangles on a continuous surface may share a brush.
        // Evaluate the old hit plane at the query rather than comparing raw
        // depths between texel centers, which would erase inclined surfaces.
        const dx = sx - tx, dy = sy - ty
        if (from.face[k] !== to.face[i] &&
          Math.abs(from.depth[k] + from.slope[2 * k] * dx + from.slope[2 * k + 1] * dy - sz) > tolerance) continue
        const w = (1 - Math.abs(dx)) * (1 - Math.abs(dy)), q = 4 * k, area = src[q + 3] * w
        if (mask & coverage) { alphaWeight += w; alphaSum += area }
        if (mask & pigment) {
          rgbWeight += w; rgbArea += area
          red += area * src[q]; green += area * src[q + 1]; blue += area * src[q + 2]
        }
        if (mask & exposure) { gainWeight += w; gainArea += area; gainSum += area * (layer.gains?.[k] ?? 1) }
      }
      const oldAlpha = out[p + 3]
      // Unedited neighbours retain the earlier layer. Weight pigment and gain
      // by paint coverage so transparent edge samples cannot darken the stroke.
      if (alphaWeight) out[p + 3] = oldAlpha * (1 - alphaWeight) + alphaSum
      if (!out[p + 3]) continue
      if (rgbArea) {
        const oldArea = oldAlpha * (1 - rgbWeight), total = rgbArea + oldArea
        out[p] = (red + oldArea * out[p]) / total
        out[p + 1] = (green + oldArea * out[p + 1]) / total
        out[p + 2] = (blue + oldArea * out[p + 2]) / total
      }
      if (gainArea) {
        const oldArea = oldAlpha * (1 - gainWeight)
        result.gains ??= new Float32Array(to.face.length).fill(1)
        result.gains[i] = (gainSum + oldArea * result.gains[i]) / (gainArea + oldArea)
      }
    }
  }
  return result
}

export function createProjectorArtwork() {
  let layers: PaintedView[] = [], initialized = false
  const history: PaintedView[][] = []
  function replace(next: PaintedView[]) {
    history.push(layers)
    if (history.length > 30) history.shift()
    layers = next
  }
  const hasPaint = () => layers.length > 0
  return {
    hasPaint,
    open(view: DesignView, opticalToWorld: Mat4, saved?: DrawingSnapshot) {
      const surface = captureSurface(view, opticalToWorld)
      function commit(before: DrawingLayer, after: DrawingLayer) {
        // Consecutive edits in one frame share a mask. Keep the previous version
        // immutable for Undo and leave pixels authored from other directions intact.
        const last = layers.at(-1), merge = last && sameView(last.surface, surface)
        const old = before.strokes.data, next = after.strokes.data
        let channels: Uint8Array | undefined
        for (let i = 0; i < surface.face.length; i++) {
          const p = 4 * i
          const changedAlpha = old[p + 3] !== next[p + 3]
          const changedColor = changedAlpha || old[p] !== next[p] || old[p + 1] !== next[p + 1] || old[p + 2] !== next[p + 2]
          const changedGain = (before.gains?.[i] ?? 1) !== (after.gains?.[i] ?? 1)
          if (!(changedColor || changedGain)) continue
          channels ??= merge ? last.channels.slice() : new Uint8Array(surface.face.length)
          channels[i] |= (changedAlpha ? coverage : 0) | (changedColor ? pigment : 0) | (changedGain ? exposure : 0)
        }
        if (channels) {
          const painted = { surface: merge ? last.surface : surface, ...after, channels }
          replace(merge ? [...layers.slice(0, -1), painted] : [...layers, painted])
        }
      }
      if (!initialized && saved) {
        let previous = blank(surface)
        const snapshots = [...saved.history.map((strokes, i) => ({ strokes, gains: saved.historyGains?.[i] })), saved]
        for (const sample of snapshots) {
          if (sample.strokes.data.some((v, i) => (i & 3) === 3 && v > 0)) commit(previous, sample)
          else if (layers.length) replace([])
          previous = sample
        }
        // The first recorded image is the oldest available state after history truncation.
        if (history.length > saved.history.length) history.shift()
      }
      initialized = true
      return {
        image: () => project(layers, surface),
        historyImages: () => history.map(state => project(state, surface)),
        hasPaint,
        canUndo: () => history.length > 0,
        commit,
        clear() { if (layers.length) replace([]) },
        undo() { if (history.length) layers = history.pop()! },
      }
    },
  }
}

export type ProjectorArtwork = ReturnType<typeof createProjectorArtwork>
