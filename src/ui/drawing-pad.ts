import type { DesignView } from '../optics/design-view'
import type { TargetImage } from '../contracts'
import { sRGBToLinear } from '../color'
import type { Mat4 } from 'wgpu-matrix'
import type { ProjectorArtwork } from './projector-artwork'

export interface DrawingLayer {
  strokes: ImageData
  gains?: Float32Array
}

export interface DrawingSnapshot extends DrawingLayer {
  history: ImageData[]
  historyGains?: (Float32Array | undefined)[]
}

export function createDrawingPad(
  canvas: HTMLCanvasElement,
  size: Pick<TargetImage, 'width' | 'height'>,
  onChange: (target: TargetImage) => void,
  view?: DesignView,
  onHistory?: (canUndo: boolean) => void,
  saved?: DrawingSnapshot,
  surfaceArtwork?: {
    artwork: ProjectorArtwork
    opticalToWorld: Mat4
    clearOnOpen?: boolean
  },
) {
  const { width, height } = size
  if (
    !Number.isInteger(width) || !Number.isInteger(height) ||
    width < 1 || height < 1
  ) {
    throw new Error('Drawing dimensions must be positive integers.')
  }
  if (saved && (saved.strokes.width !== width || saved.strokes.height !== height)) {
    throw new Error('The drawing does not match this scene.')
  }

  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('Failed to create drawing context.')

  // Keep target resolution independent of CSS size and display density.
  canvas.width = width
  canvas.height = height
  if (view) {
    if (view.width !== width || view.height !== height) throw new Error('Drawing size must match the design view.')
    // CSS backing never enters the brush alpha channel used for the loss.
    const guide = document.createElement('canvas')
    guide.width = width
    guide.height = height
    const ctx = guide.getContext('2d')!
    const image = ctx.createImageData(width, height)
    const depths = new Float32Array(view.samples.buffer)
    let near = Infinity, far = -Infinity
    for (let i = 0; i < width * height; i++) {
      if (view.surfaceAreas[i] === 0) continue
      near = Math.min(near, depths[2*i+1])
      far = Math.max(far, depths[2*i+1])
    }
    for (let i = 0; i < width * height; i++) {
      // Use the visible depth range so a low-profile OBJ is legible against the floor.
      const relief = far > near ? (far - depths[2*i+1]) / (far - near) : 0
      // A mid-grey guide keeps white light strokes visible over the floor.
      const shade = view.surfaceAreas[i] > 0 ? 153 - 45 * relief : 215
      image.data.set([shade, shade, shade, 255], 4 * i)
    }
    ctx.putImageData(image, 0, 0)
    canvas.style.backgroundImage = `url(${guide.toDataURL()})`
    canvas.style.backgroundSize = '100% 100%'
  }
  const surface = view && surfaceArtwork?.artwork.open(view, surfaceArtwork.opticalToWorld, saved)
  context.strokeStyle = context.fillStyle = '#ffffff'
  // Keep brush size proportional when the image resolution changes.
  context.lineWidth = Math.min(width, height) * 0.05
  context.lineCap = 'round'
  context.lineJoin = 'round'
  // Measure just the active stroke on transparent pixels. This preserves its
  // coverage even over an opaque previous stroke, including in Recolor mode.
  const layer = document.createElement('canvas')
  layer.width = width
  layer.height = height
  const inkContext = layer.getContext('2d', { willReadFrequently: true })!
  inkContext.lineCap = inkContext.lineJoin = 'round'
  let version = 0, colorVersion = 0
  let previousPixels: ImageData | undefined
  let previousGains: Float32Array | undefined
  let strokeGains: Float32Array | undefined
  let values = new Float32Array(width * height)
  const history: DrawingLayer[] = []
  const historyLimit = 30
  let activePointer: number | null = null
  let previous = { x: 0, y: 0 }
  let hardness = 1
  let mode: 'paint' | 'recolor' | 'relight' = 'paint'
  let exposure = -1
  let softStroke: { hardness: number; mask: Uint8Array; pigment: Uint8ClampedArray } | undefined
  const events = new AbortController()

  // Keep the unexposed pigment for Recolor, Undo and highlights above display white.
  // Only the display copy is converted back to the pad's 8-bit sRGB canvas.
  const show = (strokes: ImageData, gains: Float32Array | undefined, left = 0, top = 0) => {
    if (!gains) {
      context.putImageData(strokes, left, top)
      return
    }
    const shown = new ImageData(new Uint8ClampedArray(strokes.data), strokes.width, strokes.height)
    for (let y = 0; y < shown.height; y++) {
      for (let x = 0; x < shown.width; x++) {
        const gain = gains[(top + y) * width + left + x]
        const p = 4 * (y * shown.width + x)
        if (gain === 1 || !shown.data[p + 3]) continue
        for (let c = 0; c < 3; c++) {
          const v = sRGBToLinear[strokes.data[p + c]] * gain
          shown.data[p + c] = 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055)
        }
      }
    }
    context.putImageData(shown, left, top)
  }

  function writeGain(i: number, gain: number) {
    if (Math.fround(gain) === (previousGains?.[i] ?? 1)) return
    strokeGains ??= previousGains?.slice() ?? new Float32Array(width * height).fill(1)
    strokeGains[i] = gain
  }

  const readStroke = (left = 0, top = 0, w = width, h = height) => {
    const strokes = softStroke ? context.createImageData(w, h) : inkContext.getImageData(left, top, w, h)
    const pixels = strokes.data
    const old = previousPixels!.data
    const recolor = mode === 'recolor'
    const selectedGain = 2 ** exposure
    // Brush inputs use opaque sRGB hex. Reading their RGB back from an 8-bit
    // premultiplied edge can otherwise turn a low-coverage amber pixel yellow.
    const ink = inkContext.fillStyle
    const rgb = softStroke?.pigment ?? (typeof ink === 'string' && /^#[\da-f]{6}$/i.test(ink)
      ? [1, 3, 5].map(offset => parseInt(ink.slice(offset, offset + 2), 16)) : undefined)
    const priorPixels = new Uint32Array(old.buffer, old.byteOffset, old.length / 4)
    const output = new Uint32Array(pixels.buffer, pixels.byteOffset, pixels.length / 4)
    for (let j = 0; j < output.length; j++) {
      const p = 4 * j
      const i = (top + Math.floor(j / w)) * width + left + j % w
      const coverage = (softStroke ? softStroke.mask[i] : pixels[p + 3]) / 255
      if (coverage === 0 || view?.surfaceAreas[i] === 0) {
        output[j] = priorPixels[i]
        continue
      }
      const prior = old[4 * i + 3] / 255
      const gain = previousGains?.[i] ?? 1
      if (mode === 'relight') {
        output[j] = priorPixels[i]
        if (prior) writeGain(i, gain + coverage * (selectedGain - gain))
        continue
      }
      const alpha = recolor ? prior : coverage + (1 - coverage) * prior
      const weight = recolor ? coverage : coverage / alpha
      // Fresh paint has unit gain; Recolor keeps the underlying exposure.
      if (!recolor && gain !== 1) writeGain(i, gain + weight * (1 - gain))
      for (let c = 0; c < 3; c++) {
        const pigment = rgb?.[c] ?? pixels[p + c]
        const priorColor = old[4 * i + c]
        pixels[p + c] = alpha ? Math.round(priorColor + weight * (pigment - priorColor)) : 0
      }
      pixels[p + 3] = Math.round(255 * alpha)
    }
    return strokes
  }

  const publish = ({ strokes, gains }: DrawingLayer, remember = true, globalPaintChanged = false) => {
    const pixels = strokes.data
    const old = previousPixels?.data
    let shapeChanged = false, colorChanged = false, usesColor = false, usesGain = false

    for (let i = 0; i < values.length; i++) {
      const p = 4 * i
      const alpha = pixels[p + 3], oldAlpha = old?.[p + 3] ?? 0
      if (alpha !== oldAlpha) shapeChanged = true
      if (!alpha && !oldAlpha) continue
      const gain = gains?.[i] ?? 1
      if (gain !== 1) usesGain = true
      if (gain !== (previousGains?.[i] ?? 1)) colorChanged = true
      for (let c = 0; c < 3; c++) {
        const channel = alpha ? pixels[p + c] : 255
        if (channel !== 255) usesColor = true
        if (channel !== (oldAlpha ? old![p + c] : 255)) colorChanged = true
      }
    }

    if (!usesGain) gains = undefined
    show(strokes, gains)
    if (previousPixels && !shapeChanged && !colorChanged && !globalPaintChanged) {
      if (surface) onHistory?.(surface.canUndo())
      return
    }
    if (remember && previousPixels) {
      const previous = { strokes: previousPixels, gains: previousGains }
      if (surface) surface.commit(previous, { strokes, gains })
      else {
        history.push(previous)
        if (history.length > historyLimit) history.shift()
      }
    }
    previousPixels = strokes
    previousGains = gains
    onHistory?.(surface?.canUndo() ?? history.length > 0)
    if (shapeChanged) {
      version++
      values = Float32Array.from({ length: width * height }, (_, i) => pixels[4 * i + 3] / 255)
    }
    if (colorChanged) colorVersion++
    // Snapshots store straight sRGB; the aperture filter consumes straight linear RGB.
    // Transparent pixels have neutral transmission and zero shape weight.
    let colors: Float32Array | undefined
    if (usesColor) {
      colors = new Float32Array(3 * width * height).fill(1)
      for (let i = 0; i < values.length; i++) {
        if (values[i] === 0) continue
        for (let c = 0; c < 3; c++) colors[3 * i + c] = sRGBToLinear[pixels[4 * i + c]]
      }
    }
    onChange({ width, height, version, colorVersion, values, colors, gains })
  }

  const pointFromEvent = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    }
  }

  const drawSegment = (point: { x: number; y: number }, first = false) => {
    const radius = inkContext.lineWidth / 2
    if (!softStroke) {
      // Unexposed hard strokes still draw directly on the pad for immediate feedback.
      const brushes = previousGains ? [inkContext] : [inkContext, context]
      for (const brush of brushes) {
        brush.beginPath()
        if (first) {
          brush.arc(point.x, point.y, radius, 0, Math.PI * 2)
          brush.fill()
        } else {
          brush.moveTo(previous.x, previous.y)
          brush.lineTo(point.x, point.y)
          brush.stroke()
        }
      }
      if (!previousGains) return
    }
    // Size is the diameter at half coverage. Widen the transition equally
    // inside and outside that contour, starting with one texel of antialiasing.
    const halfFeather = 0.5 + (1 - (softStroke?.hardness ?? 1)) * Math.max(0, radius - 0.5) * 0.65
    const outer = radius + Math.max(1, halfFeather)
    const left = Math.max(0, Math.floor(Math.min(previous.x, point.x) - outer))
    const top = Math.max(0, Math.floor(Math.min(previous.y, point.y) - outer))
    const right = Math.min(width, Math.ceil(Math.max(previous.x, point.x) + outer))
    const bottom = Math.min(height, Math.ceil(Math.max(previous.y, point.y) + outer))
    if (right <= left || bottom <= top) return

    if (softStroke) {
      const dx = point.x - previous.x, dy = point.y - previous.y
      const lengthSq = dx * dx + dy * dy
      for (let y = top; y < bottom; y++) {
        for (let x = left; x < right; x++) {
          const px = x + 0.5 - previous.x, py = y + 0.5 - previous.y
          const along = lengthSq ? Math.max(0, Math.min(1, (px * dx + py * dy) / lengthSq)) : 0
          const distance = Math.hypot(px - along * dx, py - along * dy)
          if (distance >= radius + halfFeather) continue
          const t = Math.min(1, (radius + halfFeather - distance) / (2 * halfFeather))
          const coverage = Math.round(softStroke.pigment[3] * t * t * (3 - 2 * t))
          const i = y * width + x
          // Union the swept tip so closely spaced events and turns stay equally soft.
          softStroke.mask[i] = Math.max(softStroke.mask[i], coverage)
        }
      }
    }
    const pixels = readStroke(left, top, right - left, bottom - top)
    show(pixels, strokeGains ?? previousGains, left, top)
  }

  const releasePointer = () => {
    const pointer = activePointer
    activePointer = null
    if (pointer !== null && canvas.hasPointerCapture(pointer)) {
      canvas.releasePointerCapture(pointer)
    }
  }

  const startStroke = (event: PointerEvent) => {
    if (activePointer !== null || !event.isPrimary || event.button !== 0) return
    activePointer = event.pointerId
    previous = pointFromEvent(event)
    inkContext.clearRect(0, 0, width, height)
    inkContext.strokeStyle = inkContext.fillStyle = context.fillStyle
    inkContext.lineWidth = context.lineWidth

    // Keep receiving events when the pointer leaves the canvas.
    canvas.setPointerCapture(event.pointerId)
    if (hardness < 1 || mode === 'relight') {
      inkContext.fillRect(0, 0, 1, 1)
      const pigment = inkContext.getImageData(0, 0, 1, 1).data
      if (mode === 'relight') pigment[3] = 255
      softStroke = { hardness, pigment, mask: new Uint8Array(width * height) }
    }
    drawSegment(previous, true)
  }

  const moveStroke = (event: PointerEvent) => {
    if (event.pointerId !== activePointer) return
    const point = pointFromEvent(event)
    drawSegment(point)
    previous = point
  }

  const strokeLayer = (): DrawingLayer => {
    // Relight already updated its gain mask as each segment was previewed.
    const strokes = mode === 'relight' ? previousPixels! : readStroke()
    return { strokes, gains: strokeGains ?? previousGains }
  }
  const commitStroke = () => {
    releasePointer()
    const next = strokeLayer()
    softStroke = undefined
    strokeGains = undefined
    publish(next)
  }
  const finishStroke = (event: PointerEvent) => {
    if (event.pointerId !== activePointer) return
    if (event.type === 'pointerup') moveStroke(event)
    commitStroke()
  }

  const clear = () => {
    releasePointer()
    softStroke = undefined
    strokeGains = undefined
    const hadPaint = surface?.hasPaint()
    surface?.clear()
    publish({ strokes: context.createImageData(width, height) }, !surface, hadPaint)
  }

  const undo = () => {
    if (activePointer !== null) return
    if (surface) {
      if (!surface.canUndo()) return
      const hadPaint = surface.hasPaint()
      surface.undo()
      publish(surface.image(), false, hadPaint !== surface.hasPaint())
      return
    }
    const snapshot = history.pop()
    if (!snapshot) return
    publish(snapshot, false)
  }

  const options = { signal: events.signal }
  canvas.addEventListener('pointerdown', startStroke, options)
  canvas.addEventListener('pointermove', moveStroke, options)
  canvas.addEventListener('pointerup', finishStroke, options)
  canvas.addEventListener('pointercancel', finishStroke, options)
  canvas.addEventListener('lostpointercapture', finishStroke, options)
  if (surface && surfaceArtwork?.clearOnOpen) clear()
  else if (surface) publish(surface.image(), false)
  else if (saved) {
    history.push(...saved.history.map((strokes, i) => ({ strokes, gains: saved.historyGains?.[i] })))
    publish(saved, false)
  } else clear()

  const setMode = (next: typeof mode) => {
    if (activePointer !== null && mode !== next) commitStroke()
    mode = next
    context.globalCompositeOperation = next === 'recolor' ? 'source-atop' : 'source-over'
  }

  return {
    clear,
    finishStroke() { if (activePointer !== null) commitStroke() },
    snapshot(): DrawingSnapshot {
      // A device can be lost with the pen still down. Include the unfinished
      // stroke and let Undo return to the last committed target.
      const committed = { strokes: previousPixels!, gains: previousGains }
      let layers = surface?.historyImages() ?? history, latest: DrawingLayer = committed
      if (activePointer !== null) {
        const next = strokeLayer()
        if (next.gains !== previousGains || next.strokes.data.some((v, i) => v !== committed.strokes.data[i])) {
          latest = { ...next, gains: next.gains?.slice() }
          layers = [...layers, committed].slice(-historyLimit)
        }
      }
      return { ...latest, history: layers.map(layer => layer.strokes),
        historyGains: layers.map(layer => layer.gains) }
    },
    setColor(color: string) {
      if (activePointer !== null && color !== context.fillStyle) commitStroke()
      context.strokeStyle = context.fillStyle = color
    },
    setRecolor(enabled: boolean) {
      if (enabled || mode === 'recolor') setMode(enabled ? 'recolor' : 'paint')
    },
    setRelight(enabled: boolean) {
      if (enabled || mode === 'relight') setMode(enabled ? 'relight' : 'paint')
    },
    setExposure(ev: number) {
      if (!Number.isFinite(ev)) return
      const next = Math.max(-4, Math.min(2, ev))
      if (activePointer !== null && mode === 'relight' && exposure !== next) commitStroke()
      exposure = next
    },
    undo,
    // Brush diameter as a fraction of the shorter side.
    setBrush(fraction: number) {
      if (fraction > 0) inkContext.lineWidth = context.lineWidth = Math.min(width, height) * fraction
    },
    setHardness(fraction: number) {
      if (Number.isFinite(fraction)) hardness = Math.max(0, Math.min(1, fraction))
    },
    destroy() {
      events.abort()
      releasePointer()
    },
  }
}
