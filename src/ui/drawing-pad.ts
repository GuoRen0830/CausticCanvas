import type { DesignView } from '../optics/design-view'
import type { TargetImage } from '../contracts'

const sRGBToLinear = Float32Array.from({ length: 256 }, (_, byte) => {
  const v = byte / 255
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
})

export interface DrawingSnapshot {
  strokes: ImageData
  history: ImageData[]
}

export function createDrawingPad(
  canvas: HTMLCanvasElement,
  size: Pick<TargetImage, 'width' | 'height'>,
  onChange: (target: TargetImage) => void,
  view?: DesignView,
  onHistory?: (canUndo: boolean) => void,
  saved?: DrawingSnapshot,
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
  const brushContexts = [context, inkContext]

  let version = 0, colorVersion = 0
  let previousPixels: ImageData | undefined
  let values = new Float32Array(width * height)
  // Committed RGBA snapshots preserve both the coverage and color across undo.
  const history: ImageData[] = []
  const historyLimit = 30
  let activePointer: number | null = null
  let previous = { x: 0, y: 0 }
  let hardness = 1
  let softStroke: { hardness: number; mask: Uint8Array; pigment: Uint8ClampedArray } | undefined
  const events = new AbortController()

  const readStroke = (left = 0, top = 0, w = width, h = height) => {
    const strokes = softStroke ? context.createImageData(w, h) : inkContext.getImageData(left, top, w, h)
    const pixels = strokes.data
    const old = previousPixels!.data
    const recolor = context.globalCompositeOperation === 'source-atop'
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
      const alpha = recolor ? prior : coverage + (1 - coverage) * prior
      const weight = recolor ? coverage : coverage / alpha
      for (let c = 0; c < 3; c++) {
        const pigment = rgb?.[c] ?? pixels[p + c]
        const priorColor = old[4 * i + c]
        pixels[p + c] = alpha ? Math.round(priorColor + weight * (pigment - priorColor)) : 0
      }
      pixels[p + 3] = Math.round(255 * alpha)
    }
    return strokes
  }

  const publish = (strokes: ImageData, remember = true) => {
    const pixels = strokes.data
    const old = previousPixels?.data
    let shapeChanged = false, colorChanged = false, usesColor = false

    for (let i = 0; i < values.length; i++) {
      const p = 4 * i
      const alpha = pixels[p + 3], oldAlpha = old?.[p + 3] ?? 0
      if (alpha !== oldAlpha) shapeChanged = true
      if (!alpha && !oldAlpha) continue
      for (let c = 0; c < 3; c++) {
        const channel = alpha ? pixels[p + c] : 255
        if (channel !== 255) usesColor = true
        if (channel !== (oldAlpha ? old![p + c] : 255)) colorChanged = true
      }
    }

    context.putImageData(strokes, 0, 0)
    if (previousPixels && !shapeChanged && !colorChanged) return
    if (remember && previousPixels) {
      history.push(previousPixels)
      if (history.length > historyLimit) history.shift()
    }
    previousPixels = strokes
    onHistory?.(history.length > 0)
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
    onChange({ width, height, version, colorVersion, values, colors })
  }

  const pointFromEvent = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    }
  }

  const drawSoftSegment = (point: { x: number; y: number }, stroke: NonNullable<typeof softStroke>) => {
    const radius = context.lineWidth / 2
    // Size is the diameter at half coverage. Widen the transition equally
    // inside and outside that contour, starting with one texel of antialiasing.
    const halfFeather = 0.5 + (1 - stroke.hardness) * Math.max(0, radius - 0.5) * 0.65
    const outer = radius + halfFeather
    const left = Math.max(0, Math.floor(Math.min(previous.x, point.x) - outer))
    const top = Math.max(0, Math.floor(Math.min(previous.y, point.y) - outer))
    const right = Math.min(width, Math.ceil(Math.max(previous.x, point.x) + outer))
    const bottom = Math.min(height, Math.ceil(Math.max(previous.y, point.y) + outer))
    if (right <= left || bottom <= top) return

    const dx = point.x - previous.x, dy = point.y - previous.y
    const lengthSq = dx * dx + dy * dy
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const px = x + 0.5 - previous.x, py = y + 0.5 - previous.y
        const along = lengthSq ? Math.max(0, Math.min(1, (px * dx + py * dy) / lengthSq)) : 0
        const distance = Math.hypot(px - along * dx, py - along * dy)
        if (distance >= outer) continue
        const t = Math.min(1, (outer - distance) / (2 * halfFeather))
        const coverage = Math.round(stroke.pigment[3] * t * t * (3 - 2 * t))
        const i = y * width + x
        // Union the swept tip so closely spaced events and turns stay equally soft.
        stroke.mask[i] = Math.max(stroke.mask[i], coverage)
      }
    }
    context.putImageData(readStroke(left, top, right - left, bottom - top), left, top)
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
    if (hardness < 1) {
      inkContext.fillRect(0, 0, 1, 1)
      const pigment = inkContext.getImageData(0, 0, 1, 1).data
      softStroke = { hardness, pigment, mask: new Uint8Array(width * height) }
      drawSoftSegment(previous, softStroke)
      return
    }
    for (const brush of brushContexts) {
      brush.beginPath()
      brush.arc(previous.x, previous.y, brush.lineWidth / 2, 0, Math.PI * 2)
      brush.fill()
    }
  }

  const moveStroke = (event: PointerEvent) => {
    if (event.pointerId !== activePointer) return
    const point = pointFromEvent(event)
    if (softStroke) {
      drawSoftSegment(point, softStroke)
    } else {
      for (const brush of brushContexts) {
        brush.beginPath()
        brush.moveTo(previous.x, previous.y)
        brush.lineTo(point.x, point.y)
        brush.stroke()
      }
    }
    previous = point
  }

  const commitStroke = () => {
    releasePointer()
    const strokes = readStroke()
    softStroke = undefined
    publish(strokes)
  }
  const finishStroke = (event: PointerEvent) => {
    if (event.pointerId !== activePointer) return
    if (event.type === 'pointerup') moveStroke(event)
    commitStroke()
  }

  const clear = () => {
    releasePointer()
    softStroke = undefined
    publish(context.createImageData(width, height))
  }

  const undo = () => {
    if (activePointer !== null) return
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
  if (saved) {
    history.push(...saved.history)
    publish(saved.strokes, false)
  } else clear()

  return {
    clear,
    snapshot(): DrawingSnapshot {
      // A device can be lost with the pen still down. Include the unfinished
      // stroke and let Undo return to the last committed target.
      if (activePointer !== null) {
        const strokes = readStroke()
        if (strokes.data.some((value, i) => value !== previousPixels!.data[i])) {
          return { strokes, history: [...history, previousPixels!].slice(-historyLimit) }
        }
      }
      return { strokes: previousPixels!, history: history.slice() }
    },
    setColor(color: string) {
      if (activePointer !== null && color !== context.fillStyle) commitStroke()
      context.strokeStyle = context.fillStyle = color
    },
    setRecolor(enabled: boolean) {
      if (activePointer !== null && enabled !== (context.globalCompositeOperation === 'source-atop')) commitStroke()
      context.globalCompositeOperation = enabled ? 'source-atop' : 'source-over'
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
