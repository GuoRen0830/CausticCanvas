/** Camera-relative position on the upper hemisphere. Positive Y points away from the viewer. */
export type DirectionPoint = readonly [number, number]

const overhead: DirectionPoint = [0, 0]
const arrowSteps: Record<string, DirectionPoint> = {
  ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1],
}

function clampToDisc(x: number, y: number): DirectionPoint {
  const divisor = Math.max(1, Math.hypot(x, y))
  return [x / divisor, y / divisor]
}

export function createProjectorDirection(
  button: HTMLButtonElement,
  onPreview: (point: DirectionPoint | null) => void,
  onCommit: (point: DirectionPoint) => void,
  signal: AbortSignal,
) {
  const options = { signal }
  let applied = overhead
  let shown = overhead
  let pointer: number | null = null
  const keys = new Set<string>()

  function paint(point: DirectionPoint) {
    shown = point
    const [x, y] = point
    button.style.setProperty('--light-x', (50 + 45 * x) + '%')
    button.style.setProperty('--light-y', (50 - 45 * y) + '%')
    const tilt = Math.round(Math.asin(Math.min(1, Math.hypot(x, y))) * 180 / Math.PI)
    const directions = ['far', 'far right', 'right', 'near right', 'near', 'near left', 'left', 'far left']
    const direction = directions[(Math.round(Math.atan2(x, y) * 4 / Math.PI) + 8) % 8]
    button.setAttribute('aria-valuenow', String(tilt))
    button.setAttribute('aria-valuetext', tilt ? tilt + '° from overhead, ' + direction : 'Overhead')
  }

  function preview(point: DirectionPoint) {
    paint(point)
    onPreview(point)
  }

  function finish(commit: boolean) {
    if (pointer === null && !keys.size) return
    const captured = pointer
    pointer = null
    keys.clear()
    if (captured !== null && button.hasPointerCapture(captured)) button.releasePointerCapture(captured)
    const next = shown
    const changed = Math.hypot(next[0] - applied[0], next[1] - applied[1]) > 1e-6
    if (commit) applied = next
    else paint(applied)
    onPreview(null)
    if (commit && changed) onCommit(next)
  }

  function pointAt(event: PointerEvent): DirectionPoint {
    const rect = button.getBoundingClientRect()
    const rx = button.clientWidth * .45, ry = button.clientHeight * .45
    const x = (event.clientX - rect.left - button.clientLeft - button.clientWidth / 2) / rx
    const y = (rect.top + button.clientTop + button.clientHeight / 2 - event.clientY) / ry
    if (Math.hypot(x, y) <= .10) return overhead
    const point = clampToDisc(x, y)
    // A click on the displayed marker can land a fraction of a CSS pixel off its center.
    return Math.hypot((point[0] - applied[0]) * rx, (point[1] - applied[1]) * ry) <= 1 ? applied : point
  }

  button.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || pointer !== null || button.matches(':disabled')) return
    finish(false)
    pointer = event.pointerId
    button.setPointerCapture(pointer)
    button.focus({ preventScroll: true })
    preview(pointAt(event))
    event.preventDefault()
  }, options)
  button.addEventListener('pointermove', event => {
    if (event.pointerId === pointer) preview(pointAt(event))
  }, options)
  button.addEventListener('pointerup', event => {
    if (event.pointerId !== pointer) return
    paint(pointAt(event))
    finish(true)
  }, options)
  function cancelPointer(event: PointerEvent) {
    if (event.pointerId === pointer) finish(false)
  }
  button.addEventListener('pointercancel', cancelPointer, options)
  button.addEventListener('lostpointercapture', cancelPointer, options)

  button.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      finish(false)
      return
    }
    const step = arrowSteps[event.key]
    if ((!step && event.key !== 'Home') || pointer !== null || event.metaKey || event.ctrlKey || event.altKey) return
    event.preventDefault()
    keys.add(event.key)
    const amount = event.shiftKey ? .025 : .1
    preview(step ? clampToDisc(shown[0] + step[0] * amount, shown[1] + step[1] * amount) : overhead)
  }, options)
  button.addEventListener('keyup', event => {
    if (!keys.has(event.key)) return
    if (keys.size === 1) finish(true)
    else keys.delete(event.key)
  }, options)
  const cancel = () => finish(false)
  button.addEventListener('blur', cancel, options)
  window.addEventListener('blur', cancel, options)
  signal.addEventListener('abort', cancel, { once: true })
  paint(applied)
  return {
    cancel,
    set(point: DirectionPoint) {
      if (pointer !== null || keys.size) return
      if (point[0] === applied[0] && point[1] === applied[1]) return
      applied = clampToDisc(...point)
      paint(applied)
    },
  }
}

/** A lightweight overlay during placement. The viewport-adjusted matrix maps into the full canvas. */
export function drawProjectorGuide(
  canvas: HTMLCanvasElement, vp: ArrayLike<number>, lamp: ArrayLike<number>, pivot: ArrayLike<number>,
) {
  canvas.hidden = false
  const width = canvas.clientWidth, height = canvas.clientHeight
  if (!width || !height) return
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const pixelsW = Math.round(width * dpr), pixelsH = Math.round(height * dpr)
  if (canvas.width !== pixelsW) canvas.width = pixelsW
  if (canvas.height !== pixelsH) canvas.height = pixelsH
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(pixelsW / width, 0, 0, pixelsH / height, 0, 0)
  ctx.clearRect(0, 0, width, height)
  const clip = (point: ArrayLike<number>) => [0, 1, 2, 3].map(row =>
    vp[row] * point[0] + vp[4 + row] * point[1] + vp[8 + row] * point[2] + vp[12 + row])
  const start = clip(lamp), end = clip(pivot)
  // Clip in homogeneous WebGPU coordinates before dividing by W, including when the lamp is behind the camera.
  const planes = ([x, y, z, w]: number[]) => [w + x, w - x, w + y, w - y, z, w - z]
  const startPlanes = planes(start), endPlanes = planes(end)
  let enter = 0, exit = 1
  for (let i = 0; i < startPlanes.length; i++) {
    const a = startPlanes[i], b = endPlanes[i]
    if (a < 0 && b < 0) return
    if (a < 0) enter = Math.max(enter, a / (a - b))
    if (b < 0) exit = Math.min(exit, a / (a - b))
  }
  if (enter > exit) return
  const screenAt = (t: number): [number, number] => {
    const lerp = (row: number) => start[row] + (end[row] - start[row]) * t
    const w = Math.max(1e-8, lerp(3))
    return [width * (.5 + .5 * lerp(0) / w), height * (.5 - .5 * lerp(1) / w)]
  }
  const [ax, ay] = screenAt(enter), [bx, by] = screenAt(exit)
  ctx.save()
  ctx.strokeStyle = '#ffedcb'
  ctx.lineWidth = 1.5
  ctx.shadowColor = '#312213'
  ctx.shadowBlur = 3
  ctx.setLineDash([5, 4])
  ctx.beginPath()
  ctx.moveTo(ax, ay)
  ctx.lineTo(bx, by)
  ctx.stroke()
  ctx.setLineDash([])
  if (enter === 0) {
    ctx.save()
    ctx.translate(ax, ay)
    ctx.rotate(Math.PI / 4)
    ctx.strokeRect(-4, -4, 8, 8)
    ctx.restore()
  }
  if (exit === 1) {
    ctx.beginPath()
    ctx.arc(bx, by, 4, 0, 2 * Math.PI)
    ctx.stroke()
  }
  ctx.restore()
}
