import type { Mat4 } from 'wgpu-matrix'
import { focusClipW } from '../rendering/focus-pick'

type Point = [number, number, number]
export interface CameraFocusState { point?: Point; aperture: number }

export function createCameraFocus(canvas: HTMLCanvasElement, options: {
  signal: AbortSignal
  pick: (pointer?: PointerEvent) => { point: Point; u: number; v: number } | undefined
  requestFrame: () => void
}) {
  const button = document.querySelector<HTMLButtonElement>('#pick-focus')!
  const aperture = document.querySelector<HTMLInputElement>('#focus-aperture')!
  const marker = document.querySelector<HTMLElement>('#focus-marker')!
  const events = { signal: options.signal }
  let point: Point | undefined
  let picking = false, markerTimer: number | undefined

  function hideMarker() {
    window.clearTimeout(markerTimer)
    marker.hidden = true
  }
  function setPicking(value: boolean) {
    picking = value
    button.setAttribute('aria-pressed', String(value))
    canvas.classList.toggle('is-picking-focus', value)
    if (value) canvas.focus({ preventScroll: true })
  }
  function updateAperture() {
    const label = aperture.value + '%'
    aperture.setAttribute('aria-valuetext', label)
    aperture.title = label
    options.requestFrame()
  }
  function pick(pointer?: PointerEvent) {
    const hit = options.pick(pointer)
    if (!hit) return
    point = hit.point
    if (aperture.valueAsNumber === 0) aperture.value = '50'
    setPicking(false)
    updateAperture()
    hideMarker()
    marker.style.left = (100 * hit.u) + '%'
    marker.style.top = (100 * hit.v) + '%'
    marker.hidden = false
    markerTimer = window.setTimeout(hideMarker, 700)
  }
  button.addEventListener('click', () => setPicking(!picking), events)
  canvas.addEventListener('pointerdown', event => {
    if (!picking || !event.isPrimary || event.button !== 0) return
    event.preventDefault()
    event.stopImmediatePropagation()
    pick(event)
  }, { ...events, capture: true })
  canvas.addEventListener('keydown', event => {
    if (!picking || (event.key !== 'Escape' && event.key !== 'Enter' && event.key !== ' ')) return
    event.preventDefault()
    if (event.key === 'Escape') { setPicking(false); button.focus() }
    else pick()
  }, events)
  // Camera navigation blurs the canvas on pointerdown, before the clicked control
  // receives focus. Use that control as the destination when deciding to cancel.
  function cancelOutside(event: Event) {
    if (picking && event.target !== canvas && !event.composedPath().includes(button)) setPicking(false)
  }
  canvas.ownerDocument.addEventListener('pointerdown', cancelOutside, { ...events, capture: true })
  canvas.ownerDocument.addEventListener('focusin', cancelOutside, events)
  window.addEventListener('blur', () => setPicking(false), events)
  aperture.addEventListener('input', () => {
    if (!point && aperture.valueAsNumber > 0) point = options.pick()?.point
    updateAperture()
  }, events)
  options.signal.addEventListener('abort', () => { hideMarker(); setPicking(false) }, { once: true })
  return {
    cancel() { hideMarker(); setPicking(false) },
    snapshot(): CameraFocusState { return { point, aperture: aperture.valueAsNumber } },
    restore(state?: CameraFocusState) {
      hideMarker()
      setPicking(false)
      point = state?.point
      aperture.value = String(state?.aperture ?? 0)
      updateAperture()
    },
    settings(vp: Mat4, fallback: Point) {
      const strength = aperture.valueAsNumber / 100
      if (!strength) return
      const focusDistance = focusClipW(vp, point ?? fallback)
      if (focusDistance > 0) return { focusDistance, strength }
    },
  }
}
