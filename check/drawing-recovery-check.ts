import type { TargetImage } from '../src/contracts'
import { createDrawingPad } from '../src/ui/drawing-pad'

export function checkDrawingRecovery(report: (line: string) => void) {
  const size = { width: 32, height: 32 }
  const canvas = document.createElement('canvas')
  canvas.getBoundingClientRect = () => new DOMRect(0, 0, size.width, size.height)
  canvas.setPointerCapture = () => {} // Synthetic PointerEvents have no active OS pointer.
  let target: TargetImage
  let canUndo = false
  const changed = (next: TargetImage) => { target = next }
  const historyChanged = (available: boolean) => { canUndo = available }
  let pad = createDrawingPad(canvas, size, changed, undefined, historyChanged)
  function stroke(type: string, x: number, y: number) {
    canvas.dispatchEvent(new PointerEvent(type, { pointerId: 1, isPrimary: true, button: 0, clientX: x, clientY: y }))
  }
  function restore() {
    const saved = pad.snapshot()
    pad.destroy()
    pad = createDrawingPad(canvas, size, changed, undefined, historyChanged, saved)
  }
  function matches(first: TargetImage, second: TargetImage) {
    return first.values.every((v, i) => v === second.values[i])
      && Boolean(first.colors) === Boolean(second.colors)
      && (!first.colors || first.colors.every((v, i) => v === second.colors![i]))
  }
  try {
    pad.setBrush(0.28)
    pad.setColor('#ffaf24')
    stroke('pointerdown', 6.2, 9.6)
    stroke('pointerup', 9.2, 12.3)
    const amber = target!
    const edge = amber.values.findIndex(v => v > 0 && v < 0.5)
    const center = amber.values.findIndex(v => v === 1)
    if (edge < 0 || center < 0 || !amber.colors || ![0, 1, 2].every(c =>
      amber.colors![3 * edge + c] === amber.colors![3 * center + c])) {
      throw new Error('The antialiased brush edge must retain the selected pigment.')
    }
    restore()
    if (!canUndo || !matches(amber, target!)) throw new Error('Restoring changed the brush target.')
    pad.setColor('#406dff')
    stroke('pointerdown', 22, 23)
    // Device loss can interrupt a stroke before pointerup commits it.
    restore()
    if (!canUndo || !target!.colors || target!.colors[3 * (23 * size.width + 22) + 2] !== 1 ||
        target!.values[23 * size.width + 22] === 0) throw new Error('The unfinished blue stroke was lost.')
    pad.undo()
    if (!canUndo || !matches(amber, target!)) throw new Error('Undo lost the previous color or coverage.')
    pad.undo()
    if (canUndo || target!.values.some(v => v !== 0)) throw new Error('Undo did not restore the empty canvas.')
    report('PASS drawing recovery preserves coverage, antialiased color, unfinished strokes and Undo')
  } finally { pad.destroy() }
}
