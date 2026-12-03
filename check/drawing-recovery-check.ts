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
      && first.values.every((_, i) => (first.gains?.[i] ?? 1) === (second.gains?.[i] ?? 1))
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
    const mixed = target!
    for (let i = 0; i < mixed.values.length; i++) {
      if (amber.values[i] > 0 && ![0, 1, 2].every(c => mixed.colors![3*i+c] === amber.colors![3*i+c])) {
        throw new Error('Drawing blue elsewhere changed the existing amber pigment.')
      }
    }
    const blueCenter = 23 * size.width + 22
    for (let i = 0; i < mixed.values.length; i++) {
      if (mixed.values[i] > 0 && !amber.values[i] && ![0, 1, 2].every(c =>
          mixed.colors![3*i+c] === mixed.colors![3*blueCenter+c])) {
        throw new Error('A second brush color lost its pigment at the antialiased edge.')
      }
    }
    pad.setColor('#32dc85')
    pad.setRecolor(true)
    pad.setBrush(0.28)
    pad.setHardness(0.4)
    stroke('pointerdown', 7, 10)
    stroke('pointerup', 10, 13)
    if (mixed.version !== target!.version || mixed.values.some((v, i) => target!.values[i] !== v) || matches(mixed, target!)) {
      throw new Error('Recolor must change the pigment while preserving the exact coverage.')
    }
    restore()
    pad.undo()
    if (!matches(mixed, target!)) throw new Error('Undo changed the restored multicolor target.')
    pad.setRecolor(true)
    stroke('pointerdown', 30, 2)
    restore()
    if (!matches(mixed, target!)) throw new Error('An interrupted recolor on blank space changed the drawing.')
    pad.undo()
    if (!canUndo || !matches(amber, target!)) throw new Error('Undo lost the previous color or coverage.')
    pad.undo()
    if (canUndo || target!.values.some(v => v !== 0)) throw new Error('Undo did not restore the empty canvas.')
    report('PASS multicolor edge pigments, recolor coverage, unfinished strokes, recovery and Undo')

    pad.setBrush(12 / size.height)
    const profiles = [1, 0.5, 0].map(hardness => {
      pad.clear()
      pad.setHardness(hardness)
      stroke('pointerdown', 8.5, 16.5)
      stroke('pointerup', 23.5, 16.5)
      return target!
    })
    const [hard, middle, soft] = profiles
    const alphaAt = (image: TargetImage, dy: number) => image.values[(16 + dy) * size.width + 16]
    // A 12-texel stroke should cross half coverage six texels either side of its center.
    for (const image of profiles) {
      if ([-6, 6].some(dy => Math.abs(alphaAt(image, dy) - 0.5) > 0.03)) {
        throw new Error('Changing hardness shifted the half-coverage brush diameter.')
      }
    }
    if (!(alphaAt(hard, 5) > alphaAt(middle, 5) && alphaAt(middle, 5) > alphaAt(soft, 5)
        && alphaAt(hard, 7) < alphaAt(middle, 7) && alphaAt(middle, 7) < alphaAt(soft, 7))) {
      throw new Error('A softer brush must feather both sides of the nominal edge.')
    }
    pad.clear()
    stroke('pointerdown', 8.5, 16.5)
    for (let x = 9.5; x <= 23.5; x++) stroke('pointermove', x, 16.5)
    restore()
    if (!matches(soft, target!)) throw new Error('More pointer samples or recovery changed the soft stroke.')
    report('PASS brush hardness profiles and soft stroke sampling')

    pad.clear()
    pad.setColor('#ffaf24')
    pad.setHardness(1)
    pad.setBrush(18 / size.height)
    stroke('pointerdown', 4.5, 16.5)
    stroke('pointerup', 28.5, 16.5)
    const original = target!
    const gain = (t: TargetImage, x: number, y: number) => t.gains?.[y * size.width + x] ?? 1
    pad.setRelight(true)
    pad.setExposure(-3.2)
    pad.setHardness(0)
    pad.setBrush(10 / size.height)
    stroke('pointerdown', 8.5, 16.5)
    stroke('pointermove', 12.5, 16.5)
    stroke('pointermove', 8.5, 16.5)
    stroke('pointerup', 12.5, 16.5)
    const dim = target!
    if (dim.version !== original.version || dim.colorVersion === original.colorVersion ||
        dim.values.some((v, i) => v !== original.values[i]) ||
        !dim.colors?.every((v, i) => v === original.colors![i])) {
      throw new Error('Relighting must update color separately from pigment, coverage and the optimizer.')
    }
    const centerGain = gain(dim, 10, 16), edgeGain = gain(dim, 10, 21)
    if (Math.abs(centerGain - 2 ** -3.2) > 0.001 || !(centerGain < edgeGain && edgeGain < 1) ||
        gain(dim, 25, 16) !== 1 || gain(dim, 10, 1) !== 1) {
      throw new Error('The local exposure brush did not retain the selected gain, feather or its spatial mask.')
    }
    pad.setHardness(1)
    pad.setExposure(2)
    stroke('pointerdown', 10.5, 16.5)
    restore()
    const bright = target!
    if (gain(bright, 10, 16) !== 4 || gain(bright, 25, 16) !== 1) {
      throw new Error('Interrupted high-dynamic-range relighting was lost on recovery.')
    }
    pad.setRelight(true)
    pad.setExposure(0)
    pad.setBrush(10 / size.height)
    stroke('pointerdown', 10.5, 16.5)
    stroke('pointerup', 10.5, 16.5)
    if (gain(target!, 10, 16) !== 1) throw new Error('Zero EV must restore the original local brightness.')
    pad.undo()
    if (!matches(bright, target!)) throw new Error('Undo lost a gain above one.')
    pad.setRecolor(true)
    pad.setColor('#305ddc')
    stroke('pointerdown', 10.5, 16.5)
    stroke('pointerup', 10.5, 16.5)
    if (gain(target!, 10, 16) !== 4 || matches(bright, target!)) throw new Error('Recolor lost local exposure.')
    pad.undo()
    pad.clear()
    if (target!.gains?.some(v => v !== 1)) throw new Error('Clear retained a local exposure adjustment.')
    restore()
    pad.undo()
    if (!matches(bright, target!)) throw new Error('Undo after Clear and recovery lost the HDR drawing.')
    pad.undo()
    if (!matches(dim, target!)) throw new Error('Recovered HDR stroke history lost the previous local exposure.')
    pad.undo()
    if (!matches(original, target!)) throw new Error('Undo did not restore the original unexposed brush.')
    report('PASS local HDR exposure, isolated soft edges, neutral reset, recolor, Undo, Clear and interrupted recovery')
  } finally { pad.destroy() }
}
