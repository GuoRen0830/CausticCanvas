import assert from 'node:assert/strict'
import { test } from 'node:test'
import { vec4 } from 'wgpu-matrix'
import { createFrameLoop } from '../src/frame-loop.ts'
import { createFreeCamera } from '../src/rendering/free-camera.ts'
import { roomViewport } from '../src/rendering/room-viewport.ts'
import { createSimulation } from '../src/simulation.ts'
import { getExportSize } from '../src/ui/image-export.ts'

test('preview reuses the training beams and export evaluates the current lens without taking a step', () => {
  const heights = { value: 0 }
  let steps = 0, extraEvaluations = 0
  const simulation = createSimulation({ lens: { heightBuffer: heights }, optics: {}, receiver: {} }, {
    encode(_encoder, { lens }) {
      extraEvaluations++
      return { sampledHeight: lens.heightBuffer.value }
    },
  }, {
    encodeStep(_encoder, { lens }) {
      const preview = { sampledHeight: lens.heightBuffer.value }
      lens.heightBuffer.value++
      steps++
      return { preview, lens, done: false }
    },
  })
  const original = simulation.encode({}, 3)
  assert.equal(original.result.sampledHeight, 2)
  assert.deepEqual([heights.value, steps, extraEvaluations], [3, 3, 0])

  const frozen = simulation.encode({})
  assert.equal(frozen.result.sampledHeight, heights.value)
  assert.deepEqual([heights.value, steps, extraEvaluations], [3, 3, 1])
})

test('coarse updates in separate submissions only trace the fine lens for presentation', () => {
  const state = { lens: { iteration: 0 }, optics: {}, receiver: {} }
  const traces = []
  const model = createSimulation(state, {
    encode(_encoder, { lens }) { traces.push(lens.iteration); return { iteration: lens.iteration } },
  }, {
    encodeStep(_encoder, { lens }) {
      return { lens: { iteration: lens.iteration + 1 }, done: lens.iteration === 2 }
    },
  })
  assert.equal(model.train({}, 1).preview, undefined)
  assert.equal(model.train({}, 1).preview, undefined)
  assert.equal(model.train({}, 1).done, true)
  assert.deepEqual(traces, [])
  assert.equal(model.encode({}).result.iteration, 3)
  assert.deepEqual(traces, [3])
})

const room = { target: [0, 0, 0], size: [2, 0.32, 1.2], lampTop: { y: 0.8, width: 0.2, depth: 0.2 } }

function cameraFixture(t) {
  const document = new EventTarget()
  const canvas = Object.assign(new EventTarget(), {
    ownerDocument: document, clientWidth: 1024, clientHeight: 844,
    classList: { add() {}, remove() {} },
    setPointerCapture() {}, hasPointerCapture() { return false },
    focus() { document.activeElement = canvas },
    blur() { document.activeElement = undefined; canvas.dispatchEvent(new Event('blur')) },
  })
  const frames = new Map()
  let clock = 0, next = 0
  t.mock.method(performance, 'now', () => clock)
  globalThis.window = new EventTarget()
  globalThis.requestAnimationFrame = fn => { frames.set(++next, fn); return next }
  globalThis.cancelAnimationFrame = id => frames.delete(id)
  const camera = createFreeCamera(canvas, room, () => {})
  t.after(() => {
    camera.destroy()
    delete globalThis.window
    delete globalThis.requestAnimationFrame
    delete globalThis.cancelAnimationFrame
  })
  const fire = (type, fields) => canvas.dispatchEvent(Object.assign(new Event(type, { cancelable: true }), fields))
  const key = (type, code, shiftKey = false) => fire(type, { code, shiftKey })
  function tick(milliseconds = 20) {
    clock += milliseconds
    const callbacks = [...frames.values()]
    frames.clear()
    callbacks.forEach(fn => fn(clock))
  }
  function drag(dx, dy, button = 0) {
    const pointer = { pointerType: 'mouse', pointerId: 1, isPrimary: true, button, buttons: button === 2 ? 2 : 1 }
    fire('pointerdown', { ...pointer, clientX: 60, clientY: 50 })
    fire('pointermove', { ...pointer, clientX: 60 + dx, clientY: 50 + dy })
    fire('pointerup', { ...pointer, buttons: 0, clientX: 60 + dx, clientY: 50 + dy })
  }
  return { camera, canvas, key, tick, drag, frames, fire }
}

test('free look rotates about the eye, while walking, panning and rising translate it', t => {
  const { camera, canvas, key, tick, drag, frames } = cameraFixture(t)
  camera.update(1.2)
  const initial = camera.currentPose()
  assert.equal(camera.savedPose(), undefined)
  drag(100, -35)
  const looked = camera.currentPose()
  assert.deepEqual(looked.position, initial.position)
  assert.ok(looked.yaw > initial.yaw && looked.pitch > initial.pitch)
  drag(-40, 20, 2)
  const panned = camera.currentPose()
  assert.notDeepEqual(panned.position, looked.position)
  assert.deepEqual([panned.yaw, panned.pitch], [looked.yaw, looked.pitch])

  key('keydown', 'KeyW')
  tick()
  key('keyup', 'KeyW')
  const forward = camera.currentPose()
  const travel = forward.position.map((v, i) => v - panned.position[i])
  const length = Math.hypot(...travel)
  const direction = [Math.sin(looked.yaw) * Math.cos(looked.pitch), Math.sin(looked.pitch),
    -Math.cos(looked.yaw) * Math.cos(looked.pitch)]
  assert.ok(length > 0 && travel.every((v, i) => Math.abs(v / length - direction[i]) < 1e-8))
  assert.deepEqual([forward.yaw, forward.pitch], [looked.yaw, looked.pitch])

  key('keydown', 'KeyE', true)
  tick()
  const risen = camera.currentPose()
  assert.equal(risen.position[0], forward.position[0])
  assert.equal(risen.position[2], forward.position[2])
  assert.ok(risen.position[1] - forward.position[1] > length)
  window.dispatchEvent(new Event('blur'))
  tick()
  assert.equal(frames.size, 0)
  assert.deepEqual(camera.currentPose(), risen)
  key('keydown', 'KeyA')
  canvas.blur()
  tick()
  assert.equal(frames.size, 0)
  assert.deepEqual(camera.currentPose(), risen)
  canvas.dispatchEvent(new Event('dblclick'))
  assert.deepEqual(camera.currentPose(), initial)
  assert.equal(camera.savedPose(), undefined)
})

test('two touch contacts move forward and pan, then one contact resumes looking in place', t => {
  const { camera, fire } = cameraFixture(t)
  camera.update(1.2)
  const initial = camera.currentPose()
  const touch = (type, pointerId, clientX, clientY) => fire(type, {
    pointerType: 'touch', pointerId, clientX, clientY, button: 0, buttons: type === 'pointerup' ? 0 : 1,
  })
  touch('pointerdown', 1, 50, 50)
  touch('pointerdown', 2, 150, 50)
  touch('pointermove', 1, 25, 50)
  touch('pointermove', 2, 175, 50)
  const pinched = camera.currentPose()
  assert.ok(Math.hypot(...pinched.position) < Math.hypot(...initial.position), 'Spread should fly towards the scene')
  assert.deepEqual([pinched.yaw, pinched.pitch], [initial.yaw, initial.pitch])
  touch('pointermove', 1, 60, 70)
  touch('pointermove', 2, 210, 70)
  const panned = camera.currentPose()
  assert.notDeepEqual(panned.position, pinched.position)
  assert.deepEqual([panned.yaw, panned.pitch], [initial.yaw, initial.pitch])
  touch('pointerup', 2, 210, 70)
  touch('pointermove', 1, 71, 70)
  const looked = camera.currentPose()
  assert.deepEqual(looked.position, panned.position)
  assert.ok(looked.yaw > panned.yaw)
})

test('export frames the Room area on desktop and mobile and retains the translated Room camera', t => {
  const layouts = [
    [[1440, 900, 378, 74, 61], { left: 378, top: 61, width: 1062, height: 839 }],
    [[390, 844, 390, 523, 60], { left: 0, top: 60, width: 390, height: 463 }],
  ]
  const { camera, canvas, drag, key, tick } = cameraFixture(t)
  const initial = camera.update(1.2).slice()
  drag(88, 30)
  key('keydown', 'KeyD')
  tick()
  key('keyup', 'KeyD')
  assert.notDeepEqual(camera.update(1.2), initial)
  const landmark = [0.6, 0.1, 0.4, 1]
  function point(aspect, framing) {
    const clip = vec4.transformMat4(landmark, camera.update(aspect, framing))
    return [0.5 + 0.5 * clip[0] / clip[3], 0.5 - 0.5 * clip[1] / clip[3]]
  }
  for (const [params, expected] of layouts) {
    camera.frame(room)
    const area = roomViewport(...params)
    assert.deepEqual(area, expected)
    const aspect = area.width / area.height
    const preview = point(aspect, room)
    const saved = camera.currentPose()
    const debug = { target: [1,2,3], size: [8,9,10] }
    camera.frame(debug)
    camera.update(aspect)
    drag(-40, 30)
    assert.deepEqual(point(aspect, room), preview)
    for (const edge of [1024, 2048, 4096]) {
      const { width, height } = getExportSize(aspect, edge)
      assert.equal(Math.max(width, height), edge)
      const image = point(width / height, room)
      assert.ok(Math.abs(image[0] - preview[0]) * width < 0.5)
      assert.ok(Math.abs(image[1] - preview[1]) * height < 0.5)
    }
    camera.frame(room)
    assert.deepEqual(camera.currentPose(), saved)
    canvas.dispatchEvent(new Event('dblclick'))
    assert.notDeepEqual(camera.currentPose(), saved)
    camera.restorePose(saved, room)
    saved.position[0]++
    assert.deepEqual(point(aspect, room), preview)
  }
})

test('export pause preserves queued changes and training across cancel, completion and disposal', async t => {
  const frames = new Map()
  let sequence = 0
  globalThis.requestAnimationFrame = callback => { frames.set(++sequence, callback); return sequence }
  globalThis.cancelAnimationFrame = id => frames.delete(id)
  t.after(() => { delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame })
  let gpuComplete
  const device = { queue: { submit() {}, onSubmittedWorkDone: () => new Promise(done => { gpuComplete = done }) } }
  const steps = []
  const loop = createFrameLoop(device, count => { steps.push(count); return {} }, {
    maxStepsPerFrame: 3, onError: assert.fail,
  })
  const tick = () => {
    assert.equal(frames.size, 1)
    const [[id, callback]] = frames
    frames.delete(id)
    callback()
  }
  loop.setRunning(true)
  loop.setPaused(true)
  assert.equal(frames.size, 0)
  loop.requestFrame()
  loop.requestFrame()
  assert.equal(frames.size, 0)
  loop.setPaused(false)
  tick()
  assert.deepEqual(steps, [3])

  // A submitted training batch can finish while an export is active.
  loop.setPaused(true)
  gpuComplete()
  await Promise.resolve()
  assert.equal(frames.size, 0)
  loop.setPaused(false)
  tick()
  assert.deepEqual(steps, [3, 3])

  // Cancel while another batch is in flight; its fence must wake exactly
  // one repainted frame, retaining any edit to the running flag.
  loop.setPaused(true)
  loop.setRunning(false)
  loop.requestFrame()
  loop.setPaused(false)
  assert.equal(frames.size, 0)
  gpuComplete()
  await Promise.resolve()
  tick()
  assert.deepEqual(steps, [3, 3, 0])
  loop.setPaused(true)
  loop.destroy()
  gpuComplete()
  await Promise.resolve()
  loop.setPaused(false)
  loop.requestFrame()
  assert.equal(frames.size, 0)
})

test('dense training, display preparation and presentation finish in separate GPU submissions', async t => {
  let callback, complete
  globalThis.requestAnimationFrame = fn => { assert.equal(callback, undefined); callback = fn; return 1 }
  globalThis.cancelAnimationFrame = () => { callback = undefined }
  t.after(() => { delete globalThis.requestAnimationFrame; delete globalThis.cancelAnimationFrame })
  const submitted = []
  const device = { queue: {
    submit: ([command]) => submitted.push(command),
    onSubmittedWorkDone: () => new Promise(resolve => { complete = resolve }),
  } }
  const loop = createFrameLoop(device, steps => { assert.equal(steps, 0); return 'draw' }, {
    maxStepsPerFrame: 3, onError: assert.fail,
    training: { step: () => 'step', prepareDisplay: () => 'prepare' },
  })
  async function tick() {
    assert.ok(callback)
    const fn = callback
    callback = undefined
    fn()
    assert.equal(callback, undefined, 'Do not enqueue the next stage before the queue fence resolves')
    complete()
    await Promise.resolve()
  }
  loop.setRunning(true)
  for (let i = 0; i < 5; i++) await tick()
  assert.deepEqual(submitted, ['step','step','step','prepare','draw'])
  await tick()
  loop.requestFrame() // orbit or paint while a batch of steps is underway
  await tick()
  loop.setPaused(true) // export here, between preparation and presentation
  assert.equal(callback, undefined)
  loop.setRunning(false)
  loop.setPaused(false)
  await tick()
  assert.deepEqual(submitted.slice(5), ['step','prepare','draw'])
  assert.equal(callback, undefined)
  loop.destroy()
})
