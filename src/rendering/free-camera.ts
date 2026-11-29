import { mat4 } from 'wgpu-matrix'

type Point = [number, number, number]

export interface CameraFraming {
  target: Point
  size: Point
  azimuth?: number
  elevation?: number
  lampTop?: { y: number; width: number; depth: number }
}

export interface CameraPose {
  position: Point
  yaw: number
  pitch: number
}

const standardElevation = Math.PI / 4
const standardAzimuth = Math.atan2(1.3, 1.8)
const verticalFov = Math.PI / 4
const pitchLimit = Math.PI / 2 - 0.001
const movementKeys = new Set(['KeyW', 'KeyS', 'KeyA', 'KeyD', 'KeyQ', 'KeyE'])

// Fit the subject and inlet separately. A single box as wide as the whole
// model at lamp height would make the camera back away into empty space.
function fitDistance(options: CameraFraming, aspect: number, verticalShift: number) {
  const { size, target, lampTop, elevation: initialElevation = standardElevation } = options
  const heading = options.azimuth ?? standardAzimuth
  const sin = Math.sin(heading), cos = Math.cos(heading)
  const up = Math.sin(initialElevation), horizontal = Math.cos(initialElevation)
  const tanY = Math.tan(verticalFov / 2)
  const edge = 1 / 1.12
  let distance = 0
  function include(x: number, y: number, z: number) {
    const along = x * sin + z * cos
    const depth = along * horizontal + y * up
    const projectedY = y * horizontal - along * up
    const halfX = Math.abs(x * cos - z * sin) / (aspect * edge)
    const halfY = Math.abs(projectedY) / (edge - Math.sign(projectedY) * verticalShift)
    distance = Math.max(distance, depth + Math.max(halfX, halfY) / tanY)
  }
  for (const x of [-size[0] / 2, size[0] / 2])
    for (const y of [-size[1] / 2, size[1] / 2])
      for (const z of [-size[2] / 2, size[2] / 2]) include(x, y, z)
  if (lampTop) {
    for (const x of [-lampTop.width / 2, lampTop.width / 2])
      for (const z of [-lampTop.depth / 2, lampTop.depth / 2]) include(x, lampTop.y - target[1], z)
  }
  return distance
}

function homePose(options: CameraFraming, aspect: number): CameraPose {
  const heading = options.azimuth ?? standardAzimuth
  const elevation = options.elevation ?? standardElevation
  const distance = fitDistance(options, aspect, options.lampTop ? -0.14 : 0)
  const horizontal = Math.cos(elevation) * distance
  const [x, y, z] = options.target
  return {
    position: [x + horizontal * Math.sin(heading), y + distance * Math.sin(elevation), z + horizontal * Math.cos(heading)],
    yaw: -heading, pitch: -elevation,
  }
}

function span(options: CameraFraming) {
  return Math.max(...options.size, (options.lampTop?.y ?? options.target[1]) - options.target[1], 1e-6)
}

function copyPose(pose: CameraPose): CameraPose {
  return { ...pose, position: [...pose.position] }
}

// Camera-local translation, with an additional world-up axis for rising or descending.
function translate(pose: CameraPose, right: number, up: number, forward: number, worldUp = 0) {
  const sin = Math.sin(pose.yaw), cos = Math.cos(pose.yaw)
  const rise = Math.sin(pose.pitch), level = Math.cos(pose.pitch)
  const horizontal = forward * level - up * rise
  pose.position[0] += right * cos + horizontal * sin
  pose.position[1] += worldUp + up * level + forward * rise
  pose.position[2] += right * sin - horizontal * cos
}

export function createFreeCamera(
  canvas: HTMLCanvasElement,
  initial: CameraFraming,
  onChange: () => void,
) {
  let framing = initial
  const poses = new WeakMap<CameraFraming, CameraPose>()
  const aspects = new WeakMap<CameraFraming, number>()
  const pointers = new Map<number, { x: number; y: number; pan: boolean; touch: boolean }>()
  const held = new Set<string>()
  let fast = false
  let movementFrame: number | undefined
  let lastTime = 0

  const events = new AbortController()
  const owner = canvas.ownerDocument ?? globalThis.document
  const view = mat4.identity()
  const projection = mat4.identity()
  const viewProjection = mat4.identity()
  const lookTarget: Point = [0, 0, 0]
  const homeEye = new Float32Array(3)

  function defaultPose(options: CameraFraming) {
    const aspect = aspects.get(options) ?? ((canvas.clientWidth || 1) / (canvas.clientHeight || 1))
    return homePose(options, aspect)
  }

  function editablePose() {
    let pose = poses.get(framing)
    if (!pose) {
      pose = defaultPose(framing)
      poses.set(framing, pose)
    }
    return pose
  }

  function stopWalking() {
    held.clear()
    fast = false
    if (movementFrame !== undefined) cancelAnimationFrame(movementFrame)
    movementFrame = undefined
  }

  function walk(now: number) {
    movementFrame = undefined
    if (!held.size || owner?.activeElement !== canvas) {
      stopWalking()
      return
    }
    const seconds = Math.min(0.1, Math.max(0, (now - lastTime) / 1000))
    lastTime = now
    const right = Number(held.has('KeyD')) - Number(held.has('KeyA'))
    const forward = Number(held.has('KeyW')) - Number(held.has('KeyS'))
    const vertical = Number(held.has('KeyE')) - Number(held.has('KeyQ'))
    if (right || forward || vertical) {
      const pose = editablePose()
      const length = Math.hypot(right, forward * Math.cos(pose.pitch), vertical + forward * Math.sin(pose.pitch))
      const step = span(framing) * (fast ? 2 : 0.5) * seconds / length
      translate(pose, right * step, 0, forward * step, vertical * step)
      onChange()
    }
    movementFrame = requestAnimationFrame(walk)
  }

  function keyDown(event: KeyboardEvent) {
    if (event.ctrlKey || event.metaKey || event.altKey) {
      stopWalking()
      return
    }
    fast = event.shiftKey
    if (!movementKeys.has(event.code)) return
    event.preventDefault()
    held.add(event.code)
    if (movementFrame === undefined) {
      lastTime = performance.now()
      movementFrame = requestAnimationFrame(walk)
    }
  }

  function keyUp(event: KeyboardEvent) {
    fast = event.shiftKey
    if (!held.delete(event.code)) return
    event.preventDefault()
    if (!held.size) stopWalking()
  }

  function release(id: number) {
    if (!pointers.delete(id)) return
    if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id)
    if (!pointers.size) canvas.classList.remove('is-navigating')
  }

  function cancelInput() {
    stopWalking()
    for (const id of pointers.keys()) release(id)
  }

  function startPointer(event: PointerEvent) {
    const touch = event.pointerType === 'touch'
    if (event.button !== 0 && event.button !== 2) return
    if (pointers.size && (!touch || pointers.size >= 2 || ![...pointers.values()][0].touch)) return
    event.preventDefault()
    canvas.focus({ preventScroll: true })
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, pan: event.button === 2, touch })
    canvas.setPointerCapture(event.pointerId)
    canvas.classList.add('is-navigating')
  }

  function movePointer(event: PointerEvent) {
    const pointer = pointers.get(event.pointerId)
    if (!pointer) return
    if (!pointer.touch && !(event.buttons & 3)) {
      release(event.pointerId)
      return
    }
    const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y
    if (!dx && !dy) return
    const pose = editablePose()
    const height = Math.max(1, canvas.clientHeight)
    if (pointers.size === 2) {
      const other = [...pointers.values()].find(p => p !== pointer)!
      const oldDistance = Math.hypot(pointer.x - other.x, pointer.y - other.y)
      const distance = Math.hypot(event.clientX - other.x, event.clientY - other.y)
      // One moving contact changes the midpoint by half its displacement.
      const scale = span(framing) / height
      translate(pose, -dx * scale / 2, dy * scale / 2, (distance - oldDistance) * scale)
    } else if (pointer.pan) {
      const scale = span(framing) / height
      translate(pose, -dx * scale, dy * scale, 0)
    } else {
      const sensitivity = Math.PI / height
      pose.yaw = (pose.yaw + dx * sensitivity) % (2 * Math.PI)
      pose.pitch = Math.max(-pitchLimit, Math.min(pitchLimit, pose.pitch - dy * sensitivity))
    }
    pointer.x = event.clientX
    pointer.y = event.clientY
    onChange()
  }

  function dolly(event: WheelEvent) {
    event.preventDefault()
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1
    const delta = Math.max(-1000, Math.min(1000, event.deltaY * unit))
    if (!delta) return
    translate(editablePose(), 0, 0, -delta * span(framing) * 0.001)
    onChange()
  }

  const options = { signal: events.signal }
  canvas.addEventListener('pointerdown', startPointer, options)
  canvas.addEventListener('pointermove', movePointer, options)
  const finishPointer = (event: PointerEvent) => release(event.pointerId)
  canvas.addEventListener('pointerup', finishPointer, options)
  canvas.addEventListener('pointercancel', finishPointer, options)
  canvas.addEventListener('lostpointercapture', finishPointer, options)
  canvas.addEventListener('contextmenu', event => event.preventDefault(), options)
  canvas.addEventListener('wheel', dolly, { ...options, passive: false })
  canvas.addEventListener('dblclick', () => {
    cancelInput()
    poses.delete(framing)
    onChange()
  }, options)
  canvas.addEventListener('keydown', keyDown, options)
  canvas.addEventListener('keyup', keyUp, options)
  canvas.addEventListener('blur', cancelInput, options)
  window.addEventListener('blur', cancelInput, options)
  owner?.addEventListener('visibilitychange', () => { if (owner.hidden) cancelInput() }, options)
  // A drawing surface can consume pointerdown without taking keyboard focus.
  owner?.addEventListener('pointerdown', event => {
    if (event.target !== canvas && owner.activeElement === canvas) canvas.blur()
  }, { ...options, capture: true })

  return {
    currentPose(options = framing): CameraPose {
      return copyPose(poses.get(options) ?? defaultPose(options))
    },
    savedPose(options = framing): CameraPose | undefined {
      const pose = poses.get(options)
      return pose && copyPose(pose)
    },
    restorePose(pose: CameraPose, options = framing) {
      cancelInput()
      poses.set(options, copyPose(pose))
      onChange()
    },
    // Turn the current view about a vertical axis through the scene centre, like a turntable.
    orbit(angle: number) {
      const pose = editablePose()
      const [cx, , cz] = framing.target
      const x = pose.position[0] - cx, z = pose.position[2] - cz
      const c = Math.cos(angle), s = Math.sin(angle)
      pose.position[0] = cx + x * c + z * s
      pose.position[2] = cz - x * s + z * c
      pose.yaw -= angle
      onChange()
    },
    frame(next: CameraFraming) {
      if (framing === next) return
      cancelInput()
      framing = next
      onChange()
    },

    update(aspect: number, exportFraming?: CameraFraming) {
      const options = exportFraming ?? framing
      if (!exportFraming) aspects.set(options, aspect)
      const saved = poses.get(options)
      const { position, yaw, pitch } = saved ?? homePose(options, aspect)
      const sceneSpan = span(options)
      const dx = position[0] - options.target[0], dy = position[1] - options.target[1], dz = position[2] - options.target[2]
      const distance = Math.hypot(dx, dy, dz)
      let near = sceneSpan * 0.005
      if (saved) {
        const level = Math.cos(pitch)
        lookTarget[0] = position[0] + level * Math.sin(yaw)
        lookTarget[1] = position[1] + Math.sin(pitch)
        lookTarget[2] = position[2] - level * Math.cos(yaw)
        mat4.lookAt(position, lookTarget, [0, 1, 0], view)
        // Tighten the near plane when inspecting surfaces within the scene bounds.
        const clearance = Math.hypot(
          Math.max(0, Math.abs(dx) - options.size[0] / 2),
          Math.max(0, Math.abs(dy) - options.size[1] / 2),
          Math.max(0, Math.abs(dz) - options.size[2] / 2),
        )
        near = Math.min(near, Math.max(sceneSpan * 0.00025, clearance * 0.05))
      } else {
        homeEye.set(position)
        mat4.lookAt(homeEye, options.target, [0, 1, 0], view)
      }
      mat4.perspective(verticalFov, aspect, near, distance + sceneSpan * 2, projection)
      projection[9] = options.lampTop ? 0.14 : 0
      // Borrowed matrix, reused on the next update.
      return mat4.multiply(projection, view, viewProjection)
    },

    destroy() {
      events.abort()
      cancelInput()
    },
  }
}
