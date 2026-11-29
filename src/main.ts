import './style.css'
import { mat4 } from 'wgpu-matrix'
import { config, incidentColumnHeight } from './config'
import { initializeGPU } from './gpu/context'
import { createDrawingPad, type DrawingSnapshot } from './ui/drawing-pad'
import { createImageExport } from './ui/image-export'
import { loadSession, saveSession } from './ui/session-store'
import { bundledScenes, defaultScene, readBundledScene, type BundledScene } from './geometry/bundled-scenes'
import { readObjAsset } from './geometry/obj-materials'
import type { CoveSourceState } from './geometry/cove-source-textures'
import { placeObjOnReceiver } from './geometry/place-obj'
import { createFreeCamera, type CameraFraming, type CameraPose } from './rendering/free-camera'
import { isAnimated, lookPresets, plainLook, type LookPreset, type ShowcaseLook } from './rendering/showcase-look'
import { roomViewport } from './rendering/room-viewport'
import { buildSceneGeometry, type SceneMapSlot, type SceneMaterial } from './rendering/scene-mesh'
import type { BeamView } from './rendering/beam-renderer'
import { createFrameLoop } from './frame-loop'
import { buildDesignView } from './optics/design-view'
import { createSceneSession, type SceneSession } from './scene-session'

function element<K extends keyof HTMLElementTagNameMap>(id: string, tag: K) {
  const node = document.querySelector<HTMLElementTagNameMap[K]>(`${tag}#${id}`)
  if (!node) throw new Error(`Missing application control: ${id}.`)
  return node
}

async function readImportedModel(model: File, files: File[], signal: AbortSignal) {
  if (/\.obj$/i.test(model.name)) return readObjAsset(model, files)
  const { readGltfAsset } = await import('./geometry/gltf-asset')
  return readGltfAsset(model, files, signal)
}

const pageLifetime = new AbortController()
if (import.meta.hot) import.meta.hot.dispose(() => pageLifetime.abort())

interface SessionRecovery {
  source: BundledScene | File
  files: File[]
  drawing?: DrawingSnapshot
  view: BeamView
  roomPose?: CameraPose
  debugPose?: CameraPose
  recolor?: boolean
  look?: ShowcaseLook
}

function offerRecovery(message: string, details: unknown, recovery: SessionRecovery) {
  console.error(details)
  const status = element('status', 'p')
  status.textContent = message
  status.title = details instanceof Error ? details.message : String(details)
  const button = document.createElement('button')
  button.type = 'button'
  button.textContent = 'Restore session'
  status.append(' ', button)
  button.addEventListener('click', () => start(recovery), { once: true, signal: pageLifetime.signal })
}

const materialDebug: Partial<Record<BeamView, { slots?: SceneMapSlot[]; legend?: string }>> = {
  albedo: { slots: ['map'] },
  normals: { slots: ['normalMap'] },
  'geometric-normals': {},
  'normal-map': { slots: ['normalMap'], legend: 'Flat = blue-purple · No map = black' },
  roughness: { slots: ['roughnessMap', 'metallicRoughnessMap'], legend: 'Black = smooth · White = rough' },
  metallic: { slots: ['metallicMap', 'metallicRoughnessMap'], legend: 'Black = dielectric · White = metal' },
  occlusion: { slots: ['occlusionMap'], legend: 'Black = occluded · White = open' },
  emissive: { slots: ['emissiveMap'] },
  'map-coverage': { legend: 'Red = normal · Green = roughness · Blue = metallic' },
}
const usesRoomFraming = (mode: BeamView) => mode === 'lit' || mode in materialDebug

async function main(lifetime: AbortController, recovery?: SessionRecovery) {
  const canvas = element('gpu-canvas', 'canvas'), causticCanvas = element('caustic-canvas', 'canvas')
  const targetCanvas = element('target-canvas', 'canvas'), clearButton = element('clear-target', 'button')
  const status = element('status', 'p'), causticStatus = element('caustic-status', 'p')
  const sceneStatus = element('scene-status', 'p')
  const restoreButton = element('restore-textures', 'button')
  const importButton = element('import-model', 'button'), modelFiles = element('model-files', 'input')
  const folderButton = element('import-folder', 'button'), folderInput = element('asset-folder', 'input')
  const sceneSelect = element('bundled-scene', 'select'), beamSelect = element('beam-view', 'select')
  const credit = element('scene-credit', 'a')
  const topbar = element('topbar', 'header')
  const panel = element('design-panel', 'aside'), undoButton = element('undo-target', 'button')
  const brushSize = element('brush-size', 'input')
  const brushColor = element('brush-color', 'input'), swatches = element('brush-swatches', 'div')
  const recolor = element('recolor', 'button')
  const debugControl = element('debug-control', 'div')
  const debugLegend = element('debug-legend', 'output')
  const roomOptions = element('room-options', 'fieldset')
  const roomMaterials = element('room-materials', 'input')
  const lightPaths = element('light-paths', 'input')
  const viewButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('#view-switch button[data-view]'))
  let currentView: BeamView = 'lit'
  if (sceneSelect.options.length === 1) {
    for (const [id, preset] of Object.entries(bundledScenes)) sceneSelect.add(new Option(preset.name, id))
  }
  const query = new URLSearchParams(location.search)
  const requestedScene = query.get('scene')
  const requestedView = query.get('view')
  const initialView = Array.from(beamSelect.options).some(option => option.value === requestedView)
    ? requestedView as BeamView : 'lit'
  const initialScene = requestedScene && Object.hasOwn(bundledScenes, requestedScene)
    ? requestedScene as BundledScene : defaultScene
  sceneSelect.value = initialScene
  const events = { signal: lifetime.signal }

  if (recovery) {
    status.title = ''
    status.textContent = 'Restoring session…'
  }

  importButton.disabled = folderButton.disabled = true
  const { device, context, format } = await initializeGPU(canvas, config.lens)
  if (events.signal.aborted) { device.destroy(); return }
  let active: SceneSession | undefined
  let frameLoop: ReturnType<typeof createFrameLoop> | undefined
  let pad: ReturnType<typeof createDrawingPad> | undefined
  let camera: ReturnType<typeof createFreeCamera> | undefined
  let hasTarget = false, optimizationDone = false, switching = false
  let runStarted = 0, runTimer: number | undefined
  let activeLabel = '', activePreset: BundledScene | undefined
  let activeFiles: Pick<SessionRecovery, 'source' | 'files'> | undefined
  let originalMaps: { source: CoveSourceState; materials: Map<string, SceneMaterial>; missing: number; upgrades: number } | undefined
  let restoreRequest: AbortController | undefined
  let materialUpload: Promise<void> | undefined
  let exportJob: Promise<ImageData> | undefined
  let exportStarted: number | undefined

  function updateMaterialLegend() {
    const info = materialDebug[currentView]
    const coverage = info?.slots && active?.mapCoverage(info.slots)
    const summary = coverage?.materials ? `Mapped materials ${coverage.mapped}/${coverage.materials}` : ''
    const text = [info?.legend, summary].filter(Boolean).join('\n')
    debugLegend.textContent = text
    debugLegend.hidden = !text
    debugLegend.title = coverage?.triangles ? `${(100 * coverage.mappedTriangles / coverage.triangles).toFixed(1)}% of triangles assigned a material sample this channel from a texture.` : ''
  }

  function updateRestoreButton() {
    if (events.signal.aborted) return
    const pending = originalMaps ? originalMaps.missing + originalMaps.upgrades : 0
    restoreButton.hidden = !pending
    restoreButton.disabled = switching || !!restoreRequest
    restoreButton.textContent = restoreRequest ? 'Loading original maps…' : `Load original maps (${pending})`
  }

  async function restoreOriginalMaps() {
    const owner = active, maps = originalMaps
    if (!owner || !maps || (!maps.missing && !maps.upgrades) || switching || restoreRequest) return
    const request = new AbortController()
    restoreRequest = request
    updateRestoreButton()
    try {
      const result = await maps.source.restore(maps.materials, request.signal)
      request.signal.throwIfAborted()
      const restored = (maps.missing - result.missing) + (maps.upgrades - result.upgrades)
      if (restored > 0) {
        // Keep all tiles of an export on the same material set.
        while (exportJob) {
          await exportJob.catch(() => {})
          request.signal.throwIfAborted()
        }
        const upload = owner.replaceMaterials(result.materials, request.signal)
        materialUpload = upload
        try { await upload }
        finally { if (materialUpload === upload) materialUpload = undefined }
        request.signal.throwIfAborted()
        maps.materials = result.materials
        updateMaterialLegend()
        frameLoop?.requestFrame()
      }
      maps.missing = result.missing
      maps.upgrades = result.upgrades
      const message = restored > 0 ? `Loaded ${restored} original maps.` : ''
      const missing = result.missing && result.warnings.length
        ? `${result.missing} original maps unavailable. Showing local materials.` : ''
      const upgrades = result.upgrades && result.warnings.length
        ? `Using the bundled resolution for ${result.upgrades} maps.` : ''
      sceneStatus.textContent = [message, missing, upgrades, !missing && !upgrades ? result.warnings[0] : ''].filter(Boolean).join(' ')
      sceneStatus.title = result.warnings.join('\n')
    } catch (error) {
      if (!request.signal.aborted) sceneStatus.textContent = error instanceof Error ? error.message : String(error)
    } finally {
      if (restoreRequest === request) {
        restoreRequest = undefined
        updateRestoreButton()
      }
    }
  }
  restoreButton.addEventListener('click', () => { void restoreOriginalMaps() }, events)

  lifetime.signal.addEventListener('abort', () => {
    restoreRequest?.abort()
    restoreButton.disabled = true
    if (runTimer !== undefined) window.clearInterval(runTimer)
    panel.classList.remove('is-working')
    importButton.disabled = folderButton.disabled = true
    sceneSelect.disabled = roomOptions.disabled = true
    frameLoop?.destroy()
    camera?.destroy()
    pad?.destroy()
    active?.destroy()
    device.destroy()
  }, { once: true })

  function fail(error: unknown, message = 'Rendering stopped.') {
    if (events.signal.aborted) return
    const snapshot: SessionRecovery = activeFiles && pad ? {
      ...activeFiles, drawing: pad.snapshot(), view: currentView,
      roomPose: camera?.savedPose(roomFraming), debugPose: camera?.savedPose(sceneFraming),
      recolor: recolor.getAttribute('aria-pressed') === 'true', look,
    } : recovery ?? { source: initialScene, files: [], view: initialView }
    lifetime.abort()
    causticStatus.textContent = 'Computation stopped.'
    offerRecovery(message + (snapshot.drawing ? ' Your drawing is held in this tab.' : ''), error, snapshot)
  }
  device.addEventListener('uncapturederror', event => fail(new Error(`GPU error: ${event.error.message}`)), events)
  void device.lost.then(info => fail(new Error(`GPU device lost. ${info.message}`), 'The GPU stopped responding.'))

  const previewContext = causticCanvas.getContext('webgpu')
  if (!previewContext) throw new Error('Failed to create caustic canvas context.')
  const { receiver, lens } = config
  previewContext.configure({ device, format, alphaMode: 'opaque' })
  const defaultFraming: CameraFraming = {
    target: [0, (receiver.z - lens.thickness) / 2, 0],
    size: [lens.sizeX, receiver.z, lens.sizeY],
  }
  let roomFraming = defaultFraming, sceneFraming = defaultFraming
  camera = createFreeCamera(canvas, defaultFraming, () => frameLoop?.requestFrame())
  const viewportTransform = mat4.identity()

  function composition() {
    const panelRect = panel.getBoundingClientRect()
    return roomViewport(Math.max(1, canvas.clientWidth), Math.max(1, canvas.clientHeight),
      panelRect.right, panelRect.top, topbar.getBoundingClientRect().bottom)
  }

  const imageExport = createImageExport({
    signal: events.signal,
    getScene() {
      if (!active || switching || events.signal.aborted) return
      const rect = composition()
      return {
        name: activeLabel, aspect: rect.width / rect.height,
        materialMode: roomMaterials.checked ? 'pbr' : 'basecolor',
      }
    },
    async render(request) {
      if (!active || !frameLoop || switching || exportJob) throw new Error('The scene is busy. Try again in a moment.')
      const owner = active, loop = frameLoop
      const viewProjection = mat4.copy(camera!.update(request.width / request.height, roomFraming))
      const signal = AbortSignal.any([request.signal, events.signal])
      const started = performance.now(), trainingSince = runTimer === undefined ? undefined : runStarted
      exportStarted = started
      loop.setPaused(true)
      const job = (async () => {
        if (materialUpload) await materialUpload.catch(() => {})
        await device.queue.onSubmittedWorkDone()
        signal.throwIfAborted()
        return owner.exportImage({ ...request, signal, viewProjection })
      })()
      exportJob = job
      try { return await job }
      finally {
        exportJob = undefined
        exportStarted = undefined
        if (trainingSince === runStarted && runTimer !== undefined && active === owner) {
          runStarted += performance.now() - started
        }
        if (!events.signal.aborted && active === owner) {
          loop.setPaused(false)
          loop.requestFrame()
        }
      }
    },
  })

  const seconds = () => Math.max(0, Math.round(((exportStarted ?? performance.now()) - runStarted) / 1000))
  function updateRunState() {
    const running = !!active?.canOptimize && hasTarget && !optimizationDone
    frameLoop?.setRunning(running)
    panel.classList.toggle('is-working', running)
    if (running && runTimer === undefined) {
      runStarted = performance.now()
      runTimer = window.setInterval(() => { causticStatus.textContent = `Shaping the glass · ${seconds()} s` }, 1000)
    } else if (!running && runTimer !== undefined) {
      window.clearInterval(runTimer)
      runTimer = undefined
    }
    if (!active?.canOptimize) {
      causticStatus.textContent = active?.state.optics.incidentIrradiance === 0 ? 'The lamp is off' : 'Preview only'
    } else if (!hasTarget) {
      causticStatus.textContent = 'Scene lighting'
    } else if (optimizationDone) {
      causticStatus.textContent = runStarted ? `Done in ${seconds()} s` : 'Done'
    } else {
      causticStatus.textContent = `Shaping the glass · ${seconds()} s`
    }
  }

  function changeView(mode: BeamView = currentView) {
    currentView = mode
    const debug = mode !== 'lit'
    debugControl.hidden = !debug
    roomOptions.hidden = debug
    updateMaterialLegend()
    camera!.frame(usesRoomFraming(mode) ? roomFraming : sceneFraming)
    for (const button of viewButtons) button.setAttribute('aria-pressed', String(button.dataset.view === (debug ? 'debug' : mode)))
    frameLoop?.requestFrame()
  }
  beamSelect.addEventListener('change', () => changeView(beamSelect.value as BeamView), events)
  roomMaterials.addEventListener('change', () => {
    active?.setMaterialsEnabled(roomMaterials.checked)
    frameLoop?.requestFrame()
  }, events)
  lightPaths.addEventListener('change', () => {
    active?.setLightPathsVisible(lightPaths.checked)
    frameLoop?.requestFrame()
  }, events)
  for (const button of viewButtons) {
    button.addEventListener('click', () => {
      changeView((button.dataset.view === 'debug' ? beamSelect.value : button.dataset.view) as BeamView)
    }, events)
  }
  // Effects only restyle the picture; the glass and its training are untouched.
  const lookButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('#look-presets button[data-look]'))
  const lookInputs = Array.from(document.querySelectorAll<HTMLInputElement>('#look-panel input[data-look-key]'))
  const lookValues = Array.from(document.querySelectorAll<HTMLOutputElement>('#look-panel output[data-look-value]'))
  const lookResets = Array.from(document.querySelectorAll<HTMLButtonElement>('#look-panel button[data-look-reset]'))
  // Haze scales the air light; cycle is a rate; the rest read as a share of full strength.
  const formatLook = (key: keyof ShowcaseLook, value: number) =>
    key === 'haze' ? `×${value.toFixed(2)}` : key === 'cycle' ? `${value.toFixed(2)}/s` : `${Math.round(100 * value)}%`
  const orbitButton = element('look-orbit', 'button'), recordButton = element('look-record', 'button')
  let look: ShowcaseLook = { ...plainLook }
  let orbiting = false, animationFrame: number | undefined, lastTick = 0
  let recording: { recorder: MediaRecorder; started: number; timer: number; copy?: number } | undefined

  function animate(now: number) {
    animationFrame = undefined
    if (events.signal.aborted) return
    // Each redraw ends a batch of training steps, so while the glass is
    // being shaped the effects refresh a few times a second instead.
    if (runTimer !== undefined && now - lastTick < 250) {
      animationFrame = requestAnimationFrame(animate)
      return
    }
    const elapsed = Math.min(0.5, (now - lastTick) / 1000)
    lastTick = now
    // The camera keeps still while an export reads its framing.
    if (orbiting && !exportJob) camera!.orbit(0.15 * elapsed)
    else frameLoop?.requestFrame()
    keepAnimating()
  }
  function keepAnimating() {
    if (animationFrame !== undefined || !(orbiting || recording || isAnimated(look))) return
    lastTick = performance.now()
    animationFrame = requestAnimationFrame(animate)
  }
  function applyLook(next: ShowcaseLook, preset?: LookPreset) {
    look = next
    for (const input of lookInputs) input.value = String(look[input.dataset.lookKey as keyof ShowcaseLook])
    for (const output of lookValues) {
      const key = output.dataset.lookValue as keyof ShowcaseLook
      output.value = formatLook(key, look[key])
    }
    for (const button of lookResets) {
      button.disabled = button.dataset.lookReset!.split(',').every(key => look[key as keyof ShowcaseLook] === plainLook[key as keyof ShowcaseLook])
    }
    for (const button of lookButtons) button.setAttribute('aria-pressed', String(button.dataset.look === preset))
    active?.setLook(look)
    frameLoop?.requestFrame()
    keepAnimating()
  }
  for (const button of lookButtons) {
    const preset = button.dataset.look as LookPreset
    button.addEventListener('click', () => applyLook({ ...lookPresets[preset] }, preset), events)
  }
  for (const input of lookInputs) {
    input.addEventListener('input', () => {
      applyLook({ ...look, [input.dataset.lookKey as keyof ShowcaseLook]: Number(input.value) })
    }, events)
  }
  for (const button of lookResets) {
    button.addEventListener('click', () => {
      const next = { ...look }
      for (const key of button.dataset.lookReset!.split(',') as (keyof ShowcaseLook)[]) next[key] = plainLook[key]
      applyLook(next)
    }, events)
  }
  // Highlight a look only when every value still matches it.
  const presetOf = (value: ShowcaseLook) => (Object.keys(lookPresets) as LookPreset[]).find(name =>
    (Object.keys(plainLook) as (keyof ShowcaseLook)[]).every(key => lookPresets[name][key] === value[key]))
  const restoredLook = recovery?.look ? { ...plainLook, ...recovery.look } : look
  applyLook(restoredLook, presetOf(restoredLook))

  window.addEventListener('pagehide', () => {
    const scene = activeFiles?.source
    if (typeof scene !== 'string' || !pad) return
    saveSession({
      scene, view: currentView, look,
      roomPose: camera?.savedPose(roomFraming), debugPose: camera?.savedPose(sceneFraming),
      recolor: recolor.getAttribute('aria-pressed') === 'true',
      drawing: hasTarget ? pad.snapshot() : undefined,
    })
  }, events)
  orbitButton.addEventListener('click', () => {
    orbiting = !orbiting
    orbitButton.setAttribute('aria-pressed', String(orbiting))
    keepAnimating()
  }, events)
  lifetime.signal.addEventListener('abort', () => {
    if (animationFrame !== undefined) cancelAnimationFrame(animationFrame)
    stopRecording()
  }, { once: true })

  // Record only the Room picture, without the panels that float over it.
  function startRecording() {
    const type = ['video/mp4;codecs=avc1', 'video/webm;codecs=vp9', 'video/webm']
      .find(candidate => MediaRecorder.isTypeSupported(candidate))
    if (!type) {
      sceneStatus.textContent = 'This browser cannot record video.'
      return
    }
    const rect = composition(), scale = canvas.width / Math.max(1, canvas.clientWidth)
    const crop = document.createElement('canvas')
    // Video encoders want even dimensions.
    crop.width = 2 * Math.round(rect.width * scale / 2)
    crop.height = 2 * Math.round(rect.height * scale / 2)
    const pen = crop.getContext('2d')!
    const recorder = new MediaRecorder(crop.captureStream(30), { mimeType: type, videoBitsPerSecond: 16e6 })
    const chunks: Blob[] = []
    recorder.addEventListener('dataavailable', event => { if (event.data.size) chunks.push(event.data) })
    recorder.addEventListener('stop', () => {
      const link = document.createElement('a')
      link.href = URL.createObjectURL(new Blob(chunks, { type }))
      link.download = `${activeLabel || 'Caustic Canvas'}.${type.startsWith('video/mp4') ? 'mp4' : 'webm'}`
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 60000)
    })
    const session = { recorder, started: performance.now(), timer: 0, copy: undefined as number | undefined }
    const copy = () => {
      pen.drawImage(canvas, rect.left * scale, rect.top * scale, crop.width, crop.height, 0, 0, crop.width, crop.height)
      session.copy = requestAnimationFrame(copy)
    }
    copy()
    recorder.start(1000)
    session.timer = window.setInterval(() => {
      recordButton.textContent = `Stop · ${Math.round((performance.now() - session.started) / 1000)} s`
    }, 500)
    recording = session
    recordButton.setAttribute('aria-pressed', 'true')
    recordButton.textContent = 'Stop · 0 s'
    keepAnimating()
  }
  function stopRecording() {
    if (!recording) return
    if (recording.copy !== undefined) cancelAnimationFrame(recording.copy)
    window.clearInterval(recording.timer)
    recording.recorder.stop()
    recording = undefined
    recordButton.setAttribute('aria-pressed', 'false')
    recordButton.textContent = 'Record'
  }
  recordButton.addEventListener('click', () => recording ? stopRecording() : startRecording(), events)

  clearButton.addEventListener('click', () => pad?.clear(), events)
  undoButton.addEventListener('click', () => pad?.undo(), events)
  brushSize.addEventListener('input', () => pad?.setBrush(Number(brushSize.value)), events)
  const palette = [
    ['White', '#ffffff'], ['Red', '#ff3846'], ['Amber', '#ffaf24'],
    ['Green', '#32dc85'], ['Blue', '#406dff'], ['Violet', '#b35aff'],
  ]
  function selectColor(color: string) {
    brushColor.value = color
    let custom = true
    for (const button of swatches.querySelectorAll('button')) {
      const selected = button.value === color
      button.setAttribute('aria-pressed', String(selected))
      if (selected) custom = false
    }
    brushColor.parentElement!.classList.toggle('selected', custom)
    brushColor.parentElement!.style.setProperty('--swatch', color)
    pad?.setColor(color)
  }
  const swatchButtons = document.createDocumentFragment()
  for (const [name, color] of palette) {
    const button = document.createElement('button')
    button.type = 'button'
    button.value = color
    button.title = name + ' light'
    button.setAttribute('aria-label', button.title)
    button.style.setProperty('--swatch', color)
    button.addEventListener('click', () => selectColor(color), events)
    swatchButtons.append(button)
  }
  swatches.replaceChildren(swatchButtons)
  selectColor(brushColor.value)
  brushColor.addEventListener('input', () => selectColor(brushColor.value), events)
  recolor.addEventListener('click', () => {
    const selected = recolor.getAttribute('aria-pressed') !== 'true'
    recolor.setAttribute('aria-pressed', String(selected))
    pad?.setRecolor(selected)
  }, events)
  window.addEventListener('resize', () => frameLoop?.requestFrame(), events)
  // In the stacked layout, a status message or debug legend can move the
  // drawing panel and change the camera viewport while the window is idle.
  const layoutObserver = new ResizeObserver(() => {
    frameLoop?.requestFrame()
    imageExport.refresh()
  })
  for (const block of [topbar, panel, element('footnote', 'footer'), element('view-controls', 'div')]) {
    layoutObserver.observe(block)
  }
  lifetime.signal.addEventListener('abort', () => layoutObserver.disconnect(), { once: true })

  function drawSceneFrame(scene: SceneSession, steps: number, mode: BeamView) {
    const ratio = Math.min(window.devicePixelRatio, config.rendering.maxPixelRatio)
    const limit = device.limits.maxTextureDimension2D
    const cssWidth = Math.max(1, canvas.clientWidth), cssHeight = Math.max(1, canvas.clientHeight)
    const width = Math.min(limit, Math.max(1, Math.round(cssWidth * ratio)))
    const height = Math.min(limit, Math.max(1, Math.round(cssHeight * ratio)))
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    const encoder = device.createCommandEncoder()
    const rect = composition()
    // Fit every camera in the visible rectangle. The projection still maps to the full
    // canvas, so camera rays and G-buffer depth keep the same pixel coordinates.
    const viewProjection = camera!.update(rect.width / rect.height)
    viewportTransform[0] = rect.width / cssWidth
    viewportTransform[5] = rect.height / cssHeight
    viewportTransform[12] = rect.left / cssWidth
    viewportTransform[13] = 1 - (2 * rect.top + rect.height) / cssHeight
    mat4.multiply(viewportTransform, viewProjection, viewProjection)
    const done = scene.render(encoder, context.getCurrentTexture(), previewContext!.getCurrentTexture(),
      viewProjection, mode, steps)
    return { done, commands: encoder.finish() }
  }

  function encodeFrame(steps: number) {
    const { done, commands } = drawSceneFrame(active!, steps, currentView)
    if (done) { optimizationDone = true; updateRunState() }
    return commands
  }

  const trainingWork = {
    step() {
      const encoder = device.createCommandEncoder({ label: 'Interactive training step' })
      if (active!.train(encoder, 1)) { optimizationDone = true; updateRunState() }
      return encoder.finish()
    },
    prepareDisplay() {
      const encoder = device.createCommandEncoder({ label: 'Prepare trained lens for display' })
      active!.prepareDisplay(encoder)
      return encoder.finish()
    },
  }

  async function loadScene(source: BundledScene | File, files: File[] = [], view: BeamView = 'lit',
    saved?: SessionRecovery) {
    if (switching || events.signal.aborted) return
    restoreRequest?.abort()
    restoreRequest = undefined
    switching = true
    imageExport.refresh()
    updateRestoreButton()
    roomOptions.disabled = true
    importButton.disabled = folderButton.disabled = sceneSelect.disabled = true
    const preset = typeof source === 'string' ? bundledScenes[source] : undefined
    const name = typeof source === 'string' ? bundledScenes[source].name : source.name
    const roomCamera = preset && 'roomCamera' in preset ? preset.roomCamera : undefined
    sceneStatus.title = ''
    sceneStatus.textContent = `Loading ${name}…`
    let candidate: SceneSession | undefined
    let loaded = false
    let warnings = new Set<string>()
    try {
      if (exportJob) await exportJob.catch(() => {})
      if (events.signal.aborted) return
      const asset: Awaited<ReturnType<typeof readImportedModel>> & { sourceTextures?: CoveSourceState } =
        typeof source === 'string' ? await readBundledScene(source, events.signal)
        : await readImportedModel(source, files, events.signal)
      if (events.signal.aborted) return
      warnings = asset.warnings
      const bounds = placeObjOnReceiver(asset.mesh, lens, receiver)
      const fitted = bounds.receiver
      // Place the fitted receiver on the world floor, with the lamp directly above it.
      const opticalToWorld = mat4.multiply(mat4.translation([0, fitted.z, 0]), mat4.rotationX(Math.PI / 2))
      const geometry = buildSceneGeometry(fitted, {
        mesh: asset.mesh, receiverFloor: source !== 'smugglers-cove',
      })
      geometry.materials = asset.materials
      const framing: CameraFraming = {
        target: [0, bounds.height / 2, 0], size: [fitted.sizeX, bounds.height, fitted.sizeY],
      }
      const { mesh } = geometry
      const storageLimit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)
      if (mesh.vertices.byteLength > device.limits.maxBufferSize || mesh.indices.byteLength > device.limits.maxBufferSize ||
          mesh.indices.length / 3 * 48 > storageLimit) {
        throw new Error('Scene geometry exceeds the GPU buffer limit.')
      }
      const designView = buildDesignView(mesh, fitted)
      if (designView.bvh.nodes.byteLength > storageLimit) throw new Error('Scene BVH exceeds the GPU buffer limit.')

      // Hold the old lens and target until the new GPU resources and first evaluation succeed.
      frameLoop?.destroy()
      frameLoop = undefined
      await device.queue.onSubmittedWorkDone()
      if (events.signal.aborted) return
      device.pushErrorScope('out-of-memory')
      device.pushErrorScope('validation')
      try {
        candidate = await createSceneSession(device, format, opticalToWorld, geometry, fitted, designView,
          message => warnings.add(message))
        if (events.signal.aborted) return
        candidate.setMaterialsEnabled(roomMaterials.checked)
        candidate.setLightPathsVisible(lightPaths.checked)
        candidate.setLook(look)
        // Include G-buffer allocation and first-hit splatting in the same validation scope.
        device.queue.submit([drawSceneFrame(candidate, 0, 'lit').commands])
        await device.queue.onSubmittedWorkDone()
      } finally {
        const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
        const error = validation ?? memory
        if (error) throw new Error(error.message || 'GPU could not prepare this scene.')
      }
      if (events.signal.aborted) return

      const next = candidate
      let lastShapeVersion: number | undefined
      const newPad = createDrawingPad(targetCanvas, fitted, target => {
        hasTarget = next.setTarget(target)
        recolor.disabled = !hasTarget
        if (!hasTarget) {
          recolor.setAttribute('aria-pressed', 'false')
          pad?.setRecolor(false)
        }
        if (lastShapeVersion !== target.version) {
          lastShapeVersion = target.version
          optimizationDone = false
          if (runTimer !== undefined) runStarted = performance.now()
          updateRunState()
        }
        frameLoop?.requestFrame()
      }, designView, canUndo => { undoButton.disabled = !canUndo }, saved?.drawing)
      newPad.setBrush(Number(brushSize.value))
      newPad.setColor(brushColor.value)
      if (saved?.recolor && hasTarget) {
        recolor.setAttribute('aria-pressed', 'true')
        newPad.setRecolor(true)
      }
      pad?.destroy()
      active?.destroy()
      pad = newPad
      active = next
      activeFiles = { source, files }
      originalMaps = asset.sourceTextures ? {
        source: asset.sourceTextures, materials: asset.materials,
        missing: asset.sourceTextures.missing, upgrades: asset.sourceTextures.upgrades,
      } : undefined
      candidate = undefined
      sceneFraming = framing
      const aperture = next.state.lens
      const roomHeight = fitted.z + incidentColumnHeight(fitted.z, Math.max(aperture.sizeX, aperture.sizeY))
      // Frame the shore itself so the overhead lamp does not push the
      // starting view away from the surfaces the artist wants to paint.
      roomFraming = roomCamera ? { ...sceneFraming, ...roomCamera } : {
        ...sceneFraming, azimuth: 0.65,
        lampTop: { y: roomHeight, width: aperture.sizeX, depth: aperture.sizeY },
      }
      causticCanvas.width = fitted.width
      causticCanvas.height = fitted.height
      for (const c of [targetCanvas, causticCanvas]) {
        c.style.setProperty('--scene-aspect', String(fitted.sizeX / fitted.sizeY))
        c.style.aspectRatio = String(fitted.sizeX / fitted.sizeY)
      }
      activePreset = typeof source === 'string' ? source : undefined
      sceneSelect.value = activePreset ?? ''
      credit.hidden = !activePreset
      if (activePreset) {
        const { attribution, credit: link } = bundledScenes[activePreset]
        credit.href = link
        credit.textContent = attribution
      }
      // The model credit lives in the scene picker's tooltip.
      sceneSelect.title = activePreset ? credit.textContent : ''
      if (view !== 'lit') beamSelect.value = view
      changeView(view)
      if (saved?.roomPose) camera!.restorePose(saved.roomPose, roomFraming)
      if (saved?.debugPose) camera!.restorePose(saved.debugPose, sceneFraming)
      activeLabel = name
      sceneStatus.textContent = [...warnings].join(' ')
      status.textContent = ''
      loaded = true
    } catch (error) {
      if (events.signal.aborted) return
      if (saved) throw error // Keep the original drawing available for another restore attempt.
      const reason = error instanceof Error ? error.message : String(error)
      sceneStatus.textContent = `Could not load ${name}. ${reason} ` +
        (active ? `Current scene: ${activeLabel}.` : 'Select a scene or open a model.')
      sceneSelect.value = activePreset ?? ''
      if (!active) status.textContent = 'Waiting for a scene.'
    } finally {
      candidate?.destroy()
      switching = false
      updateRestoreButton()
      imageExport.refresh()
      if (!events.signal.aborted) importButton.disabled = folderButton.disabled = sceneSelect.disabled = false
      if (!events.signal.aborted && active) {
        roomOptions.disabled = false
        frameLoop ??= createFrameLoop(device, encodeFrame, {
          maxStepsPerFrame: config.maxStepsPerFrame, training: trainingWork, onError: fail,
        })
        updateRunState()
        frameLoop.requestFrame()
        if (loaded && originalMaps) void restoreOriginalMaps()
      }
    }
  }

  importButton.addEventListener('click', () => modelFiles.click(), events)
  folderButton.addEventListener('click', () => folderInput.click(), events)
  for (const picker of [modelFiles, folderInput]) {
    picker.addEventListener('change', () => {
      const files = Array.from(picker.files ?? [])
      picker.value = ''
      if (!files.length) return
      const models = files.filter(file => /\.(glb|gltf|obj)$/i.test(file.name))
      if (models.length !== 1) {
        sceneStatus.textContent = `Found ${models.length} models. Choose one GLB, glTF or OBJ together with its companion files.`
        return
      }
      void loadScene(models[0], files)
    }, events)
  }
  sceneSelect.addEventListener('change', () => { void loadScene(sceneSelect.value as BundledScene) }, events)
  if (recovery) {
    await loadScene(recovery.source, recovery.files, recovery.view, recovery)
    recovery = undefined
  } else await loadScene(initialScene, [], initialView)
}

function start(recovery?: SessionRecovery) {
  const lifetime = new AbortController()
  pageLifetime.signal.addEventListener('abort', () => lifetime.abort(), { signal: lifetime.signal, once: true })
  void main(lifetime, recovery).catch((error: unknown) => {
    if (lifetime.signal.aborted) return
    lifetime.abort()
    if (recovery) offerRecovery('Could not restore the renderer. Your session is still held in this tab.', error, recovery)
    else {
      console.error(error)
      const status = document.querySelector('#status')
      if (status) status.textContent = error instanceof Error ? error.message : String(error)
    }
  })
}

const stored = loadSession()
start(stored && Object.hasOwn(bundledScenes, stored.scene) ? {
  source: stored.scene as BundledScene, files: [], view: stored.view as BeamView, drawing: stored.drawing,
  roomPose: stored.roomPose, debugPose: stored.debugPose, recolor: stored.recolor, look: stored.look,
} : undefined)
