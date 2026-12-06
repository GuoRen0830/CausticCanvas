import './style.css'
import { mat4 } from 'wgpu-matrix'
import { config, incidentColumnHeight, sceneLamp } from './config'
import { initializeGPU } from './gpu/context'
import { createDrawingPad, type DrawingSnapshot } from './ui/drawing-pad'
import { createProjectorArtwork } from './ui/projector-artwork'
import { createProjectorDirection, drawProjectorGuide, type DirectionPoint } from './ui/projector-direction'
import { createProjectorRig, paintedPivot, type ProjectorPose } from './geometry/projector-rig'
import { createImageExport } from './ui/image-export'
import { createCameraFocus, type CameraFocusState } from './ui/camera-focus'
import { pickFocusPoint } from './rendering/focus-pick'
import { bundledScenes, defaultScene, readBundledScene, type BundledScene } from './geometry/bundled-scenes'
import { readObjAsset } from './geometry/obj-materials'
import type { CoveSourceState } from './geometry/cove-source-textures'
import { placeObjOnReceiver } from './geometry/place-obj'
import { createFreeCamera, type CameraFraming, type CameraPose } from './rendering/free-camera'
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

type BrushMode = 'paint' | 'recolor' | 'relight'
type WorldPoint = [number, number, number]
type LampPlacement = { direction: DirectionPoint; pivot: WorldPoint }

interface SessionRecovery {
  source: BundledScene | File
  files: File[]
  drawing?: DrawingSnapshot
  view: BeamView
  roomPose?: CameraPose
  debugPose?: CameraPose
  brushMode?: BrushMode
  cameraFocus?: CameraFocusState
  placement?: LampPlacement
  artwork?: ReturnType<typeof createProjectorArtwork>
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
  const brushHardness = element('brush-hardness', 'input')
  const brushColor = element('brush-color', 'input'), swatches = element('brush-swatches', 'div')
  const recolor = element('recolor', 'button'), relight = element('relight', 'button')
  const exposureControl = element('exposure-control', 'label')
  const brushExposure = element('brush-exposure', 'input'), exposureValue = element('exposure-value', 'span')
  const debugControl = element('debug-control', 'div')
  const debugLegend = element('debug-legend', 'output')
  const roomOptions = element('room-options', 'fieldset')
  const directionButton = element('light-direction', 'button'), guide = element('projector-guide', 'canvas')
  const roomMaterials = element('room-materials', 'input')
  const lightPaths = element('light-paths', 'input')
  const beamWidth = element('beam-width', 'input'), beamDensity = element('beam-density', 'input')
  const fillStrength = element('fill-strength', 'input'), fillColor = element('fill-color', 'input')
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
  let brushMode: BrushMode = 'paint'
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
  let projector: {
    model: Awaited<ReturnType<typeof prepareProjectorModel>>
    placement: LampPlacement
    pose: ProjectorPose
    designView: ReturnType<typeof buildDesignView>
  } | undefined
  let previewPivot: WorldPoint | undefined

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
    recolor.disabled = relight.disabled = brushExposure.disabled = true
    frameLoop?.destroy()
    camera?.destroy()
    pad?.destroy()
    active?.destroy()
    device.destroy()
  }, { once: true })

  function fail(error: unknown, message = 'Rendering stopped.') {
    if (events.signal.aborted) return
    pad?.finishStroke()
    const snapshot: SessionRecovery = activeFiles && pad ? {
      ...activeFiles, view: currentView,
      roomPose: camera?.savedPose(roomFraming), debugPose: camera?.savedPose(sceneFraming),
      brushMode, cameraFocus: cameraFocus.snapshot(), placement: projector?.placement, artwork: projector?.model.artwork,
    } : recovery ?? { source: initialScene, files: [], view: initialView }
    lifetime.abort()
    causticStatus.textContent = 'Computation stopped.'
    const hasDrawing = snapshot.artwork?.hasPaint() || snapshot.drawing
    offerRecovery(message + (hasDrawing ? ' Your drawing is held in this tab.' : ''), error, snapshot)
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
  camera = createFreeCamera(canvas, defaultFraming, () => {
    syncDirection()
    frameLoop?.requestFrame()
  })
  const viewportTransform = mat4.identity()

  function composition() {
    const panelRect = panel.getBoundingClientRect()
    return roomViewport(Math.max(1, canvas.clientWidth), Math.max(1, canvas.clientHeight),
      panelRect.right, panelRect.top, topbar.getBoundingClientRect().bottom)
  }

  function canvasProjection(rect = composition()) {
    const cssWidth = Math.max(1, canvas.clientWidth), cssHeight = Math.max(1, canvas.clientHeight)
    const vp = camera!.update(rect.width / rect.height)
    viewportTransform[0] = rect.width / cssWidth
    viewportTransform[5] = rect.height / cssHeight
    viewportTransform[12] = rect.left / cssWidth
    viewportTransform[13] = 1 - (2 * rect.top + rect.height) / cssHeight
    return mat4.multiply(viewportTransform, vp, vp)
  }

  const cameraFocus = createCameraFocus(canvas, {
    signal: events.signal,
    requestFrame: () => frameLoop?.requestFrame(),
    pick(pointer) {
      if (!projector || currentView !== 'lit' || switching || exportJob) return
      const bounds = canvas.getBoundingClientRect()
      const rect = composition()
      const x = pointer ? pointer.clientX - bounds.left : rect.left + rect.width / 2
      const y = pointer ? pointer.clientY - bounds.top : rect.top + rect.height / 2
      if (x < rect.left || x >= rect.left + rect.width || y < rect.top || y >= rect.top + rect.height) return
      const u = x / bounds.width, v = y / bounds.height
      const point = pickFocusPoint(projector.designView.bvh, projector.pose.opticalToWorld, canvasProjection(rect), u, v)
      if (point) return { point, u, v }
    },
  })

  // Right and forward on the disc map to world X/Z. This orthogonal matrix is its own inverse.
  function cameraRelative([x, y]: DirectionPoint): DirectionPoint {
    const yaw = camera!.currentPose(roomFraming).yaw
    const c = Math.cos(yaw), s = Math.sin(yaw)
    return [c * x + s * y, s * x - c * y]
  }

  function syncDirection() {
    if (projector) directionControl.set(cameraRelative(projector.placement.direction))
  }

  function aimCenter(): WorldPoint {
    const current = projector!
    const coverage = active?.state.target?.values
    if (coverage) {
      const center = paintedPivot(current.designView, current.pose.opticalToWorld, coverage)
      if (center) return center
    }
    return current.model.artwork.hasPaint() ? current.placement.pivot : current.model.rig.center
  }

  const directionControl = createProjectorDirection(directionButton, point => {
    if (!point) {
      guide.hidden = true
      previewPivot = undefined
      if (!switching && !exportJob) frameLoop?.setPaused(false)
      return
    }
    if (!projector || switching || exportJob) return
    if (!previewPivot) {
      pad?.finishStroke()
      previewPivot = aimCenter()
      frameLoop?.setPaused(true)
    }
    const [x, y] = cameraRelative(point)
    const matrix = projector.model.rig.pose({ x, y }, previewPivot).opticalToWorld
    drawProjectorGuide(guide, canvasProjection(), [matrix[12], matrix[13], matrix[14]], previewPivot)
  }, point => {
    if (!activeFiles || switching || exportJob) { syncDirection(); return }
    const placement = { direction: cameraRelative(point), pivot: aimCenter() }
    void loadScene(activeFiles.source, activeFiles.files, currentView, undefined, placement)
  }, events.signal)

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
      const depthOfField = cameraFocus.settings(viewProjection, roomFraming.target)
      const signal = AbortSignal.any([request.signal, events.signal])
      const started = performance.now(), trainingSince = runTimer === undefined ? undefined : runStarted
      exportStarted = started
      loop.setPaused(true)
      const job = (async () => {
        if (materialUpload) await materialUpload.catch(() => {})
        await device.queue.onSubmittedWorkDone()
        signal.throwIfAborted()
        return owner.exportImage({ ...request, signal, viewProjection, depthOfField })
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
      causticStatus.textContent = projector?.model.artwork.hasPaint() ? 'Strokes out of view' : 'Scene lighting'
    } else if (optimizationDone) {
      causticStatus.textContent = runStarted ? `Done in ${seconds()} s` : 'Done'
    } else {
      causticStatus.textContent = `Shaping the glass · ${seconds()} s`
    }
  }

  function changeView(mode: BeamView = currentView) {
    directionControl.cancel()
    cameraFocus.cancel()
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
  beamWidth.addEventListener('input', () => {
    active?.setBeamWidth(beamWidth.valueAsNumber / 100)
    frameLoop?.requestFrame()
  }, events)
  beamDensity.addEventListener('input', () => {
    active?.setBeamDensity(beamDensity.valueAsNumber / 100)
    frameLoop?.requestFrame()
  }, events)
  function updateFill() {
    const percent = fillStrength.value + '%'
    fillStrength.title = percent
    fillStrength.setAttribute('aria-valuetext', percent)
    active?.setEnvironmentFill(fillStrength.valueAsNumber / 100, fillColor.value)
    frameLoop?.requestFrame()
  }
  updateFill()
  fillStrength.addEventListener('input', updateFill, events)
  fillColor.addEventListener('input', updateFill, events)
  for (const button of viewButtons) {
    button.addEventListener('click', () => {
      changeView((button.dataset.view === 'debug' ? beamSelect.value : button.dataset.view) as BeamView)
    }, events)
  }
  clearButton.addEventListener('click', () => pad?.clear(), events)
  undoButton.addEventListener('click', () => pad?.undo(), events)
  brushSize.addEventListener('input', () => pad?.setBrush(Number(brushSize.value)), events)
  brushHardness.addEventListener('input', () => pad?.setHardness(brushHardness.valueAsNumber / 100), events)
  function setBrushMode(mode: BrushMode) {
    brushMode = mode
    recolor.setAttribute('aria-pressed', String(mode === 'recolor'))
    relight.setAttribute('aria-pressed', String(mode === 'relight'))
    exposureControl.hidden = mode !== 'relight'
    pad?.setRecolor(mode === 'recolor')
    pad?.setRelight(mode === 'relight')
  }
  function updateExposure() {
    const ev = brushExposure.valueAsNumber
    const value = `${ev < 0 ? '−' : ev > 0 ? '+' : ''}${Math.abs(ev)} EV`
    exposureValue.textContent = value
    brushExposure.setAttribute('aria-valuetext', value)
    pad?.setExposure(ev)
  }
  updateExposure()
  brushExposure.addEventListener('input', updateExposure, events)
  const palette = [
    ['White', '#ffffff'], ['Red', '#ff3846'], ['Amber', '#ffaf24'],
    ['Green', '#32dc85'], ['Blue', '#406dff'], ['Violet', '#b35aff'],
  ]
  function selectColor(color: string) {
    if (brushMode === 'relight') setBrushMode('paint')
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
  recolor.addEventListener('click', () => setBrushMode(brushMode === 'recolor' ? 'paint' : 'recolor'), events)
  relight.addEventListener('click', () => setBrushMode(brushMode === 'relight' ? 'paint' : 'relight'), events)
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

  function drawSceneFrame(scene: SceneSession, steps: number, mode: BeamView,
    roomOutput?: GPUTexture, previewOutput?: GPUTexture) {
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
    const vp = canvasProjection(rect)
    const focus = mode === 'lit' && active === scene ? cameraFocus.settings(vp, roomFraming.target) : undefined
    const done = scene.render(encoder, roomOutput ?? context.getCurrentTexture(), previewOutput ?? previewContext!.getCurrentTexture(),
      vp, mode, steps, focus, rect.height * height / cssHeight)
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

  async function prepareProjectorModel(source: BundledScene | File, files: File[], artwork = createProjectorArtwork()) {
    const asset: Awaited<ReturnType<typeof readImportedModel>> & { sourceTextures?: CoveSourceState } =
      typeof source === 'string' ? await readBundledScene(source, events.signal)
      : await readImportedModel(source, files, events.signal)
    events.signal.throwIfAborted()
    const { receiver: fitted, height } = placeObjOnReceiver(asset.mesh, lens, receiver)
    const opticalToWorld = mat4.multiply(mat4.translation([0, fitted.z, 0]), mat4.rotationX(Math.PI / 2))
    let geometry = buildSceneGeometry(fitted, { mesh: asset.mesh, receiverFloor: source !== 'smugglers-cove' })
    geometry.materials = asset.materials
    const framingMesh = geometry.mesh
    if (source === 'smugglers-cove') {
      const { extendCoveWater } = await import('./geometry/cove-open-water')
      geometry = await extendCoveWater(geometry)
    }
    const framing: CameraFraming = {
      target: [0, height / 2, 0], size: [fitted.sizeX, height, fitted.sizeY],
      farExtent: source === 'smugglers-cove' ? 16 * Math.max(fitted.sizeX, fitted.sizeY) : undefined,
    }
    const maps = asset.sourceTextures ? {
      source: asset.sourceTextures, materials: geometry.materials!,
      missing: asset.sourceTextures.missing, upgrades: asset.sourceTextures.upgrades,
    } : undefined
    return { rig: createProjectorRig(geometry, fitted, opticalToWorld, framingMesh), fitted, framing, maps, artwork, warnings: asset.warnings }
  }

  async function loadScene(source: BundledScene | File, files: File[] = [], view: BeamView = 'lit',
    saved?: SessionRecovery, newPlacement?: LampPlacement) {
    if (switching || events.signal.aborted) return
    cameraFocus.cancel()
    directionControl.cancel()
    pad?.finishStroke()
    const resumeMapRestore = !newPlacement || !!restoreRequest
    const refocusDirection = newPlacement && document.activeElement === directionButton
    restoreRequest?.abort()
    restoreRequest = undefined
    switching = true
    panel.inert = true
    imageExport.refresh()
    updateRestoreButton()
    roomOptions.disabled = true
    importButton.disabled = folderButton.disabled = sceneSelect.disabled = true
    const preset = typeof source === 'string' ? bundledScenes[source] : undefined
    const name = typeof source === 'string' ? bundledScenes[source].name : source.name
    const roomCamera = preset && 'roomCamera' in preset ? preset.roomCamera : undefined
    sceneStatus.title = ''
    sceneStatus.textContent = newPlacement ? 'Turning light…' : `Loading ${name}…`
    let candidate: SceneSession | undefined
    let loaded = false
    try {
      if (exportJob) await exportJob.catch(() => {})
      if (materialUpload) await materialUpload.catch(() => {})
      if (events.signal.aborted) return
      const model = newPlacement && projector ? projector.model : await prepareProjectorModel(source, files, saved?.artwork)
      if (events.signal.aborted) return
      const { warnings, rig } = model
      const placement: LampPlacement = newPlacement ?? saved?.placement ?? { direction: [0, 0], pivot: rig.center }
      const [x, y] = placement.direction
      const pose = rig.pose({ x, y }, placement.pivot)
      const { opticalToWorld, receiver: fitted } = pose
      const geometry = rig.geometryFor(pose)
      if (model.maps) geometry.materials = model.maps.materials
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
      let roomOutput: GPUTexture | undefined, previewOutput: GPUTexture | undefined
      try {
        candidate = await createSceneSession(device, format, opticalToWorld, geometry, fitted, designView,
          message => warnings.add(message), newPlacement ? active?.materialTextures : undefined)
        if (events.signal.aborted) return
        candidate.setMaterialsEnabled(roomMaterials.checked)
        candidate.setLightPathsVisible(lightPaths.checked)
        candidate.setBeamWidth(beamWidth.valueAsNumber / 100)
        candidate.setBeamDensity(beamDensity.valueAsNumber / 100)
        candidate.setEnvironmentFill(fillStrength.valueAsNumber / 100, fillColor.value)
        // Validate the new G-buffer and splats without flashing an unpainted room over the artwork.
        if (model.artwork.hasPaint()) {
          const attachment = (width: number, height: number) => device.createTexture({
            size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
          roomOutput = attachment(canvas.width, canvas.height)
          previewOutput = attachment(fitted.width, fitted.height)
        }
        device.queue.submit([drawSceneFrame(candidate, 0, 'lit', roomOutput, previewOutput).commands])
        await device.queue.onSubmittedWorkDone()
      } finally {
        roomOutput?.destroy()
        previewOutput?.destroy()
        const [validation, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
        const error = validation ?? memory
        if (error) throw new Error(error.message || 'GPU could not prepare this scene.')
      }
      if (events.signal.aborted) return

      const next = candidate
      let lastShapeVersion: number | undefined
      const newPad = createDrawingPad(targetCanvas, fitted, target => {
        hasTarget = next.setTarget(target, model.artwork.hasPaint())
        recolor.disabled = relight.disabled = brushExposure.disabled = !hasTarget
        if (!hasTarget && active === next) setBrushMode('paint')
        if (lastShapeVersion !== target.version) {
          lastShapeVersion = target.version
          optimizationDone = false
          if (runTimer !== undefined) runStarted = performance.now()
        }
        if (active === next) updateRunState()
        frameLoop?.requestFrame()
      }, designView, canUndo => { undoButton.disabled = !canUndo }, saved?.drawing,
      { artwork: model.artwork, opticalToWorld, clearOnOpen: !!newPlacement })
      newPad.setBrush(Number(brushSize.value))
      newPad.setHardness(brushHardness.valueAsNumber / 100)
      newPad.setColor(brushColor.value)
      newPad.setExposure(brushExposure.valueAsNumber)
      pad?.destroy()
      active?.destroy()
      pad = newPad
      active = next
      projector = { model, pose, placement, designView }
      setBrushMode(hasTarget ? (newPlacement ? brushMode : saved?.brushMode) ?? 'paint' : 'paint')
      activeFiles = { source, files }
      originalMaps = model.maps
      candidate = undefined
      if (!newPlacement) {
        cameraFocus.restore(saved?.cameraFocus)
        sceneFraming = model.framing
        const aperture = sceneLamp(model.fitted).lens
        const roomHeight = model.fitted.z + incidentColumnHeight(model.fitted.z, Math.max(aperture.sizeX, aperture.sizeY))
        roomFraming = roomCamera ? { ...sceneFraming, ...roomCamera } : {
          ...sceneFraming, azimuth: 0.65,
          lampTop: { y: roomHeight, width: aperture.sizeX, depth: aperture.sizeY },
        }
      }
      causticCanvas.width = fitted.width
      causticCanvas.height = fitted.height
      for (const canvas of [targetCanvas, causticCanvas]) {
        canvas.style.setProperty('--scene-aspect', String(fitted.sizeX / fitted.sizeY))
        canvas.style.aspectRatio = String(fitted.sizeX / fitted.sizeY)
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
      const nextView = newPlacement ? currentView : view
      if (nextView !== 'lit') beamSelect.value = nextView
      changeView(nextView)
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
      panel.inert = false
      syncDirection()
      updateRestoreButton()
      imageExport.refresh()
      if (!events.signal.aborted) importButton.disabled = folderButton.disabled = sceneSelect.disabled = false
      if (!events.signal.aborted && active) {
        roomOptions.disabled = false
        if (refocusDirection && !roomOptions.hidden && document.activeElement === document.body) {
          directionButton.focus({ preventScroll: true })
        }
        frameLoop ??= createFrameLoop(device, encodeFrame, {
          maxStepsPerFrame: config.maxStepsPerFrame, training: trainingWork, onError: fail,
        })
        updateRunState()
        frameLoop.requestFrame()
        if (loaded && originalMaps && resumeMapRestore) void restoreOriginalMaps()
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

start()
