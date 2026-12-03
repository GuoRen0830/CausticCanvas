import type { Mat4 } from 'wgpu-matrix'
import { sRGBToLinear } from './color'
import { config, sceneLamp } from './config'
import type { AppState, ForwardModel, ForwardResult, LensOptimizer, ReceiverPlane, TargetImage } from './contracts'
import { createFlatLens, createLens } from './geometry/lens-mesh'
import type { DesignView } from './optics/design-view'
import { createForwardModel } from './optics/forward-model'
import { createApertureColor } from './optics/aperture-color'
import { createLensOptimizer } from './optimization/lens-optimizer'
import { uniformIlluminationHeights } from './optimization/uniform-illumination'
import { createBeamRenderer, type BeamView } from './rendering/beam-renderer'
import type { EnvironmentColor } from './rendering/beam-frame'
import { defaultBeamAppearance } from './rendering/room-light-paths'
import { createCausticDisplay } from './rendering/caustic-display'
import type { SceneGeometry } from './rendering/scene-mesh'
import type { MaterialTextureCache } from './rendering/scene-materials'
import { createSceneRenderer } from './rendering/scene-renderer'
import type { renderRoomExport } from './rendering/room-export'
import type { FocusSettings } from './rendering/depth-of-field'
import { createSimulation } from './simulation'

// A scene owns its lens, training state and draw resources. A failed replacement
// can be discarded before the active scene or its drawing pad is touched.
export async function createSceneSession(
  device: GPUDevice, format: GPUTextureFormat, opticalToWorld: Mat4, geometry: SceneGeometry, receiver: ReceiverPlane, designView: DesignView,
  warn: (message: string) => void = console.warn,
  sharedTextures?: MaterialTextureCache,
) {
  const lamp = sceneLamp(receiver)
  // Training writes to optimizer-owned buffers. The original lens is also the
  // reusable all-scene illumination when the artist clears the drawing.
  const initialLens = createLens(device, lamp.lens,
    uniformIlluminationHeights(lamp.lens, lamp.optics, receiver, designView))
  const state: AppState = { target: null, lens: initialLens, optics: lamp.optics, receiver }
  let forward: ForwardModel | undefined
  let coarseForward: ForwardModel | undefined
  let coarseHeights: GPUBuffer | undefined
  let optimizer: LensOptimizer | null = null
  let scene: Awaited<ReturnType<typeof createSceneRenderer>> | undefined
  let beams: ReturnType<typeof createBeamRenderer> | undefined
  let display: ReturnType<typeof createCausticDisplay> | undefined
  let apertureColor: ReturnType<typeof createApertureColor> | undefined

  function destroy() {
    display?.destroy()
    beams?.destroy()
    apertureColor?.destroy()
    scene?.destroy()
    optimizer?.destroy()
    forward?.destroy()
    coarseForward?.destroy()
    coarseHeights?.destroy()
    initialLens.heightBuffer.destroy()
  }

  try {
    scene = await createSceneRenderer(device, geometry.mesh, opticalToWorld, geometry.materials, warn, sharedTextures)
    beams = createBeamRenderer(device, format, opticalToWorld,
      config.rendering.causticExposure, geometry, lamp.optics.lensIOR / lamp.optics.outsideIOR)
    let environmentLight: number = config.rendering.environmentLight
    let environmentColor: EnvironmentColor = [1, 1, 1]
    beams.setEnvironmentLight(environmentLight, environmentColor)
    display = createCausticDisplay(device, format)
    display.setExposure(config.rendering.causticExposure)
    forward = await createForwardModel(device, state, { designView })
    // Coarse-to-fine training traces the same scene on a coarse copy of the lens.
    const coarseCells = lamp.optimizer.coarseGridCells
    if (coarseCells > 0) {
      const coarseLens = createFlatLens(device, { ...lamp.lens,
        columns: coarseCells + 1, rows: coarseCells + 1 })
      coarseHeights = coarseLens.heightBuffer
      coarseForward = await createForwardModel(device, { ...state, lens: coarseLens }, { designView })
    }
    optimizer = await createLensOptimizer(device, state, forward, lamp.optimizer, { coarseForward })
    const simulation = createSimulation(state, forward, optimizer ?? undefined)
    const initial = device.createCommandEncoder({ label: 'Initial scene evaluation' })
    let result = simulation.encode(initial).result
    await Promise.all([display.prepare(result.caustic.kind), display.prepare('rgb')])
    display.setImage(result.caustic)
    device.queue.submit([initial.finish()])

    let calibration: { result: ForwardResult; target: TargetImage; shapeVersion: number; colorVersion?: number } | undefined
    let filterRevision = 0, lastCalibration = -Infinity
    let colorFilter: GPUTextureView | undefined
    let lightPathsVisible = true
    const beamAppearance = { ...defaultBeamAppearance }
    let materialsEnabled = true
    let artworkHidden = false
    let roomExposure: number = config.rendering.causticExposure
    let evaluation: 'current' | 'previous' | 'missing' = 'current'
    let resultUpdated = false
    let trainingInProgress = false
    // The forward buffers may be reused. Recompute from the current evaluation,
    // and keep both color textures on the GPU between updates and during camera motion.
    function updateColor(encoder: GPUCommandEncoder, target: TargetImage | null, training: boolean, evaluated: boolean) {
      if (!target || (!target.colors && !target.gains)) {
        if (calibration) beams!.setColorFilter(undefined)
        colorFilter = undefined
        if (calibration || evaluated) display!.setImage(result.caustic)
        calibration = undefined
        return
      }
      const now = performance.now()
      if (calibration?.target === target && calibration.shapeVersion === target.version &&
          calibration.colorVersion === target.colorVersion) {
        if (calibration.result === result || (training && now - lastCalibration < 100)) return
      }
      apertureColor ??= createApertureColor(device)
      const { filter, image } = apertureColor.update(encoder, result, target, designView)
      colorFilter = filter
      beams!.setColorFilter(filter, ++filterRevision)
      display!.setImage({ kind: 'rgb', view: image, width: receiver.width, height: receiver.height })
      calibration = { result, target, shapeVersion: target.version, colorVersion: target.colorVersion }
      lastCalibration = now
    }

    // The panel starts exposed for the floodlit scene. Once there is a drawing,
    // expose for the irradiance a fully painted pixel would get if all light
    // landed on the drawing, so the drawing reads white whatever its area and
    // stray light stays as dark as its share of the power.
    let exposedVersion: number | null | undefined = null
    const exposeFor = (target: TargetImage | null) => {
      const version = target?.version ?? null
      if (version === exposedVersion) return
      exposedVersion = version
      if (artworkHidden) {
        roomExposure = 0
        display!.setExposure(0)
        beams!.setExposure(0)
        return
      }
      let paintedArea = 0
      if (target) {
        for (let i = 0; i < target.values.length; i++) paintedArea += target.values[i] * (designView.surfaceAreas[i] ?? 0)
      }
      const power = state.optics.incidentIrradiance * state.lens.sizeX * state.lens.sizeY
      const drawing = config.rendering.drawingExposure > 0 && paintedArea > 0 && power > 0
      display!.setExposure(drawing ? config.rendering.drawingExposure * paintedArea / power : config.rendering.causticExposure)
      // In the room, keep the brightest strokes just below white so the
      // surface under the light still shows; the initial illumination uses 1.
      roomExposure = drawing ? Math.min(1, config.rendering.roomExposure * paintedArea / power) : 1
      beams!.setExposure(roomExposure)
    }

    function evaluate(encoder: GPUCommandEncoder) {
      result = simulation.encode(encoder).result
      resultUpdated = true
      evaluation = 'current'
    }

    function train(encoder: GPUCommandEncoder, count: number) {
      optimizer?.setTarget(state.target)
      if (!state.target) { trainingInProgress = false; return false }
      const { done, preview } = simulation.train(encoder, count)
      evaluation = preview ? 'previous' : 'missing'
      if (preview) {
        result = preview
        resultUpdated = true
      }
      trainingInProgress = !done
      return done
    }

    function prepareDisplay(encoder: GPUCommandEncoder) {
      if (!state.target) optimizer?.setTarget(null)
      const restoreInitialLens = !state.target && state.lens.heightBuffer !== initialLens.heightBuffer
      if (restoreInitialLens) state.lens = initialLens
      if (restoreInitialLens || evaluation === 'missing') evaluate(encoder)
      exposeFor(state.target)
      updateColor(encoder, state.target, trainingInProgress, resultUpdated)
      resultUpdated = false
    }

    return {
      state, canOptimize: !!optimizer, destroy, train, prepareDisplay, materialTextures: scene.materialTextures,
      replaceMaterials: scene.replaceMaterials,
      mapCoverage: scene.mapCoverage,
      setTarget(target: TargetImage | null, hasSurfacePaint = false) {
        if (target?.colors && target.colors.length !== 3 * target.values.length) {
          throw new Error('Brush colors must have one RGB triplet per target pixel.')
        }
        if (target?.gains && target.gains.length !== target.values.length) {
          throw new Error('Local exposure must have one gain per target pixel.')
        }
        state.target = target?.values.some((value, i) => value > 0 && designView.surfaceAreas[i] > 0) ? target : null
        const hidden = !state.target && hasSurfacePaint
        if (hidden !== artworkHidden) {
          artworkHidden = hidden
          beams!.setLightPathsVisible(lightPathsVisible && !hidden)
          // Re-expose the uniform lens after Clear, even though both targets are empty.
          exposedVersion = undefined
        }
        if (!state.target) trainingInProgress = false
        return state.target !== null
      },
      setLightPathsVisible(value: boolean) {
        lightPathsVisible = value
        beams!.setLightPathsVisible(value && !artworkHidden)
      },
      setBeamWidth(value: number) {
        if (Number.isFinite(value)) beamAppearance.width = Math.max(0, Math.min(1, value))
      },
      setBeamDensity(value: number) {
        if (Number.isFinite(value)) beamAppearance.density = Math.max(0, value)
      },
      setEnvironmentFill(strength: number, hex: string) {
        if (!Number.isFinite(strength) || !/^#[0-9a-f]{6}$/i.test(hex)) return
        const rgb = parseInt(hex.slice(1), 16)
        environmentColor = [sRGBToLinear[rgb >>> 16], sRGBToLinear[(rgb >>> 8) & 255], sRGBToLinear[rgb & 255]]
        environmentLight = Math.max(0, Math.min(1, strength))
        beams!.setEnvironmentLight(environmentLight, environmentColor)
      },
      setMaterialsEnabled(value: boolean) {
        materialsEnabled = value
      },
      async exportImage(request: Parameters<typeof renderRoomExport>[2]) {
        const { renderRoomExport } = await import('./rendering/room-export')
        request.signal.throwIfAborted()
        // Training can show the previous iteration's beams. Evaluate the
        // current lens and its RGB filter together, without taking an Adam step.
        device.pushErrorScope('out-of-memory')
        device.pushErrorScope('validation')
        try {
          const encoder = device.createCommandEncoder({ label: 'Evaluate lens for export' })
          const restoreInitialLens = !state.target && state.lens.heightBuffer !== initialLens.heightBuffer
          if (restoreInitialLens) state.lens = initialLens
          if (evaluation !== 'current' || restoreInitialLens) evaluate(encoder)
          exposeFor(state.target)
          updateColor(encoder, state.target, false, resultUpdated)
          resultUpdated = false
          device.queue.submit([encoder.finish()])
          await device.queue.onSubmittedWorkDone()
        } finally {
          const [invalid, memory] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
          if (!request.signal.aborted && (invalid || memory)) throw new Error((invalid || memory)!.message)
        }
        request.signal.throwIfAborted()
        return renderRoomExport(device, {
          geometry, opticalToWorld, result, scene: scene!, exposure: roomExposure,
          environmentLight, environmentColor, incidentIrradiance: state.optics.incidentIrradiance,
          relativeIOR: state.optics.lensIOR / state.optics.outsideIOR, colorFilter,
          lightPathsVisible: lightPathsVisible && !artworkHidden, materialsEnabled,
          beamAppearance: { ...beamAppearance },
        }, request)
      },
      render(encoder: GPUCommandEncoder, output: GPUTexture, preview: GPUTexture, vp: Mat4,
        mode: BeamView, steps: number, focus?: FocusSettings, compositionHeight = output.height) {
        const done = steps > 0 && train(encoder, steps)
        prepareDisplay(encoder)
        beams!.setReferenceIrradiance(state.optics.incidentIrradiance)
        scene!.update(vp)
        beams!.render(encoder, output, vp, mode, result, scene!.draw, trainingInProgress, materialsEnabled,
          beamAppearance, focus, compositionHeight)
        const pass = encoder.beginRenderPass({ label: 'Caustic preview', colorAttachments: [{
          view: preview.createView(), clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store',
        }] })
        display!.draw(pass)
        pass.end()
        return done
      },
    }
  } catch (error) {
    destroy()
    throw error
  }
}

export type SceneSession = Awaited<ReturnType<typeof createSceneSession>>
