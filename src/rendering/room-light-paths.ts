import type { Mat3, Mat4 } from 'wgpu-matrix'
import type { ForwardResult } from '../contracts'
import { beamVolumeBounds, createBeamVolume } from './beam-volume'
import { createRoomGlass } from './room-glass'
import { createVolumeMarch } from './volume-march'

export interface BeamAppearance {
  width: number   // Additional lateral spread, from 0 to 1.
  density: number // Multiplier on the room's scattering coefficient.
}

export const defaultBeamAppearance: BeamAppearance = { width: 0, density: 1 }

// Each orbit re-integrates the same refracted light field along the new camera rays.
export function createRoomLightPaths(device: GPUDevice, layout: GPUBindGroupLayout, referenceRotation: Mat3, fullResolution = false) {
  const volume = createBeamVolume(device, fullResolution)
  const march = createVolumeMarch(device, fullResolution)
  const glass = createRoomGlass(device, referenceRotation)
  let sampledResult: ForwardResult | undefined
  let sampledFilter: GPUTextureView | undefined
  let sampledCorners: GPUTextureView | undefined
  let sampledColorRevision = 0
  let sampledDuringTraining = false
  let lastUpdate = -Infinity
  let overlay: GPUTexture | undefined
  let overlayView: GPUTextureView
  let lastFog: GPUTextureView | undefined
  let group: GPUBindGroup | undefined

  return {
    prepare(encoder: GPUCommandEncoder, output: GPUTexture, depth: GPUTextureView,
      vp: Mat4, inverseVP: Mat4, result: ForwardResult, offsets: GPUBuffer,
      incidentIrradiance: number, relativeIOR: number, training: boolean, appearance: BeamAppearance,
      colorFilter?: GPUTextureView, colorRevision = 0, corners?: GPUTextureView) {
      const { lens } = result.beams
      const z = result.receiver.z
      const now = performance.now()
      // New evaluations may reuse the same GPU buffers. Limit field rebuilds
      // during optimization, then resolve the settled lens at full density.
      const needsField = sampledResult !== result || sampledFilter !== colorFilter ||
        sampledColorRevision !== colorRevision || (sampledDuringTraining && !training)
      const updateDue = needsField && (!training || now - lastUpdate >= 100)
      if (appearance.density > 0 && (sampledCorners !== corners || updateDue)) {
        volume.update(encoder, result, offsets, z, training, colorFilter, corners, incidentIrradiance)
        sampledResult = result
        sampledFilter = colorFilter
        sampledCorners = corners
        sampledColorRevision = colorRevision
        sampledDuringTraining = training
        lastUpdate = now
      }
      const width = appearance.density > 0 ? appearance.width : 0
      const fog = march.render(encoder, output.width, output.height, depth, volume.viewForWidth(encoder, width),
        volume.sampler, inverseVP, beamVolumeBounds(result, z), [lens.sizeX, lens.sizeY], z, incidentIrradiance,
        relativeIOR, [result.receiver.sizeX, result.receiver.sizeY], width, appearance.density, volume.textureView)
      if (!overlay || overlay.width !== output.width || overlay.height !== output.height) {
        overlay?.destroy()
        overlay = device.createTexture({
          label: 'Room glass overlay', size: [output.width, output.height],
          format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        })
        overlayView = overlay.createView()
        group = undefined
      }
      const pass = encoder.beginRenderPass({
        label: 'Room glass',
        colorAttachments: [{ view: overlayView, loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }],
        depthStencilAttachment: { view: depth, depthReadOnly: true },
      })
      glass.draw(pass, vp, lens, offsets, relativeIOR)
      pass.end()
      if (!group || fog !== lastFog) {
        group = device.createBindGroup({ layout, entries: [
          { binding: 3, resource: fog }, { binding: 4, resource: overlayView },
        ] })
        lastFog = fog
      }
      return group
    },
    destroy() {
      overlay?.destroy()
      glass.destroy()
      march.destroy()
      volume.destroy()
    },
  }
}
