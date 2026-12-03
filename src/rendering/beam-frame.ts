import { mat3, mat4, type Mat4 } from 'wgpu-matrix'
import type { LensState } from '../contracts'

export type EnvironmentColor = readonly [number, number, number]
export const beamFrameFloats = 60
const white: EnvironmentColor = [1, 1, 1]

interface FrameLighting {
  environmentLight: number
  environmentColor?: EnvironmentColor
  incidentIrradiance: number
  exposure: number
  colorFilter?: GPUTextureView
  materialsEnabled?: boolean
}

// Shared binary layout with Frame in beam-common.wgsl. Each renderer owns its
// uniform and scratch matrices so an export can use a different projection.
export function createBeamFrame(device: GPUDevice, opticalToWorld: Mat4, label: string, referenceFromOptical?: Mat4) {
  const data = new Float32Array(beamFrameFloats)
  const words = new Uint32Array(data.buffer)
  const localVP = data.subarray(0, 16), inverseLocalVP = data.subarray(16, 32)
  const referenceRotation = data.subarray(48, 60)
  if (referenceFromOptical) mat3.fromMat4(referenceFromOptical, referenceRotation)
  else mat3.identity(referenceRotation)
  const uniform = device.createBuffer({ label, size: data.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  return {
    uniform, localVP, inverseLocalVP, referenceRotation,
    update(viewProjection: Mat4, lens: Readonly<LensState>, width: number, height: number, mode: number,
      lighting: FrameLighting) {
      mat4.multiply(viewProjection, opticalToWorld, localVP)
      mat4.inverse(localVP, inverseLocalVP)
      words.set([lens.columns, lens.rows], 32)
      data.set([lens.sizeX, lens.sizeY, lighting.environmentLight, Math.max(lighting.incidentIrradiance, 1e-6),
        width, height], 34)
      words[40] = mode
      data[41] = lighting.exposure
      words[42] = Number(!!lighting.colorFilter) | (lighting.materialsEnabled === false ? 2 : 0)
      data[43] = lens.flatThickness ?? 0
      data.set(lighting.environmentColor ?? white, 44)
      device.queue.writeBuffer(uniform, 0, data)
    },
    destroy() { uniform.destroy() },
  }
}
