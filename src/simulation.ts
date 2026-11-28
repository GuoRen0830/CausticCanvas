import type {
  AppState,
  ForwardModel,
  ForwardResult,
  LensOptimizer,
} from './contracts'

// Modules own resources; the caller delivers targets and submits GPU commands.
export function createSimulation(
  state: AppState,
  forward: ForwardModel,
  optimizer?: LensOptimizer,
) {
  function runSteps(encoder: GPUCommandEncoder, steps: number) {
    if (!Number.isSafeInteger(steps) || steps < 0) {
      throw new Error('Optimization steps must be a non-negative safe integer.')
    }

    if (steps > 0 && !optimizer) throw new Error('Optimization steps require an optimizer.')

    let lens = { ...state.lens }
    const optics = { ...state.optics }
    const receiver = { ...state.receiver }
    let done = false
    let preview: ForwardResult | undefined

    if (optimizer) {
      for (let step = 0; step < steps; step++) {
        const update = optimizer.encodeStep(encoder, { lens, optics, receiver })
        lens = update.lens
        done = update.done
        preview = update.preview
        if (done) break
      }
    }
    return { input: { lens, optics, receiver }, preview: done ? undefined : preview, done }
  }

  return {
    // Coarse steps only update lens heights. Trace the full scene once when
    // the new lens is presented, even when the steps are submitted separately.
    train(encoder: GPUCommandEncoder, steps: number) {
      const { input, preview, done } = runSteps(encoder, steps)
      state.lens = input.lens
      return { preview, done }
    },
    encode(encoder: GPUCommandEncoder, steps = 0) {
      const { input, preview, done } = runSteps(encoder, steps)
      const result = preview ?? forward.encode(encoder, input)

      state.lens = input.lens
      return { result, done }
    },
  }
}
