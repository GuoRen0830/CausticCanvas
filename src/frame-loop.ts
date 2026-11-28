interface FrameLoopOptions {
  maxStepsPerFrame: number
  onError(error: unknown): void
  training?: {
    step(): GPUCommandBuffer
    prepareDisplay(): GPUCommandBuffer
  }
}

export function createFrameLoop(
  device: GPUDevice,
  encodeFrame: (steps: number) => GPUCommandBuffer,
  { maxStepsPerFrame, onError, training }: FrameLoopOptions,
) {
  if (!Number.isSafeInteger(maxStepsPerFrame) || maxStepsPerFrame < 1) {
    throw new Error('Frame step limit must be a positive safe integer.')
  }

  let frameId: number | null = null
  let gpuBusy = false
  let dirty = false
  let running = false
  let paused = false
  let disposed = false
  let stage: 'idle' | 'training' | 'prepare' | 'display' = 'idle'
  let remainingSteps = 0

  function schedule() {
    if (disposed || paused || gpuBusy || frameId !== null || (!dirty && !running && stage === 'idle')) return
    frameId = requestAnimationFrame(tick)
  }

  function destroy() {
    disposed = true
    running = false
    dirty = false
    if (frameId !== null) cancelAnimationFrame(frameId)
    frameId = null
  }

  function fail(error: unknown) {
    if (disposed) return
    destroy()
    onError(error)
  }

  function tick() {
    frameId = null
    if (disposed || paused || (!dirty && !running && stage === 'idle')) return

    // After a brush or camera edit, present the latest completed step before
    // doing another one. A pause (e.g. Export) keeps the presentation pending.
    if (stage === 'training' && (!running || dirty)) stage = 'prepare'
    dirty = false
    gpuBusy = true

    try {
      let commands: GPUCommandBuffer
      if (training && running && stage === 'idle') {
        remainingSteps = maxStepsPerFrame
        stage = 'training'
      }
      if (training && stage === 'training') {
        commands = training.step()
        if (--remainingSteps === 0 || !running) stage = 'prepare'
      } else if (training && stage === 'prepare') {
        commands = training.prepareDisplay()
        stage = 'display'
      } else {
        stage = 'idle'
        commands = encodeFrame(running && !training ? maxStepsPerFrame : 0)
      }
      device.queue.submit([commands])

      // Bound queued GPU work without blocking input events or reading results back.
      void device.queue.onSubmittedWorkDone().then(
        () => {
          gpuBusy = false
          schedule()
        },
        fail,
      )
    } catch (error) {
      fail(error)
    }
  }

  return {
    setPaused(value: boolean) {
      paused = value
      if (paused && frameId !== null) {
        cancelAnimationFrame(frameId)
        frameId = null
      }
      schedule()
    },

    requestFrame() {
      if (disposed) return
      // Coalesce changes while a frame is scheduled or the GPU is busy.
      dirty = true
      schedule()
    },

    setRunning(value: boolean) {
      if (disposed) return
      running = value
      schedule()
    },

    destroy,
  }
}
