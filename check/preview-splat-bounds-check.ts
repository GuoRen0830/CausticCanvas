import apertureUV from '../src/rendering/shaders/aperture-uv.wgsl?raw'
import frame from '../src/rendering/shaders/beam-common.wgsl?raw'
import hitTypes from '../src/rendering/shaders/scene-hit.wgsl?raw'
import coverage from '../src/rendering/shaders/pixel-coverage.wgsl?raw'
import splat from '../src/rendering/shaders/hit-splat.wgsl?raw'

// Rasterize the same clipped footprints twice. The reference integrates the
// whole bounding rectangle; the optimized draw uses the production bounds
// and edge tests. The second channel counts candidate fragments.
export async function checkPreviewSplatBounds(device: GPUDevice, report: (line: string) => void) {
  const size = 64
  const shader = device.createShaderModule({ code: [apertureUV, frame, hitTypes, coverage, splat, `
    struct Shape { a: vec2f, b: vec2f, c: vec2f, d: vec2f }
    @group(0) @binding(7) var<uniform> shape: Shape;
    override optimized: bool;
    @vertex fn boundsVS(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
      let s = shape;
      let lo = min(min(s.a,s.b),min(s.c,s.d)); let hi = max(max(s.a,s.b),max(s.c,s.d));
      let box = mix(floor(lo),ceil(hi),vec2f(f32(i & 1u),f32(i >> 1u)));
      let p = select(box,candidateVertex(s.a,s.b,s.c,s.d,lo,hi,i),optimized);
      return vec4f((p/${size}.0)*vec2f(2,-2) + vec2f(-1,1),0,1);
    }
    @fragment fn areaFS(@builtin(position) p: vec4f) -> @location(0) vec2f {
      let s = shape; let o = floor(p.xy);
      var area = select(-1.0,coarseCoverage(s.a,s.b,s.c,s.d,p.xy),optimized);
      if (area < 0.0) {
        area = pixelCoverage(s.a-o,s.b-o,s.c-o);
        if (any(s.c != s.d)) { area += pixelCoverage(s.a-o,s.c-o,s.d-o); }
      }
      return vec2f(area,1.0);
    }`].join('\n') })
  const pipelines = await Promise.all([0,1].map(optimized => device.createRenderPipelineAsync({
    layout: 'auto', primitive: { topology: 'triangle-strip' },
    vertex: { module: shader, entryPoint: 'boundsVS', constants: { optimized } },
    fragment: { module: shader, entryPoint: 'areaFS', constants: { optimized }, targets: [{ format: 'rg32float' }] },
  })))
  const params = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const groups = pipelines.map(pipe => device.createBindGroup({ layout: pipe.getBindGroupLayout(0),
    entries: [{ binding: 7, resource: { buffer: params } }] }))
  const output = device.createTexture({ size: [size,size], format: 'rg32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC })
  const view = output.createView(), frameBytes = size*size*8
  const read = device.createBuffer({ size: 2*frameBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
  const fixtures = [
    [-40,-10, 95,84.2, 2,19.5, 2,19.5],         // grazing x-major triangle
    [4.5,-22, 5,-22, 63.6,93, 60,89.4],         // clipped y-major quad
    [-24,84.7, 89,-36, 18,40.9, 18,40.9],       // negative slope
    [-5.7,-3.2, 7.5,60.4, 74.1,63.6, 67,12.1], // wide, clockwise quad
  ]
  let candidates = 0, referenceCandidates = 0, lit = 0
  try {
    for (const shape of fixtures) {
      device.queue.writeBuffer(params, 0, new Float32Array(shape))
      const encoder = device.createCommandEncoder()
      for (const [i,pipeline] of pipelines.entries()) {
        const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store',
          clearValue: [0,0,0,0] }] })
        pass.setPipeline(pipeline)
        pass.setBindGroup(0,groups[i])
        pass.draw(4)
        pass.end()
        encoder.copyTextureToBuffer({ texture: output }, { buffer: read, offset: i*frameBytes, bytesPerRow: size*8 }, [size,size])
      }
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const values = new Float32Array(read.getMappedRange()), second = frameBytes/4
      for (let i=0; i<second; i+=2) {
        const expected = values[i], actual = values[i+second]
        if ((expected > 0 && !actual) || !(Math.abs(actual-expected) < 1e-4)) {
          throw new Error(`Grazing footprint changed pixel coverage from ${expected} to ${actual}.`)
        }
        if (expected > 0) lit++
        candidates += values[i+second+1]
        referenceCandidates += values[i+1]
      }
      read.unmap()
    }
    if (!lit || candidates >= 0.5*referenceCandidates) throw new Error('Large slivers retained excessive raster bounds.')
    report(`Grazing splats preserved ${lit} covered pixels with ${candidates}/${referenceCandidates} candidate fragments.`)
  } finally { params.destroy(); output.destroy(); read.destroy() }
}
