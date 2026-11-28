import { createCornerProjection } from '../src/rendering/corner-projection'
import { buildSceneBvh } from '../src/rendering/scene-bvh'
import cornerRay from '../src/rendering/shaders/corner-ray.wgsl?raw'

export async function checkCornerProjection(device: GPUDevice, report: (line: string) => void) {
  const columns = 5, rows = 3, count = columns * rows, eta = 1.5
  const objects: { destroy(): void }[] = []
  function keep<T extends { destroy(): void }>(value: T) { objects.push(value); return value }
  function buffer(size: number, usage: GPUBufferUsageFlags) {
    return keep(device.createBuffer({ size, usage }))
  }
  const heights = new Float32Array(count), offsets = new Float32Array(count * 2)
  const offsetX = 0.019, offsetY = -0.024
  offsets.set([offsetX,offsetY], 2 * (columns + 2))
  const x = (i: number) => i % columns / (columns - 1) - 0.5 + offsets[2*i]
  const y = (i: number) => Math.floor(i/columns) / (rows - 1) - 0.5 + offsets[2*i+1]
  const fill = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  const hb = buffer(heights.byteLength, fill), ob = buffer(offsets.byteLength, fill)
  const field = { lens: { columns, rows, sizeX: 1, sizeY: 1, heightBuffer: hb }, buffer: hb }
  const bvh = buildSceneBvh({ vertices: new Float32Array([[-3,-3],[0,5],[5,-3]]
    .flatMap(([a,b]) => [a,b,1,0,0,-1,1,1,1,0,1])), indices: new Uint32Array([0,1,2]) })
  const triangles = buffer(bvh.triangles.byteLength, fill), nodes = buffer(bvh.nodes.byteLength, fill)
  device.queue.writeBuffer(triangles, 0, bvh.triangles)
  device.queue.writeBuffer(nodes, 0, bvh.nodes)
  device.queue.writeBuffer(ob, 0, offsets)
  const bytes = count * 16, output = buffer(bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
  const read = buffer(bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
  const origins = new Float32Array(4*count), source = buffer(origins.byteLength,fill)
  const inspect = device.createComputePipeline({ layout: 'auto', compute: {
    module: device.createShaderModule({ code: cornerRay + `
      @group(0) @binding(0) var input: texture_2d<u32>;
      @group(0) @binding(1) var<storage,read_write> result: array<vec4f>;
      @group(0) @binding(2) var<storage,read> source: array<vec4f>;
      @compute @workgroup_size(1) fn inspect(@builtin(global_invocation_id) p: vec3u) {
        let id = p.x + p.y*textureDimensions(input).x;
        let r = decodeCornerRay(textureLoad(input, p.xy, 0), source[id].xyz);
        result[id] = vec4f(r.direction, select(0.0,r.distance,r.hit != 0u));
      }` }), entryPoint: 'inspect' } })
  const projection = keep(createCornerProjection(device))
  async function sample(height: (x: number, y: number) => number, hasScene = true) {
    for (let i = 0; i < count; i++) {
      heights[i] = height(x(i),y(i))
      origins.set([x(i),y(i),heights[i]],4*i)
    }
    device.queue.writeBuffer(hb, 0, heights)
    device.queue.writeBuffer(source, 0, origins)
    const encoder = device.createCommandEncoder()
    const view = projection.encode(encoder, field, ob, eta, hasScene ? triangles : undefined, hasScene ? nodes : undefined)
    const pass = encoder.beginComputePass()
    pass.setPipeline(inspect)
    pass.setBindGroup(0, device.createBindGroup({ layout: inspect.getBindGroupLayout(0), entries: [
      {binding:0, resource:view}, {binding:1, resource:{buffer:output}}, {binding:2, resource:{buffer:source}} ] }))
    pass.dispatchWorkgroups(columns,rows)
    pass.end()
    encoder.copyBufferToBuffer(output, 0, read, 0, bytes)
    device.queue.submit([encoder.finish()])
    await read.mapAsync(GPUMapMode.READ)
    const values = new Float32Array(read.getMappedRange().slice(0))
    read.unmap()
    return values
  }
  const near = (actual: number, expected: number) => {
    if (!(Math.abs(actual - expected) < 1e-5)) throw new Error(`Corner projection: expected ${expected}, received ${actual}`)
  }
  function refractedPlane(ax: number, ay: number) {
    const nz = 1/Math.hypot(ax,ay,1), f = Math.sqrt(1-eta*eta*(1-nz*nz)) - eta*nz
    return [-f*nz*ax, -f*nz*ay, eta+f*nz]
  }
  try {
    const ax = 0.13, ay = -0.2
    const xyz = (u: number,v: number) => 0.22 + ax*u + ay*v
    const direction = refractedPlane(ax,ay)
    const tilted = await sample(xyz)
    for (let i=0; i<count; i++) {
      direction.forEach((value,k) => near(tilted[i*4+k],value))
      near(tilted[i*4+3],(1-xyz(x(i),y(i)))/direction[2])
    }
    const tir = await sample(u => 0.05 + 2*u)
    for (const value of tir) near(value,0)
    const contact = await sample(() => 1 - 2e-7)
    for (const value of contact) near(value,0)
    const oblique = await sample(u => 0.45 + 0.88*u)
    for (let i=0; i<count; i++) {
      refractedPlane(0.88,0).forEach((v,k) => near(oblique[4*i+k],v))
      near(oblique[4*i+3],(1-heights[i])/oblique[4*i+2])
    }
    const absent = await sample(() => 0.02,false)
    near(absent[2],1)
    near(absent[3],0)
    const crease = await sample(u => 0.05 + 0.7*Math.abs(u))
    near(crease[2*4+2],0) // Top boundary vertex on the ridge.
    near(crease[2],refractedPlane(-0.7,0)[2])
    offsets.fill(0)
    device.queue.writeBuffer(ob, 0, offsets)
    const quadratic = await sample((u,v) => 0.15 + 0.14*(u*u+v*v))
    for (let i = 0; i < count; i++) {
      if (Math.abs(x(i)) === 0.5 || Math.abs(y(i)) === 0.5) {
        refractedPlane(0.28*x(i),0.28*y(i)).forEach((value,k) => near(quadratic[4*i+k],value))
      }
    }
    report('Shared-corner hits match Snell on displaced and curved apertures, including boundary slopes and oblique rays. Creases, near-contact hits and TIR fall back safely.')
  } finally { for (const resource of objects) resource.destroy() }
}
