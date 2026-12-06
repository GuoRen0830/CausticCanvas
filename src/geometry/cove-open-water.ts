import offshoreColor from '../../scene/smugglers-cove/offshore-color.png?inline'
import offshoreNormal from '../../scene/smugglers-cove/offshore-normal.png?inline'
import { sRGBToLinear } from '../color'
import { sceneVertexStride, type SceneGeometry, type SceneMesh } from '../rendering/scene-mesh'

type Edge = { x: number; y: number; z: number; u: number; v: number }
const halfWidth = 7.6, back = -4.5, front = 7.4
const materialName = 'Open water'
// Distances in original harbor model units, measured from the edge of the cove.
const rings = [0, .08, .20, .40, .68, 1, 1.45, 2, 2.8, 3.8, 5, 6.5, 8.5, 11, 15, 20, 27, 38, 54, 76, 110, 155]

function smooth(x: number) {
  const t = Math.min(1, Math.max(0, x))
  return t * t * (3 - 2 * t)
}

function tileFile(url: string, name: string) {
  const bytes = atob(url.slice(url.indexOf(',') + 1))
  return new File([Uint8Array.from(bytes, c => c.charCodeAt(0))], name, { type: 'image/png' })
}

const map = tileFile(offshoreColor, 'offshore-color.png')
const normalMap = tileFile(offshoreNormal, 'offshore-normal.png')

async function readPixels(file: File) {
  const image = await createImageBitmap(file)
  try {
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const ctx = canvas.getContext('2d')!
    ctx.drawImage(image, 0, 0)
    return ctx.getImageData(0, 0, image.width, image.height)
  } finally { image.close() }
}

function extend(data: Float32Array, extra: number | number[]) {
  const joined = new Float32Array(data.length + (typeof extra === 'number' ? extra : extra.length))
  joined.set(data)
  if (typeof extra !== 'number') joined.set(extra, data.length)
  return joined
}

// Densely sampled rings share the original wave heights at the wet perimeter.
// On the dry side the ring meets the terrain skirt at sea level. Append after
// fitting the harbor so its painted raster and original triangle IDs stay stable.
export async function extendCoveWater(geometry: SceneGeometry): Promise<SceneGeometry> {
  const mesh = geometry.mesh, uv = mesh.uvs
  const water = mesh.draws?.find(d => d.material === 'material-1' || d.material?.endsWith('/water') || d.material === 'water')
  const source = water?.material ? geometry.materials?.get(water.material) : undefined
  if (!water || !source?.map || !uv) throw new Error('Missing the harbor water surface or its bathymetry atlas.')
  const atlas = await readPixels(source.map)
  const west = new Map<number, Edge>(), east = new Map<number, Edge>(), south = new Map<number, Edge>()
  const shore = new Map<number, number>()
  for (let j = water.firstIndex; j < water.firstIndex + water.indexCount; j++) {
    const i = mesh.indices[j], u = uv[2*i], v = uv[2*i+1], k = sceneVertexStride*i
    if (u !== 0 && u !== 1 && v !== 0 && v !== 1) continue
    const e = { x: mesh.vertices[k], y: mesh.vertices[k+1], z: mesh.vertices[k+2], u, v }
    if (u === 0) west.set(v, e)
    if (u === 1) east.set(v, e)
    if (v === 0) south.set(u, e)
    if (v === 1) shore.set(u, e.z)
  }
  if (Math.min(west.size, east.size, south.size, shore.size) < 2) throw new Error('Incomplete harbor shoreline.')
  const seaLevel = [...shore.values()].reduce((a, b) => a+b, 0) / shore.size
  const left = west.get(0)!.x, right = east.get(0)!.x
  const scale = (right - left) / (2 * halfWidth), xc = (left + right)/2
  const farY = south.get(0)!.y, nearY = farY - scale*(front-back), yc = (nearY+farY)/2
  const halfDepth = (front - back)/2
  function landSide(x: number, u: number, tip: Edge) {
    return Array.from({ length: 32 }, (_, i) => {
      const y = nearY + (tip.y - nearY)*i/32
      return { x, y, z: seaLevel, u, v: .40 + .60*smooth(1 - (tip.y-y)/(1.2*scale)) }
    })
  }
  const edge: Edge[] = [
    ...Array.from({ length: 128 }, (_, i) => ({ x: left+(right-left)*i/128, y: nearY, z: seaLevel, u:i/128, v:.4 })),
    ...landSide(right, 1, east.get(1)!),
    ...[...east.values()].sort((a,b) => a.y-b.y).slice(0,-1),
    ...[...south.values()].sort((a,b) => b.x-a.x).slice(0,-1),
    ...[...west.values()].sort((a,b) => b.y-a.y),
    ...landSide(left, 0, west.get(1)!).reverse().slice(0,-1),
  ]
  const edgeColors = edge.map(e => {
    const ix = Math.round(e.u*(atlas.width-1)), iy = Math.round((1-e.v)*(atlas.height-1))
    return source.color.map((c, j) => c*sRGBToLinear[atlas.data[(iy*atlas.width+ix)*4+j]])
  })
  const offshore = [42, 89, 104].map(c => sRGBToLinear[c])
  // The inshore and offshore meshes form one optical receiver. Keeping its
  // surface ID lets splats and filtered highlights cross the perimeter.
  const surfaceId = mesh.vertices[sceneVertexStride*mesh.indices[water.firstIndex]+10]
  const vertices: number[] = [], coords: number[] = []
  for (const r of rings) {
    const blend = smooth(r/2.2), swell = smooth(r/1.1)
    for (const [i, e] of edge.entries()) {
      const x = e.x + (e.x-xc)*r/halfWidth, y = e.y + (e.y-yc)*r/halfDepth
      const xm = (x-xc)/scale, zm = (y-yc)/scale
      const a = .68*zm+.23*xm, b = .37*xm-.32*zm
      const height = .019*Math.sin(a)+.013*Math.sin(b)
      const z = e.z + swell*(seaLevel-e.z-scale*height)
      const nx = -swell*(.019*.23*Math.cos(a) + .013*.37*Math.cos(b))
      const ny = -swell*(.019*.68*Math.cos(a) - .013*.32*Math.cos(b))
      const len = Math.hypot(nx, ny, 1)
      const variation = 1 + .055*Math.sin(.38*xm-.27*zm) + .035*Math.sin(.54*zm+.23*xm)
      const color = offshore.map((c,j) => ((1-blend)*edgeColors[i][j]+blend*c*variation)/.6684)
      vertices.push(x, y, z, nx/len, ny/len, -1/len, ...color, 0, surfaceId)
      coords.push(xm/7.4, -zm/7.4)
    }
  }
  const n = edge.length, start = mesh.vertices.length/sceneVertexStride, added = rings.length*n
  const indices = new Uint32Array(mesh.indices.length + (rings.length-1)*n*6)
  indices.set(mesh.indices)
  let at = mesh.indices.length
  for (let j=0; j<rings.length-1; j++) for (let i=0; i<n; i++) {
    const a = start+j*n+i, b = start+j*n+(i+1)%n
    indices.set([a, b, a+n, b, b+n, a+n], at)
    at += 6
  }
  const extended: SceneMesh = {
    ...mesh, vertices: extend(mesh.vertices, vertices), indices, uvs: extend(uv, coords),
    uvs1: mesh.uvs1 && extend(mesh.uvs1, 2*added), tangents: mesh.tangents && extend(mesh.tangents, 4*added),
    draws: [...mesh.draws!, { firstIndex: mesh.indices.length, indexCount: indices.length-mesh.indices.length,
      hasUV:true, material: materialName }],
  }
  const materials = new Map(geometry.materials)
  materials.set(materialName, { color:[1,1,1], vertexColor:true, roughness:.26, map, normalMap })
  return { ...geometry, mesh:extended, materials }
}
