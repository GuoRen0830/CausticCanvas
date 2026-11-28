import type { HarborMesh } from './cove-quayside'

type Point = [number, number, number]
type UV = [number, number]
type Surface = (u: number, v: number) => Point
type Domain = [uMin: number, uMax: number, vMin: number, vMax: number]

// Keep the material chart and its smooth normal independent of how a panel is
// tessellated. Only the caller's declared boundaries (e.g. tile lips) are hard.
export function surfacePatch(surface: Surface, u0: number, u1: number, v0: number, v1: number,
  outward: Point, chart: (p: Point, u: number, v: number) => UV, domain?: Domain) {
  const corners: UV[] = [[u0,v0],[u1,v0],[u1,v1],[u0,v1]]
  const points = corners.map(([u,v]) => surface(u,v))
  const normals = corners.map(([u,v]): Point => {
    const step = 0.0001
    const a = surface(domain ? Math.max(domain[0],u-step) : u-step,v)
    const b = surface(domain ? Math.min(domain[1],u+step) : u+step,v)
    const c = surface(u,domain ? Math.max(domain[2],v-step) : v-step)
    const d = surface(u,domain ? Math.min(domain[3],v+step) : v+step)
    const dx = b[0]-a[0], dy = b[1]-a[1], dz = b[2]-a[2]
    const ex = d[0]-c[0], ey = d[1]-c[1], ez = d[2]-c[2]
    const x = dy*ez-dz*ey, y = dz*ex-dx*ez, z = dx*ey-dy*ex
    const sign = x*outward[0]+y*outward[1]+z*outward[2] < 0 ? -1 : 1
    const length = Math.hypot(x,y,z)
    if (length < 1e-16) {
      const fallback = Math.hypot(...outward) || 1
      return [outward[0]/fallback,outward[1]/fallback,outward[2]/fallback]
    }
    const scale = sign / length
    return [x*scale,y*scale,z*scale]
  })
  return { points, normals, uvs: corners.map(([u,v],i) => chart(points[i],u,v)) }
}

export function curvedPanel(mesh: HarborMesh, material: string, surface: Surface,
  u0: number, u1: number, v0: number, v1: number, outward: Point, chart: (u: number, v: number) => UV) {
  const patch = surfacePatch(surface,u0,u1,v0,v1,outward,(_,u,v)=>chart(u,v))
  mesh.face(material,patch.points,outward,patch.normals,patch.uvs)
}
