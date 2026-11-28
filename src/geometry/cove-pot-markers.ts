import { HarborMesh } from './cove-quayside'
import { shoreHeight } from './cove-shore'

type Point = [number, number, number]
type Ring = [height: number, radius: number, finish: string]
const red = 'vermilion buoy paint', cream = 'ivory buoy paint', cork = 'oiled cork'

// Rings share a tilted axis. The larger pear-shaped float sits upright, while
// the smaller corks are threaded lengthwise onto the floating ground line.
function lathe(mesh: HarborMesh, center: Point, axis: Point, rings: Ring[], sides: number) {
  const length = Math.hypot(...axis), [a,b,c] = axis.map(v => v / length)
  const h = Math.hypot(a,c)
  const u: Point = h > 0 ? [c / h, 0, -a / h] : [1,0,0]
  const v: Point = [b*u[2], c*u[0]-a*u[2], -b*u[0]]
  const radial = Array.from({ length:sides }, (_,j):Point => {
    const angle = 2*Math.PI*j/sides, cs = Math.cos(angle), sn = Math.sin(angle)
    return [cs*u[0]+sn*v[0], cs*u[1]+sn*v[1], cs*u[2]+sn*v[2]]
  })
  // A monotone cubic rounds the shoulders without overshooting the authored
  // shape. The red and ivory paint boundaries stay at their original heights.
  const slopes = rings.slice(1).map(([t,r],i) => (r-rings[i][1])/(t-rings[i][0]))
  const tangents = rings.map((_,i) => {
    const left = slopes[Math.max(0,i-1)], right = slopes[Math.min(i,slopes.length-1)]
    return left*right > 0 ? 2*left*right/(left+right) : 0
  })
  const profile = [{ t:rings[0][0], r:rings[0][1], slope:tangents[0], material:rings[0][2] }]
  for (let i=0; i<rings.length-1; i++) {
    const [t0,r0] = rings[i], [t1,r1,material] = rings[i+1], dt=t1-t0
    const m0=dt*tangents[i], m1=dt*tangents[i+1]
    const quadratic=3*(r1-r0)-2*m0-m1, cubic=2*(r0-r1)+m0+m1
    for (const s of [0.5,1]) profile.push({
      t:t0+s*dt, r:r0+s*(m0+s*(quadratic+s*cubic)),
      slope:(m0+s*(2*quadratic+3*s*cubic))/dt, material,
    })
  }
  const sections = profile.map(({t,r,slope}) => ({
    points: radial.map(([x,y,z]):Point => [center[0]+t*a+r*x,center[1]+t*b+r*y,center[2]+t*c+r*z]),
    normals: radial.map(([x,y,z]):Point => {
      const d=Math.hypot(1,slope)
      return [(x-a*slope)/d,(y-b*slope)/d,(z-c*slope)/d]
    }),
  }))
  mesh.face(profile[0].material,sections[0].points,[-a,-b,-c])
  // Wrap once around the marker. Keep the longitudinal texel scale relative
  // to its circumference so the enamel doesn't change scale across a stripe.
  const circumference = 2*Math.PI*Math.max(...rings.map(row => row[1]))
  let v0=0
  for (let i=1; i<sections.length; i++) {
    const bottom=sections[i-1], top=sections[i]
    const v1=v0+Math.hypot(profile[i].t-profile[i-1].t, profile[i].r-profile[i-1].r)/circumference
    for (let j = 0; j < sides; j++) {
      const k=(j+1)%sides, lo=j/sides, hi=(j+1)/sides
      mesh.face(profile[i].material,[bottom.points[j],bottom.points[k],top.points[k],top.points[j]],radial[j],
        [bottom.normals[j],bottom.normals[k],top.normals[k],top.normals[j]],[[lo,v0],[hi,v0],[hi,v1],[lo,v1]])
    }
    v0=v1
  }
  mesh.face(profile.at(-1)!.material,sections.at(-1)!.points,[a,b,c])
}

export function makeCovePotMarkers() {
  const mesh = new HarborMesh()
  const pear: Ring[] = [[-0.16,0.075,red],[-0.10,0.166,red],[0.02,0.214,red],
    [0.095,0.208,red],[0.165,0.185,cream],[0.23,0.148,red],[0.33,0.075,red],
    [0.374,0.045,cream],[0.414,0.044,cream]]
  lathe(mesh, [-2.42,0,3.19], [0.14,1,-0.09], pear, 36)
  mesh.beam('hemp rope', [-2.38,0.39,3.15], [-2.37,0.464,3.13], 0.018,0.018)
  mesh.beam('hemp rope', [-2.37,0.464,3.13], [-2.33,0.40,3.15], 0.018,0.018)

  const line: Point[] = [[-2.42,0.015,3.20],[-2.71,0.012,3.27],[-2.93,0.015,3.34],
    [-3.16,0.016,3.36],[-3.33,0.013,3.35],[-3.58,0.015,3.31],[-3.79,-0.013,3.26]]
  for (let i = 1; i < line.length; i++) mesh.beam('hemp rope', line[i-1], line[i], 0.015,0.015)
  for (const [i, size] of [[2,1],[5,0.77]]) {
    ++mesh.object
    const p = line[i], prev = line[i-1], axis: Point = [p[0]-prev[0],0,p[2]-prev[2]]
    const rings: Ring[] = [[-0.115,0.035,cork],[-0.08,0.078,cork],[-0.035,0.085,cream],
      [0.055,0.083,cork],[0.096,0.057,cork],[0.11,0.034,cork]]
    lathe(mesh, p, axis, rings.map(([t,r,m]) => [t*size,r*size,m]), 20)
  }

  // Spare gear hangs on the free end of the net rack's ridge.
  ++mesh.object
  const ridge = Math.max(shoreHeight(-3.06,-2.89), shoreHeight(-0.40,-2.89)) + 1.17
  const hang: Point = [-3.17,ridge-0.45,-2.815]
  lathe(mesh, hang, [0,1,0], pear.map(([t,r,m]) => [t*0.68,r*0.68,m]), 28)
  mesh.beam('hemp rope', [-3.17,ridge-0.17,-2.815], [-3.17,ridge+0.031,-2.89], 0.016,0.016)
  const result = mesh.finish()
  result.materials.set(red, { color: [0.59,0.091,0.040], roughness: 0.36 })
  result.materials.set(cream, { color: [0.82,0.70,0.48], roughness: 0.45 })
  result.materials.set(cork, { color: [0.43,0.237,0.099], roughness: 0.67 })
  return result
}
