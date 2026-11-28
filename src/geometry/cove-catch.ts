import type { HarborMesh } from './cove-quayside'

type Point = [number, number, number]
const ochre = 'fish market marigold', silver = 'fish market silver', mackerel = 'fish market mackerel'

// The catch has a dark dorsal half, pale belly and a forked, pinched tail.
// The same little model is turned upright to hang as the fishmonger's sign.
export function fish(mesh: HarborMesh, origin: Point, length: number, heading: number, sign = false) {
  const [x,y,z] = origin, co = Math.cos(heading), si = Math.sin(heading)
  const transform = (s: number, w: number, h: number): Point => sign
    ? [x+length*s,y+length*w,z+length*h]
    : [x+length*(s*co-w*si),y+length*h,z+length*(s*si+w*co)]
  const normal = (s: number, w: number, h: number): Point => sign ? [s,w,h] : [s*co-w*si,h,s*si+w*co]
  const sections = [[-0.30,0.026,0.016],[-0.245,0.035,0.022],[-0.165,0.071,0.044],
    [-0.055,0.103,0.060],[0.072,0.116,0.070],[0.16,0.111,0.072],
    [0.25,0.093,0.063],[0.33,0.067,0.047],[0.40,0.035,0.028],[0.44,0.010,0.010]]
  const sides=16, step=2*Math.PI/sides
  const rings = sections.map(([s,w,h],i) => {
    const prev=sections[Math.max(0,i-1)], next=sections[Math.min(sections.length-1,i+1)]
    const dw=(next[1]-prev[1])/(next[0]-prev[0]), dh=(next[2]-prev[2])/(next[0]-prev[0])
    return Array.from({length:sides}, (_,j) => {
      const cw=Math.cos(j*step), sh=Math.sin(j*step)
      const ns=-(dw*cw*cw/w+dh*sh*sh/h), nw=cw/w, nh=sh/h
      const scale=Math.hypot(ns,nw,nh)
      return {p:transform(s,w*cw,h*sh), n:normal(ns/scale,nw/scale,nh/scale)}
    })
  })
  for (let i = 1; i < rings.length; i++) for (let j = 0; j < sides; j++) {
    const k = (j+1)%sides, a = (j+0.5)*step
    const band=[rings[i-1][j],rings[i][j],rings[i][k],rings[i-1][k]]
    const u0=sections[i-1][0]+0.3, u1=sections[i][0]+0.3, v0=j/sides, v1=(j+1)/sides
    mesh.face(sign ? ochre : Math.cos(a) > 0 ? mackerel : silver,
      band.map(v => v.p), normal(0,Math.cos(a),Math.sin(a)), band.map(v => v.n),
      [[u0,v0],[u1,v0],[u1,v1],[u0,v1]])
  }
  mesh.face(sign ? ochre : mackerel,rings[0].map(v => v.p),normal(-1,0,0))
  mesh.face(sign ? ochre : silver,rings.at(-1)!.map(v => v.p),normal(1,0,0))

  // The iris hugs the cheek and the pupil domes out slightly. Build at the
  // cheek's actual slope, on both flanks, including the hanging market sign.
  for (const flank of [-1,1]) {
    const eye=(s:number,w:number,rise:number):Point => {
      const t=(s-0.25)/0.08, width=0.093-0.026*t, depth=0.063-0.016*t
      return transform(s,w,flank*(depth*Math.sqrt(1-(w/width)**2)+rise))
    }
    const cx=0.286, cy=0.016, radius=0.019
    const rim=Array.from({length:12},(_,j) => {
      const dx=radius*Math.cos(j*Math.PI/6), dy=radius*Math.sin(j*Math.PI/6)
      return {outer:eye(cx+dx,cy+dy,0.0004),inner:eye(cx+0.62*dx,cy+0.62*dy,0.0028)}
    })
    const peak=eye(cx,cy,0.0065), outward=normal(0.20,0.13,flank)
    for (let j=0;j<rim.length;j++) {
      const a=rim[j], b=rim[(j+1)%rim.length]
      mesh.face(sign ? ochre : silver,[a.outer,b.outer,b.inner,a.inner],outward)
      mesh.face('fish eye',[a.inner,b.inner,peak],outward)
    }
  }
  for (const side of [-1,1]) {
    const base = transform(-0.28,0.008*side,0), tip = transform(-0.52,0.145*side,0)
    const notch = transform(-0.46,0,0), top = transform(-0.415,0.04*side,0.018), low = transform(-0.415,0.04*side,-0.018)
    const outline = [base,tip,notch]
    for (let i = 0; i < outline.length; i++) {
      const j = (i+1)%outline.length
      mesh.face(sign ? ochre : silver,[outline[i],outline[j],top],normal(0,0,1))
      mesh.face(sign ? ochre : silver,[outline[i],outline[j],low],normal(0,0,-1))
    }
  }
}
