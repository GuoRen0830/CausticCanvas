import limestone from '../../scene/smugglers-cove/quay-limestone.png?inline'
import stoneRoughness from '../../scene/smugglers-cove/quay-stone-roughness.png?inline'
import timber from '../../scene/smugglers-cove/quay-timber.png?inline'
import sailcloth from '../../scene/smugglers-cove/lug-sailcloth.png?inline'
import { sceneVertexStride, type SceneMaterial, type SceneMesh } from '../rendering/scene-mesh'
import { shoreHeight } from './cove-shore'

type Point = [number, number, number]
const subtract = (a: Point, b: Point): Point => [a[0]-b[0], a[1]-b[1], a[2]-b[2]]
const cross = (a: Point, b: Point): Point => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
const dot = (a: Point, b: Point) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
function unit(v: Point): Point {
  const length = Math.hypot(...v)
  return [v[0]/length, v[1]/length, v[2]/length]
}

export const quayLevel = 0.80, quayFront = -1.47
const stairDepth = 0.26, stairCount = 4
export const pierApproach = { x: 2.57, z: quayFront + stairCount * stairDepth }

// Planar dressed faces share one UV frame across the entire cap. A narrow
// sloping shoulder and four differently clipped corners take real highlights.
export function dressedStone(mesh: HarborMesh, material: string, corners: Point[], thickness: number, bevel: number) {
  const [a,b,c,d] = corners
  const span = Math.hypot(b[0]-a[0],b[2]-a[2]), depth = Math.hypot(d[0]-a[0],d[2]-a[2])
  const seed = a[0]*17.7 + a[2]*39.3
  const clips = corners.map((_,i) => bevel*(1.0+2.6*Math.sin(seed+1.9*i)**6))
  function ring(inset: number, drop: number): Point[] {
    const lo = inset/span, near = inset/depth, hi = 1-lo, far = 1-near
    const ux = clips.map(size => Math.min(0.14, size/span)), vz = clips.map(size => Math.min(0.16, size/depth))
    const plan = [[lo+ux[0],near], [hi-ux[1],near], [hi,near+vz[1]], [hi,far-vz[2]],
      [hi-ux[2],far], [lo+ux[3],far], [lo,far-vz[3]], [lo,near+vz[0]]]
    return plan.map(([u,v]): Point => [0,1,2].map(k =>
      (1-v)*((1-u)*a[k]+u*b[k])+v*((1-u)*d[k]+u*c[k]) - (k===1 ? drop : 0)) as Point)
  }
  const top = ring(bevel,0), shoulder = ring(0,bevel*0.8), bottom = ring(0,thickness)
  mesh.face(material,top,[0,1,0])
  mesh.face(material,bottom,[0,-1,0])
  const center = corners.reduce((sum,p) => [sum[0]+0.25*p[0],0,sum[2]+0.25*p[2]] as Point,[0,0,0] as Point)
  for (let i=0; i<top.length; i++) {
    const j=(i+1)%top.length
    const out: Point = [shoulder[i][0]+shoulder[j][0]-2*center[0],0,shoulder[i][2]+shoulder[j][2]-2*center[2]]
    mesh.face(material,[bottom[i],bottom[j],shoulder[j],shoulder[i]],out)
    mesh.face(material,[shoulder[i],shoulder[j],top[j],top[i]],[0,1,0])
  }
}

// Flush iron cramps tie adjacent coping stones together. Their splayed ends
// seat in the stone and only a slim iron bridge is exposed over the joint.
export function stoneCramp(mesh: HarborMesh, a: Point, b: Point) {
  const dx=b[0]-a[0], dz=b[2]-a[2], length=Math.hypot(dx,dz)
  const edge=(t: number, across: number, below=0): Point =>
    [a[0]+t*dx-across*dz/length,a[1]+t*(b[1]-a[1])-below,a[2]+t*dz+across*dx/length]
  const profile = [[0,0.027],[0.16,0.027],[0.26,0.014],[0.74,0.014],[0.84,0.027],[1,0.027]]
  for (let i=1; i<profile.length; i++) {
    const [t0,w0]=profile[i-1], [t1,w1]=profile[i]
    mesh.face('wrought iron',[edge(t0,-w0),edge(t1,-w1),edge(t1,w1),edge(t0,w0)],[0,1,0])
    mesh.face('wrought iron',[edge(t0,-w0,0.014),edge(t1,-w1,0.014),edge(t1,w1,0.014),edge(t0,w0,0.014)],[0,-1,0])
    for (const s of [-1,1]) mesh.face('wrought iron',
      [edge(t0,s*w0),edge(t1,s*w1),edge(t1,s*w1,0.014),edge(t0,s*w0,0.014)],[-s*dz,0,s*dx])
  }
  for (const t of [0,1]) mesh.face('wrought iron',
    [edge(t,-0.027),edge(t,0.027),edge(t,0.027,0.014),edge(t,-0.027,0.014)],[(2*t-1)*dx,0,(2*t-1)*dz])
}

export function makeQuayside(deckY: number) {
  const mesh = new HarborMesh()
  const left = 0.39, right = 5.84, back = -3.87
  const cx = (left+right)/2, cz = (back+quayFront)/2, wallTop = quayLevel - 0.13, foundation = -0.16
  function flag(mat: string, x0: number, x1: number, z0: number, z1: number, top: number, thickness: number, wear: number) {
    dressedStone(mesh,mat,[[x0,top,z0],[x1,top,z0],[x1,top,z1],[x0,top,z1]],thickness,wear)
  }
  mesh.box('lime mortar', cx, (wallTop+foundation)/2, cz, right-left-0.035, wallTop-foundation, quayFront-back-0.025)
  const stones = ['sandstone', 'weathered limestone', 'warm freestone', 'weathered limestone']
  // An unbroken core sits behind the mortar joints where the beach falls away.
  for (let row = 0; row < 4; row++) {
    const h = (wallTop-foundation)/4
    for (const edge of ['front','back','left','right']) {
      const alongX = edge === 'front' || edge === 'back'
      const start = alongX ? left : back+0.105, end = alongX ? right : quayFront-0.105
      const cuts = [start]
      for (let t = start+0.48+(row%2)*0.32; t < end-0.17; t += 0.71+0.077*Math.sin(t*3.9+row)) cuts.push(t)
      cuts.push(end)
      for (let k = 1; k < cuts.length; k++) {
        const mid = (cuts[k]+cuts[k-1])/2, width = cuts[k]-cuts[k-1]-0.017
        const y = foundation+(row+0.5)*h, mat = stones[(row*3+k)%stones.length]
        if (alongX) mesh.box(mat, mid, y, edge==='front' ? quayFront-0.036 : back+0.036, width, h-0.012, 0.13)
        else mesh.box(mat, edge === 'left' ? left+0.037 : right-0.037, y, mid, 0.13, h-0.012, width)
      }
    }
  }
  mesh.box('lime mortar', cx, (wallTop+quayLevel-0.021)/2, cz, right-left-0.056, quayLevel-0.021-wallTop, quayFront-back-0.056)
  for (let row = 0; row < 5; row++) {
    const depth = (quayFront-back)/5, z = quayFront-(row+0.5)*depth, ends = [left]
    for (let x = left+0.49+(row%2)*0.42; x < right-0.18; x += 0.93) ends.push(x)
    ends.push(right)
    for (let i = 1; i < ends.length; i++) {
      flag(row === 0 ? 'capstone' : stones[(row+i*3)%stones.length],
        ends[i-1]+0.006,ends[i]-0.006,z-depth/2+0.006,z+depth/2-0.006,quayLevel,0.132,row===0 ? 0.017 : 0.010)
      if (row===0 && (i===1 || i===4 || i===5)) {
        stoneCramp(mesh,[ends[i]-0.114,quayLevel+0.003,z+0.11],[ends[i]+0.114,quayLevel+0.003,z+0.11])
      }
    }
  }
  ++mesh.object
  for (let i = 0; i < stairCount; i++) {
    const top = quayLevel + (deckY-quayLevel)*(i+1)/stairCount
    const height = top-0.036-foundation, z = quayFront+(i+0.5)*stairDepth
    mesh.box('weathered limestone', pierApproach.x, foundation+height/2, z, 1.38, height, stairDepth+0.001)
    const x0=pierApproach.x-0.7125, x1=pierApproach.x+0.7125
    const joint=pierApproach.x + [-0.20,0.15,-0.09,0.23][i]
    for (const [a,b] of [[x0,joint-0.004],[joint+0.004,x1]]) {
      flag('capstone',a,b,z-stairDepth/2-0.004,z+stairDepth/2+0.022,top,0.053,0.018)
    }
  }
  return mesh.finish()
}

// A-frame pairs straddle the slope. The fishing net hangs from a level ridge
// and bows between its supports, with open diamonds that cast real shadows.
export function makeDryingRack() {
  const mesh = new HarborMesh()
  const left = -3.06, right = -0.40, z = -2.89
  const ridge = Math.max(shoreHeight(left,z), shoreHeight(right,z)) + 1.17
  for (const x of [left, right]) {
    for (const side of [-1,1]) {
      const foot = z + side*0.36
      mesh.beam('dock oak', [x,shoreHeight(x,foot)-0.047,foot], [x,ridge+0.058,z], 0.096, 0.085)
    }
    mesh.beam('dock oak', [x,ridge-0.64,z-0.195], [x,ridge-0.64,z+0.195], 0.054, 0.068)
  }
  mesh.beam('sawn cedar', [left-0.15,ridge,z], [right+0.15,ridge,z], 0.082, 0.10)
  const span = right-left-0.22, columns = 13, rows = 5
  function knot(col: number, row: number): Point {
    const u = (col+(row%2)*0.5)/columns, v = row/rows
    return [left+0.11 + u*span,
      ridge+0.055 - 0.79*v - 0.17*Math.sin(Math.PI*u)*(0.30+v),
      z + 0.075 + 0.24*v + 0.13*Math.sin(Math.PI*v)]
  }
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col <= columns-(row%2); col++) {
      for (const target of [col,col+(row%2 ? 1 : -1)]) {
        if (target < 0 || target > columns-((row+1)%2)) continue
        mesh.beam('hemp rope', knot(col,row), knot(target,row+1), 0.014,0.014)
      }
    }
  }
  for (let col = 0; col < columns; col++) {
    const a = knot(col,0), b = knot(col+1,0)
    mesh.beam('hemp rope', a,b,0.021,0.021)
    if (col%2 === 0) mesh.beam('ochre boards', a, [a[0]+0.082,a[1],a[2]], 0.054,0.054)
  }
  return mesh.finish()
}

function cooperedBarrel(mesh: HarborMesh) {
  const height=0.87, staves=18, angle=2*Math.PI/staves
  const radius=(y: number) => 0.26+0.36*(y/height)*(1-y/height)
  const boards=['dock oak','sawn cedar','dock oak','ochre boards','dock oak','sawn cedar']
  const fractions=[0,0.055,0.5,0.945,1], recess=[-0.003,0,0,0,-0.003]
  for (let stave=0; stave<staves; stave++) {
    const mat=boards[stave%boards.length]
    for (let k=1; k<fractions.length; k++) {
      const drda=(recess[k]-recess[k-1])/((fractions[k]-fractions[k-1])*angle)
      for (let row=0; row<6; row++) {
        const points: Point[]=[], normals: Point[]=[], uvs: [number,number][]=[]
        for (const [j,layer] of [[k-1,row],[k,row],[k,row+1],[k-1,row+1]]) {
          const y=layer*height/6, a=(stave+fractions[j])*angle
          const r=radius(y)+recess[j], c=Math.cos(a), s=Math.sin(a), t=-drda/r
          points.push([r*c,y,r*s])
          normals.push([c-s*t,-0.36*(1-2*y/height)/height,s+c*t])
          uvs.push([0.92*y+0.43*stave,0.13*fractions[j]+0.27*stave])
        }
        mesh.face(mat,points,normals[0],normals,uvs)
      }
    }
  }
  for (const y of [0.074,0.227,0.643,0.796]) {
    const band: [number,number][]= [[-0.022,-0.006],[-0.022,0.003],[-0.018,0.006],
      [0.018,0.006],[0.022,0.003],[0.022,-0.006]].map(([dy,dr]) => [y+dy,radius(y+dy)+dr])
    mesh.turnedSurface('wrought iron',0,0,band,36)
  }
  const inner=0.244
  for (const top of [false,true]) {
    const y=top ? height : 0, inset=top ? -0.014 : 0.014
    const n: Point=[0,top ? 1 : -1,0], head=y+inset
    for (let stave=0; stave<staves; stave++) for (let k=1; k<fractions.length; k++) {
      const a=(stave+fractions[k-1])*angle, b=(stave+fractions[k])*angle
      const edge=(theta: number, r: number, level: number): Point => [r*Math.cos(theta),level,r*Math.sin(theta)]
      const innerA=edge(a,inner,y), innerB=edge(b,inner,y)
      const rim=[edge(a,radius(y)+recess[k-1],y),edge(b,radius(y)+recess[k],y),innerB,innerA]
      mesh.face(boards[stave%boards.length],rim,n,undefined,rim.map(([px,,pz]) => [px*1.32,pz*1.32]))
      mesh.face('dock oak',[innerA,innerB,edge(b,inner,head),edge(a,inner,head)],
        [-Math.cos((a+b)/2),0,-Math.sin((a+b)/2)])
    }
    const disk=Array.from({length:36},(_,i): Point =>
      [inner*Math.cos(i*Math.PI/18),head+inset*0.2,inner*Math.sin(i*Math.PI/18)])
    mesh.face('dock oak',disk,n)
    for (let i=0; i<7; i++) {
      const z0=inner*(2*i/7-1)+0.001, z1=inner*(2*(i+1)/7-1)-0.001
      // Chords track the circular head while narrow kerfs separate each plank.
      for (let j=0; j<4; j++) {
        const a=z0+(z1-z0)*j/4, b=z0+(z1-z0)*(j+1)/4
        const xa=Math.sqrt(inner*inner-a*a), xb=Math.sqrt(inner*inner-b*b)
        const corners: Point[]=[[-xa,head,a],[xa,head,a],[xb,head,b],[-xb,head,b]]
        mesh.face(i%3===0 ? 'dock oak' : 'sawn cedar',corners,n,undefined,
          corners.map(([px,,pz]) => [px*0.92+i*0.36,pz*1.34]))
      }
    }
  }
}

export function makeLocalCargo(kind: 'crate' | 'barrel' | 'lantern') {
  const mesh = new HarborMesh()
  if (kind === 'crate') {
    const width = 0.88, height = 0.65, depth = 0.72
    mesh.box('dock oak', 0, height/2, 0, width-0.059, height-0.04, depth-0.059)
    for (const side of [-1,1]) {
      for (let row = 0; row < 5; row++) {
        const y = (row+0.5)*height/5
        mesh.box('sawn cedar', 0, y, side*depth/2, width, height/5-0.009, 0.037,0.004)
        mesh.beam('sawn cedar',[side*width/2,y,-depth/2],[side*width/2,y,depth/2],0.037,height/5-0.009,0.004)
      }
      for (const x of [-0.38,0.38]) mesh.beam('dock oak',[x,-0.005,side*(depth/2+0.026)],
        [x,height+0.005,side*(depth/2+0.026)],0.072,0.039,0.004)
      mesh.beam('ochre boards', [-0.34,0.043,side*(depth/2+0.026)],
        [0.34,height-0.043,side*(depth/2+0.026)], 0.032, 0.075,0.004)
    }
    for (let i = 0; i < 5; i++) mesh.box('sawn cedar', 0, height+0.012, -depth/2+(i+0.5)*depth/5, width, 0.032, depth/5-0.005,0.003)
  } else if (kind === 'barrel') {
    cooperedBarrel(mesh)
  } else {
    mesh.column('wrought iron', 0, 0, [[0,0.115], [0.008,0.122],[0.031,0.122],[0.036,0.12], [0.07,0.086]],24,'smooth')
    mesh.column('lamp glass', 0, 0, [[0.065,0.081], [0.205,0.099], [0.228,0.086]], 8)
    for (const x of [-0.065,0.065]) for (const z of [-0.065,0.065]) {
      mesh.beam('wrought iron', [x,0.056,z], [1.18*x,0.232,1.18*z], 0.014, 0.014)
    }
    mesh.column('wrought iron', 0, 0, [[0.224,0.112],[0.227,0.118],[0.239,0.118],[0.242,0.114],
      [0.279,0.043],[0.295,0.041],[0.30,0.038]],24,'smooth')
    let last: Point = [-0.07,0.263,0]
    for (let i = 1; i <= 10; i++) {
      const angle = Math.PI*i/10, p: Point = [-0.07*Math.cos(angle), 0.263+0.127*Math.sin(angle), 0]
      mesh.beam('wrought iron', last, p, 0.011, 0.011)
      last = p
    }
  }
  return mesh.finish()
}

export function makeMoorings(points: { post: Point; boat: Point }[]) {
  const mesh = new HarborMesh()
  for (const { post: [x,y,z], boat } of points) {
    ++mesh.object
    mesh.column('wrought iron', x, z, [[y,0.102],[y+0.005,0.105],[y+0.026,0.105],[y+0.030,0.101],
      [y+0.058,0.058],[y+0.144,0.044],[y+0.16,0.046],[y+0.18,0.071],[y+0.185,0.074],[y+0.203,0.074],
      [y+0.21,0.067]],24,'smooth')
    const from: Point = [x,y+0.112,z]
    let last = from
    for (let i = 1; i <= 11; i++) {
      const t = i/11
      const p: Point = [from[0]+(boat[0]-from[0])*t, from[1]+(boat[1]-from[1])*t-0.14*4*t*(1-t),
        from[2]+(boat[2]-from[2])*t]
      mesh.beam('hemp rope', last, p, 0.018, 0.018)
      last = p
    }
  }
  return mesh.finish()
}

function image(data: string, name: string) {
  const binary = atob(data.slice(data.indexOf(',') + 1))
  return new File([Uint8Array.from(binary, c => c.charCodeAt(0))], name, { type: 'image/png' })
}
const stoneMap = image(limestone, 'quay-limestone.png'), woodMap = image(timber, 'quay-timber.png')
export const harborSailcloth = image(sailcloth, 'lug-sailcloth.png')
const roughnessMap = image(stoneRoughness, 'quay-stone-roughness.png')
const finishes = new Map<string, SceneMaterial>([
  ['lime mortar', { color: [0.28, 0.27, 0.23], map: stoneMap, roughness: 0.96 }],
  ['sandstone', { color: [0.59, 0.52, 0.39], map: stoneMap, roughness: 0.97, roughnessMap }],
  ['weathered limestone', { color: [0.53, 0.53, 0.46], map: stoneMap, roughness: 0.90, roughnessMap }],
  ['warm freestone', { color: [0.62, 0.53, 0.43], map: stoneMap, roughness: 0.93, roughnessMap }],
  ['capstone', { color: [0.67, 0.64, 0.57], map: stoneMap, roughness: 0.70, roughnessMap }],
  ['dock oak', { color: [0.39, 0.26, 0.13], map: woodMap, roughness: 0.72 }],
  ['sawn cedar', { color: [0.63, 0.45, 0.26], map: woodMap, roughness: 0.86 }],
  ['ochre boards', { color: [0.62, 0.31, 0.13], map: woodMap, roughness: 0.60 }],
  ['wrought iron', { color: [0.19, 0.20, 0.19], metallic: 0.82, roughness: 0.41 }],
  ['hemp rope', { color: [0.53, 0.40, 0.24], roughness: 0.95 }],
  ['lamp glass', { color: [0.76, 0.60, 0.30], roughness: 0.16 }],
  ['fish market silver', { color: [0.78,0.83,0.76], roughness: 0.24 }],
  ['fish market mackerel', { color: [0.22,0.38,0.42], roughness: 0.27 }],
  ['fish eye', { color: [0.026,0.038,0.043], roughness: 0.20 }],
  ['aged zinc', { color: [0.27, 0.35, 0.35], metallic: 0.70, roughness: 0.49 }],
  ['weathered zinc', { color: [0.245, 0.325, 0.31], metallic: 0.41, roughness: 0.63 }],
  ['zinc flashing', { color: [0.41, 0.47, 0.46], metallic: 0.92, roughness: 0.31 }],
  ['harbor blue', { color: [0.105, 0.255, 0.275], map: woodMap, roughness: 0.53 }],
])

// Build the fittings as indexed surfaces with physical thickness so the camera
// and the top-light solver agree on steps, rope shadows, and exposed cargo.
export class HarborMesh {
  private vertices: number[] = []
  private uvs: number[] = []
  private batches = new Map<string, number[]>()
  object = 2

  private batch(material: string) {
    let indices = this.batches.get(material)
    if (!indices) { indices = []; this.batches.set(material, indices) }
    return indices
  }

  private vertex(p: Point, normal: Point, u: number, v: number) {
    const index = this.vertices.length / sceneVertexStride
    this.vertices.push(...p, ...normal, 1,1,1,0,this.object)
    this.uvs.push(u,v)
    return index
  }

  face(material: string, corners: Point[], outward: Point, normals?: Point[], uvs?: [number,number][]) {
    const n = unit(cross(subtract(corners[1], corners[0]), subtract(corners[2], corners[0])))
    const flip = dot(n, outward) < 0, sign = flip ? -1 : 1
    const batch = this.batch(material)
    const edge = subtract(corners[1], corners[0]), other = subtract(corners.at(-1)!, corners[0])
    const grain = unit(Math.hypot(...edge) >= Math.hypot(...other) ? edge : other)
    const across = cross(n, grain), first = this.vertices.length / sceneVertexStride
    const flat: Point = [sign*n[0],sign*n[1],sign*n[2]]
    for (const [i,p] of corners.entries()) {
      const uv = uvs?.[i]
      this.vertex(p,normals ? unit(normals[i]) : flat,
        uv ? uv[0] : dot(p,grain)*0.92, uv ? uv[1] : dot(p,across)*1.34)
    }
    for (let i = 2; i < corners.length; i++) batch.push(first, first+(flip ? i : i-1), first+(flip ? i-1 : i))
  }

  beam(material: string, a: Point, b: Point, width: number, depth: number, bevel=0) {
    const axis = unit(subtract(b, a)), guide: Point = Math.abs(axis[1]) > 0.97 ? [0,0,1] : [0,1,0]
    const side = unit(cross(axis, guide)), vertical = cross(side, axis)
    const w=width/2, d=depth/2, c=Math.min(bevel,w*0.45,d*0.45)
    const sectionCorners = c>0 ? [[-w+c,-d],[w-c,-d],[w,-d+c],[w,d-c],
      [w-c,d],[-w+c,d],[-w,d-c],[-w,-d+c]] : [[-w,-d],[w,-d],[w,d],[-w,d]]
    const section = (origin: Point) => sectionCorners.map(([u,v]): Point => [
      origin[0] + u*side[0]+v*vertical[0],origin[1] + u*side[1]+v*vertical[1],origin[2] + u*side[2]+v*vertical[2]])
    const start = section(a), end = section(b)
    this.face(material, start, subtract(a,b))
    this.face(material, end, axis)
    for (let i = 0; i < start.length; i++) {
      const j = (i+1) % start.length
      const outward = start[i].map((v,k) => v + start[j][k] - 2*a[k]) as Point
      this.face(material, [start[i], end[i], end[j], start[j]], outward)
    }
  }

  box(mat: string, x: number, y: number, z: number, w: number, h: number, d: number, bevel=0) {
    this.beam(mat, [x-w/2,y,z], [x+w/2,y,z], d,h,bevel)
  }

  // An increasing profile faces out, a decreasing profile faces in. Hollow
  // castings can continue across their lip and return along the inside.
  turnedSurface(mat: string, x: number, z: number, rings: [number,number][], sides: number, bands?: string[]) {
    const segments = rings.slice(1).map(([y,r], i) => {
      const dy = y-rings[i][0], dr = r-rings[i][1], length = Math.hypot(dy,dr)
      return { radial:dy/length, up:-dr/length, length }
    })
    const angles = Array.from({length:sides+1}, (_,i) => 2*Math.PI*(i%sides)/sides)
    // Integer wraps meet exactly across the seam. U follows the axis so
    // wooden grips, turned posts and timber poles have longitudinal grain.
    const repeats = Math.max(1,Math.round(2*Math.PI*Math.max(...rings.map(([,r]) => r))*1.34))
    function join(a: number, b: number) {
      return segments[a].radial*segments[b].radial + segments[a].up*segments[b].up >= Math.cos(Math.PI/4)
    }
    const ring = (row: number, segment: number, distance: number) => {
      let {radial,up} = segments[segment]
      if (row>0 && row<segments.length && join(row-1,row)) {
        radial = segments[row-1].radial + segments[row].radial
        up = segments[row-1].up + segments[row].up
      }
      const magnitude = Math.hypot(radial,up), [y,r] = rings[row]
      return angles.map((a,i) => {
        const c=Math.cos(a), s=Math.sin(a)
        return this.vertex([x+r*c,y,z+r*s],[radial*c/magnitude,up/magnitude,radial*s/magnitude],
          distance*0.92,repeats*i/sides)
      })
    }
    let previous: number[] = [], distance=0
    for (let i=0; i<segments.length; i++) {
      const start = i>0 && join(i-1,i) ? previous : ring(i,i,distance)
      distance += segments[i].length
      const end = ring(i+1,i,distance), batch = this.batch(bands?.[i] ?? mat)
      for (let j=0; j<sides; j++) batch.push(start[j],end[j],end[j+1],start[j],end[j+1],start[j+1])
      previous = end
    }
  }

  column(mat: string, x: number, z: number, rings: [number, number][], sides = 14, finish?: string[] | 'smooth') {
    const cap = ([y,r]: [number,number]): Point[] => Array.from({length:sides}, (_,i) =>
      [x+r*Math.cos(2*Math.PI*i/sides),y,z+r*Math.sin(2*Math.PI*i/sides)])
    if (finish === 'smooth') {
      this.face(mat,cap(rings[0]),[0,-1,0])
      this.face(mat,cap(rings.at(-1)!),[0,1,0])
      this.turnedSurface(mat,x,z,rings,sides)
      return
    }
    const sections = rings.map(cap)
    this.face(mat, sections[0], [0,-1,0])
    this.face(mat, sections.at(-1)!, [0,1,0])
    for (let row = 1; row < sections.length; row++) for (let i = 0; i < sides; i++) {
      const j = (i+1) % sides, a = sections[row-1], b = sections[row]
      this.face(finish?.[i%finish.length] ?? mat, [a[i], a[j], b[j], b[i]],
        [a[i][0]+a[j][0]-2*x, 0, a[i][2]+a[j][2]-2*z])
    }
  }

  finish() {
    const indices: number[] = [], materials = new Map<string, SceneMaterial>()
    const draws = Array.from(this.batches, ([material, batch]) => {
      const firstIndex = indices.length
      for (const index of batch) indices.push(index)
      materials.set(material, finishes.get(material)!)
      return { material, hasUV: true, indexCount: batch.length, firstIndex }
    })
    const mesh: SceneMesh = { vertices: new Float32Array(this.vertices), indices: new Uint32Array(indices),
      uvs: new Float32Array(this.uvs), draws }
    return { mesh, materials, warnings: new Set<string>() }
  }
}
