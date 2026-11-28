// Offline authoring tool. Set FFMPEG to the executable path if it is not on PATH.
// All generated files are local estimates or artist-authored surfaces. None are
// registered as Poly Haven originals. The application ships the baked PNGs.
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, mkdirSync } from 'node:fs'
import { basename, join } from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../scene/smugglers-cove/', import.meta.url))
const target = join(root, 'detail')
const tau = 2 * Math.PI
const clamp = (n, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, n))
const frac = x => x - Math.floor(x)
const mix = (a, b, t) => a + (b - a) * t
function smooth(a, b, x) {
  const t = clamp((x - a) / (b - a))
  return t * t * (3 - 2 * t)
}

function ffmpeg(args, input) {
  const out = spawnSync(process.env.FFMPEG || 'ffmpeg', ['-v', 'error', ...args], {
    input, maxBuffer: 64 * 1024 * 1024,
  })
  if (out.error || out.status !== 0) throw new Error(out.error?.message || out.stderr.toString())
  return out.stdout
}

function readImage(file, w, h = w) {
  const bytes = ffmpeg(['-i', file, '-vf', `scale=${w}:${h}:flags=lanczos`,
    '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
  if (bytes.length !== 3 * w * h) throw new Error('Invalid image extent for ' + file)
  return bytes
}

function write(name, w, h, channels, bytes) {
  ffmpeg(['-y', '-f', 'rawvideo', '-pixel_format', channels === 1 ? 'gray' : 'rgb24',
    '-video_size', `${w}x${h}`, '-i', 'pipe:0', '-frames:v', '1',
    '-compression_level', '9', '-pred', 'mixed', join(target, name + '.png')], bytes)
}

const byte = x => Math.round(255 * clamp(x))
const mod = (i, n) => (i + n) % n
// A separable, periodic low-pass removes the photographed light gradient.
function blur(input, w, h, radius) {
  const temp = new Float32Array(input.length), out = new Float32Array(input.length)
  const span = 2 * radius + 1
  for (let y = 0; y < h; y++) {
    let sum = 0
    for (let i = -radius; i <= radius; i++) sum += input[y*w + mod(i,w)]
    for (let x = 0; x < w; x++) {
      temp[y*w+x] = sum / span
      sum += input[y*w+mod(x+radius+1,w)] - input[y*w+mod(x-radius,w)]
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0
    for (let i = -radius; i <= radius; i++) sum += temp[mod(i,h)*w+x]
    for (let y = 0; y < h; y++) {
      out[y*w+x] = sum / span
      sum += temp[mod(y+radius+1,h)*w+x] - temp[mod(y-radius,h)*w+x]
    }
  }
  return out
}

function heightNormals(height, w, h, strength) {
  // The engine uses a bottom-left OBJ tangent basis. The vertical derivative
  // has the opposite sign to U because the decoded image has a top-left origin.
  const rgb = Buffer.alloc(3*w*h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const dx = (height[y*w+mod(x-1,w)] - height[y*w+mod(x+1,w)]) * strength
    const dy = (height[mod(y+1,h)*w+x] - height[mod(y-1,h)*w+x]) * strength
    const len = Math.hypot(1, dx, dy), i = 3*(y*w+x)
    rgb[i] = byte(0.5 + 0.5*dx/len)
    rgb[i+1] = byte(0.5 + 0.5*dy/len)
    rgb[i+2] = byte(0.5 + 0.5/len)
  }
  return rgb
}

function sandAO(height, w) {
  const ao = Buffer.alloc(w*w)
  const directions = [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]]
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) {
    let occlusion = 0
    for (const [dx,dy] of directions) {
      let horizon = 0
      for (const distance of [2,5,12]) {
        const rim = height[mod(y+dy*distance,w)*w+mod(x+dx*distance,w)]
        horizon = Math.max(horizon, (rim - height[y*w+x]) / (distance * Math.hypot(dx,dy)))
      }
      occlusion += horizon / Math.sqrt(1 + horizon*horizon)
    }
    ao[y*w+x] = byte(1 - Math.min(0.30, occlusion/directions.length))
  }
  return ao
}

function photoDetail(stem, file, w, slope, { normals = true, roughness = true } = {}) {
  const rgb = readImage(file,w), luma = new Float32Array(w*w)
  for (let i = 0; i < luma.length; i++) {
    // Log intensity suppresses slowly varying baked illumination in these
    // relief estimates. Broad color changes never directly become height.
    luma[i] = Math.log(24 + 0.23*rgb[3*i] + 0.68*rgb[3*i+1] + 0.09*rgb[3*i+2])
  }
  const fine = blur(luma,w,w,1), mid = blur(fine,w,w,4), broad = blur(mid,w,w,17)
  const height = new Float32Array(w*w)
  let meanAbs = 0
  for (let i = 0; i < height.length; i++) {
    height[i] = 0.24*(luma[i]-fine[i]) + (fine[i]-mid[i]) + 0.60*(mid[i]-broad[i])
    meanAbs += Math.abs(height[i])
  }
  meanAbs = Math.max(0.001, meanAbs / height.length)
  for (let i = 0; i < height.length; i++) height[i] = 2 * Math.tanh(height[i] / (2*meanAbs))
  if (normals) write(stem+'-normal', w,w,3, heightNormals(height,w,w,slope))
  if (roughness) {
    const values = Buffer.from(height.map(h => byte(0.85 - 0.125*Math.tanh(h))))
    write(stem+'-roughness',w,w,1,values)
  }
  if (stem === 'sand') write('sand-ao',w,w,1,sandAO(height,w))
  return { rgb, height }
}

// Stable identification across rebakes that renumber the OBJ's map_Kd files.
function localScans() {
  const catalog = JSON.parse(readFileSync(join(root,'source-catalog.json'),'utf8'))
  const signatures = new Map()
  function visit(node) {
    if (!node || typeof node !== 'object') return
    if (node.url && /_diff_1k\.jpg$/i.test(node.url)) signatures.set(node.md5, basename(new URL(node.url).pathname))
    for (const child of Object.values(node)) visit(child)
  }
  visit(catalog)
  const scans = new Map(), directory = join(root,'preview','textures')
  for (const name of readdirSync(directory).filter(n => /\.jpg$/i.test(n))) {
    const file = join(directory,name), id = createHash('md5').update(readFileSync(file)).digest('hex')
    if (signatures.has(id)) scans.set(signatures.get(id), file)
  }
  return name => {
    const file = scans.get(name+'_diff_1k.jpg')
    if (!file) throw new Error('Missing original 1K base color for '+name)
    return file
  }
}

function chestMetal(file) {
  const w = 1024
  const { rgb, height } = photoDetail('chest',file,w,0,{normals:false,roughness:false})
  const mr = Buffer.alloc(3*w*w)
  for (let i = 0; i < height.length; i++) {
    const r = rgb[3*i], g = rgb[3*i+1], b = rgb[3*i+2]
    // On this atlas the timber is warm brown; the straps, hinges, and lock
    // use grey iron, interrupted by ochre rust. Limit the mask to those regions.
    const warm = (r - b) / Math.max(r, 28)
    const iron = 1 - smooth(0.26, 0.43, warm)
    const polished = smooth(52, 135, (r + 2*g + b)/4)
    mr[3*i] = 255
    mr[3*i+1] = byte(mix(0.79 - 0.075*Math.tanh(height[i]), 0.69 - 0.36*polished, iron))
    mr[3*i+2] = byte(iron * (0.69 + 0.29*polished))
  }
  write('chest-mr',w,w,3,mr)
}

function pierMetal(rgb) {
  // The scanned plank atlas dedicates a small L-shaped island to grey iron
  // hardware. The four brown patches in this island are oxidation. The poles
  // and the timber outside this island are dielectrics.
  const w=1024, mask=Buffer.alloc(w*w)
  const island = [[811,168],[849,164],[920,165],[950,177],[952,216],
    [943,230],[927,249],[902,249],[902,206],[811,206]]
  for (let y=164; y<=249; y++) for (let x=811; x<=952; x++) {
    let inside=false, edgeDistance=Infinity
    for (let i=0; i<island.length; i++) {
      const [ax,ay]=island[i], [bx,by]=island[(i+1)%island.length]
      if ((ay>y)!==(by>y) && x<(bx-ax)*(y-ay)/(by-ay)+ax) inside=!inside
      const dx=bx-ax, dy=by-ay
      const t=clamp(((x-ax)*dx+(y-ay)*dy)/(dx*dx+dy*dy))
      edgeDistance=Math.min(edgeDistance,Math.hypot(x-ax-t*dx,y-ay-t*dy))
    }
    if (!inside) continue
    const i=y*w+x, r=rgb[3*i], b=rgb[3*i+2]
    const rust=smooth(0.07,0.34,(r-b)/Math.max(24,r))
    mask[i]=byte(mix(0.90,0.08,rust)*smooth(0,2,edgeDistance))
  }
  write('pier-planks-metallic',w,w,1,mask)
}

function lattice(x,y) {
  let n = Math.imul(x+37, 0x45d9f3b) ^ Math.imul(y+11, 0x119de1f3)
  n = Math.imul(n ^ (n >>> 16), 0x45d9f3b)
  return ((n ^ (n >>> 16)) >>> 0) / 2**32
}

function noise(u,v,nx,ny) {
  const x = frac(u)*nx, y = frac(v)*ny, ix = Math.floor(x), iy = Math.floor(y)
  const a = smooth(0,1,frac(x)), b = smooth(0,1,frac(y))
  const xn = (ix+1)%nx, yn=(iy+1)%ny
  return mix(mix(lattice(ix,iy),lattice(xn,iy),a),mix(lattice(ix,yn),lattice(xn,yn),a),b)
}

// The oxidized layer has its own dielectric color and masks the conductor.
// Color is authored in linear RGB. Only its PNG receives an sRGB transfer.
const tint = (a,b,t) => a.map((c,i) => mix(c,b[i],t))
const linearToSrgb = c => c <= 0.0031308 ? c*12.92 : 1.055*c**(1/2.4)-0.055

function zincCrystal(u,v) {
  // Wrapped Voronoi grains give the galvanized sheet a quiet spangle.
  const x = u*25, y = v*22, ix = Math.floor(x), iy = Math.floor(y)
  let best = Infinity, shade = 0
  for (let j=-1; j<=1; j++) for (let i=-1; i<=1; i++) {
    const col = mod(ix+i,25), row = mod(iy+j,22)
    const dx = ix+i+0.12+0.76*lattice(col,row)-x
    const dy = iy+j+0.12+0.76*lattice(col+47,row)-y
    const distance = dx*dx+dy*dy
    if (distance < best) { best=distance; shade=lattice(col,row+39) }
  }
  return shade
}

const metals = {
  'patinated-copper'(u,v) {
    const grain = noise(u,v,62,59), broad = noise(u,v,4,5)
    const veins = noise(u + 0.043*broad,v,19,11)
    const deposit = 0.53*broad + 0.28*noise(u,v,10,13) + 0.19*veins
    const oxide = smooth(0.29,0.51,deposit)
    const bloom = smooth(0.47,0.74,deposit+0.14*(veins-0.5))
    const substrate = tint([0.34,0.135,0.072],[0.76,0.37,0.20],smooth(0.22,0.72,veins))
    const patina = tint([0.087,0.20,0.155],[0.22,0.46,0.38],bloom)
    return {color:tint(substrate,patina,oxide), height:0.11*oxide+0.12*bloom+0.04*grain,
      roughness:mix(0.29+0.13*veins,0.55+0.21*bloom,oxide), metallic:mix(0.93,0.055,oxide)}
  },
  'weathered-brass'(u,v) {
    const brush = noise(u,v,5,113), grain = noise(u,v,58,49)
    const tarnish = smooth(0.48,0.74,0.51*noise(u,v,5,6)+0.34*noise(u,v,14,16)+0.15*grain)
    const gold = tint([0.72,0.49,0.20],[0.86,0.64,0.32],brush)
    return {color:tint(gold,[0.29,0.193,0.09],tarnish), height:0.065*brush+0.035*grain+0.055*tarnish,
      roughness:mix(0.28+0.08*brush,0.51+0.08*grain,tarnish), metallic:mix(0.96,0.30,tarnish)}
  },
  'forged-iron'(u,v) {
    const grain = noise(u,v,76,71), scale = noise(u,v,17,12)
    const rust = smooth(0.56,0.77,0.49*noise(u,v,6,7)+0.37*scale+0.14*grain)
    const worn = smooth(0.42,0.77,0.65*noise(u,v,4,5)+0.35*scale)
    const iron = tint([0.083,0.093,0.09],[0.44,0.45,0.43],worn)
    const oxide = tint([0.185,0.065,0.029],[0.31,0.114,0.052],grain)
    return {color:tint(iron,oxide,rust), height:0.19*scale+0.13*rust+0.072*grain,
      roughness:mix(0.52-0.19*worn,0.74+0.09*grain,rust), metallic:mix(0.50+0.45*worn,0.025,rust)}
  },
  'rolled-zinc'(u,v) {
    const grain = zincCrystal(u,v), roll = noise(u,v,5,86)
    const bloom = smooth(0.44,0.75,0.54*noise(u,v,6,8)+0.31*noise(u,v,14,15)+0.15*roll)
    const zinc = tint([0.39,0.44,0.44],[0.53,0.57,0.57],grain)
    return {color:tint(zinc,[0.41,0.43,0.39],bloom), height:0.032*grain+0.052*roll+0.094*bloom,
      roughness:mix(0.43+0.13*grain,0.66+0.095*roll,bloom), metallic:mix(0.88,0.085,bloom)}
  },
}

function bakeMetal(name, sample) {
  const w=512, color=Buffer.alloc(3*w*w), packed=Buffer.alloc(3*w*w), height=new Float32Array(w*w)
  for (let y=0; y<w; y++) for (let x=0; x<w; x++) {
    const i=y*w+x, s=sample((x+0.5)/w,1-(y+0.5)/w)
    height[i]=s.height
    for (let c=0; c<3; c++) color[3*i+c]=byte(linearToSrgb(s.color[c]))
    packed[3*i]=255
    packed[3*i+1]=byte(s.roughness)
    packed[3*i+2]=byte(s.metallic)
  }
  write(name+'-color',w,w,3,color)
  write(name+'-normal',w,w,3,heightNormals(height,w,w,1.45))
  write(name+'-mr',w,w,3,packed)
}

// Each prototype describes a surface the project modeled. UVs on ropes and
// beams run along U. Shells and blades have their own radial/longitudinal UVs.
const surfaces = {
  rope(u,v) {
    const twist = tau*(8*u-24*v), strands = (Math.cos(twist)+1)*0.5
    const fibre = Math.sin(5*twist+tau*u) * (0.25 + 0.75*strands)
    return [0.65*strands + 0.055*fibre, 0.83+0.10*(1-strands)]
  },
  grass(u,v) {
    const spine = Math.exp(-((u-0.5)**2)/0.004) * (0.65+0.35*Math.sin(Math.PI*v))
    const ridges = Math.cos(tau*(6*u + 0.15*Math.sin(Math.PI*v)))
    return [0.86*spine+0.10*ridges, 0.92-0.22*spine-0.035*ridges]
  },
  glass(u,v) {
    const flow = Math.sin(tau*(2*v+0.23*Math.sin(tau*u)))
    return [0.18*flow+0.035*Math.sin(tau*(3*u+v)), 0.91+0.065*flow]
  },
  enamel(u,v) {
    const peel = noise(u,v,40,40), undercoat = noise(u,v,8,8)
    return [0.026*peel+0.085*undercoat, 0.79+0.10*peel+0.065*undercoat]
  },
  fish(u,v) {
    const row = Math.floor(v*56), along = frac(38*u + 0.5*(row%2)) - 0.5
    const edge = frac(v*56) - (0.88 - 1.65*along*along)
    const ridge = Math.exp(-edge*edge/0.037)
    return [0.23*ridge, 0.71+0.22*ridge]
  },
  cork(u,v) {
    const pores = smooth(0.56,0.89,noise(u,v,48,54)), flecks = noise(u,v,15,17)
    return [0.20*flecks - 0.27*pores, 0.77+0.18*pores+0.04*flecks]
  },
  'fired-clay'(u,v) {
    const pores = smooth(0.63,0.91,noise(u,v,49,53))
    const grain = noise(u,v,90,86), tooling = noise(u,v,8,31)
    return [0.14*tooling + 0.09*grain - 0.26*pores, 0.80+0.10*tooling+0.09*pores]
  },
  'sea-star'(u,v) {
    const ossicles = smooth(0.38,0.85,noise(u,v,34,32))
    const skin = noise(u,v,79,80)
    return [0.16*ossicles+0.045*skin, 0.74+0.14*ossicles+0.07*skin]
  },
  shell(u,v) {
    const x = u-0.5, y = v-0.5, r = Math.hypot(x,y)
    const ribs = Math.cos(18*Math.atan2(y,x))
    const ring = 0.5 + 0.5*Math.cos(tau*(18*r + 0.12*ribs))
    return [smooth(0.025,0.12,r)*(0.11*ring+0.08*ribs), 0.79+0.16*ring]
  },
}

function makeSurface(stem, scale) {
  const w = 256, height = new Float32Array(w*w), surface = Buffer.alloc(w*w)
  for (let y=0; y<w; y++) for (let x=0; x<w; x++) {
    const i=y*w+x, [h, rough] = surfaces[stem]((x+0.5)/w,1-(y+0.5)/w)
    height[i]=h
    surface[i]=byte(rough)
  }
  write(stem+'-normal',w,w,3,heightNormals(height,w,w,scale))
  write(stem+'-roughness',w,w,1,surface)
}

mkdirSync(target,{recursive:true})
const scan = localScans()
photoDetail('sand',scan('coast_sand_01'),1024,0.44)
const planks = photoDetail('pier-planks',scan('modular_wooden_pier_planks'),1024,0.48)
pierMetal(planks.rgb)
photoDetail('pier-poles',scan('modular_wooden_pier_poles'),1024,0.54)
photoDetail('reef',join(root,'rock-shore-color.jpg'),1024,0,{normals:false})
chestMetal(scan('treasure_chest'))
photoDetail('timber',join(root,'quay-timber.png'),256,0.36)
photoDetail('sailcloth',join(root,'lug-sailcloth.png'),256,0.29)
photoDetail('linen',join(root,'market-linen.png'),192,0.32)
photoDetail('stone',join(root,'quay-limestone.png'),256,0.36,{roughness:false})
for (const [name,scale] of Object.entries({
  rope:0.86, grass:2.5, glass:0.8, enamel:1.65, fish:0.9, cork:1.45, shell:1.9,
  'fired-clay':1.65, 'sea-star':1.1,
})) makeSurface(name,scale)
for (const [name,sample] of Object.entries(metals)) bakeMetal(name,sample)

// The existing water normal atlas already describes the direction of capillary
// ripples. Accumulated unresolved slopes broaden the lobe in rougher patches.
const waterPath = join(root,'tide-normal.png')
const waterHeader = readFileSync(waterPath)
const waterWidth = waterHeader.readUInt32BE(16), waterHeight = waterHeader.readUInt32BE(20)
const water = readImage(waterPath,waterWidth,waterHeight)
const slopes = new Float32Array(waterWidth*waterHeight)
for (let i=0; i<slopes.length; i++) slopes[i] = Math.hypot(water[3*i]-127.5,water[3*i+1]-127.5)/127.5
const envelope = blur(slopes,waterWidth,waterHeight,Math.max(1, Math.round(waterWidth*5/512)))
write('water-roughness',waterWidth,waterHeight,1,Buffer.from(envelope.map(s => byte(0.68+0.30*Math.tanh(6*s)))))
