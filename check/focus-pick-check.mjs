import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createServer } from 'vite'
import { mat4, vec3, vec4 } from 'wgpu-matrix'
import { focusClipW, pickFocusPoint } from '../src/rendering/focus-pick.ts'

const vite = await createServer({ server: { middlewareMode: true, hmr: false, watch: null } })
const { buildSceneBvh } = await vite.ssrLoadModule('/src/rendering/scene-bvh.ts').finally(() => vite.close())

function plates(layers) {
  const vertices = [], indices = [], draws = []
  for (const [plate, { z, x = 0, reversed = false, doubleSided = false }] of layers.entries()) {
    for (const [dx, dy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      vertices.push(x + dx, dy, z, 0, 0, 1, 1, 1, 1, 0, plate + 2)
    }
    const faces = reversed ? [2, 1, 0, 3, 2, 0] : [0, 1, 2, 0, 2, 3]
    draws.push({ firstIndex: indices.length, indexCount: 6, doubleSided })
    indices.push(...faces.map(i => 4 * plate + i))
  }
  return buildSceneBvh({ vertices: new Float32Array(vertices), indices: new Uint32Array(indices), draws })
}

test('an off-center click picks the nearest visible geometry in world space after a projector rotation', () => {
  const bvh = plates([{ z: 0 }, { z: .4 }, { z: .8, reversed: true }, { z: .9, x: 4 }])
  const opticalToWorld = mat4.multiply(mat4.translation([-.7, .3, .12]), mat4.rotationY(.65))
  const world = p => Array.from(vec3.transformMat4(p, opticalToWorld))
  const eye = world([0, 0, 2]), target = world([0, 0, 0])
  const view = mat4.lookAt(eye, target, [0, 1, 0])
  const projection = mat4.perspective(Math.PI / 4, 1.92, .012, 4)
  projection[9] = .14
  // The preview occupies the visible part of the canvas beside the controls.
  const viewport = mat4.scaling([.7, .93, 1])
  viewport[12] = .3
  viewport[13] = -.07
  const vp = mat4.multiply(viewport, mat4.multiply(projection, view))
  const expected = world([.31, -.25, .4])
  const [x, y, , w] = vec4.transformMat4([...expected, 1], vp)
  const picked = pickFocusPoint(bvh, opticalToWorld, vp, .5 + .5 * x / w, .5 - .5 * y / w)
  assert.ok(picked && vec3.distance(picked, expected) < 2e-6)
  assert.ok(Math.abs(focusClipW(vp, picked) - 1.6) < 2e-6)

  const moved = mat4.multiply(mat4.perspective(Math.PI / 4, .6, .01, 5),
    mat4.lookAt(world([0, 0, 2.4]), target, [0, 1, 0]))
  assert.ok(Math.abs(focusClipW(moved, picked) - 2) < 2e-6)
})

test('focus picking respects two-sided surfaces, shared edges, the clip planes and the canvas boundary', () => {
  const model = mat4.identity(), vp = mat4.perspective(Math.PI / 2, 1, .1, 5)
  const bvh = plates([{ z: -3 }, { z: -2, reversed: true, doubleSided: true }, { z: -.05 }])
  // The center ray lies exactly on the dividing edge between both triangles.
  assert.deepEqual(pickFocusPoint(bvh, model, vp, .5, .5), [0, 0, -2])
  assert.equal(pickFocusPoint(bvh, model, vp, .99, .01), undefined)
  assert.equal(pickFocusPoint(bvh, model, vp, NaN, .5), undefined)
  assert.equal(pickFocusPoint(bvh, model, vp, -.1, .5), undefined)
  assert.equal(pickFocusPoint(plates([{ z: -9 }, { z: .2 }]), model, vp, .5, .5), undefined)
})
