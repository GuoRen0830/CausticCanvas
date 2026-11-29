import type { CameraPose } from '../rendering/free-camera'
import type { ShowcaseLook } from '../rendering/showcase-look'
import type { DrawingSnapshot } from './drawing-pad'

// A reload (by hand, or by a dev server reacting to a synced folder) should
// not throw away a drawing. The tab keeps one session; a new tab starts fresh.
const storageKey = 'caustic-canvas-session'

export interface StoredSession {
  scene: string
  view: string
  roomPose?: CameraPose
  debugPose?: CameraPose
  recolor?: boolean
  look?: ShowcaseLook
  drawing?: DrawingSnapshot
}

interface StoredImage {
  width: number
  height: number
  data: string
}

// Raw RGBA keeps each stroke's colour exact, including its soft alpha edge.
function encodeImage(image: ImageData): StoredImage {
  let text = ''
  for (let i = 0; i < image.data.length; i += 0x8000) {
    text += String.fromCharCode(...image.data.subarray(i, i + 0x8000))
  }
  return { width: image.width, height: image.height, data: btoa(text) }
}

function decodeImage({ width, height, data }: StoredImage) {
  const text = atob(data)
  const bytes = new Uint8ClampedArray(text.length)
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i)
  return new ImageData(bytes, width, height)
}

export function saveSession({ drawing, ...session }: StoredSession) {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify({ ...session, strokes: drawing && encodeImage(drawing.strokes) }))
  } catch {
    // Storage can be full or blocked; the next load then starts fresh.
  }
}

export function loadSession(): StoredSession | undefined {
  try {
    const text = sessionStorage.getItem(storageKey)
    if (!text) return
    const { strokes, ...session } = JSON.parse(text) as Omit<StoredSession, 'drawing'> & { strokes?: StoredImage }
    return { ...session, drawing: strokes ? { strokes: decodeImage(strokes), history: [] } : undefined }
  } catch {
    return undefined
  }
}
