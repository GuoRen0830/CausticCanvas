import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { defineConfig, type Plugin } from 'vite'

// Cloud-synced folders such as an iCloud Desktop touch files while uploading
// them. The watcher reports a change, and the dev server reloads the page in
// the middle of a drawing. Forward a change only when the bytes differ from
// the last version the server saw.
function ignoreUnchangedFiles(): Plugin {
  const seen = new Map<string, string>()
  const digest = (file: string) => {
    try { return createHash('sha1').update(readFileSync(file)).digest('hex') }
    catch { return undefined }
  }
  const remember = (file: string) => {
    if (!seen.has(file)) {
      const hash = digest(file)
      if (hash) seen.set(file, hash)
    }
  }
  return {
    name: 'ignore-unchanged-files',
    apply: 'serve',
    transform(_code, id) {
      remember(id.split('?')[0])
    },
    transformIndexHtml(_html, context) {
      remember(context.filename)
    },
    configureServer(server) {
      const watcher = server.watcher
      const emit = watcher.emit.bind(watcher) as (event: string | symbol, ...args: unknown[]) => boolean
      watcher.emit = ((event: string | symbol, ...args: unknown[]) => {
        const file = args[0]
        if (event === 'change' && typeof file === 'string') {
          const hash = digest(file)
          if (hash && seen.get(file) === hash) return false
          if (hash) seen.set(file, hash)
        }
        return emit(event, ...args)
      }) as typeof watcher.emit
    },
  }
}

export default defineConfig({
  plugins: [ignoreUnchangedFiles()],
})
