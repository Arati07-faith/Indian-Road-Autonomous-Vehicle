import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    port: 5173,
    strictPort: false,
    open: false,
  },
  build: {
    target: 'esnext',
    outDir: 'dist',
  },
})
