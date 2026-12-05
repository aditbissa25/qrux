import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The web app is UI only: every NLP request goes to the Python API (/api/*).
// In development, Vite proxies /api to the Flask server (python server.py).
export default defineConfig({
  base: './',
  plugins: [react()],
  build: { outDir: 'dist', target: 'es2022', chunkSizeWarningLimit: 1600, assetsInlineLimit: 0 },
  server: { host: '127.0.0.1', proxy: { '/api': 'http://127.0.0.1:5000' } },
});
