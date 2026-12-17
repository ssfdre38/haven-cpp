import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'path';

export default defineConfig({
  plugins: [react()],
  base: '/',
  server: {
    port: 5173,
    proxy: {
      '/v1': 'http://127.0.0.1:11436',
      '/api': 'http://127.0.0.1:11436',
      '/health': 'http://127.0.0.1:11436',
      '/props': 'http://127.0.0.1:11436',
      '/slots': 'http://127.0.0.1:11436',
      '/completion': 'http://127.0.0.1:11436',
      '/uploads': 'http://127.0.0.1:11436',
    },
  },
  build: {
    outDir: '../wwwroot',
    // Critical: preserve runtime files in wwwroot/ (.hmb vaults, memories.json, uploads/, models_config.json)
    emptyOutDir: false,
    assetsDir: 'assets',
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        gallery: resolve(__dirname, 'gallery.html'),
        memories: resolve(__dirname, 'memories.html'),
      },
    },
  },
});
