import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { VitePWA } from 'vite-plugin-pwa';

export default defineConfig({
  base: './',
  plugins: [
    react(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['img/*', 'icon.svg'],
      manifest: {
        name: 'Viria',
        short_name: 'Viria',
        description: 'Viria – the HIV strategy board game',
        theme_color: '#f6f1e7',
        background_color: '#f6f1e7',
        display: 'fullscreen',
        orientation: 'landscape',
        start_url: './',
        icons: [
          { src: 'icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
        ],
      },
      workbox: { globPatterns: ['**/*.{js,css,html,webp,png,svg,mp3,json,woff2}'], maximumFileSizeToCacheInBytes: 12_000_000 }, // 512-unit network ~9 MB (shrink later)
    }),
  ],
  server: { host: true },
});
