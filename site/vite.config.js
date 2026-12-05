import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  base: './',
  resolve: {
    alias: {
      '@forest-ml': resolve(__dirname, 'src/ml'),
      '@forest-world': resolve(__dirname, 'src/world'),
      '@shared': resolve(__dirname, 'src/shared'),
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        p01: resolve(__dirname, '01-make-it-better/index.html'),
        p02: resolve(__dirname, '02-20-questions/index.html'),
        p03: resolve(__dirname, '03-spiky-bluebird/index.html'),
        p04: resolve(__dirname, '04-dog-on-a-leash/index.html'),
        p05: resolve(__dirname, '05-license-plate/index.html'),
        p06: resolve(__dirname, '06-opposite-goals/index.html'),
        p08: resolve(__dirname, '08-shadow-puppet/index.html'),
        p09: resolve(__dirname, '09-forest-rovers/index.html'),
        p10: resolve(__dirname, '10-flipped-amdahl/index.html'),
        p11: resolve(__dirname, '11-shannon-entropy/index.html'),
        p12: resolve(__dirname, '12-compression-and-dpi/index.html'),
        p13: resolve(__dirname, '13-rate-distortion/index.html'),
        p14: resolve(__dirname, '14-alignment-as-distortion/index.html'),
        p15: resolve(__dirname, '15-the-lagoon/index.html'),
        p16: resolve(__dirname, '16-three-song-radio/index.html'),
        p18: resolve(__dirname, '18-pareto-frontier/index.html'),
        p19: resolve(__dirname, '19-inner-outer-loop/index.html'),
      },
    },
  },
});
