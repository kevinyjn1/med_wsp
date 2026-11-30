import { defineConfig } from "vite";

// three.js is most of the bundle; keep it in its own chunk so the app code stays small and caches separately.
export default defineConfig({
  // Relative asset paths: the built site works from any folder, e.g. https://<user>.github.io/<repo>/.
  base: "./",
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/three")) return "three";
        },
      },
    },
  },
});
