import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build output goes to backend/static so the FastAPI app can serve the whole
// product from ONE port (offline-first demo). In dev, /api and /assets are
// proxied to the backend on :8000.
export default defineConfig({
  plugins: [react()],
  // served by FastAPI under /app-assets (see backend/app/main.py)
  base: "/app-assets/",
  build: {
    outDir: "../backend/static",
    emptyOutDir: true,
    chunkSizeWarningLimit: 1600,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/assets": "http://127.0.0.1:8000",
    },
  },
});
