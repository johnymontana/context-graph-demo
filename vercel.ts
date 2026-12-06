import { withEve } from "eve/vercel";

// One Vercel project: the Next.js app (apps/web) plus the eve agent (agent/), which withEve adds
// as its own service and routes at /eve/v1/*. Local: `npm run dev:all` (vercel dev --local).
export default await withEve({
  services: {
    web: {
      framework: "nextjs",
      root: "apps/web",
      buildCommand: "node ../../scripts/copy-wasm.mjs && node ../../node_modules/next/dist/bin/next build",
    },
  },
  routes: [{ src: "^(.*)$", destination: { type: "service", service: "web" } }],
});
