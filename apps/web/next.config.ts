import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { withBotId } from "botid/next/config";
import type { NextConfig } from "next";

const repoRoot = path.join(import.meta.dirname, "../..");

// Part of the browser's OPFS cache key (workers/load-snapshot.ts), so an engine upgrade reloads the graph.
const relateWasmVersion: string = JSON.parse(
  readFileSync(path.join(path.dirname(createRequire(import.meta.url).resolve("@relate/relate-wasm")), "package.json"), "utf8"),
).version;

const nextConfig: NextConfig = {
  reactStrictMode: true,
  env: { NEXT_PUBLIC_RELATE_WASM_VERSION: relateWasmVersion },
  transpilePackages: ["@neo4j-nvl/react", "@neo4j-nvl/base"],
  experimental: { optimizePackageImports: ["@chakra-ui/react"] },
  // The in-browser graph worker reuses the agent's Cypher and graph helpers from ../../agent/lib.
  turbopack: { root: repoRoot },
  outputFileTracingRoot: repoRoot,
  // `npm run dev:web` against a separately started `eve dev` (EVE_DEV_URL=http://127.0.0.1:2000).
  // Deployed, and under `vercel dev --local`, /eve/v1/* is routed to the agent service by vercel.ts.
  async rewrites() {
    const eve = process.env.EVE_DEV_URL;
    return eve ? [{ source: "/eve/:path*", destination: `${eve}/eve/:path*` }] : [];
  },
};

export default withBotId(nextConfig);
