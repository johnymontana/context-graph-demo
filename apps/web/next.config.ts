import path from "node:path";
import { withBotId } from "botid/next/config";
import type { NextConfig } from "next";

const repoRoot = path.join(import.meta.dirname, "../..");

const nextConfig: NextConfig = {
  reactStrictMode: true,
  transpilePackages: ["@neo4j-nvl/react", "@neo4j-nvl/base"],
  experimental: { optimizePackageImports: ["@chakra-ui/react"] },
  // The explorer reuses the agent's Cypher and graph helpers from ../../agent/lib.
  turbopack: { root: repoRoot },
  outputFileTracingRoot: repoRoot,
  outputFileTracingIncludes: {
    "/api/**": ["./data/**", "../../node_modules/@relate/relate-wasm/relate_bg.wasm"],
  },
  serverExternalPackages: ["@relate/relate-wasm"],
  // `npm run dev:web` against a separately started `eve dev` (EVE_DEV_URL=http://127.0.0.1:2000).
  // Deployed, and under `vercel dev --local`, /eve/v1/* is routed to the agent service by vercel.ts.
  async rewrites() {
    const eve = process.env.EVE_DEV_URL;
    return eve ? [{ source: "/eve/:path*", destination: `${eve}/eve/:path*` }] : [];
  },
};

export default withBotId(nextConfig);
