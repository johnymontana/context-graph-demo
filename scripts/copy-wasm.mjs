// Serves the Relate WASM binary as a static asset (apps/web/public/relate/relate_bg.wasm) for the
// in-browser graph worker. Run before `next dev` / `next build`; the copy is git-ignored.
import { copyFileSync, mkdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const src = join(dirname(require.resolve("@relate/relate-wasm")), "relate_bg.wasm");
const dest = join(import.meta.dirname, "..", "apps", "web", "public", "relate", "relate_bg.wasm");
mkdirSync(dirname(dest), { recursive: true });
copyFileSync(src, dest);
console.log(`relate_bg.wasm → ${dest} (${(statSync(dest).size / 1e6).toFixed(1)} MB)`);
