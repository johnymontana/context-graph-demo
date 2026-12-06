// Checks that the committed Relate store matches its manifest checksum (same algorithm as
// pipeline/finalize.py store_checksum), so a half-updated snapshot can't ship.
//   node scripts/verify-snapshot.ts
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";

const workspace = path.join(import.meta.dirname, "../agent/sandbox/workspace");
const store = path.join(workspace, "graph");
const manifest = JSON.parse(readFileSync(path.join(workspace, "manifest.json"), "utf8"));

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = path.join(dir, name);
    return statSync(p).isDirectory() ? files(p) : [p];
  });
}

// Python sorts Path objects component-wise; sorting by relative POSIX path with "/" first matches it.
const rel = files(store)
  .filter((p) => path.basename(p) !== ".relate.writer")
  .map((p) => path.relative(store, p).split(path.sep));
rel.sort((a, b) => {
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1;
  return a.length - b.length;
});

const h = createHash("sha256");
for (const parts of rel) {
  h.update(parts.join("/"));
  h.update(readFileSync(path.join(store, ...parts)));
}
const actual = h.digest("hex");
if (actual !== manifest.store_sha256) {
  console.error(`snapshot checksum mismatch: store ${actual.slice(0, 12)}, manifest ${String(manifest.store_sha256).slice(0, 12)}`);
  process.exit(1);
}
console.log(`snapshot ok: ${actual.slice(0, 12)} (${rel.length} files, built ${manifest.built_at})`);
