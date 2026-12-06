// Checks that the committed snapshot is complete and consistent, so a half-updated snapshot can't ship:
//   1. the Relate store matches agent/sandbox/workspace/manifest.json's store_sha256 (same algorithm as
//      pipeline/finalize.py store_checksum);
//   2. the explorer copy (apps/web/public/graph/manifest.json) and the bundled fallback
//      (agent/lib/snapshot.generated.ts) carry the same store_sha256, content_sha256 and built_at.
//   node scripts/verify-snapshot.ts
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { MANIFEST as BUNDLED } from "../agent/lib/snapshot.generated.ts";

const root = path.join(import.meta.dirname, "..");
const workspace = path.join(root, "agent/sandbox/workspace");
const store = path.join(workspace, "graph");
const manifest = JSON.parse(readFileSync(path.join(workspace, "manifest.json"), "utf8"));
const webManifest = JSON.parse(readFileSync(path.join(root, "apps/web/public/graph/manifest.json"), "utf8"));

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

const problems: string[] = [];
const short = (v: unknown) => String(v).slice(0, 12);
if (actual !== manifest.store_sha256) {
  problems.push(`store checksum ${short(actual)} != agent/sandbox/workspace/manifest.json store_sha256 ${short(manifest.store_sha256)}`);
}
const copies: [string, Record<string, unknown>][] = [
  ["apps/web/public/graph/manifest.json", webManifest],
  ["agent/lib/snapshot.generated.ts MANIFEST", BUNDLED],
];
for (const [name, copy] of copies) {
  for (const key of ["store_sha256", "content_sha256", "built_at"]) {
    if (!manifest[key]) problems.push(`agent/sandbox/workspace/manifest.json has no ${key}`);
    else if (copy[key] !== manifest[key]) {
      problems.push(`${name} ${key} ${short(copy[key])} != agent/sandbox/workspace/manifest.json ${short(manifest[key])}`);
    }
  }
}

if (problems.length) {
  console.error("snapshot is inconsistent (rerun pipeline/finalize.py and commit all of its outputs together):");
  for (const p of new Set(problems)) console.error(`  - ${p}`);
  process.exit(1);
}
console.log(
  `snapshot ok: ${short(actual)} (${rel.length} files, built ${manifest.built_at}); ` +
    `explorer copy and bundled manifest agree (content ${short(manifest.content_sha256)})`,
);
