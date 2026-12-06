import { DefaultSandbox, defineSandbox } from "eve/sandbox";

// Each session gets its own sandbox seeded from agent/sandbox/workspace/: the Relate graph store
// built by the pipeline (graph/), bin/rq, ontology.json (Neo4j Ontology Graph Spec; also stored in the graph) and manifest.json. Relate serves it on
// loopback: 7401 writer (tools), 7402 read-only (model-written Cypher). Deny-all network policy:
// nothing in the sandbox needs the internet after `prepare`.

// Pinned Relate CLI build, checked against the signed v1.5.0 SHA256SUMS.
const RELATE_VERSION = "v1.5.0";
const RELATE_SHA256: Record<string, string> = {
  amd64: "fc4eec69a6bd1d6ece7a08fb058171d932aeee0ab4c53b6b8be194263a59dd1c",
  arm64: "37a104fa1a8e0b2fe5cb92c6e9e3a44631c44afe2edf94f1765888d53493e9d9",
};

const installRelate = `
set -euo pipefail
case "$(uname -m)" in
  x86_64|amd64) arch=amd64; sum=${RELATE_SHA256.amd64} ;;
  aarch64|arm64) arch=arm64; sum=${RELATE_SHA256.arm64} ;;
  *) echo "unsupported arch $(uname -m)" >&2; exit 1 ;;
esac
tmp=$(mktemp -d)
curl -sSfL -o "$tmp/relate" "https://github.com/relatedb/relate/releases/download/${RELATE_VERSION}/relate-linux-$arch"
echo "$sum  $tmp/relate" | sha256sum -c -
sudo install -m 0755 "$tmp/relate" /usr/local/bin/relate
rm -rf "$tmp"
relate --version | head -1
`;

// DefaultSandbox: Vercel Sandbox on Vercel, Docker for local `eve dev`; the same workspace runs on both.
export const environment = DefaultSandbox.environment({
  vercel: { resources: { vcpus: 2 } },
  idleTimeoutMs: 5 * 60 * 1000,
  prepare: async (sandbox) => {
    const install = await sandbox.run({ command: installRelate });
    if (install.exitCode !== 0) throw new Error(`Relate install failed: ${install.stderr || install.stdout}`);
    // Build-time check: the seeded store opens read-only with this binary on this OS.
    const check = await sandbox.run({
      command: `relate query "MATCH (d:Decision) RETURN count(d) AS decisions" --database graph --read-only --mode jsonl`,
    });
    if (check.exitCode !== 0) throw new Error(`Seed store check failed: ${check.stderr || check.stdout}`);
    console.log(`[prepare] ${install.stdout.trim()} :: ${check.stdout.trim()}`);
  },
});

export default defineSandbox(async () => {
  const sandbox = await environment.open({ networkPolicy: "deny-all" });
  // Warm both Relate servers at session open (safe to repeat: rq is a no-op when they're up),
  // so the first tool call doesn't pay ~1 s of server start.
  // `wait PID` returns that job's exit status (a bare `wait` always returns 0).
  const warm = await sandbox.run({ command: "bash bin/rq 7401 & a=$!; bash bin/rq 7402 & b=$!; wait $a && wait $b" });
  if (warm.exitCode !== 0) throw new Error(`Relate warm-up failed: ${warm.stderr || warm.stdout}`);
  return sandbox;
});
