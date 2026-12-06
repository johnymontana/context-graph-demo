// Starts `relate serve` (writer + read-only) on a throwaway copy of the pipeline snapshot, so tool
// tests exercise the real Cypher against the real engine, without a sandbox.
import { type ChildProcess, spawn } from "node:child_process";
import { cpSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { TestProject } from "vitest/node";

const SNAPSHOT = join(import.meta.dirname, "..", "agent", "sandbox", "workspace", "graph");
const procs: ChildProcess[] = [];
let dir = "";

async function waitUp(url: string) {
  for (let i = 0; i < 100; i++) {
    try {
      await fetch(url);
      return;
    } catch {
      await new Promise((r) => setTimeout(r, 100));
    }
  }
  throw new Error(`relate serve did not start at ${url}`);
}

export default async function setup(project: TestProject) {
  dir = mkdtempSync(join(tmpdir(), "cg-relate-"));
  cpSync(SNAPSHOT, join(dir, "graph"), { recursive: true });
  const writer = 17401 + Math.floor(Math.random() * 500);
  const ro = writer + 1000;
  const common = ["--auth", "relate:test", "--preview", "hybrid-search,ontology", "--database", join(dir, "graph")];
  procs.push(spawn("relate", ["serve", "--http", String(writer), ...common], { stdio: "ignore" }));
  await waitUp(`http://127.0.0.1:${writer}/`);
  // The same limits bin/rq gives the sandbox's read-only server (model-written Cypher).
  const roLimits = ["--query-timeout-secs", "20", "--query-timeout-max-secs", "20", "--max-traversal-depth", "20",
    "--expression-memory-limit", "64mb"];
  procs.push(spawn("relate", ["serve", "--read-only=live", "--http", String(ro), ...roLimits, ...common], { stdio: "ignore" }));
  await waitUp(`http://127.0.0.1:${ro}/`);
  project.provide("relate", { writer: `http://127.0.0.1:${writer}`, readOnly: `http://127.0.0.1:${ro}` });
  return async () => {
    await Promise.all(
      procs.map((p) => new Promise<void>((resolve) => (p.exitCode !== null ? resolve() : (p.once("exit", () => resolve()), p.kill())))),
    );
    rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  };
}

declare module "vitest" {
  export interface ProvidedContext {
    relate: { writer: string; readOnly: string };
  }
}
