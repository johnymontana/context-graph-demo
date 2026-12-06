// Shared by the graph worker (in-memory load) and the persist worker (OPFS copy for next visit):
// downloads the snapshot copy in /graph/*.jsonl and loads it into a Relate store.
import init, { RelateDb } from "@relate/relate-wasm";

// hybrid-search: SEARCH (structural lookalikes); ontology: db.ontology.* (the schema drawer, the console)
export const PREVIEW = "hybrid-search,ontology";
const MARKER = "_LoadComplete";

export function execOn(db: RelateDb) {
  return (q: string, p: unknown = {}): any => {
    const r = JSON.parse(db.execute(q, JSON.stringify(p)));
    if (r.error) throw new Error(typeof r.error === "string" ? r.error : (r.error.message ?? JSON.stringify(r.error)));
    return r;
  };
}

let initialized: Promise<unknown> | undefined;
export const initWasm = () => (initialized ??= init({ module_or_path: "/relate/relate_bg.wasm" }));

const STORE_PREFIX = "ctxgraph-";
// Set by next.config.ts from the installed package: a new engine version gets a fresh store.
const ENGINE_VERSION = (process.env.NEXT_PUBLIC_RELATE_WASM_VERSION ?? "0").replace(/[^A-Za-z0-9]/g, "");

/** The OPFS store name: the snapshot hash plus the engine version. */
export async function storeKey(): Promise<string> {
  const manifest = await fetch("/graph/manifest.json").then((r) => r.json()).catch(() => ({}));
  const snapshot = String(manifest.store_sha256 ?? manifest.built_at ?? "dev").replace(/[^A-Za-z0-9]/g, "").slice(0, 16);
  return `${STORE_PREFIX}${snapshot}-r${ENGINE_VERSION}`;
}

/** Deletes the OPFS stores of other snapshots and engine versions (relate-wasm keeps them in relate/<name>/). */
export async function dropStaleStores(keep: string) {
  try {
    const base = await (await navigator.storage.getDirectory()).getDirectoryHandle("relate");
    const names: string[] = [];
    for await (const name of (base as unknown as { keys(): AsyncIterable<string> }).keys()) names.push(name);
    for (const name of names) {
      if (!name.startsWith(STORE_PREFIX) || name === keep) continue;
      // Another tab still on an old version holds its files open: that one goes on a later visit.
      await base.removeEntry(name, { recursive: true }).catch(() => {});
    }
  } catch {
    // No OPFS, or nothing stored yet.
  }
}

export const isComplete = (db: RelateDb) => Number(execOn(db)(`MATCH (m:${MARKER}) RETURN count(m) AS n`).rows[0]?.n ?? 0) > 0;

let snapshot: Promise<{ nodes: any[]; rels: any[]; ontology: string | null; bytes: number }> | undefined;
async function fetchSnapshot() {
  const get = async (u: string) => {
    const res = await fetch(u);
    if (!res.ok) throw new Error(`${u}: HTTP ${res.status}`);
    return res.text();
  };
  const [n, r, ontology] = await Promise.all([
    get("/graph/nodes.jsonl"),
    get("/graph/rels.jsonl"),
    get("/graph/ontology.json").catch(() => null),
  ]);
  const lines = (t: string) => t.split("\n").filter(Boolean).map((l) => JSON.parse(l));
  return { nodes: lines(n), rels: lines(r), ontology, bytes: n.length + r.length };
}

/** Loads the snapshot into an empty store; returns the bytes downloaded. */
export async function loadSnapshot(db: RelateDb, phase: (p: string) => void = () => {}): Promise<number> {
  const exec = execOn(db);
  phase("Downloading the graph snapshot");
  const { nodes, rels, ontology, bytes } = await (snapshot ??= fetchSnapshot());
  phase(`Loading ${nodes.length.toLocaleString("en-US")} nodes into Relate`);
  const created = exec(
    "UNWIND $rows AS row CREATE (n:$(row.labels)) SET n = row.p, n.__eid = row.id RETURN row.id AS eid, id(n) AS nid",
    { rows: nodes },
  ).rows as { eid: string; nid: number }[];
  const nid = new Map(created.map((r) => [r.eid, r.nid]));
  phase(`Linking ${rels.length.toLocaleString("en-US")} relationships`);
  exec(
    `UNWIND $rows AS row MATCH (a) WHERE id(a) = row.s MATCH (b) WHERE id(b) = row.t
     CREATE (a)-[x:$(row.type)]->(b) SET x = row.p, x.__eid = row.id`,
    { rows: rels.map((r: any) => ({ id: r.id, type: r.type, s: nid.get(r.s), t: nid.get(r.t), p: r.p })) },
  );
  exec("CREATE INDEX decision_id IF NOT EXISTS FOR (d:Decision) ON (d.id)");
  const dims = Number(exec("MATCH (d:Decision) WHERE d.fast_rp_embedding IS NOT NULL RETURN size(d.fast_rp_embedding) AS n LIMIT 1").rows[0]?.n ?? 0);
  if (dims) {
    exec(`CREATE VECTOR INDEX decision_fastrp_idx IF NOT EXISTS FOR (d:Decision) ON (d.fast_rp_embedding)
          OPTIONS {indexConfig: {\`vector.dimensions\`: ${dims}, \`vector.similarity_function\`: 'cosine'}}`);
  }
  // The graph's ontology (Neo4j Ontology Graph Spec), stored the same way finalize stores it in the
  // sandbox snapshot: CALL db.ontology.get() then answers in the browser too.
  if (ontology) {
    try {
      exec("CALL db.ontology.set($o)", { o: ontology });
    } catch (e) {
      console.warn("ontology not stored:", e);
    }
  }
  exec(`CREATE (:${MARKER} {at: $at})`, { at: new Date().toISOString() });
  return bytes;
}

export { RelateDb };
