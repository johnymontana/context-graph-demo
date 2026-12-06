/// <reference lib="webworker" />
// The graph explorer, running in the visitor's browser: Relate compiled to WebAssembly in a
// dedicated worker. The snapshot the agent's sandbox serves is fetched once (/graph/*.jsonl),
// loaded into an OPFS-backed store keyed by the snapshot hash, and reopened instantly on later
// visits. Graph browsing, the decision trace, the schema, similarity search and the Cypher console
// all run here, so they cost the server nothing.
//
// Node/relationship ids are the snapshot's elementIds (kept as __eid), so ids from agent tool
// results and from this engine refer to the same nodes.

import { initWasm, isComplete, loadSnapshot, PREVIEW, RelateDb, storeKey } from "./load-snapshot";
import * as Q from "../../../agent/lib/queries";
import { graphFrom } from "../../../agent/lib/graph";
import { fromWasmPlan, profilable, type QueryLogEntry, slimNotifications, slimParams } from "../../../agent/lib/inspect";

declare const self: DedicatedWorkerGlobalScope;

type Row = Record<string, unknown>;
type WasmNode = { kind: "node"; id: number; labels: string[]; properties: Record<string, unknown> };
type WasmRel = { kind: "relationship"; id: number; type: string; start_node: number; end_node: number; properties: Record<string, unknown> };

export type EngineStatus = {
  state: "loading" | "ready" | "error";
  phase?: string;
  source?: "network" | "opfs";
  persisted?: boolean;
  /** Set when OPFS works but holds no copy yet: the page starts the persist worker with it. */
  persistKey?: string;
  ms?: number;
  nodes?: number;
  relationships?: number;
  bytes?: number;
  vectors?: number;
  error?: string;
};

let db: RelateDb;
const eidOf = new Map<number, string>();
let status: EngineStatus = { state: "loading", phase: "Starting" };

function post(msg: unknown) {
  self.postMessage(msg);
}
function setStatus(s: Partial<EngineStatus>) {
  status = { ...status, ...s };
  post({ type: "status", status });
}

function exec(q: string, p: unknown = {}): any {
  const r = JSON.parse(db.execute(q, JSON.stringify(p)));
  if (r.error) throw new Error(typeof r.error === "string" ? r.error : (r.error.message ?? JSON.stringify(r.error)));
  return r;
}

/** WASM values to the Query API shape the agent's graph helpers understand. */
function toApi(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(toApi);
  if (v && typeof v === "object") {
    const o = v as Record<string, any>;
    if (o.kind === "node") {
      const { __eid, ...properties } = (o as WasmNode).properties;
      return { elementId: String(__eid ?? `wasm:${o.id}`), labels: o.labels, properties };
    }
    if (o.kind === "relationship") {
      const r = o as WasmRel;
      const { __eid, ...properties } = r.properties;
      return {
        elementId: String(__eid ?? `wasm-r:${r.id}`),
        type: r.type,
        startNodeElementId: eidOf.get(r.start_node) ?? `wasm:${r.start_node}`,
        endNodeElementId: eidOf.get(r.end_node) ?? `wasm:${r.end_node}`,
        properties,
      };
    }
    return Object.fromEntries(Object.entries(o).map(([k, x]) => [k, toApi(x)]));
  }
  return v;
}

/** Snapshot elementIds live in __eid here. */
const rewrite = (statement: string) => statement.replace(/elementId\((\w+)\)/g, "$1.__eid");

function query(statement: string, params: Row = {}): Row[] {
  return (exec(rewrite(statement), params).rows as Row[]).map((row) => toApi(row) as Row);
}

// --- Loading -----------------------------------------------------------------------------------

async function load() {
  const t0 = performance.now();
  setStatus({ phase: "Loading the graph engine (WebAssembly)" });
  await initWasm();
  const key = await storeKey();

  // A complete OPFS copy from an earlier visit opens in well under a second. Otherwise load into
  // memory (fast) and let the persist worker write the OPFS copy in the background.
  let source: EngineStatus["source"] = "network";
  let bytes = 0;
  let persistKey: string | undefined;
  let opfs: RelateDb | undefined;
  try {
    opfs = await RelateDb.open(`opfs://${key}`, false, PREVIEW);
  } catch {
    opfs = undefined; // No OPFS (private browsing, old browser): in-memory, reloaded each visit.
  }
  if (opfs && isComplete(opfs)) {
    db = opfs;
    source = "opfs";
  } else {
    if (opfs) {
      opfs.free(); // Release the sync access handles for the persist worker.
      persistKey = key;
    }
    db = new RelateDb(false, PREVIEW);
    bytes = await loadSnapshot(db, (phase) => setStatus({ phase }));
  }
  for (const r of exec("MATCH (n) WHERE n.__eid IS NOT NULL RETURN id(n) AS nid, n.__eid AS eid").rows as { nid: number; eid: string }[]) eidOf.set(r.nid, r.eid);
  const counts = exec(`MATCH (n) WHERE NOT n:_LoadComplete WITH count(n) AS nodes
    RETURN nodes, COUNT { ()-[]->() } AS rels,
           COUNT { MATCH (d:Decision) WHERE d.fast_rp_embedding IS NOT NULL } AS vectors`).rows[0];
  setStatus({
    state: "ready",
    phase: undefined,
    source,
    persisted: source === "opfs",
    persistKey,
    bytes,
    ms: Math.round(performance.now() - t0),
    nodes: Number(counts.nodes),
    relationships: Number(counts.rels),
    vectors: Number(counts.vectors),
  });
}

const ready = load().catch((e) => {
  setStatus({ state: "error", error: e instanceof Error ? e.message : String(e) });
  throw e;
});

// --- Operations --------------------------------------------------------------------------------

const WRITE = /\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b/i;
const ROW_CAP = 200;

const ops: Record<string, (args: any) => unknown> = {
  sample: ({ limit = 12 }) => graphFrom(query(Q.SAMPLE_GRAPH, { limit })[0]),

  expand: ({ id, limit = 40 }) => graphFrom(query(Q.EXPAND_NODE, { id, limit })),

  relationshipsBetween: ({ ids }) =>
    query(Q.RELATIONSHIPS_BETWEEN, { ids: (ids as string[]).slice(0, 500) }).map((r: any) => ({
      id: r.r.elementId, type: r.r.type, startNodeId: r.r.startNodeElementId, endNodeId: r.r.endNodeElementId, properties: r.r.properties,
    })),

  trace: ({ id, depth = 2 }) => {
    const similar = query(Q.SIMILAR_DECISIONS, { id, limit: 5 });
    const causes = query(Q.CAUSES, { id, depth });
    const effects = query(Q.EFFECTS, { id, depth });
    return {
      similar: similar.map((s: any) => ({
        decision: { ...s, risk_factors: [], status: "", reasoning: s.reasoning_summary ?? "" },
        similarity_score: s.fast_rp_cosine_similarity,
        similarity_type: s.approximate ? "structural (approximate)" : "structural",
      })),
      causal: { decision_id: id, depth, causes: causes.map((c: any) => c.decision), effects: effects.map((e: any) => e.decision) },
    };
  },

  /** Structural lookalikes by FastRP vector, computed here (exact top-k scan in Relate). */
  similarByStructure: ({ id, k = 8 }) => {
    const statement = `MATCH (a:Decision {id: $id}) WHERE a.fast_rp_embedding IS NOT NULL
      MATCH (d:Decision)
      SEARCH d IN (VECTOR INDEX decision_fastrp_idx FOR a.fast_rp_embedding LIMIT $k) SCORE AS score
      WITH d, score WHERE d.id <> $id
      RETURN d.id AS id, d.decision_type AS decision_type, d.category AS category, d.reasoning_summary AS summary, score
      ORDER BY score DESC`;
    return run(statement, { id, k: k + 1 });
  },

  /** The schema drawer: drawn from the graph's ontology (Neo4j Ontology Graph Spec), read back from Relate. */
  schema: async () => {
    const manifest: any = await fetch("/graph/manifest.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    let ontology: any = {};
    let ontologySource = "CALL db.ontology.get('json')";
    try {
      const text = query("CALL db.ontology.get('json') YIELD ontology RETURN ontology")[0]?.ontology;
      if (typeof text === "string") ontology = JSON.parse(text);
    } catch {
      /* not stored (old cache): fall back to the file */
    }
    if (!ontology.nodes) {
      ontology = await fetch("/graph/ontology.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      ontologySource = "/graph/ontology.json";
    }
    const nodes = Object.entries<any>(ontology.nodes ?? {});
    const labelOf = (id: string) => {
      const n = ontology.nodes?.[id];
      return n?.labels?.identifier ?? n?.label ?? id;
    };
    const rels = Object.values<any>(ontology.relationships ?? {});
    const count = (x: any) => Number(x?.extensions?.custom?.count ?? 0);
    return {
      node_labels: nodes.map(([id]) => labelOf(id)),
      node_counts: Object.fromEntries(nodes.map(([id, n]) => [labelOf(id), count(n)])),
      relationship_types: [...new Set(rels.map((r) => r.type as string))],
      relationship_counts: manifest.relationship_counts ?? {},
      relationship_patterns: rels.map((r) => ({
        from_label: labelOf(r.from.node), rel_type: r.type, to_label: labelOf(r.to.node), count: count(r),
      })),
      property_keys: [...new Set(nodes.flatMap(([, n]) => Object.keys(n.properties ?? {})))].sort(),
      indexes: nodes.flatMap(([id, n]) => Object.values<any>(n.extensions?.indexes ?? {}).map((i) => ({
        name: i.name, type: i.type, labels_or_types: i.labels ?? [labelOf(id)], properties: i.properties ?? [], state: "ONLINE",
      }))),
      constraints: nodes.flatMap(([id, n]) => Object.entries<any>(n.constraints ?? {}).map(([cid, c]) => ({
        name: c.name ?? cid, type: c.type, labels_or_types: [labelOf(id)], properties: c.properties ?? [],
      }))),
      ontology,
      ontology_source: ontologySource,
      manifest,
    };
  },

  /** The Cypher console: read-only, profiled, with plan and notifications. */
  run: ({ statement, params = {} }) => run(statement, params),
};

function run(statement: string, params: Row) {
  const text = String(statement).trim().replace(/;\s*$/, "");
  const entry: QueryLogEntry = {
    seq: 1, statement: text, parameters: slimParams(params), server: "browser", mode: "run", rows: 0, notifications: [],
  };
  const stripped = text.replace(/'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"/g, "''").replace(/\/\/.*$/gm, "");
  if (WRITE.test(stripped)) {
    entry.error = { code: "read_only", message: "The console is read-only: this copy of the graph is shared with the explorer." };
    return { rows: [], columns: [], graph: { nodes: [], relationships: [] }, inspect: entry };
  }
  const explicit = /^\s*(EXPLAIN|PROFILE)\b/i.exec(text)?.[1]?.toUpperCase();
  const wrapped = explicit ? text : profilable(text) ? `PROFILE ${text}` : text;
  entry.mode = explicit === "EXPLAIN" ? "explain" : wrapped.startsWith("PROFILE") ? "profile" : "run";
  const t = performance.now();
  const r = JSON.parse(db.execute(rewrite(wrapped), JSON.stringify(params)));
  entry.roundTripMs = Math.round((performance.now() - t) * 1000) / 1000;
  if (r.error) {
    entry.error = { code: String(r.error.code ?? "error"), message: String(r.error.message ?? r.error) };
    entry.notifications = slimNotifications(r.notifications);
    return { rows: [], columns: [], graph: { nodes: [], relationships: [] }, inspect: entry };
  }
  const rows = (r.rows as Row[]).slice(0, ROW_CAP).map((row) => toApi(row) as Row);
  entry.rows = r.rows.length;
  entry.engineMs = typeof r.elapsed_ms === "number" ? Math.round(r.elapsed_ms * 1000) / 1000 : undefined;
  entry.notifications = slimNotifications(r.notifications);
  entry.plan = fromWasmPlan(r.plan);
  return { rows, columns: r.columns ?? [], truncated: r.rows.length > ROW_CAP, graph: graphFrom(rows), inspect: entry };
}

self.onmessage = async (ev: MessageEvent<{ id: number; op: string; args?: unknown }>) => {
  const { id, op, args } = ev.data;
  if (op === "status") return post({ type: "status", status });
  try {
    await ready;
    const fn = ops[op];
    if (!fn) throw new Error(`unknown op ${op}`);
    post({ type: "result", id, ok: true, value: await fn(args ?? {}) });
  } catch (e) {
    post({ type: "result", id, ok: false, error: e instanceof Error ? e.message : String(e) });
  }
};
