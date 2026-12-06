import "server-only";
// The graph explorer: the same snapshot the agent's sandbox serves, loaded into an in-process
// Relate (WASM) once per warm function instance (~1 s). Read-only lookups for the graph panel,
// trace panel and schema drawer, so the UI never spends model tokens or sandbox time.
//
// Node/relationship ids are the snapshot's elementIds (kept as __eid), so ids from agent tool
// results and from the explorer refer to the same nodes.

import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import path from "node:path";
import init, { RelateDb } from "@relate/relate-wasm";
import YAML from "yaml";
import * as Q from "../../../agent/lib/queries.ts";
import { graphFrom, type GraphData } from "../../../agent/lib/graph.ts";

const DATA = path.join(process.cwd(), "data");

type WasmNode = { kind: "node"; id: number; labels: string[]; properties: Record<string, unknown> };
type WasmRel = { kind: "relationship"; id: number; type: string; start_node: number; end_node: number; properties: Record<string, unknown> };

class Explorer {
  constructor(private db: RelateDb, private eidOf: Map<number, string>) {}

  query(statement: string, params: Record<string, unknown> = {}): Record<string, unknown>[] {
    // Snapshot elementIds live in __eid here.
    const stmt = statement.replace(/elementId\((\w+)\)/g, "$1.__eid");
    const r = JSON.parse(this.db.execute(stmt, JSON.stringify(params)));
    if (r.error) throw new Error(typeof r.error === "string" ? r.error : JSON.stringify(r.error));
    return (r.rows as Record<string, unknown>[]).map((row) => this.toApi(row) as Record<string, unknown>);
  }

  /** Converts WASM values to the Query API shape the agent's graph helpers understand. */
  private toApi(v: unknown): unknown {
    if (Array.isArray(v)) return v.map((x) => this.toApi(x));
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
          startNodeElementId: this.eidOf.get(r.start_node) ?? `wasm:${r.start_node}`,
          endNodeElementId: this.eidOf.get(r.end_node) ?? `wasm:${r.end_node}`,
          properties,
        };
      }
      return Object.fromEntries(Object.entries(o).map(([k, x]) => [k, this.toApi(x)]));
    }
    return v;
  }
}

async function load(): Promise<Explorer> {
  // Located at runtime (not via require.resolve) so the bundler leaves the binary alone;
  // next.config.ts traces it into the function.
  const wasmPath = [process.cwd(), path.join(process.cwd(), "../..")]
    .map((d) => path.join(d, "node_modules/@relate/relate-wasm/relate_bg.wasm"))
    .find((f) => existsSync(f));
  if (!wasmPath) throw new Error("relate_bg.wasm not found");
  const wasm = await readFile(wasmPath);
  await init({ module_or_path: wasm });
  const db = new RelateDb();
  const exec = (q: string, p: unknown) => {
    const r = JSON.parse(db.execute(q, JSON.stringify(p)));
    if (r.error) throw new Error(JSON.stringify(r.error));
    return r.rows as any[];
  };
  const lines = async (f: string) =>
    (await readFile(path.join(DATA, "graph", f), "utf8")).split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const [nodes, rels] = await Promise.all([lines("nodes.jsonl"), lines("rels.jsonl")]);

  const created = exec("UNWIND $rows AS row CREATE (n:$(row.labels)) SET n = row.p, n.__eid = row.id RETURN row.id AS eid, id(n) AS nid",
    { rows: nodes });
  const nid = new Map<string, number>(created.map((r) => [r.eid, r.nid]));
  const eidOf = new Map<number, string>(created.map((r) => [r.nid, r.eid]));
  exec(`UNWIND $rows AS row MATCH (a) WHERE id(a) = row.s MATCH (b) WHERE id(b) = row.t
        CREATE (a)-[x:$(row.type)]->(b) SET x = row.p, x.__eid = row.id`,
    { rows: rels.map((r) => ({ id: r.id, type: r.type, s: nid.get(r.s), t: nid.get(r.t), p: r.p })) });
  exec("CREATE INDEX decision_id FOR (d:Decision) ON (d.id)", {});
  return new Explorer(db, eidOf);
}

let loading: Promise<Explorer> | undefined;
export function explorer(): Promise<Explorer> {
  loading ??= load().catch((e) => {
    loading = undefined;
    throw e;
  });
  return loading;
}

// --- Lookups ---------------------------------------------------------------------------------

export async function sampleGraph(limit = 12): Promise<GraphData> {
  const [row] = (await explorer()).query(Q.SAMPLE_GRAPH, { limit });
  return graphFrom(row);
}

export async function expandNode(id: string, limit = 40): Promise<GraphData> {
  return graphFrom((await explorer()).query(Q.EXPAND_NODE, { id, limit }));
}

export async function relationshipsBetween(ids: string[]): Promise<GraphData["relationships"]> {
  const ex = await explorer();
  const rows = ex.query(Q.RELATIONSHIPS_BETWEEN, { ids: ids.slice(0, 500) });
  // graphFrom drops relationships whose endpoints are absent, so build them directly.
  return rows.map((r: any) => ({
    id: r.r.elementId, type: r.r.type, startNodeId: r.r.startNodeElementId, endNodeId: r.r.endNodeElementId,
    properties: r.r.properties,
  }));
}

export async function decisionTrace(id: string, depth = 2) {
  const ex = await explorer();
  const similar = ex.query(Q.SIMILAR_DECISIONS, { id, limit: 5 });
  const causes = ex.query(Q.CAUSES, { id, depth });
  const effects = ex.query(Q.EFFECTS, { id, depth });
  return {
    similar: similar.map((s: any) => ({
      decision: { ...s, risk_factors: [], status: "", reasoning: s.reasoning_summary ?? "" },
      similarity_score: s.fast_rp_cosine_similarity,
      similarity_type: s.approximate ? "structural (approximate)" : "structural",
    })),
    causal: { decision_id: id, depth, causes: causes.map((c: any) => c.decision), effects: effects.map((e: any) => e.decision) },
  };
}

export async function graphSchema() {
  const ex = await explorer();
  const [ontology, manifest] = await Promise.all([
    readFile(path.join(DATA, "ontology.yaml"), "utf8").then((t) => YAML.parse(t)),
    readFile(path.join(DATA, "manifest.json"), "utf8").then((t) => JSON.parse(t)),
  ]);
  const patterns = ex.query(
    `MATCH (a)-[r]->(b) WITH labels(a)[0] AS from_label, type(r) AS rel_type, labels(b)[0] AS to_label
     RETURN from_label, rel_type, to_label, count(*) AS count ORDER BY count DESC`);
  return {
    node_labels: Object.keys(ontology.labels ?? {}),
    node_counts: manifest.label_counts ?? {},
    relationship_types: Object.keys(ontology.relationships ?? {}),
    relationship_counts: manifest.relationship_counts ?? {},
    relationship_patterns: patterns,
    property_keys: [...new Set(Object.values<any>(ontology.labels ?? {}).flatMap((l) => Object.keys(l.properties ?? {})))].sort(),
    indexes: (manifest.indexes ?? []).map((i: any) => ({ name: i.name, type: i.type, labels_or_types: [], properties: [], state: i.state })),
    constraints: [],
    ontology,
    manifest,
  };
}
