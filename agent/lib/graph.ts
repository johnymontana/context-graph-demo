// Shapes Relate Query API results for the UI (NVL graph payload) and for the model (slim rows).
import type { QueryLogEntry } from "./inspect";

// The payload matches the web app's GraphData type: {nodes: [{id, labels, properties}],
// relationships: [{id, type, startNodeId, endNodeId, properties}]}.

export type GraphNode = { id: string; labels: string[]; properties: Record<string, unknown> };
export type GraphRelationship = {
  id: string;
  type: string;
  startNodeId: string;
  endNodeId: string;
  properties: Record<string, unknown>;
};
export type GraphData = { nodes: GraphNode[]; relationships: GraphRelationship[] };

export const MAX_NODES = 60;
export const MAX_RELS = 90;

type ApiNode = { elementId: string; labels: string[]; properties: Record<string, unknown> };
type ApiRel = {
  elementId: string;
  type: string;
  startNodeElementId: string;
  endNodeElementId: string;
  properties: Record<string, unknown>;
};

const isNode = (v: any): v is ApiNode =>
  v && typeof v === "object" && typeof v.elementId === "string" && Array.isArray(v.labels);
const isRel = (v: any): v is ApiRel =>
  v && typeof v === "object" && typeof v.elementId === "string" && typeof v.startNodeElementId === "string";

/** Drops embeddings, shortens long strings and lists. Used for everything that leaves a tool. */
export function slimProperties(props: Record<string, unknown> = {}, maxString = 300): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(props)) {
    if (k.endsWith("_embedding") || k === "embedding") continue;
    if (typeof v === "string" && v.length > maxString) out[k] = v.slice(0, maxString) + "…";
    else if (Array.isArray(v) && v.length > 10) out[k] = [...v.slice(0, 10), `…(+${v.length - 10})`];
    else out[k] = v;
  }
  return out;
}

/** Query rows as they leave a tool for the UI: nodes and relationships keep their shape with slimmed
 * properties, and embeddings are dropped everywhere (bare vectors are collapsed to a note). */
export function slimRows(value: unknown, depth = 0): unknown {
  if (depth > 8) return "…";
  if (Array.isArray(value)) {
    if (value.length > 24 && value.every((x) => typeof x === "number")) return `[vector: ${value.length} floats]`;
    return value.map((v) => slimRows(v, depth + 1));
  }
  if (isNode(value) || isRel(value)) return { ...value, properties: slimProperties(value.properties) };
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .filter(([k]) => !k.endsWith("_embedding") && k !== "embedding")
        .map(([k, v]) => [k, slimRows(v, depth + 1)]),
    );
  }
  return value;
}

export class GraphBuilder {
  private nodes = new Map<string, GraphNode>();
  private rels = new Map<string, GraphRelationship>();

  add(value: unknown): this {
    if (Array.isArray(value)) value.forEach((v) => this.add(v));
    else if (isRel(value)) this.addRel(value);
    else if (isNode(value)) this.addNode(value);
    else if (value && typeof value === "object") Object.values(value).forEach((v) => this.add(v));
    return this;
  }

  addNode(n: ApiNode) {
    if (!this.nodes.has(n.elementId) && this.nodes.size < MAX_NODES) {
      this.nodes.set(n.elementId, { id: n.elementId, labels: n.labels, properties: slimProperties(n.properties) });
    }
  }

  addRel(r: ApiRel) {
    if (!this.rels.has(r.elementId) && this.rels.size < MAX_RELS) {
      this.rels.set(r.elementId, {
        id: r.elementId,
        type: r.type,
        startNodeId: r.startNodeElementId,
        endNodeId: r.endNodeElementId,
        properties: slimProperties(r.properties),
      });
    }
  }

  build(): GraphData {
    // Only keep relationships whose endpoints are both present, so NVL never draws dangling edges.
    const relationships = [...this.rels.values()].filter((r) => this.nodes.has(r.startNodeId) && this.nodes.has(r.endNodeId));
    return { nodes: [...this.nodes.values()], relationships };
  }
}

export function graphFrom(...values: unknown[]): GraphData {
  const b = new GraphBuilder();
  values.forEach((v) => b.add(v));
  return b.build();
}

const KEY_PROPS = ["id", "name", "account_number", "decision_type", "category", "status", "amount", "risk_score",
  "confidence_score", "reasoning_summary", "community_id", "title", "description", "outcome"];

/** For the model: replace node/relationship objects with compact summaries; strip embeddings. */
export function slimForModel(value: unknown, depth = 0): unknown {
  if (depth > 6) return "…";
  if (Array.isArray(value)) return value.slice(0, 50).map((v) => slimForModel(v, depth + 1));
  if (isRel(value)) return { type: value.type, ...slimProperties(value.properties, 160) };
  if (isNode(value)) {
    const p = slimProperties(value.properties, 200);
    const keyed = Object.fromEntries(KEY_PROPS.filter((k) => k in p).map((k) => [k, p[k]]));
    return { labels: value.labels, elementId: value.elementId, ...(Object.keys(keyed).length ? keyed : p) };
  }
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .filter(([k]) => !k.endsWith("_embedding"))
        .map(([k, v]) => [k, slimForModel(v, depth + 1)]),
    );
  }
  if (typeof value === "string" && value.length > 600) return value.slice(0, 600) + "…";
  return value;
}

export type ToolOutput<T> = {
  result: T;
  graph?: GraphData;
  /** Statements the call ran, with plans and timings: UI-only (query inspector), never sent to the model. */
  queries?: QueryLogEntry[];
  /** Element ids (nodes and relationships) the UI should emphasise, e.g. a path. UI-only. */
  highlight?: string[];
};

/** toModelOutput for every graph tool: the model gets `result` (slimmed), never the graph payload. */
export function modelView(output: Partial<ToolOutput<unknown>> & { progress?: unknown }) {
  const value = slimForModel(output.result) as Record<string, unknown> | unknown;
  const shown = output.graph ? { graph: `${output.graph.nodes.length} nodes shown in the UI graph panel` } : {};
  return { type: "json" as const, value: { result: value, ...shown } as any };
}
