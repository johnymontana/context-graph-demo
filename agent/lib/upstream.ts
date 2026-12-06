// Phase 6 write-back: copy one recorded decision's 1-hop subgraph into a moderated Neo4j database.
// Runs in the agent runtime with NEO4J_* from the server environment, so the Neo4j credentials
// never enter the sandbox. (`relate push` would need the store's writer lock, which the session's
// writer server holds.) Idempotent: everything is MERGEd on id.
import * as Q from "./queries";
import type { Relate } from "./relate";

/** Write-back needs WRITEBACK_ENABLED=true, a Neo4j target, and a gated deployment (EVE_PUBLIC=false):
 * on the public demo any anonymous visitor could approve the push. */
export const writebackEnabled = () =>
  process.env.WRITEBACK_ENABLED === "true" && process.env.EVE_PUBLIC === "false" &&
  !!process.env.NEO4J_QUERY_URL && !!process.env.NEO4J_PASSWORD;

async function neo4j(statement: string, parameters: Record<string, unknown>) {
  const auth = Buffer.from(`${process.env.NEO4J_USERNAME ?? "neo4j"}:${process.env.NEO4J_PASSWORD}`).toString("base64");
  const res = await fetch(process.env.NEO4J_QUERY_URL!, {
    method: "POST",
    headers: { Authorization: `Basic ${auth}`, "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({ statement, parameters }),
  });
  const body: any = await res.json().catch(() => ({}));
  if (!res.ok || body.errors?.length) throw new Error(`Neo4j write failed: ${body.errors?.[0]?.message ?? res.status}`);
  return body;
}

const JSONABLE = (v: unknown): unknown =>
  Array.isArray(v) || v === null || ["string", "number", "boolean"].includes(typeof v) ? v : String(v);

export async function pushDecision(relate: Relate, id: string) {
  if (!writebackEnabled()) throw new Error("Write-back is off on this deployment.");
  const rows = await relate.read(Q.PUSH_SUBGRAPH, { id });
  if (!rows.length) throw new Error(`No decision ${id} in this session's graph`);
  const decision = Object.fromEntries(
    Object.entries(rows[0].decision as Record<string, unknown>)
      .filter(([k]) => k !== "fast_rp_embedding" && k !== "community_id") // GDS recomputes these upstream
      .map(([k, v]) => [k, JSONABLE(v)]),
  );
  if (decision.source !== "agent") throw new Error("Only decisions recorded by the agent can be pushed upstream.");
  const rels = (rows[0].rels as any[]).filter((r) => r.type && r.id && !/^(HAS_SIMILAR_FACTORS|BELONGS_TO_DECISION_COMMUNITY)$/.test(r.type));
  await neo4j(Q.UPSTREAM_MERGE_DECISION, { decision });
  const res = await neo4j(Q.UPSTREAM_MERGE_RELS, { id, rels });
  return { decision_id: id, relationships: rels.length, merged: res.data?.values?.[0]?.[0] ?? rels.length };
}
