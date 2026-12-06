// Records a decision with its evidence (plan §8.4) and approximate structure (§8.2).
import { createHash } from "node:crypto";
import { embed } from "./embed";
import { approximateFastRP, majorityCommunity } from "./inductive";
import * as Q from "./queries";
import { type Relate, WRITER_PORT } from "./relate";
import type { Retrieval } from "./state";

export type RecordInput = {
  decision_type: string;
  category: string;
  reasoning: string;
  customer_id?: string;
  account_id?: string;
  transaction_id?: string;
  risk_factors: string[];
  precedent_ids: string[];
  policy_ids: string[];
  confidence_score: number;
  requires_escalation: boolean;
};

/** A UUID-shaped id derived from the tool call, so a replayed call never creates a second decision. */
export function decisionIdFor(callId: string): string {
  const h = createHash("sha256").update(`decision:${callId}`).digest("hex");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-4${h.slice(13, 16)}-a${h.slice(17, 20)}-${h.slice(20, 32)}`;
}

/** Approximate structure from the neighbours the GDS projection would give this decision. Safe to
 * repeat: it SETs the vector and community and MERGEs the similarity edges. */
async function applyStructure(relate: Relate, id: string): Promise<Record<string, unknown>> {
  const neighbours = await relate.read(Q.STRUCTURAL_NEIGHBOURS, { id });
  const vector = approximateFastRP(neighbours.map((n) => n.embedding as number[]));
  if (!vector) return { approximate: true, neighbours: neighbours.length, embedding: false };
  const nearest = await relate.read(Q.NEAREST_BY_STRUCTURE, { k: 11, embedding: vector, id });
  const community_id = majorityCommunity(nearest.map((n) => ({ community_id: n.community_id, score: Number(n.score) })));
  const similar = nearest.filter((n) => Number(n.score) >= 0.6).slice(0, 10).map((n) => ({ id: n.id, score: n.score }));
  await relate.write(Q.APPLY_STRUCTURE, { id, embedding: vector, community_id, similar });
  return { approximate: true, neighbours: neighbours.length, embedding: true, community_id, similar: similar.length };
}

export async function recordDecision(
  relate: Relate,
  input: RecordInput,
  ctx: { sessionId: string; callId: string; retrievals: Retrieval[]; signal?: AbortSignal },
) {
  const id = decisionIdFor(ctx.callId);
  // The decision and its evidence are written in one transaction (below), so an existing decision is
  // a complete one. Structure is derived afterwards and is idempotent: a replay redoes it, in case the
  // earlier run stopped between the two steps.
  const existing = await relate.read(Q.DECISION_EXISTS, { id });
  if (existing.length) return { decision_id: id, status: "already_recorded" as const, structure: await applyStructure(relate, id) };

  const embedding = await embed(input.reasoning, ctx.signal).catch(() => null);
  const subjects = [input.customer_id, input.account_id, input.transaction_id].filter(Boolean) as string[];
  // Cite each precedent with the retrieval that surfaced it, so the trace shows how it was found.
  const cited = input.precedent_ids.map((pid) => {
    const via = [...ctx.retrievals].reverse().find((r) => r.decision_ids.includes(pid));
    const rank = via ? via.decision_ids.indexOf(pid) + 1 : null;
    return { id: pid, method: via?.name ?? "agent", score: rank ? Math.round((1 / rank) * 1000) / 1000 : null };
  });
  const summary = input.reasoning.length > 120 ? input.reasoning.slice(0, 117) + "…" : input.reasoning;

  const [, , linkedSubjects, linkedCited, linkedPolicies, linkedCalls] = await relate.batch(WRITER_PORT, [
    { statement: Q.ENSURE_SESSION, parameters: { session_id: ctx.sessionId, channel: "eve" } },
    {
      statement: Q.CREATE_DECISION,
      parameters: {
        session_id: ctx.sessionId, id, decision_type: input.decision_type, category: input.category,
        reasoning: input.reasoning, reasoning_summary: summary, confidence_score: input.confidence_score,
        risk_factors: input.risk_factors, requires_escalation: input.requires_escalation, embedding,
      },
    },
    { statement: Q.LINK_SUBJECTS, parameters: { id, subject_ids: subjects } },
    { statement: Q.LINK_CITED, parameters: { id, cited } },
    { statement: Q.LINK_POLICIES, parameters: { id, policy_ids: input.policy_ids } },
    {
      statement: Q.RECORD_TOOL_CALLS,
      parameters: { id, session_id: ctx.sessionId, calls: ctx.retrievals.map(({ decision_ids: _, ...c }) => c) },
    },
  ], { transaction: true });

  const structure = await applyStructure(relate, id);
  const count = (r: { rows: Record<string, unknown>[] }) => Number(r.rows[0]?.linked ?? 0);
  return {
    decision_id: id,
    status: "recorded" as const,
    linked: {
      subjects: count(linkedSubjects),
      cited_precedents: count(linkedCited),
      policies: count(linkedPolicies),
      evidence_tool_calls: count(linkedCalls),
    },
    text_embedding: embedding !== null,
    structure,
  };
}
