import { defineTool } from "eve/tools";
import { always } from "eve/tools/approval";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { recordDecision } from "../lib/record";
import { relateFor } from "../lib/relate";
import { sessionRetrievals } from "../lib/state";
import { CATEGORIES } from "./find_precedents";

export const DECISION_TYPES = ["approval", "rejection", "escalation", "exception", "override", "review"] as const;

export default defineTool({
  description:
    "Record a decision as a decision trace in this session's graph: reasoning, risk factors, confidence, the entities " +
    "it is about, the precedents and policies it relied on, and the retrievals that informed it. A person must approve " +
    "each call. Only record after presenting the recommendation and when the user asks for it.",
  inputSchema: z.object({
    decision_type: z.enum(DECISION_TYPES),
    category: z.enum(CATEGORIES),
    reasoning: z.string().min(20).max(4000).describe("Full reasoning, citing precedents and policies by name"),
    customer_id: z.string().optional(),
    account_id: z.string().optional(),
    transaction_id: z.string().optional(),
    risk_factors: z.array(z.string()).max(12).default([]),
    precedent_ids: z.array(z.string()).max(10).default([]).describe("Decision ids of the precedents relied on"),
    policy_ids: z.array(z.string()).max(10).default([]).describe("Policy ids or names applied"),
    confidence_score: z.number().min(0).max(1),
    requires_escalation: z.boolean().default(false),
  }),
  approval: always(),
  availableInSubagents: false,
  label: { start: ({ decision_type, category }) => `Record ${category} ${decision_type}` },
  async execute(input, ctx) {
    const relate = await relateFor(ctx);
    const result = await recordDecision(relate, input, {
      sessionId: ctx.session.id,
      callId: ctx.callId,
      retrievals: sessionRetrievals(),
      signal: ctx.abortSignal,
    });
    const graph = await relate.read(Q.DECISION_EVIDENCE, { id: result.decision_id });
    return { queries: relate.queries, result, graph: graphFrom(graph) };
  },
  toModelOutput: modelView,
});
