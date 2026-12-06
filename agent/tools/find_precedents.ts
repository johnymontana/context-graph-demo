import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import { findPrecedents } from "../lib/precedents";
import * as Q from "../lib/queries";
import { relateFor } from "../lib/relate";
import { noteRetrieval } from "../lib/state";

export const CATEGORIES = ["credit", "fraud", "compliance", "trading", "support", "account_management"] as const;

export default defineTool({
  description:
    "Find precedent decisions for a scenario with hybrid retrieval: semantic (OpenAI embeddings of the reasoning), " +
    "lexical (fulltext) and structural (GDS FastRP graph embeddings), fused with reciprocal rank fusion. Each result " +
    "carries per-method ranks/scores and why it matched. Call this before recommending a decision.",
  inputSchema: z.object({
    scenario: z.string().min(5).describe("The situation in plain language, e.g. 'credit limit increase for a customer with late payments'"),
    category: z.enum(CATEGORIES).optional(),
    limit: z.number().int().min(1).max(15).default(5),
  }),
  label: { start: ({ scenario }) => `Find precedents for “${scenario.slice(0, 60)}”` },
  async execute({ scenario, category, limit }, ctx) {
    const relate = await relateFor(ctx);
    const result = await findPrecedents(relate, { scenario, category, limit, signal: ctx.abortSignal });
    const ids = result.precedents.map((p) => p.id);
    noteRetrieval(ctx.callId, "find_precedents", { scenario, category }, ids);
    const graph = ids.length ? await relate.read(Q.PRECEDENT_GRAPH, { ids }) : [];
    return { result, graph: graphFrom(graph) };
  },
  toModelOutput: modelView,
});
