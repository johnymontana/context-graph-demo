import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { noteRetrieval } from "../lib/state";

export default defineTool({
  description:
    "Find structurally similar decisions: GDS KNN over FastRP graph embeddings (HAS_SIMILAR_FACTORS, cosine in [0,1]). " +
    "Similar means a similar position in the graph (shared entities, causes, precedents, related accounts), not similar wording. " +
    "Decisions recorded in this session have approximate similarity (marked approximate).",
  inputSchema: z.object({
    decision_id: z.string().describe("Decision.id"),
    limit: z.number().int().min(1).max(20).default(5),
  }),
  async execute({ decision_id, limit }, ctx) {
    const relate = await relateFor(ctx);
    const [similar, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.SIMILAR_DECISIONS, parameters: { id: decision_id, limit } },
      { statement: Q.SIMILAR_GRAPH, parameters: { id: decision_id, limit } },
    ]);
    noteRetrieval(ctx.callId, "find_similar_decisions", { decision_id }, similar.rows.map((r) => String(r.id)));
    return {
      queries: relate.queries,
      result: {
        similar_decisions: similar.rows,
        note: similar.rows.length ? undefined : "No structural neighbours above the KNN cutoff (0.6); the decision may be isolated in the decision graph.",
      },
      graph: graphFrom(graph.rows),
    };
  },
  toModelOutput: modelView,
});
