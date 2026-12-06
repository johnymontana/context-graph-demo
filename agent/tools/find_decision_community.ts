import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { noteRetrieval } from "../lib/state";

export default defineTool({
  description:
    "Get a decision's Leiden community (decisions connected through causal chains, precedents and shared entities): " +
    "its size, category and type mix, rejection rate, and the members structurally closest to the decision.",
  inputSchema: z.object({
    decision_id: z.string(),
    example_count: z.number().int().min(1).max(15).default(5),
  }),
  async execute({ decision_id, example_count }, ctx) {
    const relate = await relateFor(ctx);
    const [community, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.DECISION_COMMUNITY, parameters: { id: decision_id, limit: example_count } },
      { statement: Q.COMMUNITY_GRAPH, parameters: { id: decision_id } },
    ]);
    const row = community.rows[0] ?? {};
    const sample = (row.sample_community_decisions as { id: string }[] | undefined) ?? [];
    noteRetrieval(ctx.callId, "find_decision_community", { decision_id }, sample.map((d) => d.id));
    return { queries: relate.queries, result: row, graph: graphFrom(graph.rows) };
  },
  toModelOutput: modelView,
});
