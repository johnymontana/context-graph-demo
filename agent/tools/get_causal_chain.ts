import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";

export default defineTool({
  description: "Trace a decision's causal chain: earlier decisions that CAUSED or INFLUENCED it, and later decisions it led to (up to 3 hops).",
  inputSchema: z.object({
    decision_id: z.string(),
    direction: z.enum(["both", "causes", "effects"]).default("both"),
    depth: z.number().int().min(1).max(3).default(3),
  }),
  async execute({ decision_id, direction, depth }, ctx) {
    const relate = await relateFor(ctx);
    const [causes, effects, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.CAUSES, parameters: { id: decision_id, depth } },
      { statement: Q.EFFECTS, parameters: { id: decision_id, depth } },
      { statement: Q.CAUSAL_GRAPH, parameters: { id: decision_id } },
    ]);
    return {
      result: {
        decision_id,
        depth,
        causes: direction === "effects" ? [] : causes.rows.map((r) => r.decision),
        effects: direction === "causes" ? [] : effects.rows.map((r) => r.decision),
      },
      graph: graphFrom(graph.rows),
    };
  },
  toModelOutput: modelView,
});
