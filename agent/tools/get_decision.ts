import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { setSubject } from "../lib/state";

export default defineTool({
  description: "Get one decision in full: reasoning, entities it is about, policies, who made it, GDS community and influence.",
  inputSchema: z.object({ decision_id: z.string().describe("Decision.id") }),
  async execute({ decision_id }, ctx) {
    const relate = await relateFor(ctx);
    const [detail, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.DECISION_DETAIL, parameters: { id: decision_id } },
      { statement: Q.DECISION_EVIDENCE, parameters: { id: decision_id } },
    ]);
    const decision = detail.rows[0]?.decision;
    if (!decision) throw new Error(`No decision with id ${decision_id}`);
    setSubject({ kind: "decision", id: decision_id });
    return { queries: relate.queries, result: { decision }, graph: graphFrom(graph.rows) };
  },
  toModelOutput: modelView,
});
