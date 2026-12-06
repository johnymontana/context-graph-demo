import { defineTool } from "eve/tools";
import { z } from "zod";
import { modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { ONTOLOGY } from "../lib/snapshot.generated";

export default defineTool({
  description:
    "Get the graph ontology: node labels and relationship types with descriptions, property names and types, " +
    "relationship patterns, plus live counts (which include anything recorded in this session). Use before execute_cypher.",
  inputSchema: z.object({}),
  async execute(_input, ctx) {
    const relate = await relateFor(ctx);
    const [labels, rels] = await relate.batch(WRITER_PORT, [
      { statement: Q.LABEL_COUNTS, parameters: {} },
      { statement: Q.REL_COUNTS, parameters: {} },
    ]);
    const live = {
      labels: Object.fromEntries(labels.rows.map((r) => [r.label, r.count])),
      relationships: Object.fromEntries(rels.rows.map((r) => [r.type, r.count])),
    };
    return { queries: relate.queries, result: { ontology: ONTOLOGY, live_counts: live } };
  },
  // The ontology is the point of this tool: give it to the model whole (it is ~10 KB).
  toModelOutput: (o) => ({ type: "json", value: o.result as any }),
});
