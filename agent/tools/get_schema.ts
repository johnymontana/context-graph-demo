import { defineTool } from "eve/tools";
import { z } from "zod";
import * as Q from "../lib/queries";
import { relateFor, RelateError, WRITER_PORT } from "../lib/relate";
import { ONTOLOGY } from "../lib/snapshot.generated";

export default defineTool({
  description:
    "Get the graph ontology, a Neo4j Ontology Graph Spec document stored in the graph: node labels and relationship " +
    "patterns with descriptions, property types (with allowed values in one_of), constraints, vector and fulltext " +
    "indexes, plus live counts (which include anything recorded in this session). Use before execute_cypher.",
  inputSchema: z.object({}),
  async execute(_input, ctx) {
    const relate = await relateFor(ctx);
    const [labels, rels] = await relate.batch(WRITER_PORT, [
      { statement: Q.LABEL_COUNTS, parameters: {} },
      { statement: Q.REL_COUNTS, parameters: {} },
    ]);
    // Read the ontology from Relate (db.ontology.get), which is what any client of the graph sees. The bundled
    // copy is the fallback for a server started without the ontology preview.
    let ontology: Record<string, unknown> = ONTOLOGY;
    let source = "bundled copy (agent/lib/snapshot.generated.ts)";
    try {
      const [got] = await relate.batch(WRITER_PORT, [{ statement: Q.ONTOLOGY_GET, parameters: {} }], { profile: false });
      const text = got.rows[0]?.ontology;
      if (typeof text === "string") {
        ontology = JSON.parse(text);
        source = "CALL db.ontology.get('json')";
      }
    } catch (e) {
      if (!(e instanceof RelateError)) throw e;
    }
    const live = {
      labels: Object.fromEntries(labels.rows.map((r) => [r.label, r.count])),
      relationships: Object.fromEntries(rels.rows.map((r) => [r.type, r.count])),
    };
    return { queries: relate.queries, result: { ontology, source, live_counts: live } };
  },
  // The ontology is the point of this tool: give it to the model whole (about 20 KB).
  toModelOutput: (o) => ({ type: "json", value: o.result as any }),
});
