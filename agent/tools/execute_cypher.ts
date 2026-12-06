import { defineTool } from "eve/tools";
import { z } from "zod";
import { runUntrusted } from "../lib/cypher";
import { graphFrom, modelView } from "../lib/graph";
import { relateFor } from "../lib/relate";

export default defineTool({
  description:
    "Run a custom read-only Cypher query for analysis the other tools don't cover. Call get_schema first and use " +
    "only labels, relationship types and properties from it. Use $parameters for values and always LIMIT. The query " +
    "is checked with EXPLAIN and against the graph's ontology first: unknown names (with the ontology's suggestion), " +
    "values outside a property's allowed values, or risky plans come back as `needs_repair` with remedies; fix and " +
    "retry once. Writes are impossible (read-only server). Never return *_embedding properties.",
  inputSchema: z.object({
    cypher: z.string().min(6).max(4000),
    parameters: z.record(z.string(), z.unknown()).optional(),
    accept_warnings: z.boolean().optional().describe("Run despite EXPLAIN warnings (only after reading them)"),
  }),
  label: { start: () => "Run a custom Cypher query" },
  async execute({ cypher, parameters, accept_warnings }, ctx) {
    const relate = await relateFor(ctx);
    const outcome = await runUntrusted(relate, cypher, parameters ?? {}, { acceptWarnings: accept_warnings });
    return { queries: relate.queries, result: outcome, graph: outcome.status === "ok" ? graphFrom(outcome.rows) : undefined };
  },
  toModelOutput: modelView,
});
