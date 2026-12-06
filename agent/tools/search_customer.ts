import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import { fuzzyQuery } from "../lib/lucene";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { setSubject } from "../lib/state";

export default defineTool({
  description:
    "Search customers (Person) by name, email or account number. Falls back to fuzzy name matching when " +
    "nothing matches exactly. Returns ids, risk scores and account/decision counts; use the id with other tools.",
  inputSchema: z.object({
    query: z.string().min(2).describe("Name, email fragment, or account number (e.g. ACC00000042)"),
    limit: z.number().int().min(1).max(25).default(10),
  }),
  label: { start: ({ query }) => `Search customers for “${query}”` },
  async execute({ query, limit }, ctx) {
    const relate = await relateFor(ctx);
    let customers = await relate.read(Q.SEARCH_CUSTOMERS, { query, limit });
    let match = "substring";
    if (!customers.length && fuzzyQuery(query)) {
      customers = await relate.read(Q.SEARCH_CUSTOMERS_FULLTEXT, { query: fuzzyQuery(query), limit });
      match = "fuzzy";
    }
    const top = customers.slice(0, 3);
    const graphs = top.length
      ? await relate.batch(WRITER_PORT, top.map((c) => ({ statement: Q.EXPAND_NODE, parameters: { id: c.id, limit: 15 } })))
      : [];
    if (customers.length === 1) setSubject({ kind: "customer", id: String(customers[0].id), name: String(customers[0].name) });
    return { queries: relate.queries, result: { customers, match }, graph: graphFrom(...graphs.map((g) => g.rows)) };
  },
  toModelOutput: modelView,
});
