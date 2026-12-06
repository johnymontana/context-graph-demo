import { defineTool } from "eve/tools";
import { z } from "zod";
import { resolveAccount } from "../lib/accounts";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";

export default defineTool({
  description:
    "Assess an account's fraud exposure from precomputed graph analytics: its flagged-transaction influence " +
    "(personalised PageRank from flagged transactions, 0-1), its own flagged transactions, and its Leiden account " +
    "community's flag rate with the community accounts that have the most flagged transactions.",
  inputSchema: z.object({
    account: z.string().optional().describe("Account.id or account number (ACC...); defaults to the account under review"),
    neighbor_count: z.number().int().min(1).max(20).default(5),
  }),
  async execute({ account, neighbor_count }, ctx) {
    const relate = await relateFor(ctx);
    const acc = await resolveAccount(relate, account);
    const [fraud, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.FRAUD_PATTERNS, parameters: { account_id: acc.id, limit: neighbor_count } },
      { statement: Q.FRAUD_GRAPH, parameters: { account_id: acc.id } },
    ]);
    return { queries: relate.queries, result: { account_id: acc.id, ...fraud.rows[0] }, graph: graphFrom(graph.rows) };
  },
  toModelOutput: modelView,
});
