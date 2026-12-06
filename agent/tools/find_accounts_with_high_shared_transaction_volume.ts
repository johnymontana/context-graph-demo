import { defineTool } from "eve/tools";
import { z } from "zod";
import { resolveAccount } from "../lib/accounts";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";

export default defineTool({
  description:
    "Find accounts that share a high share of transactions with an account (GDS Node Similarity, weighted Jaccard " +
    "over transaction amounts), with their owners. Useful for spotting linked or mule accounts.",
  inputSchema: z.object({
    account: z.string().optional().describe("Account.id or account number (ACC...)"),
  }),
  async execute({ account }, ctx) {
    const relate = await relateFor(ctx);
    const acc = await resolveAccount(relate, account);
    const [shared, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.SHARED_TRANSACTION_VOLUME, parameters: { account_id: acc.id } },
      { statement: Q.SHARED_GRAPH, parameters: { account_id: acc.id } },
    ]);
    return { queries: relate.queries, result: { account: acc, related_accounts: shared.rows }, graph: graphFrom(graph.rows) };
  },
  toModelOutput: modelView,
});
