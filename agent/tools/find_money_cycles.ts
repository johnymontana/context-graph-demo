import { defineTool } from "eve/tools";
import { z } from "zod";
import { resolveAccount } from "../lib/accounts";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor } from "../lib/relate";

export default defineTool({
  description:
    "Detect money cycles live: chains of 2-4 transactions where money leaves an account and comes back to it " +
    "(a classic layering / round-tripping signal). Computed at query time with a GQL TRAIL pattern over the " +
    "transactions, not from precomputed analytics. Pass an account to check just its cycles " +
    "(milliseconds); omit it with scope 'all' to scan the whole graph. Ranked by suspicion: legs just under the $10,000 " +
    "reporting threshold (structuring) and flagged transactions, then amount. Most round trips in transaction data are " +
    "benign; treat rings with no structuring or flags as noise.",
  inputSchema: z.object({
    account: z.string().optional().describe("Account.id or account number (ACC...); defaults to the account under review"),
    scope: z.enum(["account", "all"]).default("account"),
    max_hops: z.number().int().min(2).max(4).default(4),
    limit: z.number().int().min(1).max(10).default(5),
  }),
  label: {
    start: ({ scope, account }) => (scope === "all" ? "Scan the whole graph for money cycles" : `Look for money cycles through ${account ?? "the account"}`),
    delta: (_i, partial: any) => partial?.progress?.phase ?? "",
    complete: (_i, out: any) => `Found ${out?.result?.cycles?.length ?? 0} money cycles · live TRAIL query`,
  },
  async *execute({ account, scope, max_hops, limit }, ctx) {
    const relate = await relateFor(ctx);
    const acc = scope === "all" && !account ? null : await resolveAccount(relate, account);
    // Whole graph: every transaction is a possible start. One account: cycles start from its own transactions.
    const count = Number(
      (acc
        ? await relate.read("MATCH (:Account {id: $id})<-[:FROM_ACCOUNT|TO_ACCOUNT]-(t:Transaction) RETURN count(DISTINCT t) AS n", { id: acc.id })
        : await relate.read("MATCH (t:Transaction) RETURN count(t) AS n"))[0]?.n ?? 0,
    );
    const n = count.toLocaleString("en-US");
    yield {
      progress: {
        phase: acc
          ? `Following ${n} transactions of ${acc.account_number} through cycles of 2–${max_hops} hops`
          : `Scanning ${n} transactions for cycles of 2–${max_hops} hops`,
        step: 1,
        of: 2,
      },
      queries: [...relate.queries],
    };
    const rows = await relate.read(Q.MONEY_CYCLES, { account_id: acc?.id ?? null, max_hops, limit });
    const highlight = rows.flatMap((r) => (r.path_nodes as any[]).map((n) => n.elementId));
    yield {
      progress: { phase: `Found ${rows.length} cycle${rows.length === 1 ? "" : "s"}`, step: 2, of: 2, highlight },
      queries: [...relate.queries],
    };
    const cycles = rows.map(({ path_nodes, path_rels, ...r }) => r);
    yield {
      queries: relate.queries,
      result: {
        scope: acc ? { account: acc.account_number } : "whole graph",
        ...(acc ? { account_transactions: count } : { transactions_scanned: count }),
        cycles,
        method: "GQL MATCH TRAIL (a)(()<-[:FROM_ACCOUNT]-(:Transaction)-[:TO_ACCOUNT]->()){2,4}(a), evaluated live in Relate",
      },
      graph: graphFrom(rows.map((r) => [r.path_nodes, r.path_rels])),
      highlight,
    };
  },
  toModelOutput: modelView,
});
