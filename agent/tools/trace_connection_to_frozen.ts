import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor } from "../lib/relate";
import { currentSubject } from "../lib/state";

export default defineTool({
  description:
    "How is a customer, organization or account connected to a frozen account? Finds the shortest chain of " +
    "ownership and transactions to each frozen account (GQL ANY SHORTEST, computed live) and highlights the path " +
    "in the graph. Defaults to the customer or account under review.",
  inputSchema: z.object({
    from: z.string().optional().describe("Customer or organization name, Person.id, or account number (ACC...)"),
    frozen_account: z.string().optional().describe("Only this frozen account (number or id)"),
    limit: z.number().int().min(1).max(7).default(3),
  }),
  label: {
    start: ({ from }) => `Trace connections from ${from ?? "the subject"} to frozen accounts`,
    complete: (_i, out: any) => {
      const p = out?.result?.paths?.[0];
      return p ? `Nearest frozen account is ${p.hops} hops away · ANY SHORTEST` : "No connection to a frozen account";
    },
  },
  async *execute({ from, frozen_account, limit }, ctx) {
    const relate = await relateFor(ctx);
    const s = currentSubject();
    const ref = from ?? (s && s.kind !== "decision" ? s.name ?? s.id : undefined);
    if (!ref) throw new Error("Name a customer, organization or account (ACC...) to start from.");
    const rows = await relate.read(Q.PATH_TO_FROZEN, { ref, target: frozen_account ?? null, limit });
    const highlight = rows.flatMap((r) => [
      ...(r.path_nodes as any[]).map((n) => n.elementId),
      ...(r.path_rels as any[]).map((x) => x.elementId),
    ]);
    const paths = rows.map(({ path_nodes, path_rels, element_ids, ...r }) => r);
    yield {
      queries: relate.queries,
      result: {
        from: ref,
        paths,
        note: paths.length ? undefined : "No frozen account is reachable within 10 hops of ownership and transactions.",
        method: "GQL ANY SHORTEST over OWNS|OWNS_ACCOUNT|FROM_ACCOUNT|TO_ACCOUNT, up to 10 hops, evaluated live in Relate",
      },
      graph: graphFrom(rows.map((r) => [r.path_nodes, r.path_rels])),
      highlight,
    };
  },
  toModelOutput: modelView,
});
