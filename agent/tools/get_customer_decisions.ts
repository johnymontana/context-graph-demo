import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { currentSubject, setSubject } from "../lib/state";

export default defineTool({
  description:
    "Get a customer's profile (accounts, employer) and the decisions made about them: approvals, rejections, " +
    "escalations, exceptions, with reasoning, policies applied and who decided. Omit customer_id to use the " +
    "customer currently under review.",
  inputSchema: z.object({
    customer_id: z.string().optional().describe("Person.id from search_customer"),
    decision_type: z.enum(["approval", "rejection", "escalation", "exception", "override", "review"]).optional(),
    limit: z.number().int().min(1).max(50).default(20),
  }),
  async execute({ customer_id, decision_type, limit }, ctx) {
    const id = customer_id ?? (currentSubject()?.kind === "customer" ? currentSubject()!.id : undefined);
    if (!id) throw new Error("No customer_id given and no customer under review. Call search_customer first.");
    const relate = await relateFor(ctx);
    const [profile, decisions, graph] = await relate.batch(WRITER_PORT, [
      { statement: Q.CUSTOMER_PROFILE, parameters: { id } },
      { statement: Q.CUSTOMER_DECISIONS, parameters: { customer_id: id, decision_type: decision_type ?? null, limit } },
      { statement: Q.GRAPH_AROUND, parameters: { id, depth: 2, limit: 40 } },
    ]);
    const customer = profile.rows[0]?.customer as Record<string, unknown> | undefined;
    if (!customer) throw new Error(`No customer with id ${id}`);
    setSubject({ kind: "customer", id, name: String(customer.name ?? "") });
    return {
      queries: relate.queries,
      result: { customer, decisions: decisions.rows.map((r) => r.decision), count: decisions.rows.length },
      graph: graphFrom(graph.rows),
    };
  },
  toModelOutput: modelView,
});
