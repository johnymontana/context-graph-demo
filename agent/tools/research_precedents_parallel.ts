import { defineWorkflowTool, type WorkflowStepToolContext } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor } from "../lib/relate";
import { CATEGORIES } from "./find_precedents";

// Fans one scenario out to several precedent_researcher subagents at once, one per decision
// category (or angle), each with its own session, tools and typed result. The UI follows each
// child session live (useEveAgent followAgents), so the researchers are visible side by side.

const Finding = z.object({
  category: z.string(),
  precedents: z
    .array(
      z.object({
        id: z.string().describe("Decision.id"),
        summary: z.string().describe("Decision type, date and one-line reasoning"),
        why: z.string().describe("Why it matched: semantic / lexical / structural"),
        outcome: z.string().describe("What happened next, from the causal chain"),
      }),
    )
    .max(4),
  pattern: z.string().describe("Two sentences: what these precedents suggest and how consistent they are"),
});
type Finding = z.infer<typeof Finding>;

async function loadGraph(ctx: WorkflowStepToolContext, ids: string[]) {
  "use step";
  const relate = await relateFor(ctx);
  const rows = ids.length ? await relate.read(Q.PRECEDENT_GRAPH, { ids }) : [];
  return { graph: graphFrom(rows), queries: relate.queries };
}

export default defineWorkflowTool({
  description:
    "Broad precedent study in parallel: sends the scenario to several precedent_researcher subagents at once, " +
    "one per decision category (e.g. credit, fraud, compliance), and returns each one's typed shortlist and " +
    "pattern. Use it when a case spans categories or the user asks for a thorough precedent review; for a quick " +
    "lookup call find_precedents instead.",
  inputSchema: z.object({
    scenario: z.string().min(5).describe("The situation, with the customer/account facts the researchers need (they can't see the chat)"),
    categories: z.array(z.enum(CATEGORIES)).min(2).max(4).describe("One researcher per category"),
  }),
  label: {
    start: ({ categories }) => `Research precedents in parallel: ${categories.join(", ")}`,
    delta: (_i, partial: any) => partial?.progress?.phase ?? "",
    complete: (_i, out: any) => `${out?.result?.researchers?.length ?? 0} researchers reported`,
  },
  async *execute({ scenario, categories }, ctx) {
    "use workflow";
    yield { progress: { phase: `Starting ${categories.length} researchers`, researchers: categories.map((c) => ({ category: c, status: "running" })) } };

    const runs = categories.map(async (category) => {
      const session = ctx.agent("precedent_researcher");
      const response = await session.send(
        `Category: ${category}\nScenario: ${scenario}\n\nResearch precedents in the ${category} category only ` +
          `(pass category "${category}" to find_precedents). Return at most 4 precedents.`,
        { outputSchema: Finding, signal: ctx.abortSignal },
      );
      const r = await response.result();
      type Outcome = { category: string; status: string; finding?: Finding; error?: string };
      const out: Outcome = r.status === "completed" && r.data
        ? { category, status: "completed", finding: r.data as Finding }
        : {
            category,
            status: r.status === "completed" ? "failed" : r.status,
            // A researcher's session ends at its own cost cap (subagents/precedent_researcher/hooks/cost-cap.ts).
            error: r.error?.message ?? (r.status === "cancelled" ? "stopped (cost cap reached or cancelled)" : r.reply ?? "no structured result"),
          };
      return out;
    });
    const results = await Promise.all(runs);

    const ids = [...new Set(results.flatMap((r) => r.finding?.precedents.map((p) => p.id) ?? []))];
    yield { progress: { phase: `Mapping ${ids.length} precedents in the graph`, researchers: results.map((r) => ({ category: r.category, status: r.status })) } };
    const { graph, queries } = await loadGraph(ctx as unknown as WorkflowStepToolContext, ids);
    return {
      queries,
      graph,
      result: {
        scenario,
        researchers: results.map((r) =>
          r.finding ? { ...r.finding, status: r.status } : { category: r.category, status: r.status, error: r.error },
        ),
      },
    };
  },
  toModelOutput: modelView,
});
