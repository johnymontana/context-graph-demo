import { defineTool } from "eve/tools";
import { z } from "zod";
import { graphFrom, modelView } from "../lib/graph";
import { findPrecedents } from "../lib/precedents";
import { withProgress } from "../lib/progress";
import * as Q from "../lib/queries";
import { relateFor } from "../lib/relate";
import { noteRetrieval } from "../lib/state";

export const CATEGORIES = ["credit", "fraud", "compliance", "trading", "support", "account_management"] as const;

type Result = Awaited<ReturnType<typeof findPrecedents>>;

export default defineTool({
  description:
    "Find precedent decisions for a scenario with hybrid retrieval: semantic (OpenAI embeddings of the reasoning), " +
    "lexical (fulltext) and structural (GDS FastRP graph embeddings), fused inside the Relate engine (WRRF). Each " +
    "result carries per-method ranks/scores and why it matched. Call this before recommending a decision.",
  inputSchema: z.object({
    scenario: z.string().min(5).describe("The situation in plain language, e.g. 'credit limit increase for a customer with late payments'"),
    category: z.enum(CATEGORIES).optional(),
    limit: z.number().int().min(1).max(15).default(5),
  }),
  label: {
    start: ({ scenario }) => `Find precedents for “${scenario.slice(0, 60)}”`,
    delta: (_input, partial: any) => partial?.progress?.phase ?? "",
    complete: (_input, output: any) =>
      `Found ${output?.result?.precedents?.length ?? 0} precedents · fused in Relate`,
  },
  async *execute({ scenario, category, limit }, ctx) {
    const relate = await relateFor(ctx);
    let result: Result | undefined;
    for await (const ev of withProgress((emit) => findPrecedents(relate, { scenario, category, limit, signal: ctx.abortSignal }, emit))) {
      if ("progress" in ev) yield { progress: ev.progress, queries: [...relate.queries] };
      else result = ev.done;
    }
    const ids = result!.precedents.map((p) => p.id);
    noteRetrieval(ctx.callId, "find_precedents", { scenario, category }, ids);
    const graph = ids.length ? await relate.read(Q.PRECEDENT_GRAPH, { ids }) : [];
    yield { queries: relate.queries, result: result!, graph: graphFrom(graph) };
  },
  toModelOutput: modelView,
});
