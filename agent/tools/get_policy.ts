import { defineTool } from "eve/tools";
import { z } from "zod";
import { embed } from "../lib/embed";
import { modelView } from "../lib/graph";
import { fuzzyQuery } from "../lib/lucene";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { CATEGORIES } from "./find_precedents";

export default defineTool({
  description:
    "Look up business policies (thresholds and requirements). With `query`, ranks policies by meaning and keywords " +
    "(semantic + fulltext); with `category`, lists that category's policies.",
  inputSchema: z.object({
    query: z.string().optional().describe("What the policy is about, e.g. 'credit limit increase' or 'wire transfer threshold'"),
    category: z.enum(CATEGORIES).optional(),
  }),
  async execute({ query, category }, ctx) {
    const relate = await relateFor(ctx);
    if (!query) {
      const rows = await relate.read(Q.POLICIES, { category: category ?? null });
      return { queries: relate.queries, result: { policies: rows.map((r) => r.policy) } };
    }
    const embedding = await embed(query, ctx.abortSignal);
    // With a category, rank every policy (there are a few dozen at most) and filter afterwards, so the
    // top 5 of that category aren't lost to better matches in other categories.
    const k = category ? 100 : 5;
    const [sem, lex] = await relate.batch(WRITER_PORT, [
      { statement: Q.POLICIES_SEMANTIC, parameters: { k, embedding } },
      { statement: Q.POLICIES_FULLTEXT, parameters: { k, text: fuzzyQuery(query, false) || query } },
    ]);
    const scored = new Map<string, { policy: Record<string, unknown>; fused: number; semantic?: number; lexical?: number }>();
    sem.rows.forEach((r, i) => {
      const p = r.policy as Record<string, unknown>;
      scored.set(String(p.id), { policy: p, fused: 1 / (60 + i + 1), semantic: Number(r.score) });
    });
    lex.rows.forEach((r, i) => {
      const p = r.policy as Record<string, unknown>;
      const s = scored.get(String(p.id)) ?? { policy: p, fused: 0 };
      s.fused += 1 / (60 + i + 1);
      s.lexical = Number(r.score);
      scored.set(String(p.id), s);
    });
    const policies = [...scored.values()]
      .filter((s) => !category || s.policy.category === category)
      .sort((a, b) => b.fused - a.fused)
      .slice(0, 5);
    return { queries: relate.queries, result: { query, policies } };
  },
  toModelOutput: modelView,
});
