import { defineDynamic, defineTool } from "eve/tools";
import { always } from "eve/tools/approval";
import { z } from "zod";
import { modelView } from "../lib/graph";
import { relateFor } from "../lib/relate";
import { pushDecision, writebackEnabled } from "../lib/upstream";

// Phase 6 (optional): absent unless WRITEBACK_ENABLED=true and a moderated Neo4j target is configured.
const pushTool = defineTool({
      description:
        "Send a decision recorded in this session to the upstream Neo4j database, where the nightly GDS run " +
        "recomputes its FastRP embedding, similarity and community. Marked unreviewed. A person must approve.",
      inputSchema: z.object({ decision_id: z.string() }),
      approval: always(),
      availableInSubagents: false,
      async execute({ decision_id }, ctx) {
        const relate = await relateFor(ctx);
        return { queries: relate.queries, result: await pushDecision(relate, decision_id) };
      },
      toModelOutput: modelView,
    });

export default defineDynamic(() => (writebackEnabled() ? pushTool : null));
