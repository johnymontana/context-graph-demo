import { defineAgent } from "eve";
import { openai } from "eve/models/openai";
import { overSessionCap } from "./lib/cost";

// One provider, one key: OpenAI directly (OPENAI_API_KEY), not the AI Gateway.
export default defineAgent({
  model: openai(process.env.OPENAI_MODEL || "gpt-6-luna"),
  reasoning: "medium",
  // Stream OpenAI reasoning summaries as reasoning parts, shown in the UI's "Analyst's thinking".
  modelOptions: { providerOptions: { openai: { reasoningSummary: "auto" } } },
  // Only the graph tools in agent/tools: no bash/file tools in a public demo.
  defaultTools: false,
  limits: {
    // Public-demo cost cap. Token prices come from env (see lib/cost.ts) because costUsd is only
    // reported through AI Gateway. Reads `total` (delegated subagent usage included), so the turn
    // pauses with eve's budget prompt (interaction kind "budget") once the session is over the cap.
    // Accepting that prompt would only reset `window`; hooks/cost-cap.ts ends the session before
    // any further model call, so the prompt can't buy more spend.
    sessionUsage: ({ total }) => overSessionCap(total),
    sessionTimeoutMs: 2 * 60 * 60 * 1_000,
  },
});
