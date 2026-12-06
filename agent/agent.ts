import { defineAgent } from "eve";
import { openai } from "eve/models/openai";
import { estimateCostUsd, sessionCapUsd } from "./lib/cost";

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
    // reported through AI Gateway.
    sessionUsage: ({ total }) => estimateCostUsd(total) >= sessionCapUsd() || total.outputTokens >= 60_000,
    sessionTimeoutMs: 2 * 60 * 60 * 1_000,
  },
});
