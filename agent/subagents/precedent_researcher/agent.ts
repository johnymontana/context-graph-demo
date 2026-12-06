import { defineAgent } from "eve";
import { openai } from "eve/models/openai";

export default defineAgent({
  description:
    "Research precedents for a decision scenario in depth: runs semantic, lexical and structural precedent searches, " +
    "checks similar decisions, communities and causal chains of the best candidates, and returns a ranked, cited " +
    "shortlist. Send the scenario, the category and any customer/account facts; it can't see the conversation.",
  model: openai(process.env.OPENAI_MODEL || "gpt-6-luna"),
  reasoning: "low",
  // Stream OpenAI reasoning summaries as reasoning parts, shown in the UI's "Analyst's thinking".
  modelOptions: { providerOptions: { openai: { reasoningSummary: "auto" } } },
  defaultTools: false,
});
