// Session cost estimate from token usage. eve's `costUsd` comes from AI Gateway; this agent calls
// OpenAI directly, so the cap is computed from tokens with prices from the environment
// (USD per million tokens). Set them to the production model's list prices.
//
// The caps read eve's session `total`, never `window`: `total` keeps counting after a budget prompt
// is accepted, and it includes what delegated subagents spent (eve adds a child's usage to its
// parent's). See agent.ts and hooks/cost-cap.ts for how the cap is enforced.
export type Usage = { inputTokens: number; cacheReadTokens: number; outputTokens: number; costUsd?: number };

const price = (name: string, fallback: number) => {
  const v = Number(process.env[name]);
  return Number.isFinite(v) && v > 0 ? v : fallback;
};

export function estimateCostUsd(u: Usage): number {
  if (typeof u.costUsd === "number") return u.costUsd;
  const input = price("OPENAI_INPUT_USD_PER_M", 1.25);
  const cached = price("OPENAI_CACHED_INPUT_USD_PER_M", 0.125);
  const output = price("OPENAI_OUTPUT_USD_PER_M", 10);
  const fresh = Math.max(0, u.inputTokens - u.cacheReadTokens);
  return (fresh * input + u.cacheReadTokens * cached + u.outputTokens * output) / 1_000_000;
}

export const sessionCapUsd = () => price("SESSION_COST_CAP_USD", 0.5);

/** The public demo's per-conversation cap: estimated cost or output tokens, whichever trips first. */
export const overSessionCap = (total: Usage) => estimateCostUsd(total) >= sessionCapUsd() || total.outputTokens >= 60_000;

/** One precedent_researcher subagent. Defaults to a quarter of the session cap, so the four a
 * research_precedents_parallel call can start together stay within one session's budget. */
export const researcherCapUsd = () => price("RESEARCHER_COST_CAP_USD", sessionCapUsd() / 4);

export const overResearcherCap = (total: Usage) =>
  estimateCostUsd(total) >= researcherCapUsd() || total.outputTokens >= 15_000;
