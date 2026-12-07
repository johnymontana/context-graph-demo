// Session cost estimate from token usage. eve's `costUsd` comes from AI Gateway; this agent calls
// OpenAI directly, so cost is computed from tokens and the model's prices (USD per million tokens).
// The agent's cost cap and the UI's cost display (apps/web/components/ChatInterface.tsx) both use
// DEFAULT_PRICES, so keep them matched to the model the agent runs.
//
// The caps read eve's session `total`, never `window`: `total` keeps counting after a budget prompt
// is accepted, and it includes what delegated subagents spent (eve adds a child's usage to its
// parent's). See agent.ts and hooks/cost-cap.ts for how the cap is enforced.
export type Usage = { inputTokens: number; cacheReadTokens: number; outputTokens: number; costUsd?: number };

/** USD per million tokens. */
export type Prices = { input: number; cachedInput: number; output: number };

/**
 * OpenAI standard list prices for gpt-6-luna, the default model (agent.ts), checked 2026-12-06 at
 * https://developers.openai.com/docs/models/gpt-6-luna. Update them when the model changes, or the
 * cap and the UI's cost display will be wrong. Not counted: query embeddings
 * (text-embedding-3-small, a few hundred tokens per search) and the higher rates for a single request
 * over 272K input tokens.
 */
export const DEFAULT_PRICES: Prices = { input: 0.1, cachedInput: 0.01, output: 0.5 };

/** Cost of `u` at `prices`. Pure, so the browser can use it too. */
export function costUsd(u: Usage, prices: Prices = DEFAULT_PRICES): number {
  if (typeof u.costUsd === "number") return u.costUsd;
  const fresh = Math.max(0, u.inputTokens - u.cacheReadTokens);
  return (fresh * prices.input + u.cacheReadTokens * prices.cachedInput + u.outputTokens * prices.output) / 1_000_000;
}

const envNumber = (name: string, fallback: number) => {
  const v = Number(process.env[name]);
  return Number.isFinite(v) && v > 0 ? v : fallback;
};

/** The prices the server's cap uses: DEFAULT_PRICES, unless OPENAI_*_USD_PER_M overrides them. */
export const serverPrices = (): Prices => ({
  input: envNumber("OPENAI_INPUT_USD_PER_M", DEFAULT_PRICES.input),
  cachedInput: envNumber("OPENAI_CACHED_INPUT_USD_PER_M", DEFAULT_PRICES.cachedInput),
  output: envNumber("OPENAI_OUTPUT_USD_PER_M", DEFAULT_PRICES.output),
});

export const estimateCostUsd = (u: Usage): number => costUsd(u, serverPrices());

export const sessionCapUsd = () => envNumber("SESSION_COST_CAP_USD", 0.5);

/** The public demo's per-conversation cap: estimated cost or output tokens, whichever trips first. */
export const overSessionCap = (total: Usage) => estimateCostUsd(total) >= sessionCapUsd() || total.outputTokens >= 60_000;

/** One precedent_researcher subagent. Defaults to a quarter of the session cap, so the four a
 * research_precedents_parallel call can start together stay within one session's budget. */
export const researcherCapUsd = () => envNumber("RESEARCHER_COST_CAP_USD", sessionCapUsd() / 4);

export const overResearcherCap = (total: Usage) =>
  estimateCostUsd(total) >= researcherCapUsd() || total.outputTokens >= 15_000;
