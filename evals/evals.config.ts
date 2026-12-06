import { defineEvalConfig } from "eve/evals";

// Deterministic assertions only (no LLM judge), so the suite runs with just OPENAI_API_KEY.
// Each eval runs the real agent, sandbox and snapshot: `npm run eval` (local) or
// `npx eve eval --url https://<deployment>`.
export default defineEvalConfig({
  maxConcurrency: 3,
  timeoutMs: 240_000,
});
