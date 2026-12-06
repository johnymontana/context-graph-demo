import { usage } from "eve/events";
import { defineHook } from "eve/hooks";
import { overSessionCap } from "../lib/cost";

// Hard stop for the public demo's cost cap. limits.sessionUsage (agent.ts) pauses the turn with a
// budget prompt, but accepting that prompt starts a new usage window and lets the next model call
// run. This hook runs before every model call (`model.requested`) and, once the session's total
// estimated cost (subagent usage included) is over the cap, ends the session: the turn is
// cancelled before the call and the session is retired (session.ended, cause { hook: "cost-cap" }).
// A new conversation starts a new session with a fresh budget.
export default defineHook({
  events: {
    "model.requested"(_event, ctx) {
      if (overSessionCap(usage(ctx.view).total)) ctx.end("The session reached its cost cap.");
    },
  },
});
