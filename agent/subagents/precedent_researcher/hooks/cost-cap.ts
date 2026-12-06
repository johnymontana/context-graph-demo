import { usage } from "eve/events";
import { defineHook } from "eve/hooks";
import { overResearcherCap } from "../../../lib/cost";

// A researcher never waits on a person for more budget: when its own limit trips (agent.ts), eve
// would pass the budget prompt up to the parent session and hold the parent's turn until someone
// answers. Instead the researcher's session ends, so research_precedents_parallel gets a
// cancelled result for this category and carries on. The model.requested check also stops it if
// a model call is ever about to start over the cap.
export default defineHook({
  events: {
    "interaction.opened"(event, ctx) {
      if (event.data.request.kind === "budget") ctx.end("The researcher reached its cost cap.");
    },
    "model.requested"(_event, ctx) {
      if (overResearcherCap(usage(ctx.view).total)) ctx.end("The researcher reached its cost cap.");
    },
  },
});
