import { initBotId } from "botid/client/core";

// BotID: the agent's channel (agent/channels/eve.ts) calls checkBotId() on POSTs; these are the
// browser requests that carry the challenge headers.
initBotId({
  protect: [
    { path: "/eve/v1/sessions", method: "POST" },
    { path: "/eve/v1/sessions/*", method: "POST" },
  ],
});
