import { initBotId } from "botid/client/core";

// BotID: the agent's channel (agent/channels/eve.ts) calls checkBotId() on POSTs; these are the
// browser requests that carry the challenge headers. eve's routes are singular: POST
// /eve/v1/session creates a session (prewarm included); POST /eve/v1/session/:id[/...] sends
// messages, approvals, cancel and end. A POST that isn't listed here reaches checkBotId() without
// the headers and is rejected as a bot.
initBotId({
  protect: [
    { path: "/eve/v1/session", method: "POST" },
    { path: "/eve/v1/session/*", method: "POST" },
  ],
});
