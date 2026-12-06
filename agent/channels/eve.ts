import { type AuthFn, localDev, vercelOidc } from "eve/channels/auth";
import { eveChannel } from "eve/channels/eve";

// Public demo: anyone may chat, but message submissions must pass Vercel BotID (the browser side
// is initBotId in apps/web/instrumentation-client.ts). Other abuse controls: a firewall rate-limit
// rule (configured in the Vercel dashboard, not in code), the per-session cost cap (agent.ts and
// hooks/cost-cap.ts), and every session gets its own sandboxed copy of the graph, so visitors can't
// see or change each other's data.
//
// EVE_PUBLIC=false turns the demo into a gated deployment: only Vercel OIDC (your servers, the eve
// TUI) and local development are accepted; put your app's session auth in front of them.
//
// TEMPORARY: BotID is off so the deployed demo can be tested with scripted (non-browser) clients.
// Revert this PR to turn it back on; the browser still sends the challenge headers. While it's off,
// the firewall rate limit, the session cost cap and the OpenAI project limit are the controls.
const BOTID_ENFORCED = false;

const humanVisitor: AuthFn<Request> = async (request) => {
  if (BOTID_ENFORCED && request.method === "POST" && process.env.BOTID_DISABLED !== "true") {
    const { checkBotId } = await import("botid/server");
    const verdict = await checkBotId({ advancedOptions: { headers: Object.fromEntries(request.headers) } });
    if (verdict.isBot && !verdict.isVerifiedBot) return null;
  }
  return { authenticator: "public-demo", principalId: "visitor", principalType: "user", attributes: {} };
};

export default eveChannel({
  auth: process.env.EVE_PUBLIC === "false" ? [vercelOidc(), localDev()] : [vercelOidc(), localDev(), humanVisitor],
});
