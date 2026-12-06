// Drive the agent over its HTTP API and print what it did: tool calls (with timing), approvals,
// usage and the reply.
//   node scripts/chat.ts [--base URL] [--approve|--deny] "message" ["follow-up" ...]
import { Client } from "eve/client";

const args = process.argv.slice(2);
const base = args.includes("--base") ? args.splice(args.indexOf("--base"), 2)[1] : "http://127.0.0.1:2000";
const decide = args.includes("--deny") ? "deny" : args.includes("--approve") ? "approve" : null;
const messages = args.filter((a) => !a.startsWith("--"));
const client = new Client({ baseUrl: base });

const t0 = performance.now();
let session: any;
const usage = { input: 0, cached: 0, output: 0 };
for (const [i, text] of messages.entries()) {
  console.log(`\n>>> ${text}`);
  let delivery: any;
  if (i === 0) ({ session, delivery } = await client.sessions.create({ message: text }));
  else delivery = await session.send(text);
  for (;;) {
    const started = new Map<string, { name: string; at: number }>();
    const approvals: any[] = [];
    for await (const ev of delivery.stream()) {
      const e = ev as any;
      if (e.type === "call.requested") started.set(e.data.callId, { name: e.data.capability?.name, at: performance.now() });
      if (e.type === "call.settled") {
        const s = started.get(e.data.callId);
        console.log(`  [tool] ${s?.name ?? "?"} -> ${e.data.outcome} (${Math.round(performance.now() - (s?.at ?? 0))} ms)`);
        if (e.data.outcome === "failed") console.log(`         ${JSON.stringify(e.data.error).slice(0, 300)}`);
      }
      if (e.type === "interaction.requested") approvals.push(e.data);
      if (e.type === "usage.recorded") {
        usage.input += e.data.usage.inputTokens ?? 0;
        usage.cached += e.data.usage.cacheReadTokens ?? 0;
        usage.output += e.data.usage.outputTokens ?? 0;
      }
    }
    const result = await delivery.result();
    const open = (result.interactions ?? []).filter((x: any) => x.status !== "settled");
    if (open.length && decide) {
      const answers = open.map((o: any) => {
        const opts = o.request?.options ?? approvals.find((a) => a.interactionId === o.interactionId)?.request?.options ?? [];
        const pick = opts.find((x: any) => (decide === "approve" ? /approve|allow|yes|accept/i : /deny|reject|decline|no/i).test(`${x.id} ${x.label}`)) ?? opts[0];
        console.log(`  [approval] ${o.request?.prompt ?? o.interactionId} -> ${decide} (${pick?.id})`);
        return { interactionId: o.interactionId, optionId: pick?.id };
      });
      delivery = await session.respond(answers);
      continue;
    }
    if (open.length) console.log(`  [waiting on approval] ${JSON.stringify(open).slice(0, 400)}`);
    console.log(`\n<<< ${result.reply ?? `(${result.status}) ${JSON.stringify(result.error ?? "")}`}`);
    break;
  }
}
console.log(`\n[total ${Math.round(performance.now() - t0)} ms] tokens in=${usage.input} cached=${usage.cached} out=${usage.output} session=${session?.sessionId ?? session?.id}`);
