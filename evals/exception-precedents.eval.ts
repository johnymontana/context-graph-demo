import { defineEval } from "eve/evals";
import { includes } from "eve/evals/expect";

export default defineEval({
  description: "Exception request: finds precedents (optionally via the precedent_researcher subagent).",
  tags: ["capability", "exception"],
  async test(t) {
    const turn = await t.send(
      "We need to override the trading limit for Katherine Miller. Find precedents for similar exceptions.",
    );
    t.succeeded();
    t.calledSkill("exception-request").soft();
    t.calledAgent("precedent_researcher").soft();
    t.notCalledTool("record_decision");
    t.check(turn.reply, includes(/precedent|exception/i));
  },
});
