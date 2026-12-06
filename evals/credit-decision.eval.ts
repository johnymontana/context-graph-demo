import { defineEval } from "eve/evals";
import { includes, satisfies } from "eve/evals/expect";

export default defineEval({
  description: "Credit request: loads the skill, gathers customer, policy and precedent evidence, recommends, doesn't record.",
  tags: ["capability", "credit"],
  async test(t) {
    const turn = await t.send(
      "Should we approve a credit limit increase for Jessica Norris? She's requesting a $25,000 limit increase.",
    );
    t.succeeded();
    t.calledSkill("credit-decision");
    t.calledTool("search_customer");
    t.calledTool("get_policy");
    t.calledTool("find_precedents");
    t.notCalledTool("record_decision");
    t.noFailedCalls();
    t.check(turn.reply, includes(/Jessica/i));
    t.check(turn.reply, includes(/approv|reject|declin|escalat/i));
    // Precedents fused from several retrievers (semantic + lexical + structural).
    const fp = turn.toolCalls.find((c) => c.name === "find_precedents");
    t.check(fp?.output, satisfies((o: any) => (o?.result?.precedents?.length ?? 0) > 0, "found precedents"));
  },
});
