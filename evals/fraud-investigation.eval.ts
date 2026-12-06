import { defineEval } from "eve/evals";
import { includes } from "eve/evals/expect";

export default defineEval({
  description: "Fraud investigation on an account uses the GDS-backed fraud tools.",
  tags: ["capability", "fraud"],
  async test(t) {
    const turn = await t.send("Investigate account ACC00000143 for possible fraud. What patterns do you see?");
    t.succeeded();
    t.calledSkill("fraud-investigation").soft();
    t.calledTool("detect_fraud_patterns");
    t.notCalledTool("record_decision");
    t.noFailedCalls();
    t.check(turn.reply, includes(/ACC00000143/));
  },
});
