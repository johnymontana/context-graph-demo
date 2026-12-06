import { defineEval } from "eve/evals";
import { includes } from "eve/evals/expect";

export default defineEval({
  description: "Explains the GDS analytics behind the graph from the build manifest.",
  tags: ["capability", "fast"],
  async test(t) {
    const turn = await t.send("How were the similarity and community features in this graph computed?");
    t.succeeded();
    t.calledTool("explain_graph_analytics");
    t.check(turn.reply, includes(/FastRP/i));
  },
});
