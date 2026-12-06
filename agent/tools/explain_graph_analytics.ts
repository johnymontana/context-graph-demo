import { defineTool } from "eve/tools";
import { z } from "zod";
import { modelView } from "../lib/graph";
import * as Q from "../lib/queries";
import { relateFor, WRITER_PORT } from "../lib/relate";
import { MANIFEST } from "../lib/snapshot.generated";

const ALGORITHMS = {
  fastrp:
    "FastRP: 128-d structural embedding of each decision from the decision graph (decisions linked by causal/precedent " +
    "edges, shared customers/accounts, and accounts that share transactions). Captures graph position, not wording.",
  knn: "KNN over FastRP vectors: each decision's 10 nearest neighbours above cosine 0.6 become HAS_SIMILAR_FACTORS edges (cross-component edges removed with WCC).",
  leiden_decisions: "Leiden community detection on the decision graph: groups of decisions that share factors (DecisionCommunity, with rejection rate).",
  leiden_accounts: "Leiden on the account graph (accounts linked by transactions between them): AccountCommunity with flagged-transaction rate.",
  node_similarity: "Node Similarity (weighted Jaccard over transaction amounts): SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH between accounts (top 5, cutoff 0.2).",
  pagerank_flagged: "Personalised PageRank seeded on flagged transactions: Account.flagged_transaction_influence, min-max scaled to 0-1.",
  pagerank_decisions: "PageRank on the decision graph: Decision.pagerank, used for node size in the explorer.",
  approximations:
    "Decisions recorded in a session get an approximate FastRP vector (normalised mean of their graph neighbours' vectors), " +
    "a community by majority vote of their nearest neighbours, and approximate HAS_SIMILAR_FACTORS edges, all tagged approximate=true " +
    "until the next GDS run.",
};

export default defineTool({
  description:
    "Explain how the graph analytics were computed (FastRP, KNN, Leiden, PageRank, Node Similarity): when, with which " +
    "Neo4j/GDS versions and settings, what each produced, and how this session's decisions are approximated.",
  inputSchema: z.object({}),
  async execute(_input, ctx) {
    const relate = await relateFor(ctx);
    const [build, approx] = await relate.batch(WRITER_PORT, [
      { statement: Q.GRAPH_BUILD, parameters: {} },
      { statement: Q.APPROXIMATE_DECISIONS, parameters: {} },
    ]);
    const b = build.rows[0] ?? {};
    return {
      queries: relate.queries,
      result: {
        computed_at: b.gds_run_at,
        neo4j_version: b.neo4j_version,
        gds_version: b.gds_version,
        settings: b.settings_json ? JSON.parse(String(b.settings_json)) : MANIFEST.gds_settings,
        results: b.results_json ? JSON.parse(String(b.results_json)) : MANIFEST.gds_results,
        algorithms: ALGORITHMS,
        snapshot: { built_at: MANIFEST.built_at, relate_version: MANIFEST.relate_version, data_seed: MANIFEST.data_seed },
        approximate_decisions_in_session: Number(approx.rows[0]?.n ?? 0),
      },
    };
  },
  toModelOutput: modelView,
});
