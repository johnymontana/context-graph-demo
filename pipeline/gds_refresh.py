"""Run the GDS analyses on the demo graph in Neo4j (build time only).

Ported from backend/app/gds_client.py `refresh_gds_analyses()`, with these fixes:

- The decision projection matched every node (`MATCH (d1)`) and labelled it Decision, so FastRP
  wrote all-zero vectors to ~2,900 non-Decision nodes and decision Leiden overwrote
  Account.community_id. It now matches `(d1:Decision)` only.
- The transaction projection swapped its labels (accounts were labelled Transaction), so the
  PageRank "flagged transaction influence" score landed on Transaction nodes instead of the
  Account nodes `detect_fraud_patterns` reads.
- Every step runs with concurrency 1 and a fixed random seed, so the same data gives the same
  analytics on every build.
- Failures stop the build instead of being logged as warnings.
- The algorithm settings and GDS/Neo4j versions are written to a (:GraphBuild) node, so the agent
  can explain how the analytics were computed.
- Decisions also get `pagerank` (influence within the decision graph) for the explorer's node size.
- The ownership branch of the decision projection only matched co-owners of one account
  (`()-[:OWNS]->()<-[:OWNS]-()`), so it missed decisions about two accounts with the same owner and
  about a customer and their own account. It now follows up to two ownership hops in either direction.
"""

from __future__ import annotations

import json
import logging
import os
import sys

from dotenv import load_dotenv
from graphdatascience import GraphDataScience
from neo4j import GraphDatabase

from pipeline_env import anchor_date, neo4j_bolt

load_dotenv()
log = logging.getLogger("gds_refresh")

SEED = int(os.getenv("GDS_SEED", "42"))
CONCURRENCY = 1  # determinism: Leiden, Node Similarity and KNN are only reproducible single-threaded

FASTRP = {
    "embedding_dimension": int(os.getenv("FASTRP_DIMENSIONS", "128")),
    "iteration_weights": [0.0, 0.0, 1.0, 1.0],
    "random_seed": SEED,
    "concurrency": CONCURRENCY,
}
KNN = {
    "top_k": 10,
    "similarity_cutoff": 0.6,
    "initial_sampler": "randomWalk",
    "random_seed": SEED,
    "concurrency": CONCURRENCY,
}
NODE_SIMILARITY = {"top_k": 5, "similarity_cutoff": 0.2, "use_components": True, "concurrency": CONCURRENCY}
LEIDEN = {"random_seed": SEED, "concurrency": CONCURRENCY}
PAGERANK_FLAGGED = {"scaler": "MinMax", "concurrency": CONCURRENCY}
PAGERANK_DECISIONS = {"scaler": "MinMax", "concurrency": CONCURRENCY}

DECISION_PROJECTION = """//cypher
CALL () {
  // Decisions that are direct neighbours (causal / precedent links)
  MATCH (d1:Decision)
  OPTIONAL MATCH (d1)-[:INFLUENCED|CAUSED|PRECEDENT_FOR]-(d2:Decision)
  WHERE d1.id < d2.id
  RETURN d1, d2

  UNION

  // Decisions about the same customer or account, about a customer and one of their accounts, about
  // two accounts with the same owner, or about two co-owners of one account (up to two ownership
  // hops, in either direction)
  MATCH (d1:Decision)-[:ABOUT]->()-[:OWNS|OWNS_ACCOUNT]-{0,2}()<-[:ABOUT]-(d2:Decision)
  WHERE d1.id < d2.id
  RETURN d1, d2

  UNION

  // Decisions about accounts that share a high share of transactions
  MATCH (d1:Decision)-[:ABOUT]->()-[:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]-()<-[:ABOUT]-(d2:Decision)
  WHERE d1.id < d2.id
  RETURN d1, d2
}
RETURN gds.graph.project(
  'decision-graph', d1, d2,
  {sourceNodeLabels: ['Decision'], targetNodeLabels: ['Decision'], relationshipType: 'SHARES_FACTORS'},
  {undirectedRelationshipTypes: ['SHARES_FACTORS']}
)
"""

TRANSACTION_PROJECTION = """//cypher
MATCH (a:Account)
OPTIONAL MATCH (a)<-[:FROM_ACCOUNT|TO_ACCOUNT]-(tr:Transaction)
RETURN gds.graph.project('transaction-graph', a, tr,
  {
    sourceNodeLabels: ['Account'],
    targetNodeLabels: ['Transaction'],
    relationshipType: 'HAS_TRANSACTION',
    relationshipProperties: {amount: coalesce(tr.amount, 0.0)}
  })
"""

ACCOUNT_PROJECTION = """//cypher
MATCH (a1:Account)
OPTIONAL MATCH (a1)<-[:FROM_ACCOUNT]-(t:Transaction)-[:TO_ACCOUNT]->(a2:Account)
WITH CASE WHEN a2 IS NULL OR a1.id < a2.id THEN [a1, a2] ELSE [a2, a1] END AS pair, sum(t.amount) AS amount
RETURN gds.graph.project('account-graph', pair[0], pair[1],
  {
    sourceNodeLabels: ['Account'],
    targetNodeLabels: ['Account'],
    relationshipType: 'SHARE_TRANSACTIONS',
    relationshipProperties: {amount: amount}
  },
  {undirectedRelationshipTypes: ['SHARE_TRANSACTIONS']})
"""


class GDSRefresh:
    def __init__(self) -> None:
        uri, auth, self.database = neo4j_bolt()
        self.driver = GraphDatabase.driver(uri, auth=auth)
        self.gds = GraphDataScience(uri, auth=auth, database=self.database)
        self.results: dict[str, object] = {}

    def close(self) -> None:
        self.driver.close()
        self.gds.close()

    def run(self, cypher: str, **params):
        return self.driver.execute_query(cypher, params, database_=self.database)

    def project(self, name: str, cypher: str):
        self.gds.graph.drop(name, False)
        graph, _ = self.gds.graph.cypher.project(cypher)
        return graph

    # 1. Accounts that share transactions (Node Similarity)
    def related_accounts(self) -> None:
        self.run("MATCH ()-[r:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]->() DELETE r")
        g = self.project("transaction-graph", TRANSACTION_PROJECTION)
        res = self.gds.v2.node_similarity.write(
            g,
            relationship_types=["HAS_TRANSACTION"],
            relationship_weight_property="amount",
            write_relationship_type="SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH",
            write_property="weighted_jaccard_similarity",
            **NODE_SIMILARITY,
        )
        g.drop()
        self.results["node_similarity_relationships"] = res.relationships_written
        log.info("Node Similarity: %s relationships", res.relationships_written)

    # 2. Account communities (Leiden)
    def account_communities(self) -> None:
        self.run("MATCH (a:Account) REMOVE a.community_id")
        self.run("MATCH (c:AccountCommunity) DETACH DELETE c")
        g = self.project("account-graph", ACCOUNT_PROJECTION)
        res = self.gds.v2.leiden.write(g, write_property="community_id", **LEIDEN)
        g.drop()
        self.run(
            """//cypher
            CYPHER 25
            MATCH (a:Account) WHERE a.community_id IS NOT NULL
            WITH a.community_id AS communityId, collect(a) AS accounts
            CALL (communityId, accounts) {
              MERGE (c:AccountCommunity {id: communityId})
              SET c.account_count = size(accounts),
                  c.account_types = coll.sort(coll.distinct([x IN accounts | x.account_type]))
              WITH c, accounts
              UNWIND accounts AS a
              MERGE (a)-[:BELONGS_TO_ACCOUNT_COMMUNITY]->(c)
              WITH c, accounts, avg(a.balance) AS avg_balance, percentileCont(a.balance, 0.5) AS median_balance
              SET c.avg_account_balance = avg_balance, c.median_account_balance = median_balance
              WITH c, accounts
              UNWIND accounts AS a
              OPTIONAL MATCH (a)<-[:FROM_ACCOUNT|TO_ACCOUNT]-(t:Transaction)
              WITH c, count(t) AS transaction_count, sum(CASE WHEN t.status = 'flagged' THEN 1 ELSE 0 END) AS flagged
              SET c.total_transactions = transaction_count,
                  c.flagged_transactions = flagged,
                  c.percent_flagged_transactions =
                    CASE WHEN transaction_count > 0 THEN 1.0 * flagged / transaction_count ELSE 0.0 END
            }
            """
        )
        self.results["account_communities"] = res.community_count
        log.info("Account Leiden: %s communities", res.community_count)

    # 3. FastRP structural embeddings + KNN similarity edges (+ WCC filter) + decision PageRank
    def decision_embeddings(self) -> None:
        self.run("MATCH (d:Decision) REMOVE d.fast_rp_embedding, d.pagerank")
        self.run("MATCH ()-[r:HAS_SIMILAR_FACTORS]->() DELETE r")
        g = self.project("decision-graph", DECISION_PROJECTION)
        self.gds.v2.fast_rp.mutate(g, mutate_property="fast_rp_embedding", **FASTRP)
        written = self.gds.v2.graph.node_properties.write(g, ["fast_rp_embedding"])
        knn = self.gds.v2.knn.write(
            g,
            node_properties=["fast_rp_embedding"],
            write_relationship_type="HAS_SIMILAR_FACTORS",
            write_property="fast_rp_cosine_similarity",
            **KNN,
        )
        self.gds.v2.wcc.write(g, write_property="decision_wcc_id", concurrency=CONCURRENCY)
        deleted = self.run(
            """//cypher
            MATCH (d1:Decision)-[r:HAS_SIMILAR_FACTORS]->(d2:Decision)
            WHERE d1.decision_wcc_id <> d2.decision_wcc_id
            DELETE r
            """
        ).summary.counters.relationships_deleted
        self.run("MATCH (d:Decision) REMOVE d.decision_wcc_id")
        self.gds.v2.page_rank.write(g, write_property="pagerank", **PAGERANK_DECISIONS)
        g.drop()
        zero = self.run(
            "MATCH (d:Decision) WHERE all(x IN d.fast_rp_embedding WHERE x = 0.0) RETURN count(d) AS n"
        ).records[0]["n"]
        self.results.update(
            fastrp_nodes=written.properties_written,
            knn_relationships=knn.relationships_written - deleted,
            knn_cross_component_deleted=deleted,
            isolated_decisions=zero,
        )
        log.info(
            "FastRP: %s decisions (%s isolated, zero vector); KNN: %s edges kept, %s cross-component dropped",
            written.properties_written, zero, knn.relationships_written - deleted, deleted,
        )

    # 4. Decision communities (Leiden)
    def decision_communities(self) -> None:
        self.run("MATCH (d:Decision) REMOVE d.community_id")
        self.run("MATCH (c:DecisionCommunity) DETACH DELETE c")
        g = self.project("decision-graph", DECISION_PROJECTION)
        res = self.gds.v2.leiden.write(g, write_property="community_id", **LEIDEN)
        g.drop()
        self.run(
            """//cypher
            CYPHER 25
            MATCH (d:Decision) WHERE d.community_id IS NOT NULL
            WITH d.community_id AS communityId, collect(d) AS decisions
            CALL (communityId, decisions) {
              MERGE (c:DecisionCommunity {id: communityId})
              SET c.decision_count = size(decisions),
                  c.categories = coll.sort(coll.distinct([x IN decisions | x.category])),
                  c.decision_types = coll.sort(coll.distinct([x IN decisions | x.decision_type])),
                  c.rejection_rate = reduce(r = 0.0, x IN decisions |
                    r + CASE WHEN x.decision_type = 'rejection' THEN 1.0 ELSE 0.0 END) / size(decisions)
              WITH c, decisions
              UNWIND decisions AS d
              MERGE (d)-[:BELONGS_TO_DECISION_COMMUNITY]->(c)
            }
            """
        )
        self.results["decision_communities"] = res.community_count
        log.info("Decision Leiden: %s communities", res.community_count)

    # 5. Account influence from flagged transactions (personalised PageRank)
    def flagged_influence(self) -> None:
        self.run("MATCH (a:Account) REMOVE a.flagged_transaction_influence")
        g = self.project("transaction-graph", TRANSACTION_PROJECTION)
        self.gds.v2.graph.relationships.to_undirected(
            g, relationship_type="HAS_TRANSACTION", mutate_relationship_type="UNDIRECTED_HAS_TRANSACTION"
        )
        flagged = self.run(
            "MATCH (t:Transaction {status: 'flagged'}) RETURN collect(id(t)) AS ids"
        ).records[0]["ids"]
        self.gds.v2.page_rank.mutate(
            g,
            relationship_types=["UNDIRECTED_HAS_TRANSACTION"],
            source_nodes=flagged,
            mutate_property="flagged_transaction_influence",
            **PAGERANK_FLAGGED,
        )
        res = self.gds.v2.graph.node_properties.write(g, ["flagged_transaction_influence"], node_labels=["Account"])
        g.drop()
        self.results["flagged_influence_accounts"] = res.properties_written
        log.info("Flagged-transaction PageRank: %s accounts scored", res.properties_written)

    def record_build(self) -> dict:
        versions = self.run(
            "CALL dbms.components() YIELD name, versions RETURN name, versions[0] AS version"
        ).records
        settings = {
            "seed": SEED,
            "concurrency": CONCURRENCY,
            "fastrp": FASTRP,
            "knn": KNN,
            "node_similarity": NODE_SIMILARITY,
            "leiden": LEIDEN,
            "pagerank_flagged": PAGERANK_FLAGGED,
            "pagerank_decisions": PAGERANK_DECISIONS,
            "decision_projection": "Decision-Decision via causal/precedent links, shared entities, and accounts "
            "sharing a high share of transactions (undirected SHARES_FACTORS)",
        }
        build = {
            "id": "current",
            # The snapshot's logical time, not the wall clock: a timestamp here would change the store
            # checksum on every rebuild. The real build time is manifest.json's built_at.
            "gds_run_at": anchor_date(),
            "gds_version": self.gds.version(),
            "neo4j_version": next((r["version"] for r in versions if r["name"] == "Neo4j Kernel"), None),
            "settings_json": json.dumps(settings, sort_keys=True),
            "results_json": json.dumps(self.results, sort_keys=True, default=str),
        }
        self.run("MATCH (b:GraphBuild) DETACH DELETE b")
        self.run("CREATE (b:GraphBuild) SET b = $build, b.gds_run_at = datetime($build.gds_run_at)", build=build)
        return build

    def refresh(self) -> dict:
        self.related_accounts()
        self.account_communities()
        self.decision_embeddings()
        self.decision_communities()
        self.flagged_influence()
        return self.record_build()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    r = GDSRefresh()
    try:
        build = r.refresh()
        print(json.dumps({"gds_version": build["gds_version"], **r.results}, indent=2, default=str))
    finally:
        r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
