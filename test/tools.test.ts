import { beforeAll, describe, expect, it } from "vitest";
import { call, ctx, modelSees, one, relate } from "./helpers";
import detectFraud from "../agent/tools/detect_fraud_patterns";
import executeCypher from "../agent/tools/execute_cypher";
import explainAnalytics from "../agent/tools/explain_graph_analytics";
import findCommunity from "../agent/tools/find_decision_community";
import findPrecedents from "../agent/tools/find_precedents";
import findSimilar from "../agent/tools/find_similar_decisions";
import sharedVolume from "../agent/tools/find_accounts_with_high_shared_transaction_volume";
import causalChain from "../agent/tools/get_causal_chain";
import customerDecisions from "../agent/tools/get_customer_decisions";
import getDecision from "../agent/tools/get_decision";
import getPolicy from "../agent/tools/get_policy";
import getSchema from "../agent/tools/get_schema";
import recordDecision from "../agent/tools/record_decision";
import searchCustomer from "../agent/tools/search_customer";
import findMoneyCycles from "../agent/tools/find_money_cycles";
import traceFrozen from "../agent/tools/trace_connection_to_frozen";
import type { GraphData } from "../agent/lib/graph";

const noEmbeddings = (v: unknown) => expect(JSON.stringify(v)).not.toMatch(/_embedding/);

function expectGraph(g: GraphData | undefined, minNodes = 1) {
  expect(g).toBeDefined();
  expect(g!.nodes.length).toBeGreaterThanOrEqual(minNodes);
  const ids = new Set(g!.nodes.map((n) => n.id));
  for (const r of g!.relationships) {
    expect(ids.has(r.startNodeId) && ids.has(r.endNodeId)).toBe(true);
  }
  for (const n of g!.nodes) expect(n).toMatchObject({ id: expect.any(String), labels: expect.any(Array) });
  noEmbeddings(g);
}

let personId: string;
let decisionId: string;
let accountNumber: string;

beforeAll(async () => {
  personId = (await one<{ id: string }>("MATCH (p:Person {name: 'Jessica Norris'}) RETURN p.id AS id")).id;
  decisionId = (await one<{ id: string }>(
    "MATCH (d:Decision)-[:CAUSED]->() WHERE (d)-[:HAS_SIMILAR_FACTORS]->() RETURN d.id AS id ORDER BY d.id LIMIT 1",
  )).id;
  accountNumber = (await one<{ n: string }>(
    "MATCH (a:Account)<-[:FROM_ACCOUNT]-(:Transaction {status: 'flagged'}) WHERE (a)-[:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]->() RETURN a.account_number AS n ORDER BY n LIMIT 1",
  )).n;
});

describe("customers", () => {
  it("search_customer finds by name and returns a graph", async () => {
    const out = await call(searchCustomer, { query: "Jessica Norris" });
    expect(out.result.match).toBe("substring");
    expect(out.result.customers[0]).toMatchObject({ name: "Jessica Norris", id: personId });
    expectGraph(out.graph, 2);
  });

  it("search_customer falls back to fuzzy matching for typos", async () => {
    const out = await call(searchCustomer, { query: "Jesica Noris" });
    expect(out.result.match).toBe("fuzzy");
    expect(out.result.customers[0].name).toBe("Jessica Norris");
  });

  it("get_customer_decisions returns profile, decisions, graph; model view hides the graph", async () => {
    const out = await call(customerDecisions, { customer_id: personId });
    expect(out.result.customer.name).toBe("Jessica Norris");
    expect(out.result.decisions.length).toBe(out.result.count);
    expectGraph(out.graph, 2);
    const seen = modelSees(customerDecisions, out);
    expect(seen.value.graph).toMatch(/nodes shown/);
    expect(JSON.stringify(seen.value)).not.toMatch(/startNodeId/);
  });

  it("get_customer_decisions without id and no subject explains what to do", async () => {
    await expect(call(customerDecisions, {})).rejects.toThrow(/search_customer/);
  });
});

describe("decisions and GDS results", () => {
  it("get_decision", async () => {
    const out = await call(getDecision, { decision_id: decisionId });
    expect(out.result.decision.id).toBe(decisionId);
    expectGraph(out.graph);
  });

  it("find_similar_decisions returns KNN neighbours in [0,1], ordered", async () => {
    const out = await call(findSimilar, { decision_id: decisionId, limit: 5 });
    const sims = out.result.similar_decisions.map((d: any) => d.fast_rp_cosine_similarity);
    expect(sims.length).toBeGreaterThan(0);
    expect(sims.every((s: number) => s >= 0.6 && s <= 1)).toBe(true);
    expect([...sims].sort((a, b) => b - a)).toEqual(sims);
    expectGraph(out.graph, 2);
  });

  it("get_causal_chain returns causes/effects with distances", async () => {
    const out = await call(causalChain, { decision_id: decisionId });
    expect(out.result.effects.length + out.result.causes.length).toBeGreaterThan(0);
    for (const d of [...out.result.causes, ...out.result.effects]) expect(d.distance).toBeGreaterThanOrEqual(1);
    expectGraph(out.graph, 2);
  });

  it("find_decision_community", async () => {
    const out = await call(findCommunity, { decision_id: decisionId, example_count: 3 });
    expect(out.result.community_decision_count).toBeGreaterThan(0);
    expect(out.result.sample_community_decisions.length).toBeLessThanOrEqual(3);
    expectGraph(out.graph, 2);
  });

  it("detect_fraud_patterns accepts an account number", async () => {
    const out = await call(detectFraud, { account: accountNumber });
    expect(out.result.account_number).toBe(accountNumber);
    expect(out.result.account_flagged_transaction_count).toBeGreaterThan(0);
    expect(out.result.account_flagged_transaction_influence_score).toBeGreaterThanOrEqual(0);
    expectGraph(out.graph, 2);
  });

  it("find_accounts_with_high_shared_transaction_volume", async () => {
    const out = await call(sharedVolume, { account: accountNumber });
    expect(out.result.related_accounts.length).toBeGreaterThan(0);
    expectGraph(out.graph, 2);
  });

  it("unknown ids fail with a clear message", async () => {
    await expect(call(detectFraud, { account: "ACC-NOPE" })).rejects.toThrow(/No account/);
    await expect(call(getDecision, { decision_id: "nope" })).rejects.toThrow(/No decision/);
  });
});

describe("hybrid precedents", () => {
  it("fuses semantic, lexical and structural lists with per-method scores", async () => {
    const out = await call(findPrecedents, { scenario: "credit limit increase escalation for a high risk customer", category: "credit", limit: 5 });
    const { precedents, method } = out.result;
    expect(precedents.length).toBe(5);
    expect(method.lists.semantic).toBeGreaterThan(0);
    expect(method.lists.lexical).toBeGreaterThan(0);
    expect(method.lists.structural).toBeGreaterThan(0);
    for (const p of precedents) {
      expect(p.decision.category).toBe("credit");
      expect(p.why.length).toBeGreaterThan(0);
      expect(p.fused).toBeGreaterThan(0);
    }
    expect(precedents.map((p: any) => p.fused)).toEqual([...precedents.map((p: any) => p.fused)].sort((a, b) => b - a));
    expectGraph(out.graph, 5);
    noEmbeddings(out.result);
  });
});

describe("policies, schema, provenance", () => {
  it("get_policy by category and by query", async () => {
    const all = await call(getPolicy, { category: "trading" });
    expect(all.result.policies.length).toBeGreaterThan(0);
    const q = await call(getPolicy, { query: "trading position limit" });
    expect(q.result.policies.length).toBeGreaterThan(0);
    noEmbeddings(modelSees(getPolicy, q));
  });

  it("get_schema returns the Ontology Graph Spec document from Relate, and live counts", async () => {
    const out = await call(getSchema, {});
    const o = out.result.ontology;
    expect(out.result.source).toBe("CALL db.ontology.get('json')");
    expect(o.schema).toBe("https://neo4j.com/docs/ontology-graph-spec/1.1.0/schema.json");
    expect(o.nodes.Decision.properties.reasoning.type).toBe("STRING");
    expect(o.nodes.Account.properties.status.one_of).toEqual(["active", "closed", "frozen"]);
    expect(o.nodes.Decision.properties.fast_rp_embedding.dimension).toBe(128);
    const about = Object.values<any>(o.relationships).find((r) => r.type === "ABOUT" && r.to.node === "Person");
    expect(about.from.node).toBe("Decision");
    expect(o.nodes.Decision.extensions.indexes.decision_text_ft.type).toBe("FULLTEXT");
    expect(out.result.live_counts.labels.Decision).toBeGreaterThanOrEqual(600);
  });

  it("explain_graph_analytics reports versions and settings", async () => {
    const out = await call(explainAnalytics, {});
    expect(out.result.gds_version).toMatch(/^\d{4}\./);
    expect(out.result.settings.fastrp.embedding_dimension).toBe(128);
    expect(out.result.settings.concurrency).toBe(1);
  });
});

describe("execute_cypher (safe text-to-Cypher)", () => {
  it("runs a read query with a row cap", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (d:Decision) RETURN d.category AS c, count(*) AS n ORDER BY c" });
    expect(out.result.status).toBe("ok");
    expect(out.result.rows.length).toBe(6);
  });

  it("rejects writes before they reach the server", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (n) DETACH DELETE n" });
    expect(out.result.status).toBe("rejected");
    const n = await one<{ n: number }>("MATCH (n) RETURN count(n) AS n");
    expect(n.n).toBeGreaterThan(3000);
  });

  it("the read-only server rejects writes even if the regex is bypassed", async () => {
    await expect(relate().untrusted("CREATE (:Sneaky {x: 1})")).rejects.toThrow();
    const n = await one<{ n: number }>("MATCH (s:Sneaky) RETURN count(s) AS n");
    expect(n.n).toBe(0);
  });

  it("returns EXPLAIN warnings for repair, then runs when accepted", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (d:Decisoin) RETURN d.foo LIMIT 1" });
    expect(out.result.status).toBe("needs_repair");
    expect(out.result.notifications.map((n: any) => n.title)).toContain("Unknown label");
    const forced = await call(executeCypher, { cypher: "MATCH (d:Decisoin) RETURN d.foo LIMIT 1", accept_warnings: true });
    expect(forced.result.status).toBe("ok");
  });

  it("adds the ontology's suggestions to unknown-name warnings", async () => {
    const out = await call(executeCypher, {
      cypher: "MATCH (c:Customer)-[:OWNZ]->(a:Account) WHERE a.statuz = 'frozen' RETURN c.name LIMIT 5",
    });
    expect(out.result.status).toBe("needs_repair");
    const remedy = (title: string) => out.result.notifications.find((n: any) => n.title === title)?.remedy ?? "";
    expect(remedy("Unknown label")).toMatch(/^.*Ontology: use Person: /); // alias "customer"
    expect(remedy("Unknown relationship type")).toMatch(/OWNS/); // spelling
    expect(remedy("Unknown property key")).toMatch(/`status` \(on Account/);
  });

  it("flags values outside a property's one_of", async () => {
    const out = await call(executeCypher, {
      cypher: "MATCH (a:Account) WHERE a.status = $s RETURN count(a) AS n",
      parameters: { s: "Frozen" },
    });
    expect(out.result.status).toBe("needs_repair");
    expect(out.result.notifications[0]).toMatchObject({ code: "Ontology.ValueNotInOneOf", remedy: "Use 'frozen' (values are case-sensitive)." });
    const fixed = await call(executeCypher, { cypher: "MATCH (a:Account {status: 'frozen'}) RETURN count(a) AS n" });
    expect(fixed.result.status).toBe("ok");
  });

  it("lets declared agent-written names through before any data exists", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (s:AgentSession)-[:PRODUCED]->(d:Decision) RETURN count(d) AS n" });
    expect(out.result.status).toBe("ok");
    const notes = (out.result.ontology_notes ?? []).map((n: any) => n.remedy).join(" ");
    expect(notes).toMatch(/declares `PRODUCED`/); // Relate already knows the AgentSession label token
  });

  it("maps syntax errors to a repairable error", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (n) RETURN n LIMI 3" });
    expect(out.result).toMatchObject({ status: "error", code: "42N06" });
  });

  it("strips embeddings from what the model sees", async () => {
    const out = await call(executeCypher, { cypher: "MATCH (d:Decision) RETURN d LIMIT 2" });
    noEmbeddings(modelSees(executeCypher, out));
    noEmbeddings(out.graph);
  });
});

describe("record_decision", () => {
  it("records the decision with evidence and approximate structure; replay is idempotent", async () => {
    const c = ctx({ session: { id: "session-record-1" } });
    const prec = await call(findPrecedents, { scenario: "credit limit increase for long-standing customer", category: "credit", limit: 3 }, c);
    const precedentIds = prec.result.precedents.map((p: any) => p.id).slice(0, 2);
    const policy = await one<{ id: string }>("MATCH (p:Policy {category: 'credit'}) RETURN p.id AS id ORDER BY p.id LIMIT 1");
    const input = {
      decision_type: "approval",
      category: "credit",
      reasoning: "Approve a modest credit limit increase: low risk score, consistent history, two comparable approvals.",
      customer_id: personId,
      risk_factors: ["recent inquiry"],
      precedent_ids: precedentIds,
      policy_ids: [policy.id],
      confidence_score: 0.82,
    };
    const rec = ctx({ session: { id: "session-record-1" } });
    const out = await call(recordDecision, input, rec);
    expect(out.result.status).toBe("recorded");
    expect(out.result.linked).toMatchObject({ subjects: 1, cited_precedents: 2, policies: 1 });
    expect(out.result.text_embedding).toBe(true);
    expect(out.result.structure.approximate).toBe(true);
    expect(out.result.structure.embedding).toBe(true);
    expectGraph(out.graph, 3);

    const id = out.result.decision_id;
    const d = await one<any>(
      `MATCH (s:AgentSession {id: 'session-record-1'})-[:PRODUCED]->(d:Decision {id: $id})
       RETURN d.approximate AS approx, d.community_id AS community, size(d.fast_rp_embedding) AS dims,
              COUNT { (d)-[:CITED]->() } AS cited, COUNT { (d)-[:HAS_SIMILAR_FACTORS]->() } AS similar`,
      { id },
    );
    expect(d).toMatchObject({ approx: true, dims: 128, cited: 2 });
    expect(d.community).not.toBeNull();

    // Same tool call replayed (crash recovery): no second decision.
    const again = await call(recordDecision, input, rec);
    expect(again.result).toMatchObject({ decision_id: id, status: "already_recorded" });

    // The new decision takes part in structural similarity right away.
    const sim = await call(findSimilar, { decision_id: id });
    expect(sim.result.similar_decisions.every((s: any) => s.approximate === true)).toBe(true);

    // Not available to subagents; needs approval.
    expect((recordDecision as any).approval).toBeDefined();
  });
});

describe("live graph patterns", () => {
  it("find_money_cycles scans the graph with TRAIL and streams progress", async () => {
    const progress: any[] = [];
    const out = await call(findMoneyCycles, { scope: "all", limit: 3 }, ctx(), progress);
    expect(out.result.cycles.length).toBeGreaterThan(0);
    for (const c of out.result.cycles) {
      expect(c.hops).toBeGreaterThanOrEqual(2);
      expect(c.ring.length).toBe(c.hops);
      expect(new Set(c.ring).size).toBe(c.ring.length);
    }
    // The planted structuring rings (every leg just under $10k) rank above random round trips.
    expect(out.result.cycles[0].just_under_10k).toBe(out.result.cycles[0].hops);
    expect(out.result.cycles[0].members[0].owners.length).toBeGreaterThan(0);
    expect(progress.map((p) => p.progress.phase).join(" ")).toMatch(/Scanning .* transactions/);
    expect(out.highlight.length).toBeGreaterThan(0);
    expectGraph(out.graph, 3);
    expect(JSON.stringify(modelSees(findMoneyCycles, out))).not.toMatch(/elementId|PROFILE/);
  });

  it("trace_connection_to_frozen finds shortest paths with ANY SHORTEST", async () => {
    const out = await call(traceFrozen, { from: "Jessica Norris", limit: 2 });
    expect(out.result.paths.length).toBe(2);
    expect(out.result.paths[0].hops).toBeLessThanOrEqual(out.result.paths[1].hops);
    expect(out.result.paths[0].steps[0]).toMatch(/^Jessica Norris/);
    expectGraph(out.graph, 3);
    expect(out.highlight.length).toBeGreaterThan(3);
  });
});

describe("query inspector log", () => {
  it("logs each statement with a PROFILE plan and engine time, kept out of the model view", async () => {
    const out = await call(findPrecedents, { scenario: "wire transfer exception for a business customer", limit: 3 });
    const fusion = out.queries.find((q: any) => /COMBINE/.test(q.statement));
    expect(fusion).toMatchObject({ server: "writer", mode: "profile" });
    expect(fusion.plan?.op).toBeTruthy();
    expect(typeof fusion.engineMs).toBe("number");
    expect(JSON.stringify(fusion.parameters)).toMatch(/vector: \d+ floats/);
    expect(out.result.method.fusion).toMatch(/WRRF/);
    const seen = JSON.stringify(modelSees(findPrecedents, out));
    expect(seen).not.toMatch(/"queries"|"plan"|engineMs/);
  });

  it("does not PROFILE writes", async () => {
    const r = relate();
    await r.batch(7401 as any, [{ statement: "MATCH (n:NoSuchLabelXyz) SET n.x = 1 RETURN count(n) AS c", parameters: {} }]);
    expect(r.queries[0].mode).toBe("run");
  });
});
