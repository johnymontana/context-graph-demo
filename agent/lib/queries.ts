// Every Cypher statement the agent tools and the explorer run, in one place.
//
// Plain string constants only (no imports, no logic): pipeline/tests/test_parity.py loads this
// module with Node's type stripping and runs each statement against both Neo4j and the Relate
// snapshot, so a dialect difference shows up in CI instead of in a demo.
//
// Conventions: $parameters for every value; statements that feed the UI graph panel return
// whole nodes/relationships (the Query API serialises them as {elementId, labels, properties}).

// Relationship types that make neighbourhood graphs unreadable (thousands of analytic edges).
const NOISY = "!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY";

// ---------- customers ----------

export const SEARCH_CUSTOMERS = `
MATCH (p:Person)
WHERE toLower(p.name) CONTAINS toLower($query)
   OR toLower(p.email) CONTAINS toLower($query)
   OR EXISTS { MATCH (p)-[:OWNS]->(a:Account) WHERE a.account_number CONTAINS $query }
OPTIONAL MATCH (p)-[:OWNS]->(a:Account)
OPTIONAL MATCH (d:Decision)-[:ABOUT]->(p)
RETURN p.id AS id, p.name AS name, p.email AS email, p.risk_score AS risk_score,
       count(DISTINCT a) AS account_count, count(DISTINCT d) AS decision_count
ORDER BY risk_score DESC, name
LIMIT $limit`;

/** Fallback when the substring match finds nothing (typos, partial names): fulltext on Person.name. */
export const SEARCH_CUSTOMERS_FULLTEXT = `
CALL db.index.fulltext.queryNodes('person_name_ft', $query) YIELD node AS p, score
WITH p, score ORDER BY score DESC LIMIT $limit
OPTIONAL MATCH (p)-[:OWNS]->(a:Account)
OPTIONAL MATCH (d:Decision)-[:ABOUT]->(p)
RETURN p.id AS id, p.name AS name, p.email AS email, p.risk_score AS risk_score,
       count(DISTINCT a) AS account_count, count(DISTINCT d) AS decision_count, score AS match_score
ORDER BY match_score DESC, name`;

export const CUSTOMER_PROFILE = `
MATCH (p:Person {id: $id})
OPTIONAL MATCH (p)-[:OWNS]->(a:Account)
WITH p, a ORDER BY a.account_number
WITH p, collect(DISTINCT a {.id, .account_number, .account_type, .balance, .status, .risk_tier,
     .community_id, .flagged_transaction_influence}) AS accounts
OPTIONAL MATCH (p)-[:WORKS_FOR|EMPLOYED_BY]->(o:Organization)
WITH p, accounts, o ORDER BY o.name
WITH p, accounts, collect(DISTINCT o {.id, .name, .industry}) AS organizations
RETURN p {.*, accounts: accounts, organizations: organizations} AS customer`;

export const CUSTOMER_DECISIONS = `
MATCH (d:Decision)-[:ABOUT]->(p:Person {id: $customer_id})
WHERE $decision_type IS NULL OR d.decision_type = $decision_type
OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(policy:Policy)
WITH d, maker, collect(DISTINCT policy.name) AS policies_applied
RETURN d {.id, .decision_type, .category, .status, .decision_timestamp, .reasoning, .reasoning_summary,
          .confidence_score, .risk_factors, .community_id, .approximate,
          made_by: maker.name, policies_applied: policies_applied} AS decision
ORDER BY decision.decision_timestamp DESC, decision.id
LIMIT $limit`;

// ---------- neighbourhood graphs (UI panel and explorer) ----------

/** Center node by business id or elementId, up to 2 hops, without analytic edges. */
export const GRAPH_AROUND = `
MATCH (center) WHERE center.id = $id OR elementId(center) = $id
WITH center LIMIT 1
OPTIONAL MATCH (center)-[r1:${NOISY}]-(n1)
WITH center, n1, r1 ORDER BY labels(n1)[0], n1.id
WITH center, collect(DISTINCT n1)[0..$limit] AS hop1, collect(DISTINCT r1) AS rels1
OPTIONAL MATCH (h)-[r2:${NOISY}]-(n2) WHERE $depth > 1 AND h IN hop1 AND n2 <> center AND NOT n2 IN hop1
WITH center, hop1, rels1, n2, r2 ORDER BY labels(n2)[0], n2.id
WITH center, hop1, rels1, collect(DISTINCT n2)[0..$limit] AS hop2, collect(DISTINCT r2) AS rels2
RETURN [center] + hop1 + hop2 AS nodes, rels1 + rels2 AS relationships`;

export const EXPAND_NODE = `
MATCH (center) WHERE center.id = $id OR elementId(center) = $id
WITH center LIMIT 1
OPTIONAL MATCH (center)-[r]-(n)
WITH center, n, r ORDER BY labels(n)[0], n.id
WITH center, collect(DISTINCT n)[0..$limit] AS ns, collect(DISTINCT r) AS rs
RETURN [center] + ns AS nodes, rs AS relationships`;

export const RELATIONSHIPS_BETWEEN = `
MATCH (a)-[r]->(b)
WHERE elementId(a) IN $ids AND elementId(b) IN $ids
RETURN DISTINCT r`;

export const SAMPLE_GRAPH = `
MATCH (d:Decision)
WITH d ORDER BY d.pagerank DESC, d.id LIMIT $limit
OPTIONAL MATCH (d)-[r:ABOUT|CAUSED|INFLUENCED|PRECEDENT_FOR|MADE_BY|APPLIED_POLICY]-(m)
RETURN collect(DISTINCT d) + collect(DISTINCT m) AS nodes, collect(DISTINCT r) AS relationships`;

// ---------- decisions ----------

export const DECISION_DETAIL = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[:ABOUT]->(e)
WITH d, e ORDER BY labels(e)[0], e.id
WITH d, collect(DISTINCT {id: e.id, labels: labels(e), name: coalesce(e.name, e.account_number)}) AS about
OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(pol:Policy)
WITH d, about, pol ORDER BY pol.name
WITH d, about, collect(DISTINCT pol.name) AS policies
OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
WITH d, about, policies, head(collect(coalesce(maker.name, maker.id))) AS made_by
RETURN d {.id, .decision_type, .category, .status, .decision_timestamp, .reasoning, .confidence_score,
          .risk_factors, .community_id, .pagerank, .approximate,
          about: about, made_by: made_by, policies: policies} AS decision`;

export const CAUSES = `
MATCH (d:Decision {id: $id})
MATCH path = (cause:Decision)-[:CAUSED|INFLUENCED]->{1,3}(d)
WITH cause, min(length(path)) AS distance WHERE distance <= $depth
RETURN cause {.id, .decision_type, .category, .reasoning_summary, .decision_timestamp, distance: distance} AS decision
ORDER BY distance, decision.decision_timestamp, decision.id`;

export const EFFECTS = `
MATCH (d:Decision {id: $id})
MATCH path = (d)-[:CAUSED|INFLUENCED]->{1,3}(effect:Decision)
WITH effect, min(length(path)) AS distance WHERE distance <= $depth
RETURN effect {.id, .decision_type, .category, .reasoning_summary, .decision_timestamp, distance: distance} AS decision
ORDER BY distance, decision.decision_timestamp, decision.id`;

/** The chains CAUSES and EFFECTS walk, as paths with their hop counts (shortest first), so
 * get_causal_chain draws only the direction and depth it was asked for. */
export const CAUSAL_GRAPH = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH c = (:Decision)-[:CAUSED|INFLUENCED]->{1,3}(d)
WITH d, c ORDER BY length(c)
WITH d, collect(c)[0..40] AS causes
OPTIONAL MATCH e = (d)-[:CAUSED|INFLUENCED]->{1,3}(:Decision)
WITH d, causes, e ORDER BY length(e)
RETURN d, [p IN causes | {hops: length(p), path: p}] AS causes,
       [p IN collect(e)[0..40] | {hops: length(p), path: p}] AS effects`;

// ---------- GDS-derived (precomputed at build time) ----------

export const SIMILAR_DECISIONS = `
MATCH (d:Decision {id: $id})-[s:HAS_SIMILAR_FACTORS]->(o:Decision)
RETURN o.id AS id, o.decision_type AS decision_type, o.category AS category,
       o.reasoning_summary AS reasoning_summary, o.decision_timestamp AS decision_timestamp,
       s.fast_rp_cosine_similarity AS fast_rp_cosine_similarity, coalesce(s.approximate, false) AS approximate
ORDER BY fast_rp_cosine_similarity DESC, id
LIMIT $limit`;

export const DECISION_COMMUNITY = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[:BELONGS_TO_DECISION_COMMUNITY]->(c:DecisionCommunity)
RETURN c.id AS community_id, c.decision_types AS community_decision_types, c.categories AS community_categories,
       c.decision_count AS community_decision_count, c.rejection_rate AS community_rejection_rate,
       COLLECT {
         MATCH (c)<-[:BELONGS_TO_DECISION_COMMUNITY]-(n:Decision) WHERE n <> d
         WITH n, vector.similarity.cosine(n.fast_rp_embedding, d.fast_rp_embedding) AS sim
         ORDER BY sim DESC, n.id LIMIT $limit
         RETURN n {.id, .decision_type, .category, .status, .reasoning_summary, .decision_timestamp, similarity: sim}
       } AS sample_community_decisions`;

export const FRAUD_PATTERNS = `
MATCH (a:Account {id: $account_id})
OPTIONAL MATCH (a)-[:BELONGS_TO_ACCOUNT_COMMUNITY]->(c:AccountCommunity)
CALL (a) {
  OPTIONAL MATCH (a)<-[:FROM_ACCOUNT|TO_ACCOUNT]-(t:Transaction)
  RETURN count(t) AS account_related_transaction_count,
         sum(CASE WHEN t.status = 'flagged' THEN 1 ELSE 0 END) AS account_flagged_transaction_count
}
RETURN a.account_number AS account_number,
       a.flagged_transaction_influence AS account_flagged_transaction_influence_score,
       account_related_transaction_count, account_flagged_transaction_count,
       c.id AS community_id, c.account_count AS community_account_count,
       c.percent_flagged_transactions AS community_percent_flagged_transactions,
       COLLECT {
         MATCH (c)<-[:BELONGS_TO_ACCOUNT_COMMUNITY]-(n:Account) WHERE n <> a
         WITH n, COUNT { (n)<-[:FROM_ACCOUNT|TO_ACCOUNT]-(:Transaction {status: 'flagged'}) } AS flagged
         WHERE flagged > 0
         ORDER BY flagged DESC, n.id LIMIT $limit
         RETURN {account_id: n.id, account_number: n.account_number, flagged_transaction_count: flagged}
       } AS community_accounts_with_most_flagged_transactions`;

export const FRAUD_GRAPH = `
MATCH (a:Account {id: $account_id})
OPTIONAL MATCH (a)<-[r1:FROM_ACCOUNT|TO_ACCOUNT]-(t:Transaction {status: 'flagged'})
OPTIONAL MATCH (a)-[r2:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]-(o:Account)
OPTIONAL MATCH (owner)-[r3:OWNS]->(a)
RETURN a, collect(DISTINCT t)[0..15] AS txns, collect(DISTINCT r1)[0..15] AS r1s,
       collect(DISTINCT o) AS others, collect(DISTINCT r2) AS r2s, collect(DISTINCT owner) AS owners, collect(DISTINCT r3) AS r3s`;

export const SHARED_TRANSACTION_VOLUME = `
MATCH (a:Account {id: $account_id})-[s:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]->(o:Account)
RETURN o.id AS id, o.account_number AS account_number, o.account_type AS account_type, o.status AS status,
       COLLECT { MATCH (o)<-[:OWNS|OWNS_ACCOUNT]-(owner) RETURN owner.name ORDER BY owner.name } AS owners,
       s.weighted_jaccard_similarity AS percentage_of_shared_transactions
ORDER BY percentage_of_shared_transactions DESC, id`;

// ---------- hybrid precedent retrieval (semantic + lexical + structural) ----------

// Native Relate SEARCH clauses (exact top-k: Relate scans the whole index, no approximate recall
// loss). The three ranked lists explain *why* each precedent matched; the fusion itself runs in the
// engine with COMBINE ... USING WRRF (needs `relate serve --preview hybrid-search`, see bin/rq).
export const PRECEDENTS_SEMANTIC = `
MATCH (d:Decision)
SEARCH d IN (VECTOR INDEX decision_reasoning_idx FOR $embedding LIMIT $k) SCORE AS score
WITH d, score WHERE $category IS NULL OR d.category = $category
RETURN d.id AS id, elementId(d) AS eid, score,
       (d.fast_rp_embedding IS NOT NULL AND any(x IN d.fast_rp_embedding WHERE x <> 0.0)) AS has_structure
ORDER BY score DESC, id`;

export const PRECEDENTS_LEXICAL = `
MATCH (d:Decision)
SEARCH d IN (FULLTEXT INDEX decision_text_ft FOR $text LIMIT $k) SCORE AS score
WITH d, score WHERE $category IS NULL OR d.category = $category
RETURN d.id AS id, elementId(d) AS eid, score
ORDER BY score DESC, id`;

/** Structural neighbours of an anchor decision in FastRP space. Zero vectors (isolated decisions) have no direction. */
export const PRECEDENTS_STRUCTURAL = `
MATCH (a:Decision {id: $anchor})
WHERE a.fast_rp_embedding IS NOT NULL AND any(x IN a.fast_rp_embedding WHERE x <> 0.0)
MATCH (d:Decision)
SEARCH d IN (VECTOR INDEX decision_fastrp_idx FOR a.fast_rp_embedding LIMIT $k) SCORE AS score
WITH d, score WHERE $category IS NULL OR d.category = $category
RETURN d.id AS id, elementId(d) AS eid, score
ORDER BY score DESC, id`;

/** In-engine hybrid retrieval: semantic + lexical + structural lists fused by Relate (WRRF). */
export const PRECEDENTS_HYBRID = `
MATCH (a:Decision {id: $anchor})
MATCH (d:Decision)
SEARCH d IN (COMBINE (
  VECTOR INDEX decision_reasoning_idx FOR $embedding LIMIT $k,
  FULLTEXT INDEX decision_text_ft FOR $text LIMIT $k,
  VECTOR INDEX decision_fastrp_idx FOR a.fast_rp_embedding LIMIT $k
) USING WRRF LIMIT $pool) SCORE AS fused
WITH d, fused WHERE $category IS NULL OR d.category = $category
RETURN d.id AS id, elementId(d) AS eid, fused
ORDER BY fused DESC, id
LIMIT $limit`;

/** The same without a structural anchor (no semantic hit had a FastRP vector). */
export const PRECEDENTS_HYBRID_TEXT = `
MATCH (d:Decision)
SEARCH d IN (COMBINE (
  VECTOR INDEX decision_reasoning_idx FOR $embedding LIMIT $k,
  FULLTEXT INDEX decision_text_ft FOR $text LIMIT $k
) USING WRRF LIMIT $pool) SCORE AS fused
WITH d, fused WHERE $category IS NULL OR d.category = $category
RETURN d.id AS id, elementId(d) AS eid, fused
ORDER BY fused DESC, id
LIMIT $limit`;

export const DECISIONS_BY_ID = `
UNWIND $ids AS id
MATCH (d:Decision {id: id})
OPTIONAL MATCH (d)-[:ABOUT]->(e)
WITH d, e ORDER BY labels(e)[0], e.id
WITH d, collect(DISTINCT coalesce(e.name, e.account_number))[0..3] AS about
RETURN d {.id, .decision_type, .category, .status, .decision_timestamp, .reasoning_summary, .confidence_score,
          .risk_factors, .community_id, about: about,
          has_structure: d.fast_rp_embedding IS NOT NULL AND any(x IN d.fast_rp_embedding WHERE x <> 0.0)} AS decision`;

// ---------- policies ----------

// Every Policy property except description_embedding (1,536 floats per policy).
const POLICY = "p {.id, .name, .category, .description, .threshold_rules, .version, .effective_date, .created_at}";

export const POLICIES = `
MATCH (p:Policy)
WHERE $category IS NULL OR p.category = $category
RETURN ${POLICY} AS policy
ORDER BY p.name`;

export const POLICIES_SEMANTIC = `
CALL db.index.vector.queryNodes('policy_description_idx', $k, $embedding) YIELD node AS p, score
RETURN ${POLICY} AS policy, score
ORDER BY score DESC, policy.name`;

export const POLICIES_FULLTEXT = `
CALL db.index.fulltext.queryNodes('policy_text_ft', $text) YIELD node AS p, score
RETURN ${POLICY} AS policy, score
ORDER BY score DESC, policy.name
LIMIT $k`;

// ---------- provenance and schema ----------

export const GRAPH_BUILD = `
MATCH (b:GraphBuild)
RETURN b.gds_run_at AS gds_run_at, b.gds_version AS gds_version, b.neo4j_version AS neo4j_version,
       b.settings_json AS settings_json, b.results_json AS results_json`;

/** The stored Neo4j Ontology Graph Spec document (finalize stores it with db.ontology.set). */
export const ONTOLOGY_GET = `CALL db.ontology.get('json') YIELD ontology RETURN ontology`;

export const LABEL_COUNTS = `
MATCH (n) UNWIND labels(n) AS label
RETURN label, count(*) AS count ORDER BY label`;

export const REL_COUNTS = `
MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type`;

// ---------- writes (record_decision); writer server only ----------

export const ENSURE_SESSION = `
MERGE (s:AgentSession {id: $session_id})
ON CREATE SET s.started_at = datetime(), s.channel = $channel
RETURN s.id AS id`;

export const CREATE_DECISION = `
MATCH (s:AgentSession {id: $session_id})
CREATE (d:Decision {
  id: $id, decision_type: $decision_type, category: $category, status: 'completed',
  decision_timestamp: datetime(), created_at: datetime(),
  reasoning: $reasoning, reasoning_summary: $reasoning_summary,
  confidence_score: $confidence_score, risk_factors: $risk_factors,
  session_id: $session_id, source: 'agent', requires_escalation: $requires_escalation
})
CREATE (s)-[:PRODUCED]->(d)
CREATE (d)-[:MADE_BY]->(s)
WITH d
CALL (d) { WITH d WHERE $embedding IS NOT NULL SET d.reasoning_embedding = $embedding }
RETURN d.id AS id`;

export const LINK_SUBJECTS = `
MATCH (d:Decision {id: $id})
UNWIND $subject_ids AS sid
MATCH (e) WHERE (e:Person OR e:Account OR e:Transaction OR e:Organization) AND e.id = sid
MERGE (d)-[:ABOUT]->(e)
RETURN count(*) AS linked`;

export const LINK_CITED = `
MATCH (d:Decision {id: $id})
UNWIND $cited AS c
MATCH (p:Decision {id: c.id}) WHERE p <> d
MERGE (d)-[r:CITED]->(p)
SET r.score = c.score, r.method = c.method
MERGE (p)-[:PRECEDENT_FOR]->(d)
RETURN count(*) AS linked`;

export const LINK_POLICIES = `
MATCH (d:Decision {id: $id})
UNWIND $policy_ids AS pid
MATCH (p:Policy) WHERE p.id = pid OR p.name = pid
MERGE (d)-[:APPLIED_POLICY]->(p)
RETURN count(*) AS linked`;

export const RECORD_TOOL_CALLS = `
MATCH (d:Decision {id: $id})
UNWIND $calls AS c
MERGE (t:ToolCall {id: c.id})
ON CREATE SET t.name = c.name, t.input_hash = c.input_hash, t.at = datetime(c.at), t.session_id = $session_id
MERGE (d)-[:INFORMED_BY]->(t)
RETURN count(*) AS linked`;

/** Embeddings of the new decision's neighbours in the GDS decision projection (shared entities, citations). */
export const STRUCTURAL_NEIGHBOURS = `
MATCH (d:Decision {id: $id})
CALL (d) {
  MATCH (d)-[:ABOUT]->()(()-[:OWNS|OWNS_ACCOUNT]->()<-[:OWNS|OWNS_ACCOUNT]-()){0,1}()<-[:ABOUT]-(n:Decision)
  WHERE n <> d
  RETURN n
  UNION
  MATCH (d)-[:CITED|INFLUENCED|CAUSED|PRECEDENT_FOR]-(n:Decision)
  RETURN n
}
WITH n WHERE n.fast_rp_embedding IS NOT NULL AND any(x IN n.fast_rp_embedding WHERE x <> 0.0)
RETURN n.id AS id, n.fast_rp_embedding AS embedding, coalesce(n.approximate, false) AS approximate
ORDER BY id`;

export const NEAREST_BY_STRUCTURE = `
CALL db.index.vector.queryNodes('decision_fastrp_idx', $k, $embedding) YIELD node AS n, score
WHERE n.id <> $id AND n.community_id IS NOT NULL
RETURN n.id AS id, n.community_id AS community_id, score
ORDER BY score DESC, id`;

export const APPLY_STRUCTURE = `
MATCH (d:Decision {id: $id})
SET d.fast_rp_embedding = $embedding, d.community_id = $community_id, d.approximate = true
WITH d
OPTIONAL MATCH (c:DecisionCommunity {id: $community_id})
CALL (d, c) { WITH d, c WHERE c IS NOT NULL MERGE (d)-[:BELONGS_TO_DECISION_COMMUNITY {approximate: true}]->(c) }
WITH d
UNWIND $similar AS s
MATCH (o:Decision {id: s.id})
MERGE (d)-[r:HAS_SIMILAR_FACTORS]->(o)
SET r.fast_rp_cosine_similarity = s.score, r.approximate = true
RETURN count(*) AS similar_linked`;

export const DECISION_EVIDENCE = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[r]-(m)
RETURN d, collect(DISTINCT m)[0..40] AS neighbours, collect(DISTINCT r)[0..60] AS rels`;

// ---------- graph payloads for specific tools ----------

export const SIMILAR_GRAPH = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[s:HAS_SIMILAR_FACTORS]->(o:Decision)
WITH d, s, o ORDER BY s.fast_rp_cosine_similarity DESC LIMIT $limit
OPTIONAL MATCH (o)-[a:ABOUT]->(e)
RETURN d, collect(DISTINCT s) AS sims, collect(DISTINCT o) AS others, collect(DISTINCT a) AS abouts, collect(DISTINCT e) AS entities`;

export const PRECEDENT_GRAPH = `
UNWIND $ids AS id
MATCH (d:Decision {id: id})
OPTIONAL MATCH (d)-[a:ABOUT]->(e)
OPTIONAL MATCH (d)-[c:CAUSED|INFLUENCED|PRECEDENT_FOR]-(o:Decision) WHERE o.id IN $ids
RETURN collect(DISTINCT d) + collect(DISTINCT e) AS nodes, collect(DISTINCT a) + collect(DISTINCT c) AS relationships`;

export const COMMUNITY_GRAPH = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[r:BELONGS_TO_DECISION_COMMUNITY]->(c:DecisionCommunity)
OPTIONAL MATCH (c)<-[r2:BELONGS_TO_DECISION_COMMUNITY]-(n:Decision) WHERE n <> d
WITH d, r, c, n, r2 ORDER BY vector.similarity.cosine(n.fast_rp_embedding, d.fast_rp_embedding) DESC LIMIT 15
RETURN d, r, c, collect(n) AS members, collect(r2) AS memberRels`;

export const SHARED_GRAPH = `
MATCH (a:Account {id: $account_id})
OPTIONAL MATCH (a)-[s:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]-(o:Account)
OPTIONAL MATCH (o)<-[r:OWNS]-(owner)
RETURN a, collect(DISTINCT s) AS sims, collect(DISTINCT o) AS others, collect(DISTINCT r) AS owns, collect(DISTINCT owner) AS owners`;

export const RESOLVE_ACCOUNT = `
MATCH (a:Account) WHERE a.id = $ref OR a.account_number = $ref
RETURN a.id AS id, a.account_number AS account_number LIMIT 1`;

export const DECISION_EXISTS = `MATCH (d:Decision {id: $id}) RETURN d.id AS id`;

export const APPROXIMATE_DECISIONS = `
MATCH (d:Decision) WHERE d.approximate = true RETURN count(d) AS n`;

// ---------- write-back (Phase 6): read the decision's 1-hop subgraph from Relate ----------

export const PUSH_SUBGRAPH = `
MATCH (d:Decision {id: $id})
OPTIONAL MATCH (d)-[r]-(m) WHERE m.id IS NOT NULL
RETURN properties(d) AS decision,
       collect(DISTINCT {type: type(r), outgoing: startNode(r) = d, props: properties(r),
                         label: labels(m)[0], id: m.id, props_m: CASE WHEN m:AgentSession OR m:ToolCall THEN properties(m) ELSE null END}) AS rels`;

// Run against Neo4j (Query API v2), not Relate.
export const UPSTREAM_MERGE_DECISION = `
MERGE (d:Decision {id: $decision.id})
SET d += $decision, d.source = 'demo', d.reviewed = false, d.pushed_at = datetime()`;

export const UPSTREAM_MERGE_RELS = `
CYPHER 25
MATCH (d:Decision {id: $id})
UNWIND $rels AS rel
MERGE (m:$(rel.label) {id: rel.id})
ON CREATE SET m += coalesce(rel.props_m, {}), m.source = 'demo', m.reviewed = false
WITH d, m, rel
CALL (d, m, rel) {
  WITH d, m, rel WHERE rel.outgoing
  MERGE (d)-[x:$(rel.type)]->(m) SET x += rel.props
}
CALL (d, m, rel) {
  WITH d, m, rel WHERE NOT rel.outgoing
  MERGE (m)-[x:$(rel.type)]->(d) SET x += rel.props
}
RETURN count(*) AS merged`;

// ---------- live graph patterns (computed at query time, no precomputed analytics) ----------

/** Money cycles: chains of transactions that return to the starting account (GQL TRAIL: no
 * relationship is reused). Anchored on one account (milliseconds) or across the whole graph, with
 * each ring reported once (from its smallest account id). */
export const MONEY_CYCLES = `
MATCH p = TRAIL (a:Account)(()<-[:FROM_ACCOUNT]-(t:Transaction)-[:TO_ACCOUNT]->()){2,4}(a)
WHERE ($account_id IS NULL OR a.id = $account_id)
WITH a, p, t AS txs, [n IN nodes(p) WHERE n:Account] AS accts
WHERE ($account_id IS NOT NULL OR all(x IN accts WHERE a.id <= x.id))
  AND all(i IN range(1, size(accts) - 2) WHERE NOT accts[i] IN accts[i + 1..size(accts) - 1])
  AND size(txs) <= $max_hops
WITH p, txs, accts, size([x IN txs WHERE x.status = 'flagged']) AS flagged,
     size([x IN txs WHERE x.amount >= 9000 AND x.amount < 10000]) AS just_under_10k,
     reduce(s = 0.0, x IN txs | s + coalesce(x.amount, 0.0)) AS total
// Structuring (every leg just under the $10,000 reporting threshold) outranks size; random
// round trips are common in transaction data, so a ring needs a signal to matter.
WITH *, toFloat(just_under_10k) / size(txs) + 0.5 * flagged AS suspicion
ORDER BY suspicion DESC, total DESC
LIMIT $limit
RETURN [x IN accts | x.account_number][0..-1] AS ring,
       [x IN accts[0..-1] | {account: x.account_number, status: x.status,
         owners: COLLECT { MATCH (x)<-[:OWNS|OWNS_ACCOUNT]-(o) RETURN o.name }}] AS members,
       size(txs) AS hops, flagged, just_under_10k,
       round(suspicion, 2) AS suspicion, round(total, 2) AS total_amount,
       [x IN txs | {transaction_id: x.transaction_id, amount: x.amount, status: x.status, timestamp: x.timestamp}] AS transactions,
       [x IN accts WHERE x.status = 'frozen' | x.account_number] AS frozen_accounts,
       nodes(p) AS path_nodes, relationships(p) AS path_rels`;

/** Shortest connection from a customer, organization or account to frozen accounts, through
 * ownership and transactions (GQL ANY SHORTEST: one shortest path per frozen account). */
export const PATH_TO_FROZEN = `
MATCH (src) WHERE (src:Person OR src:Organization OR src:Account)
  AND (src.id = $ref OR src.name = $ref OR src.account_number = $ref)
WITH src LIMIT 1
MATCH p = ANY SHORTEST (src)-[:OWNS|OWNS_ACCOUNT|FROM_ACCOUNT|TO_ACCOUNT]-{1,10}(dst:Account {status: 'frozen'})
WHERE dst <> src AND ($target IS NULL OR dst.account_number = $target OR dst.id = $target)
WITH src, dst, p ORDER BY length(p), dst.account_number LIMIT $limit
RETURN coalesce(src.name, src.account_number) AS source, dst.account_number AS frozen_account,
       length(p) AS hops,
       [n IN nodes(p) | coalesce(n.name, n.account_number, n.transaction_id) + ' (' + labels(n)[0] + ')'] AS steps,
       [n IN nodes(p) | elementId(n)] AS element_ids,
       nodes(p) AS path_nodes, relationships(p) AS path_rels`;
