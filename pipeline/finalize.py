"""Finalize the pulled Relate store and publish it to the agent and the web app (build time only).

    uv run python finalize.py --store ../out/graph

1. Recreates the indexes `relate pull` skips (vector, fulltext) and adds constraints for the node
   types the agent writes (AgentSession, ToolCall).
2. Builds the graph's ontology as a Neo4j Ontology Graph Spec 1.1.0 document (nodes, relationships,
   property types, constraints, indexes, descriptions; counts and notes under `extensions.custom`),
   validates it against the spec's JSON Schema, and stores it in the snapshot with
   `CALL db.ontology.set()`, so the agent reads it with `CALL db.ontology.get()`. Also writes it as
   `ontology.json`. It grounds the agent's text-to-Cypher.
3. Writes `manifest.json`: counts, versions, GDS settings (incl. the FastRP config the agent's
   inductive embedding needs), data seed, and a checksum of the store.
4. Exports nodes/relationships as JSONL for the explorer, which loads them into Relate (WASM) in the
   browser: `apps/web/public/graph/` with nodes.jsonl, rels.jsonl, manifest.json and ontology.json.
   Embeddings are dropped except Decision.fast_rp_embedding (128-d, rounded), which powers
   in-browser structural similarity search.
5. Copies the store into `agent/sandbox/workspace/graph/` (the sandbox seed), WAL included.

`relate pull` output differs byte for byte between pulls of the same graph (random parquet file names,
relationship order), so finalize compares a logical `content_sha256` with the committed manifest. When the
graph is unchanged it keeps the committed store files and `built_at`, and every output stays
byte-identical (the nightly job opens no PR).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "agent" / "sandbox" / "workspace"
WEB_GRAPH = ROOT / "apps" / "web" / "public" / "graph"
# Explorer keeps these vectors (rounded); every other *_embedding property is dropped.
EXPLORER_VECTORS = {"Decision": {"fast_rp_embedding"}}
VECTOR_DECIMALS = 5

# Neo4j Ontology Graph Spec (https://neo4j.com/docs/ontology-graph-spec/). The 1.1.0 JSON Schema is
# vendored; Relate 1.5.0 accepts documents up to 1.1.0 (`ontology.supported.version`).
SPEC_URL = "https://neo4j.com/docs/ontology-graph-spec/1.1.0/schema.json"
SPEC_SCHEMA = json.loads((Path(__file__).resolve().parent / "ontology-graph-spec-1.1.0.schema.json").read_text())
SPEC_TYPES = set(SPEC_SCHEMA["$defs"]["Neo4jType"]["enum"])
ONTOLOGY_PREVIEW = "ontology"

INDEXES = """
CREATE VECTOR INDEX decision_reasoning_idx IF NOT EXISTS FOR (d:Decision) ON (d.reasoning_embedding)
  OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}};
CREATE VECTOR INDEX policy_description_idx IF NOT EXISTS FOR (p:Policy) ON (p.description_embedding)
  OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}};
CREATE VECTOR INDEX decision_fastrp_idx IF NOT EXISTS FOR (d:Decision) ON (d.fast_rp_embedding)
  OPTIONS {indexConfig: {`vector.dimensions`: 128, `vector.similarity_function`: 'cosine'}};
CREATE FULLTEXT INDEX decision_text_ft IF NOT EXISTS FOR (d:Decision) ON EACH [d.reasoning, d.reasoning_summary];
CREATE FULLTEXT INDEX policy_text_ft IF NOT EXISTS FOR (p:Policy) ON EACH [p.name, p.description];
CREATE FULLTEXT INDEX person_name_ft IF NOT EXISTS FOR (p:Person) ON EACH [p.name];
CREATE CONSTRAINT agent_session_id_unique IF NOT EXISTS FOR (s:AgentSession) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT tool_call_id_unique IF NOT EXISTS FOR (t:ToolCall) REQUIRE t.id IS UNIQUE
"""

# Human descriptions for the ontology. Anything not listed still appears with its inferred types.
LABEL_DOCS = {
    "Person": "A customer (individual). Owns accounts; subject of decisions.",
    "Account": "A bank or trading account. community_id = Leiden community over shared transactions; "
    "flagged_transaction_influence = personalised PageRank from flagged transactions (0-1).",
    "Transaction": "A money movement between accounts (FROM_ACCOUNT / TO_ACCOUNT). status may be 'flagged'.",
    "Organization": "A company: employer of persons, owner of business accounts.",
    "Employee": "Bank staff who make, approve or escalate decisions.",
    "Decision": "A recorded decision with its reasoning (decision trace). fast_rp_embedding = GDS FastRP structural "
    "embedding (128-d); reasoning_embedding = OpenAI text embedding (1536-d); community_id = Leiden community; "
    "pagerank = influence in the decision graph. approximate=true marks agent-made values not yet recomputed by GDS.",
    "Policy": "A business rule decisions apply (APPLIES_POLICY), with thresholds.",
    "Exception": "A granted exception to a policy.",
    "Escalation": "An escalation to a higher authority.",
    "DecisionContext": "Snapshot of facts at decision time (risk score, balances...).",
    "Precedent": "A decision explicitly cited as precedent.",
    "SupportTicket": "A customer support ticket.",
    "Alert": "A fraud or compliance alert.",
    "Community": "Legacy community node.",
    "AccountCommunity": "Leiden community of accounts that share transactions, with flag-rate statistics.",
    "DecisionCommunity": "Leiden community of decisions that share factors, with category mix and rejection rate.",
    "GraphBuild": "Provenance of the GDS run that produced the analytics (versions, settings, results).",
    "AgentSession": "An AI agent conversation that produced decisions in this sandbox.",
    "ToolCall": "A retrieval the agent made while forming a recorded decision.",
}
REL_DOCS = {
    "CAUSED": "Decision -> Decision: one decision directly caused another (causation_type, confidence).",
    "INFLUENCED": "Decision -> Decision: one decision influenced another (influence_type, weight).",
    "PRECEDENT_FOR": "Decision -> Decision: the earlier decision is a precedent for the later one.",
    "HAS_SIMILAR_FACTORS": "Decision -> Decision: GDS KNN over FastRP embeddings; structurally similar decisions.",
    "SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH": "Account -> Account: GDS Node Similarity over shared "
    "transaction counterparties.",
    "BELONGS_TO_ACCOUNT_COMMUNITY": "Account -> AccountCommunity (Leiden).",
    "BELONGS_TO_DECISION_COMMUNITY": "Decision -> DecisionCommunity (Leiden).",
    "ABOUT": "Decision -> Person/Account/Transaction/Organization it concerns.",
    "MADE_BY": "Decision -> Employee or AgentSession that made it.",
    "APPLIED_POLICY": "Decision -> Policy applied.",
    "PRODUCED": "AgentSession -> Decision recorded in the session.",
    "CITED": "Decision -> Decision the agent cited as evidence when it recorded the decision.",
    "INFORMED_BY": "Decision -> ToolCall whose results informed it.",
    "OWNS": "Person -> Account the customer owns.",
    "OWNS_ACCOUNT": "Organization -> Account the business owns.",
    "WORKS_FOR": "Person -> Organization that employs them (role, start_date).",
    "FROM_ACCOUNT": "Transaction -> Account the money left (the sender). Money flows "
    "(:Account)<-[:FROM_ACCOUNT]-(:Transaction)-[:TO_ACCOUNT]->(:Account).",
    "TO_ACCOUNT": "Transaction -> Account the money arrived in (the receiver).",
    "COUNTERPARTY": "Transaction -> Organization on the other side of the payment (merchant, broker, bank).",
    "TRIGGERED_BY": "Alert -> Transaction that triggered it.",
    "REGARDING": "Alert or SupportTicket -> Account it concerns.",
    "ASSIGNED_TO": "Alert or SupportTicket -> Employee handling it.",
    "RESOLVED_BY": "Alert or SupportTicket -> Decision that resolved it.",
    "SUBMITTED_BY": "SupportTicket -> Person (customer) who opened it.",
    "RELATED_TO": "SupportTicket -> Transaction it is about (for example a disputed payment).",
}
# Property descriptions, with units and ranges taken from the generator (generate_sample_data.py) and the data.
# Keys are (label or relationship type, property).
PROPERTY_DOCS = {
    ("Person", "name"): "Full name.",
    ("Person", "normalized_name"): "Lower-cased name, for case-insensitive lookup.",
    ("Person", "risk_score"): "Customer risk score, 0-1 (higher is riskier).",
    ("Person", "date_of_birth"): "Date of birth.",
    ("Person", "source_systems"): "Systems the customer record comes from (CRM, Support, ...).",
    ("Account", "account_number"): "Human-facing account number, ACC followed by 8 digits.",
    ("Account", "balance"): "Current balance in USD.",
    ("Account", "opened_date"): "Date the account was opened.",
    ("Account", "risk_tier"): "Risk tier assigned to the account.",
    ("Account", "status"): "Account status; 'frozen' accounts are blocked pending investigation.",
    ("Account", "community_id"): "Leiden community over shared transactions (see AccountCommunity).",
    ("Account", "flagged_transaction_influence"): "Personalised PageRank from flagged transactions, 0-1.",
    ("Transaction", "transaction_id"): "Human-facing transaction id, TXN followed by 10 digits.",
    ("Transaction", "amount"): "Amount in USD.",
    ("Transaction", "timestamp"): "When the transaction happened.",
    ("Transaction", "status"): "'flagged' transactions were marked suspicious by monitoring.",
    ("Transaction", "risk_score"): "Monitoring risk score, 0-1 (0.1 completed, 0.3 pending or reversed, 0.7 flagged).",
    ("Transaction", "type"): "Kind of money movement.",
    ("Transaction", "channel"): "Channel the transaction came through.",
    ("Organization", "name"): "Company name.",
    ("Organization", "sanctions_status"): "'watchlist' organizations need sanctions screening.",
    ("Organization", "risk_rating"): "Credit/risk rating, A (best) to D (worst).",
    ("Organization", "country"): "Country of registration.",
    ("Employee", "employee_id"): "Staff id, EMP followed by 5 digits.",
    ("Employee", "authorization_level"): "Approval authority, 1 (lowest) to 5 (highest).",
    ("Employee", "role"): "Job title.",
    ("Employee", "department"): "Department.",
    ("Decision", "decision_type"): "What the decision did.",
    ("Decision", "category"): "Business area of the decision.",
    ("Decision", "status"): "Outcome status of the decision.",
    ("Decision", "decision_timestamp"): "When the decision was made.",
    ("Decision", "reasoning"): "Full reasoning (the decision trace narrative).",
    ("Decision", "reasoning_summary"): "One-sentence summary of the reasoning.",
    ("Decision", "confidence_score"): "Decision maker's confidence, 0-1.",
    ("Decision", "risk_factors"): "Risk factors considered (for example high_amount, velocity_trigger).",
    ("Decision", "fast_rp_embedding"): "GDS FastRP structural embedding over the decision graph.",
    ("Decision", "reasoning_embedding"): "OpenAI text embedding of the reasoning.",
    ("Decision", "community_id"): "Leiden community over the decision graph (see DecisionCommunity).",
    ("Decision", "pagerank"): "PageRank influence in the decision graph, scaled to 0-1.",
    ("Decision", "approximate"): "true when the agent computed fast_rp_embedding/community_id inductively; "
    "the next GDS run recomputes them.",
    ("Decision", "source"): "'agent' for decisions recorded by the agent in this sandbox.",
    ("Decision", "session_id"): "AgentSession that recorded the decision (agent decisions only).",
    ("Policy", "name"): "Policy name.",
    ("Policy", "description"): "What the policy requires.",
    ("Policy", "threshold_rules"): "JSON string with the policy's thresholds, for example {\"threshold\": 10000} (USD).",
    ("Policy", "description_embedding"): "OpenAI text embedding of the policy description.",
    ("Alert", "alert_number"): "Human-facing alert id, ALT followed by 6 digits.",
    ("Alert", "risk_score"): "Alert risk score, 0-1.",
    ("Alert", "severity"): "Alert severity.",
    ("Alert", "status"): "Alert status.",
    ("Alert", "triggered_at"): "When the alert fired.",
    ("Alert", "resolved_at"): "When the alert was resolved; an ISO-8601 string on some alerts and a datetime on "
    "others, so compare with datetime(toString(a.resolved_at)).",
    ("SupportTicket", "ticket_number"): "Human-facing ticket id, TKT followed by 6 digits.",
    ("SupportTicket", "satisfaction_score"): "Customer satisfaction, 1 (worst) to 5 (best); only on closed tickets.",
    ("SupportTicket", "resolved_at"): "When the ticket was resolved, as an ISO-8601 string.",
    ("SupportTicket", "submitted_at"): "When the customer opened the ticket.",
    ("AccountCommunity", "percent_flagged_transactions"): "Share of the community's transactions that are flagged, 0-1.",
    ("AccountCommunity", "avg_account_balance"): "Mean account balance in USD.",
    ("AccountCommunity", "median_account_balance"): "Median account balance in USD.",
    ("DecisionCommunity", "rejection_rate"): "Share of the community's decisions that are rejections, 0-1.",
    ("DecisionCommunity", "decision_count"): "Decisions in the community.",
    ("GraphBuild", "settings_json"): "JSON string with the GDS settings used (see explain_graph_analytics).",
    ("GraphBuild", "results_json"): "JSON string with the GDS run's results.",
    ("AgentSession", "started_at"): "When the conversation started.",
    ("ToolCall", "name"): "Tool the agent called.",
    ("ToolCall", "input_hash"): "Hash of the tool input, to match repeated calls.",
    ("CAUSED", "causation_type"): "How the earlier decision caused the later one.",
    ("CAUSED", "confidence"): "Confidence in the causal link, 0-1.",
    ("INFLUENCED", "influence_type"): "How the earlier decision influenced the later one.",
    ("INFLUENCED", "weight"): "Strength of the influence, 0-1.",
    ("PRECEDENT_FOR", "similarity_score"): "Similarity between the two decisions, 0-1.",
    ("PRECEDENT_FOR", "outcome_relevance"): "How relevant the precedent's outcome is, 0-1.",
    ("HAS_SIMILAR_FACTORS", "fast_rp_cosine_similarity"): "Cosine similarity of the FastRP embeddings, 0-1.",
    ("SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH", "weighted_jaccard_similarity"): "GDS Node Similarity score, 0-1.",
    ("WORKS_FOR", "role"): "Role at the organization.",
    ("WORKS_FOR", "start_date"): "Employment start date.",
    ("CITED", "score"): "Reciprocal rank of the precedent in the retrieval that surfaced it (1 = top hit).",
    ("CITED", "method"): "Tool whose results surfaced the precedent (for example find_precedents).",
}
# Synonyms people use for each node type and relationship type (the spec's `aliases`). The Cypher tool maps
# them to the real name when a query uses one ("Customer" -> Person).
ALIASES = {
    "Person": ["customer", "client", "individual", "account holder"],
    "Organization": ["company", "business", "corporation", "counterparty", "merchant", "employer"],
    "Account": ["bank account", "trading account", "wallet"],
    "Transaction": ["payment", "transfer", "wire", "money movement"],
    "Employee": ["staff", "banker", "analyst", "officer", "reviewer"],
    "Decision": ["decision trace", "ruling", "outcome", "case decision"],
    "Policy": ["rule", "business rule", "regulation"],
    "Alert": ["fraud alert", "compliance alert", "flag", "warning"],
    "SupportTicket": ["ticket", "case", "support case", "complaint"],
    "DecisionCommunity": ["decision cluster"],
    "AccountCommunity": ["account cluster", "account ring"],
    "AgentSession": ["conversation", "chat session"],
    "ToolCall": ["retrieval", "tool use"],
    "OWNS": ["HAS_ACCOUNT"],
    "FROM_ACCOUNT": ["SENT_FROM", "SENDER", "DEBITED"],
    "TO_ACCOUNT": ["SENT_TO", "RECEIVER", "CREDITED"],
    "MADE_BY": ["DECIDED_BY", "APPROVED_BY"],
    "ABOUT": ["CONCERNS", "SUBJECT"],
    "APPLIED_POLICY": ["USES_POLICY", "UNDER_POLICY"],
    "WORKS_FOR": ["EMPLOYED_BY"],
}
# Value formats of the human-facing ids (the spec's `pattern`).
PATTERNS = {
    ("Account", "account_number"): r"^ACC\d{8}$",
    ("Transaction", "transaction_id"): r"^TXN\d{10}$",
    ("Employee", "employee_id"): r"^EMP\d{5}$",
    ("Alert", "alert_number"): r"^ALT\d{6}$",
    ("SupportTicket", "ticket_number"): r"^TKT\d{6}$",
}

# Shapes the agent writes at runtime (record_decision, agent/lib/queries.ts). They aren't in the
# snapshot, so the schema procedures can't see them; declare them so the ontology covers them.
AGENT_NODES = {
    "AgentSession": {"id": "STRING", "started_at": "ZONED DATETIME", "channel": "STRING"},
    "ToolCall": {"id": "STRING", "name": "STRING", "input_hash": "STRING", "at": "ZONED DATETIME",
                 "session_id": "STRING"},
}
AGENT_DECISION_PROPERTIES = {"source": "STRING", "session_id": "STRING", "approximate": "BOOLEAN"}
AGENT_RELATIONSHIPS = [
    ("AgentSession", "PRODUCED", "Decision", {}),
    ("Decision", "MADE_BY", "AgentSession", {}),
    ("Decision", "CITED", "Decision", {"score": "FLOAT", "method": "STRING"}),
    ("Decision", "INFORMED_BY", "ToolCall", {}),
]
# String properties with at most this many distinct values (over at least ENUM_MIN_ROWS nodes) get
# `one_of`, so text-to-Cypher uses real values ('frozen', 'flagged', ...).
ENUM_MAX_VALUES = 10
ENUM_MIN_ROWS = 20


def relate(store: Path, query: str, read_only: bool = False, params: dict | None = None,
           preview: str | None = None) -> list[dict]:
    cmd = ["relate", "query", query, "--database", str(store), "--mode", "jsonl", "--max-rows", "0"]
    if read_only:
        cmd.append("--read-only")
    if preview:
        cmd += ["--preview", preview]
    for k, v in (params or {}).items():
        cmd += ["--param", f"{k}={json.dumps(v)}"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"relate failed ({out.returncode}): {out.stderr.strip() or out.stdout.strip()}")
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
    for r in rows:
        if "error" in r:
            raise RuntimeError(r["error"])
    return [r for r in rows if "rowCap" not in r]


def store_checksum(store: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(store.rglob("*")):
        if p.is_file() and p.name != ".relate.writer":
            h.update(str(p.relative_to(store)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def content_fingerprint(store: Path) -> str:
    """A checksum of the graph's logical content, independent of element ids and file layout.

    `relate pull` names parquet files randomly and writes relationships in no fixed order, so two pulls
    of the same graph differ byte for byte. Nodes are hashed by labels and properties; relationships by
    type, properties and their endpoints' positions in the sorted node list.
    """
    nodes = relate(store, "MATCH (n) RETURN elementId(n) AS id, labels(n) AS l, properties(n) AS p", True)
    keyed = sorted((json.dumps([sorted(n["l"]), n["p"]], sort_keys=True), n["id"]) for n in nodes)
    pos = {eid: i for i, (_, eid) in enumerate(keyed)}
    rels = relate(store, "MATCH (a)-[r]->(b) RETURN type(r) AS t, elementId(a) AS a, elementId(b) AS b, "
                  "properties(r) AS p", True)
    h = hashlib.sha256()
    for k, _ in keyed:
        h.update(k.encode() + b"\n")
    for r in sorted(json.dumps([r["t"], pos[r["a"]], pos[r["b"]], r["p"]], sort_keys=True) for r in rels):
        h.update(r.encode() + b"\n")
    return h.hexdigest()


def spec_type(types: list[str]) -> str:
    """Relate's schema types ('STRING NOT NULL', 'LIST<FLOAT NOT NULL> NOT NULL') as a spec Neo4jType."""
    norm = {t.replace(" NOT NULL", "") for t in types}
    norm = {"LIST<ANY>" if t == "LIST<NOTHING>" else t for t in norm}  # empty lists
    if len(norm) > 1:
        norm.discard("LIST<ANY>")
    if norm == {"FLOAT", "INTEGER"}:
        return "FLOAT"
    if len(norm) == 1 and (t := norm.pop()) in SPEC_TYPES:
        return t
    return "ANY"  # mixed types, e.g. Alert.resolved_at holds strings and datetimes


def spec_id(*parts: str) -> str:
    return "-".join(re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", p).lower().replace("_", "-") for p in parts)


def build_ontology(store: Path, version: str) -> dict:
    """The graph's ontology as a Neo4j Ontology Graph Spec 1.1.0 document, validated against its schema."""
    node_props = relate(
        store,
        "CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName, propertyTypes "
        "RETURN nodeLabels, propertyName, propertyTypes",
        True,
    )
    rel_props = relate(
        store,
        "CALL db.schema.relTypeProperties() YIELD relType, propertyName, propertyTypes "
        "RETURN relType, propertyName, propertyTypes",
        True,
    )
    label_counts = {r["label"]: r["n"] for r in relate(
        store, "MATCH (n) UNWIND labels(n) AS l RETURN l AS label, count(*) AS n ORDER BY label", True)}
    patterns = relate(
        store,
        "MATCH (a)-[r]->(b) RETURN labels(a)[0] AS from, type(r) AS type, labels(b)[0] AS to, count(*) AS n "
        "ORDER BY type, from, to",
        True,
    )
    constraints = relate(store, "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties "
                         "RETURN name, type, entityType, labelsOrTypes, properties ORDER BY name", True)
    indexes = relate(store, "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options "
                     "RETURN name, type, entityType, labelsOrTypes, properties, options ORDER BY name", True)

    nodes: dict[str, dict] = {}

    def node(label: str) -> dict:
        n = nodes.setdefault(label, {"label": label, "description": LABEL_DOCS.get(label, ""), "properties": {}})
        if label in ALIASES:
            n["aliases"] = ALIASES[label]
        return n

    def prop(owner: dict, owner_label: str, name: str, ptype: str) -> None:
        entry: dict = {"type": ptype}
        if doc := PROPERTY_DOCS.get((owner_label, name)):
            entry["description"] = doc
        if pattern := PATTERNS.get((owner_label, name)):
            entry["pattern"] = pattern
        owner["properties"].setdefault(name, entry)

    for label in label_counts:
        node(label)
    for row in node_props:
        if row["propertyName"]:
            for label in row["nodeLabels"]:
                prop(node(label), label, row["propertyName"], spec_type(row["propertyTypes"]))
    for label, props in AGENT_NODES.items():
        for name, ptype in props.items():
            prop(node(label), label, name, ptype)
    for name, ptype in AGENT_DECISION_PROPERTIES.items():
        prop(node("Decision"), "Decision", name, ptype)

    # Vector dimensions and closed value sets, read from the data.
    for label, n in nodes.items():
        for name, p in n["properties"].items():
            if name.endswith("_embedding"):
                dims = relate(store, f"MATCH (x:`{label}`) WHERE x.`{name}` IS NOT NULL "
                              f"RETURN size(x.`{name}`) AS d LIMIT 1", True)
                if dims:
                    p["dimension"] = dims[0]["d"]
            elif p["type"] == "STRING" and label_counts.get(label, 0) >= ENUM_MIN_ROWS:
                values = relate(store, f"MATCH (x:`{label}`) WHERE x.`{name}` IS NOT NULL "
                                f"RETURN DISTINCT x.`{name}` AS v LIMIT {ENUM_MAX_VALUES + 1}", True)
                if 0 < len(values) <= ENUM_MAX_VALUES and label_counts[label] >= ENUM_MIN_ROWS * len(values) / 4:
                    p["one_of"] = sorted(str(v["v"]) for v in values)

    # Declared id formats must hold for every value, or the ontology would mislead text-to-Cypher.
    for (label, name), pattern in PATTERNS.items():
        bad = relate(store, f"MATCH (x:`{label}`) WHERE x.`{name}` IS NOT NULL AND NOT x.`{name}` =~ $p "
                     "RETURN count(*) AS n", True, params={"p": pattern})
        if bad and bad[0]["n"]:
            raise RuntimeError(f"{bad[0]['n']} {label}.{name} values don't match {pattern}")

    for c in constraints:
        if c["entityType"] != "NODE" or c["type"] != "NODE_PROPERTY_UNIQUENESS":
            continue
        for label in c["labelsOrTypes"]:
            n = node(label)
            for name in c["properties"]:
                n["properties"].setdefault(name, {"type": "STRING"})
            n.setdefault("constraints", {})[c["name"]] = {"type": "UNIQUE", "properties": c["properties"],
                                                          "name": c["name"]}
    backing = {c["name"] for c in constraints}
    for i in indexes:
        if i["type"] == "LOOKUP" or i["name"] in backing or i["entityType"] != "NODE":
            continue
        cfg = (i.get("options") or {}).get("indexConfig") or {}
        entry: dict = {"type": i["type"], "labels": i["labelsOrTypes"], "properties": i["properties"], "name": i["name"]}
        if i["type"] == "VECTOR":
            entry["options"] = {"type": "VECTOR", "vector.dimensions": cfg.get("vector.dimensions"),
                                "vector.similarity_function": cfg.get("vector.similarity_function", "cosine")}
        for label in i["labelsOrTypes"]:
            node(label).setdefault("extensions", {}).setdefault("indexes", {})[i["name"]] = entry

    for label, n in nodes.items():
        n["properties"] = dict(sorted(n["properties"].items()))
        n.setdefault("extensions", {})["custom"] = {"count": label_counts.get(label, 0)}
        if label in AGENT_NODES:
            n["extensions"]["custom"]["written_by"] = "agent (record_decision)"

    rel_types: dict[str, dict] = {}
    for row in rel_props:
        t = row["relType"].strip("[:]`")
        if row["propertyName"]:
            rel_types.setdefault(t, {})[row["propertyName"]] = spec_type(row["propertyTypes"])
    relationships: dict[str, dict] = {}

    def relationship(frm: str, rtype: str, to: str, count: int, props: dict, agent: bool = False) -> None:
        rid = spec_id(frm, rtype, to)
        if rid in relationships:
            return
        node(frm), node(to)
        entry: dict = {"type": rtype, "from": {"node": frm}, "to": {"node": to},
                       "description": REL_DOCS.get(rtype, "")}
        if aliases := ALIASES.get(rtype):
            entry["aliases"] = aliases
        if props:
            entry["properties"] = {}
            for k, v in sorted(props.items()):
                p: dict = {"type": v}
                if doc := PROPERTY_DOCS.get((rtype, k)):
                    p["description"] = doc
                if v == "STRING" and count:
                    values = relate(store, f"MATCH ()-[x:`{rtype}`]->() WHERE x.`{k}` IS NOT NULL "
                                    f"RETURN DISTINCT x.`{k}` AS v LIMIT {ENUM_MAX_VALUES + 1}", True)
                    if 0 < len(values) <= ENUM_MAX_VALUES:
                        p["one_of"] = sorted(str(x["v"]) for x in values)
                entry["properties"][k] = p
        entry["extensions"] = {"custom": {"count": count, **({"written_by": "agent (record_decision)"} if agent else {})}}
        relationships[rid] = entry

    for row in patterns:
        relationship(row["from"], row["type"], row["to"], row["n"], rel_types.get(row["type"], {}))
    for frm, rtype, to, props in AGENT_RELATIONSHIPS:
        relationship(frm, rtype, to, 0, props, agent=True)

    doc = {
        "schema": SPEC_URL,
        "version": version,
        "id": "context-graph",
        "name": "Context Graph",
        "description": "Financial-services decision graph: customers, accounts, transactions, and the decisions "
        "made about them with full reasoning, plus GDS analytics (FastRP, KNN, Leiden, PageRank, Node Similarity).",
        "nodes": dict(sorted(nodes.items())),
        "relationships": dict(sorted(relationships.items())),
        "extensions": {"custom": {
            "notes": [
                "Vector similarity scores are in [0,1] (1 = identical, 0.5 = orthogonal).",
                "Never return *_embedding properties; they are large and meaningless to read.",
                "Datetimes are ISO-8601 instants; compare with datetime('...').",
            ],
            "generated_by": "pipeline/finalize.py",
        }},
    }
    validate_ontology(doc)
    return doc


def validate_ontology(doc: dict) -> None:
    """JSON Schema validation plus the cross-references the schema can't check."""
    errors = sorted(Draft202012Validator(SPEC_SCHEMA).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise RuntimeError("ontology fails the Ontology Graph Spec schema: " +
                           "; ".join(f"{'/'.join(map(str, e.path))}: {e.message}" for e in errors[:5]))
    for rid, r in doc.get("relationships", {}).items():
        for end in ("from", "to"):
            if r[end]["node"] not in doc["nodes"]:
                raise RuntimeError(f"relationship {rid} {end} unknown node {r[end]['node']}")
    for nid, n in doc["nodes"].items():
        for cid, c in n.get("constraints", {}).items():
            missing = set(c["properties"]) - set(n["properties"])
            if missing:
                raise RuntimeError(f"constraint {nid}.{cid} names unknown properties {sorted(missing)}")


def store_ontology(store: Path, doc: dict) -> None:
    relate(store, "CALL db.ontology.set($o)", params={"o": json.dumps(doc)}, preview=ONTOLOGY_PREVIEW)
    stored = relate(store, "CALL db.ontology.get('json') YIELD ontology RETURN ontology", True, preview=ONTOLOGY_PREVIEW)
    if not stored or json.loads(stored[0]["ontology"])["version"] != doc["version"]:
        raise RuntimeError("db.ontology.get() did not return the ontology just stored")


def export_explorer(store: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    nodes = relate(
        store,
        "MATCH (n) RETURN elementId(n) AS id, labels(n) AS labels, "
        "properties(n) AS p ORDER BY id",
        True,
    )
    rels = relate(
        store,
        "MATCH (a)-[r]->(b) RETURN elementId(r) AS id, type(r) AS type, elementId(a) AS s, elementId(b) AS t, "
        "properties(r) AS p ORDER BY id",
        True,
    )
    with (out / "nodes.jsonl").open("w") as f:
        for n in nodes:
            keep = set().union(*(EXPLORER_VECTORS.get(label, set()) for label in n["labels"]))
            props = {}
            for k, v in n["p"].items():
                if k.endswith("_embedding"):
                    if k not in keep or not isinstance(v, list):
                        continue
                    v = [round(x, VECTOR_DECIMALS) for x in v]
                props[k] = v
            n["p"] = props
            f.write(json.dumps(n, separators=(",", ":")) + "\n")
    with (out / "rels.jsonl").open("w") as f:
        for r in rels:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    return {"nodes": len(nodes), "relationships": len(rels)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=ROOT / "out" / "graph")
    ap.add_argument("--workspace", type=Path, default=WORKSPACE)
    ap.add_argument("--web-graph", type=Path, default=WEB_GRAPH)
    ap.add_argument("--embed-mode", default=os.getenv("EMBED_MODE", "openai"))
    args = ap.parse_args()
    store: Path = args.store.resolve()

    relate(store, INDEXES)
    indexes = relate(store, "SHOW INDEXES YIELD name, type, state WHERE type IN ['VECTOR','FULLTEXT'] "
                     "RETURN name, type, state ORDER BY name", True)
    not_online = [i for i in indexes if i["state"] != "ONLINE"]
    if not_online:
        raise RuntimeError(f"indexes not online: {not_online}")

    graph_sha = content_fingerprint(store)
    ontology = build_ontology(store, version=graph_sha[:12])
    store_ontology(store, ontology)
    builds = relate(store, "MATCH (b:GraphBuild) RETURN properties(b) AS b", True)
    if len(builds) != 1:
        raise RuntimeError(f"expected one (:GraphBuild), found {len(builds)}")
    build = builds[0]["b"]
    rel_counts = relate(store, "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type", True)
    relate_version = subprocess.run(["relate", "--version"], capture_output=True, text=True).stdout.split("\n")[0]

    ws: Path = args.workspace
    dest = ws / "graph"
    # The ontology is part of the snapshot (stored in the store), so a change to it is a change.
    content_sha = hashlib.sha256((graph_sha + json.dumps(ontology, sort_keys=True)).encode()).hexdigest()
    previous = ws / "manifest.json"
    old = json.loads(previous.read_text()) if previous.exists() else {}
    # Same graph as the committed snapshot: keep its files (and built_at) so the rebuild changes nothing.
    unchanged = old.get("content_sha256") == content_sha and dest.exists() and old.get("store_sha256") == store_checksum(dest)
    if unchanged:
        store_sha, built_at = old["store_sha256"], old.get("built_at")
    else:
        store_sha, built_at = store_checksum(store), datetime.now(UTC).isoformat()

    manifest = {
        "built_at": built_at,
        "relate_version": relate_version.replace("Relate ", ""),
        "neo4j_version": build.get("neo4j_version"),
        "gds_version": build.get("gds_version"),
        "gds_run_at": build.get("gds_run_at"),
        "gds_settings": json.loads(build["settings_json"]),
        "gds_results": json.loads(build["results_json"]),
        "data_seed": int(os.getenv("DATA_SEED", "42")),
        "data_anchor_date": os.getenv("DATA_ANCHOR_DATE", "2026-11-01T00:00:00"),
        "embeddings": {"mode": args.embed_mode, "model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                       "dimensions": 1536},
        "label_counts": {k: v["extensions"]["custom"]["count"] for k, v in ontology["nodes"].items()
                         if v["extensions"]["custom"]["count"]},
        "ontology": {"spec": SPEC_URL, "version": ontology["version"]},
        "relationship_counts": {r["type"]: r["n"] for r in rel_counts},
        "indexes": indexes,
        "content_sha256": content_sha,
        "store_sha256": store_sha,
    }

    ws.mkdir(parents=True, exist_ok=True)
    if not unchanged:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(store, dest, ignore=shutil.ignore_patterns(".relate.writer"))
    # .relate.lock files are storage-role markers ("RELATE-LOCK-v1 root|wal"), not stale locks:
    # without them a read-only open fails and a writable open demands an offline migration.
    (ws / "ontology.json").write_text(json.dumps(ontology, indent=1) + "\n")
    (ws / "ontology.yaml").unlink(missing_ok=True)  # the pre-spec format
    (ws / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # The agent bundles the ontology and manifest (get_schema, explain_graph_analytics) instead of
    # reading files at runtime.
    gen = ROOT / "agent" / "lib" / "snapshot.generated.ts"
    gen.write_text(
        "// Generated by pipeline/finalize.py from the graph snapshot. Do not edit.\n"
        f"export const ONTOLOGY: Record<string, any> = {json.dumps(ontology, indent=1)};\n\n"
        f"export const MANIFEST: Record<string, any> = {json.dumps(manifest, indent=1)};\n"
    )

    web: Path = args.web_graph
    if web.exists():
        shutil.rmtree(web)
    explorer = export_explorer(dest, web)  # the published store, so element ids match the snapshot
    (web / "ontology.json").write_text(json.dumps(ontology, indent=1) + "\n")
    (web / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps({"store": str(dest), "unchanged": unchanged, "explorer": explorer, "indexes": [i["name"] for i in indexes],
                      "sha256": manifest["store_sha256"][:12]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
