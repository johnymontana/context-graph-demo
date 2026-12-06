"""Finalize the pulled Relate store and publish it to the agent and the web app (build time only).

    uv run python finalize.py --store ../out/graph

1. Recreates the indexes `relate pull` skips (vector, fulltext) and adds constraints for the node
   types the agent writes (AgentSession, ToolCall).
2. Writes `ontology.yaml`: labels, relationship types, property types, patterns, counts and
   descriptions, used to ground the agent's text-to-Cypher.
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
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "agent" / "sandbox" / "workspace"
WEB_GRAPH = ROOT / "apps" / "web" / "public" / "graph"
# Explorer keeps these vectors (rounded); every other *_embedding property is dropped.
EXPLORER_VECTORS = {"Decision": {"fast_rp_embedding"}}
VECTOR_DECIMALS = 5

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
    "CAUSED": "Decision -> Decision: one decision directly caused another.",
    "INFLUENCED": "Decision -> Decision: one decision influenced another.",
    "PRECEDENT_FOR": "Decision -> Decision: cited as precedent.",
    "HAS_SIMILAR_FACTORS": "Decision -> Decision: GDS KNN over FastRP; fast_rp_cosine_similarity in [0,1].",
    "SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH": "Account -> Account: GDS Node Similarity; "
    "weighted_jaccard_similarity in [0,1].",
    "BELONGS_TO_ACCOUNT_COMMUNITY": "Account -> AccountCommunity (Leiden).",
    "BELONGS_TO_DECISION_COMMUNITY": "Decision -> DecisionCommunity (Leiden).",
    "ABOUT": "Decision -> Person/Account/Transaction/Organization it concerns.",
    "MADE_BY": "Decision -> Employee or AgentSession that made it.",
    "APPLIED_POLICY": "Decision -> Policy applied.",
    "PRODUCED": "AgentSession -> Decision recorded in the session.",
    "CITED": "Decision -> Decision the agent cited as evidence {score, method}.",
    "INFORMED_BY": "Decision -> ToolCall whose results informed it.",
}


def relate(store: Path, query: str, read_only: bool = False) -> list[dict]:
    cmd = ["relate", "query", query, "--database", str(store), "--mode", "jsonl", "--max-rows", "0"]
    if read_only:
        cmd.append("--read-only")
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


def build_ontology(store: Path) -> dict:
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
    label_counts = relate(store, "MATCH (n) UNWIND labels(n) AS l RETURN l AS label, count(*) AS n", True)
    patterns = relate(
        store,
        "MATCH (a)-[r]->(b) RETURN labels(a)[0] AS from, type(r) AS type, labels(b)[0] AS to, count(*) AS n "
        "ORDER BY type, from, to",
        True,
    )
    labels: dict[str, dict] = {}
    for row in label_counts:
        labels[row["label"]] = {"description": LABEL_DOCS.get(row["label"], ""), "count": row["n"], "properties": {}}
    for row in node_props:
        if not row["propertyName"]:
            continue
        for label in row["nodeLabels"]:
            labels.setdefault(label, {"description": LABEL_DOCS.get(label, ""), "count": 0, "properties": {}})
            labels[label]["properties"][row["propertyName"]] = " | ".join(row["propertyTypes"])
    rels: dict[str, dict] = {}
    for row in patterns:
        r = rels.setdefault(row["type"], {"description": REL_DOCS.get(row["type"], ""), "count": 0,
                                          "patterns": [], "properties": {}})
        r["count"] += row["n"]
        r["patterns"].append(f"(:{row['from']})-[:{row['type']}]->(:{row['to']})")
    for row in rel_props:
        t = row["relType"].strip("[:]`")
        if row["propertyName"] and t in rels:
            rels[t]["properties"][row["propertyName"]] = " | ".join(row["propertyTypes"])
    for lab in labels.values():
        lab["properties"] = {k: v for k, v in sorted(lab["properties"].items())}
    return {
        "name": "context-graph",
        "description": "Financial-services decision graph: customers, accounts, transactions, and the decisions "
        "made about them with full reasoning, plus GDS analytics (FastRP, KNN, Leiden, PageRank, Node Similarity).",
        "notes": [
            "Vector similarity scores are in [0,1] (1 = identical, 0.5 = orthogonal).",
            "Never return *_embedding properties; they are large and meaningless to read.",
            "Datetimes are ISO-8601 instants; compare with datetime('...').",
        ],
        "labels": dict(sorted(labels.items())),
        "relationships": dict(sorted(rels.items())),
    }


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

    ontology = build_ontology(store)
    builds = relate(store, "MATCH (b:GraphBuild) RETURN properties(b) AS b", True)
    if len(builds) != 1:
        raise RuntimeError(f"expected one (:GraphBuild), found {len(builds)}")
    build = builds[0]["b"]
    rel_counts = relate(store, "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type", True)
    relate_version = subprocess.run(["relate", "--version"], capture_output=True, text=True).stdout.split("\n")[0]

    ws: Path = args.workspace
    dest = ws / "graph"
    content_sha = content_fingerprint(store)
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
        "label_counts": {k: v["count"] for k, v in ontology["labels"].items()},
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
    (ws / "ontology.yaml").write_text(yaml.safe_dump(ontology, sort_keys=False, width=120))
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
