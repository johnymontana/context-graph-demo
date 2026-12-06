"""Parity between the Neo4j build database and the Relate snapshot (plan §6.1 step 7).

1. Data parity: counts, value types, every node's properties and every relationship.
2. Query parity: every read statement in agent/lib/queries.ts runs against both databases with the
   same parameters and must return the same result (floats within 1e-6, datetimes as instants,
   unordered collections compared as multisets). Vector and fulltext searches are compared by
   top-k overlap, because Neo4j's HNSW is approximate and Lucene scores differ from Relate's.

Needs a running Neo4j that the pipeline just built (PIPELINE_NEO4J_*, defaults from docker-compose.yml),
the `relate` CLI and out/graph. Without them these tests skip, unless PARITY_REQUIRED=1 (set by
`make parity`), which turns a missing prerequisite into a failure.
"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

import pytest
from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship
from neo4j.graph import Path as NeoPath
from neo4j.time import Date as NeoDate
from neo4j.time import DateTime as NeoDateTime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parity_data import compare_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STORE = Path(os.getenv("RELATE_STORE", ROOT / "out" / "graph"))
QUERIES_TS = ROOT / "agent" / "lib" / "queries.ts"

# Statements that write, target Neo4j only, or need session state: not part of parity.
SKIP = {
    "ENSURE_SESSION", "CREATE_DECISION", "LINK_SUBJECTS", "LINK_CITED", "LINK_POLICIES", "RECORD_TOOL_CALLS",
    "APPLY_STRUCTURE", "UPSTREAM_MERGE_DECISION", "UPSTREAM_MERGE_RELS", "PUSH_SUBGRAPH",
    "ONTOLOGY_GET",  # db.ontology.* is Relate-only (needs the ontology preview)
}
# Relate-only syntax (SEARCH ... COMBINE ... USING WRRF): Neo4j can't run these, so they are only
# smoke-tested against Relate (test_relate_only_queries).
RELATE_ONLY = {"PRECEDENTS_HYBRID", "PRECEDENTS_HYBRID_TEXT"}
# ANY SHORTEST may return a different path among equally short ones: compare only these columns.
COLUMNS = {"PATH_TO_FROZEN": ("source", "frozen_account", "hops")}
# Approximate-index results: compare ids by overlap of the top k instead of exact equality.
OVERLAP = {
    "PRECEDENTS_SEMANTIC": 0.8, "PRECEDENTS_STRUCTURAL": 0.8, "NEAREST_BY_STRUCTURE": 0.8, "POLICIES_SEMANTIC": 0.6,
    "PRECEDENTS_LEXICAL": 0.3, "POLICIES_FULLTEXT": 0.5, "SEARCH_CUSTOMERS_FULLTEXT": 0.5,
}

FIXTURES = {
    "person": "MATCH (p:Person {name: 'Jessica Norris'}) RETURN p.id AS v",
    "decision": "MATCH ()-[:CAUSED|INFLUENCED]->(d:Decision)-[:CAUSED|INFLUENCED]->() WHERE (d)-[:HAS_SIMILAR_FACTORS]->() "
    "RETURN DISTINCT d.id AS v ORDER BY v LIMIT 1",
    "account": "MATCH (a:Account)<-[:FROM_ACCOUNT]-(:Transaction {status: 'flagged'}) "
    "WHERE (a)-[:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]->() RETURN a.id AS v ORDER BY a.id LIMIT 1",
    "account_number": "MATCH (a:Account)<-[:FROM_ACCOUNT]-(:Transaction {status: 'flagged'}) "
    "WHERE (a)-[:SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH]->() RETURN a.account_number AS v ORDER BY a.id LIMIT 1",
    "embedding": "MATCH (d:Decision) WHERE d.category = 'credit' RETURN d.reasoning_embedding AS v ORDER BY d.id LIMIT 1",
    "fastrp": "MATCH (d:Decision)-[:HAS_SIMILAR_FACTORS]->() RETURN d.fast_rp_embedding AS v ORDER BY d.id LIMIT 1",
    "policy_embedding": "MATCH (p:Policy) RETURN p.description_embedding AS v ORDER BY p.id LIMIT 1",
    # An account in one of the planted rings (generate_sample_data.inject_patterns): frozen and on a 3-cycle.
    "ring_account": "MATCH (a:Account {status: 'frozen'}) "
    "WHERE EXISTS { MATCH TRAIL (a)(()<-[:FROM_ACCOUNT]-(:Transaction)-[:TO_ACCOUNT]->()){3}(a) } "
    "RETURN a.id AS v ORDER BY a.id LIMIT 1",
}


def params_for(name: str, f: dict) -> dict:
    d = f["decision"]
    table = {
        "SEARCH_CUSTOMERS": {"query": "nor", "limit": 10},
        "SEARCH_CUSTOMERS_FULLTEXT": {"query": "Jesica~ Noris~", "limit": 5},
        "CUSTOMER_PROFILE": {"id": f["person"]},
        "CUSTOMER_DECISIONS": {"customer_id": f["person"], "decision_type": None, "limit": 20},
        "GRAPH_AROUND": {"id": f["person"], "depth": 2, "limit": 40},
        "EXPAND_NODE": {"id": f["person"], "limit": 50},
        "RELATIONSHIPS_BETWEEN": None,  # takes element ids, which differ between databases
        "SAMPLE_GRAPH": {"limit": 25},
        "DECISION_DETAIL": {"id": d},
        "CAUSES": {"id": d, "depth": 3},
        "EFFECTS": {"id": d, "depth": 3},
        "CAUSAL_GRAPH": {"id": d},
        "SIMILAR_DECISIONS": {"id": d, "limit": 10},
        "DECISION_COMMUNITY": {"id": d, "limit": 5},
        "FRAUD_PATTERNS": {"account_id": f["account"], "limit": 5},
        "FRAUD_GRAPH": {"account_id": f["account"]},
        "SHARED_TRANSACTION_VOLUME": {"account_id": f["account"]},
        "PRECEDENTS_SEMANTIC": {"k": 10, "embedding": f["embedding"], "category": None},
        "PRECEDENTS_LEXICAL": {"k": 10, "text": "credit escalation review", "category": None},
        "PRECEDENTS_STRUCTURAL": {"k": 10, "anchor": d, "category": None},
        "DECISIONS_BY_ID": {"ids": [d]},
        "POLICIES": {"category": None},
        "POLICIES_SEMANTIC": {"k": 3, "embedding": f["policy_embedding"]},
        "POLICIES_FULLTEXT": {"k": 3, "text": "trading limit"},
        "GRAPH_BUILD": {},
        "LABEL_COUNTS": {},
        "REL_COUNTS": {},
        "STRUCTURAL_NEIGHBOURS": {"id": d},
        "NEAREST_BY_STRUCTURE": {"k": 10, "embedding": f["fastrp"], "id": d},
        "DECISION_EVIDENCE": {"id": d},
        "DECISION_EXISTS": {"id": d},
        "SIMILAR_GRAPH": {"id": d, "limit": 5},
        "PRECEDENT_GRAPH": {"ids": [d]},
        "COMMUNITY_GRAPH": {"id": d},
        "SHARED_GRAPH": {"account_id": f["account"]},
        "RESOLVE_ACCOUNT": {"ref": f["account_number"]},
        "APPROXIMATE_DECISIONS": {},
        "MONEY_CYCLES": {"account_id": f["ring_account"], "max_hops": 4, "limit": 5},
        "PATH_TO_FROZEN": {"ref": "Jessica Norris", "target": None, "limit": 5},
        "PRECEDENTS_HYBRID": {"anchor": d, "embedding": f["embedding"], "text": "credit limit increase",
                              "k": 10, "pool": 20, "category": None, "limit": 5},
        "PRECEDENTS_HYBRID_TEXT": {"embedding": f["embedding"], "text": "credit limit increase",
                                   "k": 10, "pool": 20, "category": None, "limit": 5},
    }
    if name not in table:
        raise KeyError(f"no parity parameters for {name}: add it to params_for() or SKIP")
    return table[name]


def load_queries() -> dict[str, str]:
    script = f"import('{QUERIES_TS.as_posix()}').then(m => console.log(JSON.stringify(m)))"
    out = subprocess.run(["node", "--no-warnings", "-e", script], check=True, capture_output=True, text=True).stdout
    return {k: v for k, v in json.loads(out).items() if isinstance(v, str)}


# ---------- fixtures: Neo4j driver, Relate server ----------


def unavailable(reason: str) -> None:
    """Skip when a prerequisite is missing; fail instead under PARITY_REQUIRED=1 (make parity)."""
    if os.getenv("PARITY_REQUIRED", "").lower() in {"1", "true", "yes"}:
        pytest.fail(f"parity prerequisite missing: {reason}")
    pytest.skip(f"{reason} (set PARITY_REQUIRED=1 to fail instead)")


@pytest.fixture(scope="session")
def store() -> Path:
    """The pulled Relate store, checked before anything connects to Neo4j (which gets indexes added)."""
    if shutil.which("relate") is None:
        unavailable("the relate CLI is not on PATH")
    if not STORE.is_dir():
        unavailable(f"no Relate store at {STORE} (make export)")
    return STORE


@pytest.fixture(scope="session")
def neo(store):
    from pipeline_env import neo4j_bolt

    uri, auth, db = neo4j_bolt()
    driver = GraphDatabase.driver(uri, auth=auth, connection_timeout=5)
    try:
        driver.verify_connectivity()
    except Exception as e:
        driver.close()
        unavailable(f"Neo4j not reachable at {uri} ({type(e).__name__})")
    # The tool queries use the vector/fulltext indexes finalize creates in Relate; mirror them in Neo4j.
    for stmt in [
        "CREATE VECTOR INDEX decision_reasoning_idx IF NOT EXISTS FOR (d:Decision) ON (d.reasoning_embedding) "
        "OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}",
        "CREATE VECTOR INDEX policy_description_idx IF NOT EXISTS FOR (p:Policy) ON (p.description_embedding) "
        "OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}",
        "CREATE VECTOR INDEX decision_fastrp_idx IF NOT EXISTS FOR (d:Decision) ON (d.fast_rp_embedding) "
        "OPTIONS {indexConfig: {`vector.dimensions`: 128, `vector.similarity_function`: 'cosine'}}",
        "CREATE FULLTEXT INDEX decision_text_ft IF NOT EXISTS FOR (d:Decision) ON EACH [d.reasoning, d.reasoning_summary]",
        "CREATE FULLTEXT INDEX policy_text_ft IF NOT EXISTS FOR (p:Policy) ON EACH [p.name, p.description]",
        "CREATE FULLTEXT INDEX person_name_ft IF NOT EXISTS FOR (p:Person) ON EACH [p.name]",
    ]:
        driver.execute_query(stmt, database_=db)
    driver.execute_query("CALL db.awaitIndexes(120)", database_=db)
    yield driver, db
    driver.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def relate(store):
    port = free_port()
    proc = subprocess.Popen(
        ["relate", "serve", "--read-only", "--http", str(port), "--auth", "relate:parity", "--database", str(STORE)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "RELATE_PREVIEW": "hybrid-search"},  # PRECEDENTS_HYBRID* use SEARCH COMBINE
    )
    url = f"http://127.0.0.1:{port}/db/neo4j/query/v2"
    auth = "Basic " + base64.b64encode(b"relate:parity").decode()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)

    def run(statement: str, parameters: dict) -> list[dict]:
        req = urllib.request.Request(
            url, data=json.dumps({"statement": statement, "parameters": parameters}).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json", "Authorization": auth},
        )
        try:
            body = json.loads(urllib.request.urlopen(req, timeout=30).read())
        except urllib.error.HTTPError as e:
            body = json.loads(e.read() or b"{}")
        if body.get("errors"):
            raise RuntimeError(f"relate: {body['errors'][0]}")
        fields = body["data"]["fields"]
        return [dict(zip(fields, row)) for row in body["data"]["values"]]

    yield run
    proc.terminate()
    proc.wait(10)


@pytest.fixture(scope="session")
def fixtures(relate):
    out = {}
    for k, q in FIXTURES.items():
        rows = relate(q, {})
        assert rows, f"fixture {k} found nothing"
        out[k] = rows[0]["v"]
    return out


# ---------- canonical forms ----------


def is_api_node(v) -> bool:
    return isinstance(v, dict) and "elementId" in v and "labels" in v


def is_api_rel(v) -> bool:
    return isinstance(v, dict) and "elementId" in v and "startNodeElementId" in v


def parse_temporal(s: str):
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return ("date", s)
        if "T" in s and len(s) >= 19 and s[4] == "-":
            t = s.replace("Z", "+00:00")
            t = t[: t.index("[")] if "[" in t else t
            if "." in t:  # Python handles at most 6 fractional digits
                head, rest = t.split(".", 1)
                n = len(rest) - len(rest.lstrip("0123456789"))
                digits, tz = rest[:n], rest[n:]
                t = f"{head}.{digits[:6]}{tz}"
            return ("instant", round(datetime.fromisoformat(t).timestamp(), 3))
    except ValueError:
        pass
    return s


def canon(v):
    """Database-neutral form. Graph entities become (kind, labels/type, business id or props)."""
    if isinstance(v, Node):
        return ("node", tuple(sorted(v.labels)), canon(v.get("id")))
    if isinstance(v, Relationship):
        return ("rel", v.type, canon({k: x for k, x in dict(v).items() if not k.endswith("_embedding")}))
    if isinstance(v, NeoPath):
        return ("path", tuple(canon(n) for n in v.nodes), tuple(canon(r) for r in v.relationships))
    if is_api_node(v):
        return ("node", tuple(sorted(v["labels"])), canon(v["properties"].get("id")))
    if is_api_rel(v):
        return ("rel", v["type"], canon({k: x for k, x in v["properties"].items() if not k.endswith("_embedding")}))
    if isinstance(v, (NeoDateTime, datetime)):
        native = v.to_native() if isinstance(v, NeoDateTime) else v
        return ("instant", round(native.timestamp(), 3))
    if isinstance(v, (NeoDate, date)):
        return ("date", (v.to_native() if isinstance(v, NeoDate) else v).isoformat())
    if isinstance(v, str):
        return parse_temporal(v)
    if isinstance(v, float):
        return round(v, 6) if math.isfinite(v) else str(v)
    if isinstance(v, list):
        items = [canon(x) for x in v]
        # Collections of graph entities come from collect(): their order isn't defined.
        if items and all(isinstance(x, tuple) and x and x[0] in ("node", "rel", "path") for x in items):
            return ("multiset", tuple(sorted(items, key=repr)))
        return items
    if isinstance(v, dict):
        return {k: canon(x) for k, x in sorted(v.items()) if not k.endswith("_embedding")}
    return v


def relate_paths_as_neo(row):
    """Relate serialises a path as a list alternating node/relationship; canonicalise it like a Neo4j Path."""
    def walk(v):
        if isinstance(v, list) and len(v) >= 3 and is_api_node(v[0]) and len(v) % 2 == 1 and all(
            is_api_node(x) if i % 2 == 0 else is_api_rel(x) for i, x in enumerate(v)
        ):
            return ("path", tuple(canon(n) for n in v[0::2]), tuple(canon(r) for r in v[1::2]))
        if isinstance(v, dict) and not is_api_node(v) and not is_api_rel(v):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v
    return walk(row)


def floats_close(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, (int, float)) or isinstance(b, float) and isinstance(a, (int, float)):
        return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(floats_close(x, y) for x, y in zip(a, b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(floats_close(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(floats_close(a[k], b[k]) for k in a)
    return a == b


def ids_of(rows: list[dict]) -> list:
    out = []
    for r in rows:
        v = r.get("id") or r.get("policy", {}).get("id") or r.get("name")
        out.append(v)
    return out


# ---------- tests ----------


def test_data_parity(neo):
    driver, db = neo
    report, problems = compare_data(driver, db, str(STORE))
    assert not problems, f"{len(problems)} data mismatches, first: {problems[:5]}\n{json.dumps(report)}"
    assert report["nodes_compared"] > 3000


QUERIES = load_queries()


@pytest.mark.parametrize("name", sorted(n for n in QUERIES if n not in SKIP and n not in RELATE_ONLY))
def test_query_parity(name, neo, relate, fixtures):
    params = params_for(name, fixtures)
    if params is None:
        pytest.skip("parameters are database-specific (element ids)")
    driver, db = neo
    statement = QUERIES[name]
    neo_rows = [r.data() if False else dict(r) for r in driver.execute_query(statement, params, database_=db)[0]]
    rel_rows = relate(statement, params)
    assert len(neo_rows) > 0 or name in {"APPROXIMATE_DECISIONS"}, f"{name}: Neo4j returned no rows; fixture too weak"

    if name in OVERLAP:
        a, b = ids_of(neo_rows), ids_of(rel_rows)
        k = max(len(a), len(b))
        overlap = len(set(a) & set(b)) / k if k else 1.0
        assert overlap >= OVERLAP[name], f"{name}: top-k overlap {overlap:.2f} < {OVERLAP[name]}\nneo4j={a}\nrelate={b}"
        return

    if name in COLUMNS:
        neo_rows = [{k: r[k] for k in COLUMNS[name]} for r in neo_rows]
        rel_rows = [{k: r[k] for k in COLUMNS[name]} for r in rel_rows]
    ca = [canon(r) for r in neo_rows]
    cb = [canon(relate_paths_as_neo(r)) for r in rel_rows]
    ordered = "ORDER BY" in statement.split("RETURN")[-1] or len(ca) <= 1
    if not ordered:
        ca, cb = sorted(ca, key=repr), sorted(cb, key=repr)
    assert len(ca) == len(cb), f"{name}: {len(ca)} rows in Neo4j, {len(cb)} in Relate"
    for i, (x, y) in enumerate(zip(ca, cb)):
        assert floats_close(x, y), f"{name} row {i} differs:\nneo4j ={str(x)[:1500]}\nrelate={str(y)[:1500]}"


@pytest.mark.parametrize("name", sorted(RELATE_ONLY & set(QUERIES)))
def test_relate_only_queries(name, relate, fixtures):
    rows = relate(QUERIES[name], params_for(name, fixtures))
    assert rows, f"{name}: Relate returned no rows"
    fused = [r["fused"] for r in rows]
    assert fused == sorted(fused, reverse=True)


def test_every_query_is_covered():
    missing = [n for n in QUERIES if n not in SKIP and n not in OVERLAP]
    f = {k: "x" for k in FIXTURES}
    for n in missing:
        params_for(n, f)  # raises KeyError for a new query without parity parameters
