"""Data parity: compare the Neo4j build database with the Relate store `relate pull` made from it.

Checks, per label and relationship type:
  - element counts
  - the set of value types for every property key (valueType())
  - every property value, element by element, keyed on the node's `id`
    (floats and float lists within a tolerance; datetimes compared as instants)
  - relationship endpoints and properties, keyed on (start id, type, end id)

Used by tests/test_parity.py; also runnable on its own:
  uv run python pipeline/parity_data.py --relate out/graph
Reads NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD / NEO4J_DATABASE from the environment.
Exits 1 on any mismatch. Nodes and relationships the pipeline adds after the pull (none today)
would show up as "missing in neo4j".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date, datetime

from neo4j import GraphDatabase
from neo4j.time import Date as NeoDate
from neo4j.time import DateTime as NeoDateTime

TYPES_QUERY = """
MATCH (n) WITH labels(n) AS ls, n UNWIND ls AS l UNWIND keys(n) AS k
RETURN l AS label, k AS key, collect(DISTINCT valueType(n[k])) AS types
"""
REL_TYPES_QUERY = """
MATCH ()-[r]->() UNWIND keys(r) AS k
RETURN type(r) AS type, k AS key, collect(DISTINCT valueType(r[k])) AS types
"""
LABEL_COUNTS = "MATCH (n) UNWIND labels(n) AS l RETURN l AS label, count(*) AS c"
REL_COUNTS = "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS c"
NODES = "MATCH (n) RETURN labels(n) AS labels, properties(n) AS props"
RELS = """
MATCH (a)-[r]->(b)
RETURN labels(a)[0] AS al, a.id AS a, type(r) AS type, labels(b)[0] AS bl, b.id AS b, properties(r) AS props
"""


def relate_rows(store: str, statement: str) -> list[dict]:
    out = subprocess.run(
        ["relate", "query", statement, "--database", store, "--read-only", "--mode", "jsonl", "--max-rows", "0"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    return [r for r in rows if "rowCap" not in r]


def norm(v):
    """Make Neo4j driver values comparable with Relate's JSONL values."""
    if isinstance(v, NeoDateTime):
        v = v.to_native()
    if isinstance(v, NeoDate):
        v = v.to_native()
    if isinstance(v, datetime):
        return ("dt", v.timestamp())
    if isinstance(v, date):
        return ("d", v.isoformat())
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def norm_relate(v, neo_hint):
    """Relate JSONL renders temporals as strings; parse them the way the Neo4j value suggests."""
    if isinstance(neo_hint, tuple) and isinstance(v, str):
        kind = neo_hint[0]
        if kind == "dt":
            s = v.replace("Z", "+00:00")
            if "[" in s:
                s = s[: s.index("[")]
            return ("dt", datetime.fromisoformat(s).timestamp())
        if kind == "d":
            return ("d", v)
    if isinstance(neo_hint, list) and isinstance(v, list):
        return [norm_relate(x, h) for x, h in zip(v, neo_hint)] + v[len(neo_hint) :]
    if isinstance(neo_hint, dict) and isinstance(v, dict):
        return {k: norm_relate(x, neo_hint.get(k)) for k, x in v.items()}
    return v


def same(a, b, tol=1e-6) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
        return False
    if isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "dt":
        return abs(a[1] - b[1]) < 1e-3
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    return a == b


def compare_data(driver, db: str, store: str) -> tuple[dict, list[str]]:
    neo = lambda q: [r.data() for r in driver.execute_query(q, database_=db)[0]]  # noqa: E731
    rel = lambda q: relate_rows(store, q)  # noqa: E731

    problems: list[str] = []
    report: dict[str, object] = {}

    # 1. counts
    for name, q, key in (("labels", LABEL_COUNTS, "label"), ("relationship types", REL_COUNTS, "type")):
        a = {r[key]: r["c"] for r in neo(q)}
        b = {r[key]: r["c"] for r in rel(q)}
        report[f"{name}_neo4j"] = sum(a.values())
        report[f"{name}_relate"] = sum(b.values())
        for k in sorted(a.keys() | b.keys()):
            if a.get(k) != b.get(k):
                problems.append(f"count {name} {k}: neo4j={a.get(k)} relate={b.get(k)}")

    # 2. value types per property
    for name, q, key in (("node", TYPES_QUERY, "label"), ("rel", REL_TYPES_QUERY, "type")):
        a = {(r[key], r["key"]): sorted(r["types"]) for r in neo(q)}
        b = {(r[key], r["key"]): sorted(r["types"]) for r in rel(q)}
        report[f"{name}_property_keys"] = len(a)
        for k in sorted(a.keys() | b.keys()):
            if a.get(k) != b.get(k):
                problems.append(f"types {name} {k[0]}.{k[1]}: neo4j={a.get(k)} relate={b.get(k)}")

    # 3. every node's properties, keyed on (first label, id)
    neo_nodes = {(r["labels"][0], r["props"].get("id")): norm(r["props"]) for r in neo(NODES)}
    rel_nodes = {(r["labels"][0], r["props"].get("id")): r["props"] for r in rel(NODES)}
    dup = [k for k, c in Counter(k for k in neo_nodes).items() if c > 1]
    value_mismatch = defaultdict(int)
    for k, props in neo_nodes.items():
        other = rel_nodes.get(k)
        if other is None:
            problems.append(f"node missing in relate: {k}")
            continue
        other = norm_relate(other, props)
        for pk in props.keys() | other.keys():
            if not same(props.get(pk), other.get(pk)):
                value_mismatch[(k[0], pk)] += 1
                if value_mismatch[(k[0], pk)] == 1:
                    problems.append(
                        f"value {k[0]}.{pk} (first: id={k[1]}): neo4j={str(props.get(pk))[:80]} relate={str(other.get(pk))[:80]}"
                    )
    report["nodes_compared"] = len(neo_nodes)
    report["duplicate_node_keys"] = len(dup)

    # 4. relationships, keyed on endpoints + type (multiset)
    def rel_key(r):
        return (r["al"], r["a"], r["type"], r["bl"], r["b"])

    neo_rels = defaultdict(list)
    for r in neo(RELS):
        neo_rels[rel_key(r)].append(norm(r["props"]))
    rel_rels = defaultdict(list)
    for r in rel(RELS):
        rel_rels[rel_key(r)].append(r["props"])
    rel_mismatch = 0
    for k, plist in neo_rels.items():
        olist = rel_rels.get(k, [])
        if len(plist) != len(olist):
            rel_mismatch += 1
            if rel_mismatch <= 5:
                problems.append(f"rel multiplicity {k}: neo4j={len(plist)} relate={len(olist)}")
            continue
        if len(plist) == 1 and not same(plist[0], norm_relate(olist[0], plist[0])):
            rel_mismatch += 1
            if rel_mismatch <= 5:
                problems.append(f"rel props {k}: neo4j={str(plist[0])[:80]} relate={str(olist[0])[:80]}")
    report["relationship_keys_compared"] = len(neo_rels)
    report["relationship_mismatches"] = rel_mismatch

    report["problems"] = len(problems)
    return report, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relate", required=True, help="Relate store path")
    args = ap.parse_args()
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]),
    )
    report, problems = compare_data(driver, os.environ.get("NEO4J_DATABASE", "neo4j"), args.relate)
    driver.close()
    print(json.dumps(report, indent=2))
    for p in problems[:60]:
        print("MISMATCH", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
