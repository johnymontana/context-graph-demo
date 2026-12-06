"""The committed ontology is a valid Neo4j Ontology Graph Spec document (no Neo4j or relate needed)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import finalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / "agent" / "sandbox" / "workspace"
WEB = ROOT / "apps" / "web" / "public" / "graph"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_committed_ontology_is_valid_spec():
    doc = load(WORKSPACE / "ontology.json")
    assert doc["schema"] == finalize.SPEC_URL
    finalize.validate_ontology(doc)


def test_copies_agree():
    doc = load(WORKSPACE / "ontology.json")
    assert load(WEB / "ontology.json") == doc
    generated = (ROOT / "agent" / "lib" / "snapshot.generated.ts").read_text()
    body = re.search(r"export const ONTOLOGY: Record<string, any> = (\{.*?\n\});", generated, re.S)
    assert body and json.loads(body.group(1)) == doc
    assert load(WORKSPACE / "manifest.json")["ontology"] == {"spec": finalize.SPEC_URL, "version": doc["version"]}


def test_covers_the_graph_and_the_agents_writes():
    doc = load(WORKSPACE / "ontology.json")
    manifest = load(WORKSPACE / "manifest.json")
    assert set(manifest["label_counts"]) <= set(doc["nodes"])
    rel_types = {r["type"] for r in doc["relationships"].values()}
    assert set(manifest["relationship_counts"]) <= rel_types
    for label in finalize.AGENT_NODES:
        assert label in doc["nodes"]
    for frm, rtype, to, _ in finalize.AGENT_RELATIONSHIPS:
        assert any(r["type"] == rtype and r["from"]["node"] == frm and r["to"]["node"] == to
                   for r in doc["relationships"].values())


def test_is_descriptive():
    """Text-to-Cypher leans on the descriptive layer: keep it complete."""
    doc = load(WORKSPACE / "ontology.json")
    for label, node in doc["nodes"].items():
        assert node.get("description"), label
    for rid, rel in doc["relationships"].items():
        assert rel.get("description"), rid
        for prop, spec in rel.get("properties", {}).items():
            assert spec.get("description"), f"{rid}.{prop}"
    for label in ("Person", "Organization", "Account", "Transaction", "Employee", "Decision", "Alert", "SupportTicket"):
        assert doc["nodes"][label].get("aliases"), label
    # Numeric business fields say their unit or range.
    for label, prop in [("Account", "balance"), ("Transaction", "amount"), ("Decision", "confidence_score"),
                        ("Alert", "risk_score"), ("Employee", "authorization_level")]:
        assert re.search(r"USD|0-1|1 \(lowest\)", doc["nodes"][label]["properties"][prop].get("description", "")), prop
    for (label, prop), pattern in finalize.PATTERNS.items():
        assert doc["nodes"][label]["properties"][prop]["pattern"] == pattern


def test_aliases_are_unambiguous():
    """An alias must point at one node type (or one relationship type), and never shadow a real name."""
    doc = load(WORKSPACE / "ontology.json")
    norm = lambda s: re.sub(r"[\s_`-]+", "", s.lower())  # noqa: E731
    for kind, real in (("nodes", {norm(k) for k in doc["nodes"]}),
                       ("relationships", {norm(r["type"]) for r in doc["relationships"].values()})):
        owners: dict[str, set[str]] = {}
        for key, entry in doc[kind].items():
            name = entry.get("type", key)
            for alias in entry.get("aliases", []):
                owners.setdefault(norm(alias), set()).add(name)
        for alias, names in owners.items():
            assert len(names) == 1, (alias, names)
            assert alias not in real, alias


def test_validation_rejects_bad_documents():
    doc = load(WORKSPACE / "ontology.json")
    bad = json.loads(json.dumps(doc))
    bad["nodes"]["Decision"]["properties"]["reasoning"]["type"] = "TEXT"
    try:
        finalize.validate_ontology(bad)
    except RuntimeError as e:
        assert "schema" in str(e)
    else:
        raise AssertionError("an unknown Neo4j type passed validation")
    dangling = json.loads(json.dumps(doc))
    next(iter(dangling["relationships"].values()))["to"]["node"] = "Nope"
    try:
        finalize.validate_ontology(dangling)
    except RuntimeError as e:
        assert "unknown node" in str(e)
    else:
        raise AssertionError("a dangling relationship passed validation")


def test_spec_type_mapping():
    assert finalize.spec_type(["STRING NOT NULL"]) == "STRING"
    assert finalize.spec_type(["LIST<FLOAT NOT NULL> NOT NULL"]) == "LIST<FLOAT>"
    assert finalize.spec_type(["FLOAT NOT NULL", "INTEGER NOT NULL"]) == "FLOAT"
    assert finalize.spec_type(["LIST<NOTHING> NOT NULL", "LIST<STRING NOT NULL> NOT NULL"]) == "LIST<STRING>"
    assert finalize.spec_type(["STRING NOT NULL", "ZONED DATETIME NOT NULL"]) == "ANY"
