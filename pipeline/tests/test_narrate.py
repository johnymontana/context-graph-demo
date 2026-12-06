"""Unit tests for the narrative step's caching (no Neo4j or API needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import narrate  # noqa: E402

ROW = {
    "id": "d1",
    "decision": {"decision_type": "approval", "category": "credit", "status": "approved",
                 "confidence_score": 0.9, "risk_factors": ["new_account"], "decided_at": "2026-01-02T03:04:05Z",
                 "original_notes": "Decision made for credit case."},
    "customers": [{"id": "p1", "name": "Ada Lovelace", "risk_score": 0.2},
                  {"id": "p2", "name": "Alan Turing", "risk_score": 0.4}],
    "accounts": [],
    "organizations": [],
    "decided_by": [{"name": "Grace Hopper", "role": "Analyst", "department": "Credit"}],
    "policies": [],
    "alerts": [],
    "tickets": [],
    "earlier_decisions": [],
    "recent_transactions": [],
}


def test_cache_key_ignores_collection_order():
    flipped = {**ROW, "customers": list(reversed(ROW["customers"]))}
    assert narrate.cache_key(narrate.build_context(ROW)) == narrate.cache_key(narrate.build_context(flipped))


def test_cache_key_changes_with_inputs():
    changed = {**ROW, "decision": {**ROW["decision"], "status": "rejected"}}
    assert narrate.cache_key(narrate.build_context(ROW)) != narrate.cache_key(narrate.build_context(changed))


def test_empty_sections_are_dropped():
    ctx = narrate.build_context(ROW)
    assert "accounts" not in ctx and "alerts" not in ctx
    assert ctx["customers"][0]["profile"]["credit_score"] >= 560


def test_profile_is_stable_and_bounded():
    assert narrate.profile("p1", 0.2) == narrate.profile("p1", 0.2)
    for i in range(200):
        p = narrate.profile(f"person-{i}", i / 200)
        assert 560 <= p["credit_score"] <= 830
        assert 38000 <= p["annual_income"] <= 260000


def test_committed_cache_rows_are_well_formed():
    if not narrate.CACHE.exists():
        return
    with narrate.CACHE.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert set(r) >= {"id", "k", "model", "reasoning", "summary"}
        assert len(r["reasoning"]) >= 80
