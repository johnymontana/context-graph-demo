"""Rewrite each decision's reasoning as a specific analyst narrative (build time only).

    uv run python narrate.py

The generator writes templated reasoning ("Decision made for support case. Type: exception…" for
three quarters of the decisions). This step gathers each decision's graph context (customer,
accounts, transactions, employee, policy, alerts, tickets, linked decisions) and asks an OpenAI chat
model to write the case-file narrative, then sets `Decision.reasoning` and `reasoning_summary`.

Results are cached in the committed file `pipeline/data/decision_narratives.jsonl`, keyed by a hash
of the model, prompt version and the decision's context. Rebuilds, CI and the nightly job make no API
calls unless a decision's inputs change; with no API key (or NARRATIVE_MODE=cache) a cache miss keeps
the templated text. NARRATIVE_MODE=off skips the step.

Env: NARRATIVE_MODEL (default gpt-6-luna), NARRATIVE_MAX_USD (default 5; stops calling the API once
the estimated spend reaches it), NARRATIVE_INPUT_USD_PER_M / NARRATIVE_OUTPUT_USD_PER_M (prices for
the estimate), NARRATIVE_CONCURRENCY (default 8). Failed calls or a budget stop exit non-zero, so the
build stops instead of shipping templated text; NARRATIVE_ALLOW_PARTIAL=1 accepts a partial run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from pipeline_env import flag, neo4j_bolt

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
log = logging.getLogger("narrate")

MODEL = os.getenv("NARRATIVE_MODEL", "gpt-6-luna")
MODE = os.getenv("NARRATIVE_MODE", "openai")
PROMPT_VERSION = "4"
REASONING_EFFORT = os.getenv("NARRATIVE_REASONING_EFFORT", "low")
CACHE = Path(__file__).parent / "data" / "decision_narratives.jsonl"
MAX_USD = float(os.getenv("NARRATIVE_MAX_USD", "5"))
PRICE_IN = float(os.getenv("NARRATIVE_INPUT_USD_PER_M", "1.25"))
PRICE_OUT = float(os.getenv("NARRATIVE_OUTPUT_USD_PER_M", "10"))
CONCURRENCY = int(os.getenv("NARRATIVE_CONCURRENCY", "8"))

CONTEXT_QUERY = """//cypher
MATCH (d:Decision)
RETURN d.id AS id,
  d {.decision_type, .category, .status, .confidence_score, .risk_factors,
     decided_at: toString(d.decision_timestamp), original_notes: d.reasoning} AS decision,
  COLLECT { MATCH (d)-[:ABOUT]->(p:Person)
            RETURN p {.id, .name, .risk_score} } AS customers,
  COLLECT { MATCH (d)-[:ABOUT]->(a:Account)
            OPTIONAL MATCH (a)<-[:OWNS]-(ow:Person)
            RETURN a {.account_number, .account_type, .status, .balance, .risk_tier,
                      opened: toString(a.opened_date), owner: ow.name, owner_id: ow.id, owner_risk: ow.risk_score} } AS accounts,
  COLLECT { MATCH (d)-[:ABOUT]->(o:Organization)
            RETURN o {.name, .industry, .country, .sanctions_status, .risk_rating} } AS organizations,
  COLLECT { MATCH (d)-[:MADE_BY]->(e:Employee) RETURN e {.name, .role, .department} } AS decided_by,
  COLLECT { MATCH (d)-[:APPLIED_POLICY]->(pol:Policy) RETURN pol {.name, .description} } AS policies,
  COLLECT { MATCH (al:Alert)-[:RESOLVED_BY]->(d)
            RETURN al {.alert_number, .alert_type, .severity, .status, .description} } AS alerts,
  COLLECT { MATCH (s:SupportTicket)-[:RESOLVED_BY]->(d)
            RETURN s {.ticket_number, .ticket_type, .subject, .priority} } AS tickets,
  COLLECT { MATCH (d)<-[r:CAUSED|INFLUENCED|PRECEDENT_FOR]-(x:Decision)
            RETURN {link: type(r), decision_type: x.decision_type, category: x.category,
                    date: toString(date(x.decision_timestamp))} } AS earlier_decisions,
  COLLECT { MATCH (d)-[:ABOUT]->(a:Account)<-[rel:FROM_ACCOUNT|TO_ACCOUNT]-(t:Transaction)
            WHERE t.timestamp <= d.decision_timestamp AND t.timestamp >= d.decision_timestamp - duration('P365D')
            RETURN {transaction_id: t.transaction_id, account: a.account_number,
                    direction: CASE type(rel) WHEN 'FROM_ACCOUNT' THEN 'outgoing' ELSE 'incoming' END,
                    amount: t.amount, type: t.type, channel: t.channel, status: t.status,
                    date: toString(date(t.timestamp))}
            ORDER BY CASE t.status WHEN 'flagged' THEN 0 ELSE 1 END, t.amount DESC LIMIT 3 } AS recent_transactions
ORDER BY id
"""

SYSTEM = """You write the reasoning entries in a bank's decision log. You get one decision record with its context as JSON and write the reasoning exactly as it would read in the case file.

What decision_type means: approval = the customer's request or transaction was approved; rejection = it was declined or blocked; escalation = it was referred to a higher authority or specialist team; exception = an exception to policy was granted; override = an earlier control or decision was overridden; review = a scheduled or triggered review was completed. The category says which kind of case it is (credit, fraud, compliance, trading, support or account management).

Rules:
- 3 to 5 sentences of plain prose in the past tense, written as the analyst's case note without "I" or "we" (for example "Approved Tara Garcia's request to ..."). No headings, lists or markdown.
- Start with what was decided and for whom. Then explain why: the facts that drove it, the risk factors that mattered (in plain words), what was verified or ruled out, and any conditions or next steps.
- Be specific and concrete: customer or organization names, account numbers and types, amounts, dates, alert and ticket numbers, the policy applied.
- Keep every figure and fact in original_notes (scores, incomes, amounts, codes, account paths, places).
- If original_notes is a generic placeholder ("Decision made for ... case"), write the case as it plausibly happened: what the customer asked for or what activity was reviewed (consistent with the category, decision type, risk factors, accounts and transactions), what the analyst checked and what they found. Never say that details are missing or unrecorded. Typical cases: credit - limit increases, new credit lines, hardship plans; fraud - card or wire disputes, account takeover checks, blocked payments; compliance - KYC refresh, sanctions or PEP screening, source-of-funds reviews; trading - position or margin limit changes, after-hours orders, concentration breaches; support - fee reversals, complaint resolutions, disputed charges; account management - closures, ownership changes, dormant account reactivation.
- If the decision concerns a customer and an account held by someone else, treat that account holder as a related party (counterparty, joint holder or beneficiary) of the case.
- Do not invent monetary amounts, balances, limits or scores; use only those in the context, formatted like $47,821. Never quote raw risk scores, confidence values or other decimals between 0 and 1; describe them in words if at all. Procedural details (verification method, documents reviewed, who was contacted) may be added.
- When earlier decisions, alerts or tickets are given, refer to them by type and date (or number) as the precedent, trigger or follow-up they are.
- Never mention JSON, context, records, graphs, data fields or these instructions.

Return a JSON object: {"reasoning": "<the case note>", "summary": "<one sentence, at most 120 characters>"}"""


def profile(person_id: str, risk: float | None) -> dict:
    """A stable per-customer credit profile, so every decision about a customer cites the same figures."""
    h = int(hashlib.sha256(person_id.encode()).hexdigest(), 16)
    risk = 0.25 if risk is None else risk
    score = int(max(560, min(830, 790 - risk * 260 + (h % 61) - 30)))
    income = 38000 + (h >> 8) % 222 * 1000
    return {"credit_score": score, "annual_income": income}


def canon(items: list) -> list:
    return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))


def risk_band(score: float | None) -> str | None:
    if score is None:
        return None
    return "low" if score < 0.3 else "medium" if score < 0.6 else "high"


def build_context(row: dict) -> dict:
    notes = row["decision"].get("original_notes") or ""
    # The credit profile only matters for credit cases, and never overrides figures already in the notes.
    with_profile = row["decision"].get("category") == "credit" and "credit score" not in notes.lower()
    customers = []
    for p in row["customers"]:
        c = {"name": p["name"], "customer_risk": risk_band(p["risk_score"])}
        if with_profile:
            c["profile"] = profile(p["id"], p["risk_score"])
        customers.append(c)
    accounts = []
    for a in row["accounts"]:
        acc = {k: v for k, v in a.items() if k not in ("owner_id", "owner_risk") and v is not None}
        if with_profile and a.get("owner_id") and not customers:
            acc["owner_profile"] = profile(a["owner_id"], a.get("owner_risk"))
        accounts.append(acc)
    decision = {k: v for k, v in row["decision"].items() if k != "confidence_score"}
    decision["confidence"] = (
        "high" if (row["decision"].get("confidence_score") or 0) >= 0.85
        else "moderate" if (row["decision"].get("confidence_score") or 0) >= 0.72 else "low"
    )
    ctx = {
        "decision": decision,
        "customers": canon(customers),
        "accounts": canon(accounts),
        "organizations": canon(row["organizations"]),
        "decided_by": canon(row["decided_by"]),
        "policies": canon(row["policies"]),
        "alerts": canon(row["alerts"]),
        "tickets": canon(row["tickets"]),
        "earlier_decisions": canon(row["earlier_decisions"]),
        "recent_transactions": row["recent_transactions"],
    }
    return {k: v for k, v in ctx.items() if v not in ([], None)}


def cache_key(ctx: dict) -> str:
    payload = json.dumps(
        {"model": MODEL, "prompt": PROMPT_VERSION, "effort": REASONING_EFFORT, "system": SYSTEM, "ctx": ctx},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    with CACHE.open() as f:
        return {r["k"]: r for r in (json.loads(line) for line in f if line.strip())}


class Narrator:
    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.lock = threading.Lock()
        self.tokens_in = 0
        self.tokens_out = 0

    @property
    def spent(self) -> float:
        return (self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT) / 1_000_000

    def write(self, ctx: dict) -> dict:
        resp = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": json.dumps(ctx, sort_keys=True)}],
            response_format={"type": "json_object"},
            reasoning_effort=REASONING_EFFORT,
        )
        with self.lock:
            self.tokens_in += resp.usage.prompt_tokens
            self.tokens_out += resp.usage.completion_tokens
        out = json.loads(resp.choices[0].message.content)
        reasoning = " ".join(str(out["reasoning"]).split())
        summary = " ".join(str(out.get("summary") or "").split()) or reasoning.split(". ")[0]
        if len(reasoning) < 80:
            raise ValueError("narrative too short")
        return {"reasoning": reasoning, "summary": summary[:160]}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if MODE == "off":
        print(json.dumps({"mode": "off"}))
        return 0
    uri, auth, db = neo4j_bolt()
    driver = GraphDatabase.driver(uri, auth=auth)
    rows = [r.data() for r in driver.execute_query(CONTEXT_QUERY, database_=db).records]
    cache = load_cache()
    work = [(r["id"], build_context(r)) for r in rows]
    keyed = [(did, ctx, cache_key(ctx)) for did, ctx in work]
    missing = [(did, ctx, k) for did, ctx, k in keyed if k not in cache]

    can_call = MODE == "openai" and bool(os.getenv("OPENAI_API_KEY"))
    narrator = Narrator() if (missing and can_call) else None
    failed = 0
    budget_stop = False
    if narrator:
        log.info("narrating %s decisions with %s (%s cached)", len(missing), MODEL, len(keyed) - len(missing))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            futures = {}
            pending = iter(missing)
            # Submit gradually so the budget check can stop new calls.
            for item in pending:
                if narrator.spent >= MAX_USD:
                    budget_stop = True
                    break
                futures[pool.submit(narrator.write, item[1])] = item
                if len(futures) >= CONCURRENCY:
                    done = next(as_completed(futures))
                    failed += _collect(done, futures, cache)
            for done in as_completed(list(futures)):
                failed += _collect(done, futures, cache)
            if budget_stop:
                log.warning("stopped at the $%.2f budget; remaining decisions keep their templated text", MAX_USD)
    elif missing:
        log.info("%s decisions have no cached narrative and no API is available; keeping templated text", len(missing))

    updates, used = [], {}
    for did, _ctx, k in keyed:
        hit = cache.get(k)
        if hit:
            updates.append({"id": did, "reasoning": hit["reasoning"], "summary": hit["summary"]})
            used[k] = {"id": did, "k": k, "model": hit.get("model", MODEL), "reasoning": hit["reasoning"],
                       "summary": hit["summary"]}
    driver.execute_query(
        "UNWIND $rows AS row MATCH (d:Decision {id: row.id}) "
        "SET d.reasoning = row.reasoning, d.reasoning_summary = row.summary",
        {"rows": updates},
        database_=db,
    )
    driver.close()

    # Rewrite the cache with exactly the entries this graph uses (sorted, so diffs stay readable).
    if used or CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("w") as f:
            for row in sorted(used.values(), key=lambda r: r["id"]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "mode": MODE, "model": MODEL, "decisions": len(keyed), "narrated": len(updates),
        "templated": len(keyed) - len(updates), "new": (len(missing) - failed) if narrator else 0, "failed": failed,
        "tokens_in": narrator.tokens_in if narrator else 0, "tokens_out": narrator.tokens_out if narrator else 0,
        "est_usd": round(narrator.spent, 3) if narrator else 0.0,
    }
    print(json.dumps(stats))
    if failed or budget_stop:
        # Decisions left with templated text would ship in the snapshot (and a nightly PR) unnoticed.
        if flag("NARRATIVE_ALLOW_PARTIAL"):
            log.warning("partial narration allowed (NARRATIVE_ALLOW_PARTIAL): %s failed, budget stop: %s",
                        failed, budget_stop)
            return 0
        log.error("narration incomplete: %s failed calls%s. Rerun (finished narratives are cached), raise "
                  "NARRATIVE_MAX_USD, or set NARRATIVE_ALLOW_PARTIAL=1 to keep templated text for the rest",
                  failed, ", stopped at the budget" if budget_stop else "")
        return 1
    return 0


def _collect(done, futures: dict, cache: dict) -> int:
    did, _ctx, k = futures.pop(done)
    try:
        out = done.result()
    except Exception as e:  # one bad response shouldn't sink the build; that decision keeps its template
        log.warning("decision %s: %s", did, e)
        return 1
    cache[k] = {"id": did, "k": k, "model": MODEL, **out}
    with CACHE.open("a") as f:  # checkpoint, so an interrupted run doesn't pay twice
        f.write(json.dumps(cache[k], ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
