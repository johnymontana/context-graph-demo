# Context Graph Demo Examples

A demo script for https://context-graph-demo.vercel.app. Each example has a prompt to paste, what the
agent does, and the facts in the data that make it interesting.

The data is synthetic (seed 42, anchor date 2026-11-01). Every fact below was checked against the
committed snapshot (`content_sha256` 93a2bbee11f8 in `agent/sandbox/workspace/manifest.json`). If the
snapshot is rebuilt, re-check them with `relate query` (see [Checking the facts](#checking-the-facts)).

---

## 1. Credit decision with precedents (opening demo)

**Best for:** the full loop: profile, precedent search, policy, recommendation, recorded decision.

```
Should we approve a credit limit increase for Jessica Norris? She's requesting a $25,000 limit increase.
```

**What this demonstrates:**
- The `credit-decision` skill: `search_customer` → `get_customer_decisions` → `find_precedents` → `get_policy`
- Jessica Norris has two margin accounts and a risk score of 0.39. Five decisions name her (compliance,
  account, fraud and support cases); two more concern her margin accounts: a credit limit increase
  approved in September 2026 and a blocked transaction in October 2026
- `find_precedents` fuses text embeddings, keywords and FastRP structure in one Relate query (WRRF); the
  "Show query" inspector shows the Cypher and the `PROFILE` plan
- The Credit Limit Policy is the policy it compares against
- Then say "Record your recommendation as a decision": `record_decision` asks for approval, and the new
  decision appears in the graph with its precedents, policy, tool calls and agent session

**Variant (subagents):**
```
Do a thorough precedent review across credit, fraud and compliance for a $25,000 credit limit increase for Jessica Norris.
```
`research_precedents_parallel` starts one `precedent_researcher` subagent per category; they appear as live cards.

---

## 2. Fraud investigation on an account

**Best for:** GDS signals (PageRank, Leiden, Node Similarity) plus live graph patterns.

```
Analyze account ACC00000240 for fraud patterns. Who owns it, and what should we do?
```

**What this demonstrates:**
- ACC00000240 is Sean Figueroa's checking account. Its flagged-transaction influence (personalised
  PageRank from flagged transactions) is 1.0, the highest of the 350 accounts, and it has 3 flagged transactions
- `detect_fraud_patterns` also reports its Leiden account community (30 accounts, 18 flagged transactions)
- The `fraud-investigation` skill continues with shared-transaction accounts (Node Similarity),
  `find_money_cycles` and `trace_connection_to_frozen`
- Sean Figueroa has four accounts (checking, savings, margin, trading) with 7 flagged-transaction links
  between them, the most of any customer

**Alternative:**
```
Joshua Bryan has several flagged transactions. Check his accounts for fraud patterns.
```
Joshua Bryan has 6 flagged transactions: 3 on his margin account and 3 on a savings account.

---

## 3. Money cycles (live `MATCH TRAIL`)

**Best for:** a pattern no precomputed feature captures.

```
Is money cycling through any accounts? Show me the riskiest ring and who owns it.
```

**What this demonstrates:**
- `find_money_cycles` runs `MATCH TRAIL` over transfers live in Relate and ranks rings by structuring
  (legs just under $10,000) and flagged legs
- Four laundering rings are planted. The top-ranked one is ACC00000219 → ACC00000304 → ACC00000013 → ACC00000033
  (Thomas Douglas, Nicole Parrish, Glenn Gallegos with Reid, Ferguson and Sanchez, Mitchell Garcia)
- The ring ACC00000030 → ACC00000063 → ACC00000216 (Ashley James, John Ray, Jennifer Eaton) is frozen:
  a fraud rejection on 2026-08-18 froze all three accounts and filed a SAR
- Follow up with "Which ring was never flagged?": ACC00000220 → ACC00000021 → ACC00000288 → ACC00000043
  (Matthew Stanton, Douglas Heath, Kenneth Brown, Steven Greene) has no pattern-match alert and no flagged legs

---

## 4. Path to a frozen account (live `ANY SHORTEST`)

```
How is Jessica Norris connected to a frozen account?
```

**What this demonstrates:**
- `trace_connection_to_frozen` finds the shortest path through ownership and transactions
- Jessica Norris is 3 hops from two frozen accounts (ACC00000222 and ACC00000017)
- The path is highlighted in the graph; "Run it yourself" opens the query in the browser's Cypher console

---

## 5. Trading limit exception

**Best for:** exception handling with precedents and their downstream effects.

```
We need to override the trading limit for Christian Leblanc. Find precedents for similar exceptions and what the outcomes were.
```

**What this demonstrates:**
- The `exception-request` skill: `get_policy` (Trading Limit Policy, Exception Approval Authority) →
  `find_precedents` → `get_causal_chain` → `find_decision_community`
- Christian Leblanc has four accounts (checking, savings, two trading) and six decisions, including an
  escalated high-amount trading request (April 2025), a trading review (October 2025) and an approved
  90-day position-limit exception (December 2025)
- 101 of the 603 decisions are exceptions or overrides, so there are plenty of precedents

**Alternative:**
```
Samuel Jones wants to exceed his trading limit on his margin account. Find precedents for similar trading exceptions.
```
Samuel Jones has two margin and two savings accounts, an approved trading override, and a rejected credit application.

---

## 6. Decision community (Leiden)

```
Find the decision community of Christian Leblanc's trading exception. What else is in that cluster, and how often are its decisions rejected?
```

**What this demonstrates:**
- `find_decision_community` reads the decision's Leiden community (`DecisionCommunity`, via
  `BELONGS_TO_DECISION_COMMUNITY`) and its most influential members (PageRank)
- That exception sits in a community of 40 decisions spanning all six categories, with a 13% rejection rate
- Communities are structural: Leiden ran over a decision graph built from causal and precedent links,
  shared entities and shared-transaction accounts. 68 decisions have no such links and form their own
  single-decision communities

---

## 7. Causal chain

```
Trace the causal chain around Megan Richards's $14,971 transaction approval. What led to it and what followed?
```

**What this demonstrates:**
- `get_causal_chain` follows `CAUSED` and `INFLUENCED` links up to three hops each way
- Upstream: a fraud override for William Reed influenced an escalated after-hours trading limit request,
  which influenced the approval
- Downstream: the approval caused a compliance rejection for Scott Johnson
- The chain shows in the graph and in the decision trace panel

---

## 8. Policy question

```
A customer wants to make a $15,000 wire transfer. What policies apply and are there similar past decisions?
```

**What this demonstrates:**
- `get_policy` finds High-Value Transaction Review ("Review required for transactions over $10,000") and
  Wire Transfer Verification ("Verification steps for outgoing wires") by hybrid search over policy text
- `find_precedents` finds similar wire and high-value transaction decisions

---

## 9. Customer overview

```
Show me everything about Anna Gay: her accounts, flagged transactions, and any decisions made about her.
```

**What this demonstrates:**
- Anna Gay has five accounts (three savings, a checking and a trading account), 5 flagged transactions
  across them, and three decisions (a fraud review and two escalations)
- Double-click nodes in the graph to expand them; click a decision to open its trace

---

## 10. Ad-hoc question (model-written Cypher)

```
Which employees made the most fraud decisions, and how many were escalated?
```

**What this demonstrates:**
- `execute_cypher` runs model-written Cypher on the sandbox's read-only server, after an `EXPLAIN`
  check and a review against the ontology
- Derek Anderson (Director) made the most fraud decisions: 9, of which 2 were escalations

---

## Recommended demo flow

1. **Credit decision** (example 1): the whole loop in one question, ending with an approved, recorded decision.
2. **Fraud** (example 2), then **money cycles** (example 3): precomputed GDS signals, then a live pattern.
3. **Exception** (example 5), then ask for its **community** (example 6) or a **causal chain** (example 7).
4. Open the **Cypher console** and run one of the agent's queries yourself, in the browser.

### Key points to highlight

1. **Graph visualization:** double-click nodes to expand; the agent highlights the nodes each step touches.
2. **"Show query":** every step shows the Cypher, the `PROFILE` plan and engine time; "Run it yourself" opens it in the browser console.
3. **Decision trace panel:** click a decision for its reasoning, similar decisions and causal chain.
4. **Similarity methods:**
   - semantic (text embeddings): decisions with similar reasoning;
   - structural (FastRP + KNN, `HAS_SIMILAR_FACTORS`): decisions with similar graph neighbourhoods;
   - community (Leiden, `DecisionCommunity`): decisions in the same cluster;
   - all three fused in one hybrid search by `find_precedents`.
5. **Ontology:** "About & schema" shows the Neo4j Ontology Graph Spec document the agent grounds its Cypher on.

### Data highlights

| Customer | Notable feature |
|----------|-----------------|
| Sean Figueroa | 7 flagged-transaction links across 4 accounts (the most); his checking account ACC00000240 has the highest flagged-transaction influence (1.0) |
| Joshua Bryan | 6 flagged transactions: 3 on a margin account, 3 on a savings account |
| Jessica Norris | 2 margin accounts; a September 2026 credit approval on one of them; 3 hops from a frozen account |
| Christian Leblanc | 4 accounts (2 trading), 6 decisions including an approved trading exception |
| Anna Gay | 5 accounts across 3 types, 5 flagged transactions |
| Megan Richards | Her transaction approval sits in a three-hop causal chain |

| Policy | Category | Description |
|--------|----------|-------------|
| Credit Limit Policy | credit | Standard credit limits based on income and credit score |
| Exception Approval Authority | credit | Authority levels for policy exceptions |
| High-Value Transaction Review | fraud | Review required for transactions over $10,000 |
| Account Freeze Protocol | fraud | Conditions for immediate account freeze |
| Wire Transfer Verification | fraud | Verification steps for outgoing wires |
| Trading Limit Policy | trading | Maximum position sizes based on client tier |
| Margin Call Requirements | trading | Margin maintenance and call thresholds |

## Checking the facts

Query the committed snapshot read-only with the `relate` CLI, for example:

```bash
relate query -d agent/sandbox/workspace/graph --read-only \
  "MATCH (p:Person)-[:OWNS]->(a:Account)
   WITH p, sum(COUNT { (a)<-[:FROM_ACCOUNT|TO_ACCOUNT]-(:Transaction {status: 'flagged'}) }) AS flagged
   RETURN p.name, flagged ORDER BY flagged DESC LIMIT 5"
```
