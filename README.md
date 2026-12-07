# Context Graph Demo

A demonstration project showing how to build and use **Context Graphs** for AI-powered decision tracing in financial institutions. Neo4j and Graph Data Science build the graph; embedded [Relate](https://relatedb.ai) serves it to an [eve](https://eve.dev) agent and runs it in your browser.

Live demo: https://context-graph-demo.vercel.app

![The agent's answer to a credit question: the question, its tool steps with query timings and the recommendation on the left, and the graph the tools used on the right](img/answer-with-graph.png)

## What is a Context Graph?

Context Graphs are the infrastructure layer that enables AI agents to make enterprise-grade decisions. They capture **decision traces** - the tribal knowledge, exception logic, and reasoning that traditionally lives only in human experts' heads.

Key concepts:
- **State Clock**: What is true now (traditional databases)
- **Event Clock**: What happened, when, and why (context graphs)
- **Decision Traces**: Full reasoning, risk factors, confidence scores, and causal relationships

## What the demo shows

- **The agent's work, live:**
  - each tool step streams its progress and highlights the nodes it touches;
  - parallel precedent researchers (eve subagents) appear as live cards;
  - the model's reasoning summary appears as "Analyst's thinking";
  - a status strip shows token use and cost.
- **How Relate answered:** every step has a "Show query" inspector with the Cypher, the `PROFILE` plan, engine time and notifications with fixes. "Run it yourself" opens the query in the in-browser console.
- **Live graph patterns:**
  - `MATCH TRAIL` finds money cycles; four laundering rings are planted in the data;
  - `ANY SHORTEST` finds the path from a customer to a frozen account;
  - `SEARCH … COMBINE (VECTOR, FULLTEXT) USING WRRF` runs hybrid precedent search inside the engine.
- **An ontology in the graph:** the schema is a [Neo4j Ontology Graph Spec](https://neo4j.com/docs/ontology-graph-spec/) 1.1.0 document, stored in the Relate snapshot (`db.ontology.set`). It is descriptive as well as a schema: every node and relationship type has a description, properties carry units, ranges, allowed values (`one_of`) and id formats (`pattern`), and node types list `aliases` ("customer" → Person). The agent grounds its Cypher on it through `CALL db.ontology.get()`, and `execute_cypher` reviews each query against it: unknown names get the ontology's suggestion, and values outside `one_of` get the allowed values. The browser's schema drawer and console read the same document from relate-wasm.
- **Decision traces:** reasoning, causal chains, similar decisions, and structural lookalikes from FastRP vectors, searched in the browser. Recording a decision needs your approval; the new decision, the session and the tool calls behind it are written to the conversation's own copy of the graph.

![A recorded decision: the "Decision recorded" card in the chat, and the new decision's trace graph with its similar decisions, policy, account, customer, tool calls, the chat session and its cluster](img/recorded-decision.png)

On a phone, the chat, the graph and the details panel are tabs:

<img src="img/mobile.png" alt="The demo on a phone: suggested questions, with Chat, Graph and Details tabs" width="260">

## Demo scenarios

The names below are customers in the committed (synthetic) snapshot. [demo_examples.md](demo_examples.md) has a longer demo script with the facts behind each prompt.

### Scenario 1: Credit decision with precedent lookup

```
User: "Should we approve a credit limit increase for Jessica Norris? She's requesting a $25,000 limit increase."

Agent:
1. Finds her profile: two margin accounts, risk score 0.39, five past decisions about her
2. Finds the credit increase approved on her margin account in September 2026 and similar credit
   decisions (hybrid search: text, keywords, FastRP)
3. Checks the Credit Limit Policy
4. Recommends, with a confidence score, citing the precedents
5. Records the decision trace with its reasoning, once you approve
```

### Scenario 2: Fraud pattern detection

```
User: "Analyze account ACC00000240 for fraud patterns"

Agent:
1. Reads the account's flagged-transaction influence (personalised PageRank): 1.0, the highest in the data
2. Lists its three flagged transactions and its Leiden account community's flag rate
3. Checks accounts that share a high share of its transactions (Node Similarity), money cycles and paths to frozen accounts
4. Returns a risk level with the signals behind it
```

### Scenario 3: Exception request with audit trail

```
User: "We need to override the trading limit for Christian Leblanc"

Agent:
1. Reads the Trading Limit Policy and his history: two trading accounts, an escalated trading request,
   and a 90-day position-limit exception (December 2025) among his six decisions
2. Finds past exceptions and overrides and traces what followed them (causal chain)
3. Checks the precedent's decision community and its rejection rate
4. Recommends grant, deny or escalate, and records the exception with precedent and policy links once you approve
```

## Why a graph

### 1. Data model fit
Entities, decisions, and causal relationships map directly to nodes and relationships.

### 2. Graph Data Science algorithms
Structural signals, computed with Neo4j GDS at build time and stored in the snapshot:
- **FastRP**: structural embeddings of decisions, for "decisions shaped like this one";
- **KNN**: the `HAS_SIMILAR_FACTORS` links between decisions with similar FastRP embeddings;
- **Node Similarity**: accounts that share a high share of their transactions (fraud signals);
- **Leiden**: communities of decisions and of accounts;
- **PageRank**: decision influence, and each account's proximity to flagged transactions.

### 3. Vector embeddings + graph
Semantic similarity (text embeddings), keyword search and structural similarity (FastRP) are fused in one hybrid search that understands both meaning and context.

## Architecture

![Architecture. Runtime: the visitor's browser runs the Next.js UI and Relate WASM over a copy of the snapshot. One Vercel project serves the web app and an eve agent; each conversation gets a Vercel Sandbox where Relate serves its own copy of the snapshot on a writer port (7401) and a read-only port (7402). The agent calls OpenAI. Build time: the pipeline generates the data in Neo4j, adds narratives, embeddings and GDS features, exports it with relate pull, and finalize writes the committed snapshot that deploys with the app.](img/architecture.svg)

How a question flows:

1. The browser sends the message to the eve agent at `/eve/v1/*` and streams the reply. The conversation's Vercel Sandbox starts when you focus the input, with its own copy of the snapshot.
2. The model picks tools. Each tool runs its Cypher in the sandbox through `bin/rq`: the tools' own queries on the writer server (`:7401`), and model-written `execute_cypher` statements on the read-only server (`:7402`), after an `EXPLAIN` and an ontology check.
3. Each step streams its progress and result: the nodes and relationships it used, its queries, the `PROFILE` plan and engine time. The UI merges those nodes into the graph panel and lights up the ones each step touches.
4. Exploring the graph runs in your browser: the decision trace, expanding a node, structural lookalikes and the Cypher console query Relate WASM directly, with no round trip to the agent.
5. Recording a decision asks for your approval, then writes the decision, the chat session and its tool calls into that conversation's sandbox. The shared snapshot never changes.

- **Neo4j runs only at build time.** It generates the data, adds narratives and embeddings and runs GDS (FastRP, KNN, Node Similarity, Leiden, PageRank). `relate pull` exports the result, and `finalize` adds the ontology and indexes and writes the committed snapshot.
- **The agent** (`agent/`) is an eve agent on OpenAI, with a hard per-conversation cost cap. The only runtime credential is `OPENAI_API_KEY`.
- **The UI** (`apps/web`) is Next.js 16 on eve's React client (`useEveAgent`). The graph panel, the decision trace and the Cypher console run on Relate (WebAssembly) in the visitor's browser, cached in OPFS.

## Quick start

Prerequisites:
- Node.js 24 or newer (`engines` in `package.json`; CI runs Node 26);
- Docker, for the agent's local sandbox;
- the [`relate` CLI](https://relatedb.ai) v1.5.0, for `npm test`;
- an OpenAI API key.

```bash
npm install
cp .env.example .env          # set OPENAI_API_KEY
npm run dev                   # the agent on :2000 (eve, Docker sandbox)
npm run dev:web               # the UI on :3000, proxying /eve/* to the agent
```

`npm run dev:all` runs both behind the Vercel router instead (`vercel dev --local`).

Checks:
- `npm run typecheck`;
- `npm test` (every tool, against local Relate servers);
- `npm run verify:snapshot` (the store, its manifest, the explorer copy and the bundled manifest agree);
- `npm run eval` (real model and sandbox).

### Rebuilding the graph

You only need this to change the data; the snapshot is committed. It needs Docker (for Neo4j Enterprise with GDS), [`uv`](https://docs.astral.sh/uv/), the `relate` CLI and `OPENAI_API_KEY` (or `EMBED_MODE=hash` for fake embeddings).

```bash
make graph    # starts Neo4j (docker compose), then generate → narrate → embed → gds → export → finalize → parity
```

See [docs/runbook.md](docs/runbook.md) for the pipeline, deployment, abuse and cost controls, and troubleshooting.

## Project structure

```
context-graph/
├── agent/                 # eve agent
│   ├── agent.ts           #   model, limits, sandbox
│   ├── channels/          #   the HTTP channel the UI talks to
│   ├── hooks/             #   per-conversation cost cap
│   ├── instructions.md    #   system instructions
│   ├── tools/             #   tools (one file each)
│   ├── skills/            #   credit-decision, fraud-investigation, exception-request
│   ├── subagents/         #   precedent_researcher
│   ├── lib/               #   Relate client, queries, precedent search, query log
│   └── sandbox/workspace/ #   the graph snapshot, its ontology and the rq launcher
├── apps/web/              # Next.js UI
│   ├── components/        #   Workspace, ChatInterface, ContextGraphView, QueryInspector, CypherConsole, …
│   ├── workers/           #   Relate WASM graph worker (and its OPFS persist worker)
│   └── public/graph/      #   browser copy of the snapshot
├── pipeline/              # build-time data generation, narratives, GDS, export, parity tests
├── evals/                 # eve evals
├── test/                  # tool tests
├── scripts/               # snapshot check, scripted chat, WASM copy
├── docs/runbook.md
└── vercel.ts              # web + agent as Vercel services
```

## Agent tools

| Tool | What it does |
|------|--------------|
| `search_customer` | Find customers by name, email or account number |
| `get_customer_decisions` | Every decision about a customer |
| `get_decision` | One decision in full: reasoning, entities, policies, community, influence |
| `find_precedents` | Hybrid precedent search: semantic, lexical and structural, fused in Relate (WRRF) |
| `research_precedents_parallel` | Fans out one `precedent_researcher` subagent per decision category |
| `find_similar_decisions` | FastRP structural similarity |
| `find_decision_community` | The decision's Leiden community and its most influential members |
| `get_causal_chain` | Decisions that caused or influenced this one, and what it led to |
| `detect_fraud_patterns` | Graph-based fraud signals around an account or customer |
| `find_accounts_with_high_shared_transaction_volume` | Account pairs that move unusual volume between them |
| `find_money_cycles` | Circular money flows (`MATCH TRAIL`), ranked by structuring and flags |
| `trace_connection_to_frozen` | Shortest path to a frozen account (`ANY SHORTEST`) |
| `explain_graph_analytics` | What the GDS features mean and how they were computed |
| `get_policy` | Current policy rules |
| `get_schema` | The graph's ontology, a [Neo4j Ontology Graph Spec](https://neo4j.com/docs/ontology-graph-spec/) document read from Relate with `CALL db.ontology.get()` |
| `execute_cypher` | Model-written read-only Cypher, against a read-only server. Checked first with `EXPLAIN` and against the ontology; warnings come back with remedies for one repair |
| `record_decision` | Records a decision trace; needs the user's approval |
| `push_decision_upstream` | Optional write-back to Neo4j; appears only when configured, needs approval |

## Data model

![Data model. Decision is at the centre: ABOUT a Person, Organization or Account, APPLIED_POLICY a Policy, MADE_BY an Employee, in a DecisionCommunity, and linked to other decisions (CAUSED, INFLUENCED, PRECEDENT_FOR, CITED, HAS_SIMILAR_FACTORS). People OWN accounts and WORK_FOR organizations; transactions go FROM_ACCOUNT and TO_ACCOUNT; accounts form communities and share transactions. Alerts and support tickets are REGARDING an account and RESOLVED_BY a decision. record_decision writes an AgentSession and ToolCall nodes.](img/data-model.svg)

### Core entities
- `Person`, `Organization`: customers;
- `Account`: has a status (active, closed or frozen) and a flagged-transaction influence score;
- `Transaction`: `(:Transaction)-[:FROM_ACCOUNT|TO_ACCOUNT]->(:Account)`;
- `Employee`, `Policy`, `Alert`, `SupportTicket`.

### Decision traces
- `Decision`: reasoning, confidence, risk factors, a text embedding, a FastRP embedding, a PageRank score and a Leiden community;
- `DecisionCommunity`, `AccountCommunity`: GDS communities;
- `AgentSession`, `ToolCall`: written by the agent when it records a decision.

### Key relationships
```
(:Decision)-[:CAUSED|INFLUENCED|PRECEDENT_FOR|HAS_SIMILAR_FACTORS]->(:Decision)
(:Decision)-[:ABOUT]->(:Person|:Organization|:Account)
(:Decision)-[:APPLIED_POLICY]->(:Policy)
(:Decision)-[:BELONGS_TO_DECISION_COMMUNITY]->(:DecisionCommunity)
(:Person)-[:OWNS]->(:Account)   (:Organization)-[:OWNS_ACCOUNT]->(:Account)
```

The full schema, with descriptions, units and allowed values, is the ontology: `get_schema` returns it, and the app shows it under "About & schema".

## References

- [AI's Trillion-Dollar Opportunity: Context Graphs](https://foundationcapital.com/context-graphs-ais-trillion-dollar-opportunity/) - Foundation Capital
- [Relate](https://relatedb.ai)
- [eve](https://eve.dev/docs)
- [Neo4j Graph Data Science](https://neo4j.com/docs/graph-data-science/)
- [NVL Visualization Library](https://neo4j.com/docs/nvl/)

## License

[MIT](LICENSE)
