# Context Graph Demo

A demonstration project showing how to build and use **Context Graphs** for AI-powered decision tracing in financial institutions. Neo4j and Graph Data Science build the graph; embedded [Relate](https://relatedb.ai) serves it to an [eve](https://eve.dev) agent and runs it in your browser.

Live demo: https://context-graph-demo.vercel.app

![Architecture Diagram](img/arch_diagram.png)

## What is a Context Graph?

Context Graphs are the infrastructure layer that enables AI agents to make enterprise-grade decisions. They capture **decision traces** - the tribal knowledge, exception logic, and reasoning that traditionally lives only in human experts' heads.

Key concepts:
- **State Clock**: What is true now (traditional databases)
- **Event Clock**: What happened, when, and why (context graphs)
- **Decision Traces**: Full reasoning, risk factors, confidence scores, and causal relationships


## AI-powered Decision Tracing For Financial Institutions

![Graph Data Model](img/graph_data_model.png)

### AI Assistant

Ask questions about customers, decisions, and policies.


### Context Graph

Visualize entities, decisions, and causal relationships.


### Decision Trace

Inspect reasoning, precedents, and causal chains.


## Demo Scenarios

![Trading Limit Override Toolcall](img/trading_limit_override_toolcall.png)

### Scenario 1: Credit Decision with Precedent Lookup

```
User: "Should we approve a $50K credit line increase for John Smith?"

Agent:
1. Searches customer profile
2. Finds similar past decisions via FastRP embeddings
3. Cites relevant precedents
4. Makes recommendation with confidence score
5. Records decision trace with full reasoning
```

### Scenario 2: Fraud Pattern Detection

```
User: "Analyze account #12345 for fraud patterns"

Agent:
1. Uses FastRP embeddings to compare with known fraud typologies
2. Applies Node Similarity to find structural matches
3. Visualizes suspicious patterns in graph
4. Returns risk score with explanation
```

### Scenario 3: Exception Request with Audit Trail

```
User: "We need to override the trading limit for XYZ Corp"

Agent:
1. Finds past exceptions and their outcomes
2. Traces causal chain of similar exceptions
3. Records exception with justification and precedent links
4. Links to applicable policies
```

## Key Features

![Trading Limit Override Toolcard](img/trading_limit_override_toolcard.png)

This demo showcases three key differentiators of a graph for context graphs:

### 1. Data Model Fit
A graph is the natural substrate for context graphs - entities, decisions, and causal relationships map directly to nodes and relationships.

### 2. Graph Data Science Algorithms
Graph Data Science algorithms provide **structural/topological similarity** that's impossible on Postgres without a PhD in graph theory:
- **FastRP**: 75,000x faster than node2vec, captures structural embeddings
- **KNN**: Find k-nearest neighbors based on graph structure
- **Node Similarity**: Compare neighborhood patterns (fraud detection)
- **Louvain**: Community detection for decision clusters
- **PageRank**: Influence scoring for decision impact

### 3. Vector Embeddings + Graph
Combine semantic similarity (text embeddings) with structural similarity (FastRP) for hybrid search that understands both meaning and context.

## Architecture

```
build time                                              runtime (one Vercel project)
──────────                                              ────────────────────────────
make graph ─► Neo4j + GDS ─► narrate ─► relate pull ─► finalize
                                                          ├► agent/sandbox/workspace/graph ──► eve agent (/eve/v1/*)
                                                          │                                    └ Vercel Sandbox per chat,
                                                          │                                      relate serve :7401 (tools)
                                                          │                                      and :7402 (read-only Cypher)
                                                          └► apps/web/public/graph/*.jsonl ───► Next.js UI (apps/web)
                                                                                               └ Relate WASM in a Web Worker,
                                                                                                 cached in OPFS
```

- **Neo4j runs only at build time.** It generates the data, adds embeddings and runs GDS (FastRP, KNN, Leiden, PageRank). `relate pull` exports the result as a snapshot.
- **The agent** (`agent/`) is an eve agent on OpenAI. Each conversation gets a Vercel Sandbox with its own copy of the snapshot, served by `relate serve`. The only runtime credential is `OPENAI_API_KEY`.
- **The UI** (`apps/web`) is Next.js 16 on `useEveAgent`. The graph panel, the decision trace and the Cypher console run on Relate (WebAssembly) in the visitor's browser.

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
- **Decision traces:** reasoning, causal chains, similar decisions, and structural lookalikes from FastRP vectors, searched in the browser.

## Quick start

Prerequisites:
- Node.js 22+;
- the [`relate` CLI](https://relatedb.ai), for tests;
- Docker, for the local sandbox;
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
- `npm run verify:snapshot`;
- `npm run eval` (real model and sandbox).

Rebuilding the graph needs Neo4j Enterprise with GDS (`docker compose up`), then `make graph`. See [docs/runbook.md](docs/runbook.md) for the pipeline, deployment, abuse and cost controls, and troubleshooting.

## Project structure

```
context-graph/
├── agent/                 # eve agent
│   ├── agent.ts           #   model, limits, sandbox
│   ├── instructions.md    #   system instructions
│   ├── tools/             #   tools (one file each)
│   ├── skills/            #   credit-decision, fraud-investigation, exception-request
│   ├── subagents/         #   precedent_researcher
│   ├── lib/               #   Relate client, queries, precedent search, query log
│   └── sandbox/workspace/ #   the graph snapshot and the rq launcher
├── apps/web/              # Next.js UI
│   ├── components/        #   Workspace, ChatInterface, ContextGraphView, QueryInspector, CypherConsole, …
│   ├── workers/           #   Relate WASM graph worker (and its OPFS persist worker)
│   └── public/graph/      #   browser copy of the snapshot
├── pipeline/              # build-time data generation, narratives, GDS, export, parity tests
├── evals/                 # eve evals
├── test/                  # tool tests
├── cypher/                # reference Neo4j schema and GDS projections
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
(:Decision)-[:CAUSED|INFLUENCED|PRECEDENT_FOR]->(:Decision)
(:Decision)-[:ABOUT]->(:Person|:Organization|:Account|:Transaction)
(:Decision)-[:APPLIED_POLICY]->(:Policy)
(:Person)-[:OWNS]->(:Account)   (:Organization)-[:OWNS_ACCOUNT]->(:Account)
```

## References

- [AI's Trillion-Dollar Opportunity: Context Graphs](https://foundationcapital.com/context-graphs-ais-trillion-dollar-opportunity/) - Foundation Capital
- [Relate](https://relatedb.ai)
- [eve](https://eve.dev/docs)
- [NVL Visualization Library](https://neo4j.com/docs/nvl/)

## License

MIT
