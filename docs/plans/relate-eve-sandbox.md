> **Historical plan; superseded — see [README](../../README.md) and [docs/runbook.md](../runbook.md).**
> This is the proposal written before the migration. It is deployed now (https://context-graph-demo.vercel.app);
> the FastAPI backend, the old frontend and `cypher/` are gone, and the ontology is a Neo4j Ontology Graph Spec
> document (`ontology.json`), not `ontology.yaml`. Kept for the reasoning behind the design; details below are out of date.

# Plan: Context Graph on Eve + Relate (Neo4j GDS at build time)

Status: proposal · Date: 2026-12-05 · Owner: TBD

## 1. Goal

Run the whole demo as **one Vercel project with one model key (OpenAI)** and **no database server**:

- **Neo4j + GDS run only at build time.** They generate the data and compute FastRP, KNN, Leiden, PageRank, Node Similarity and WCC.
- **Relate is the runtime graph.** Each Eve session gets its own writable copy, running in its own Vercel Sandbox.
- **An Eve agent replaces FastAPI and the Claude Agent SDK.** It gains durable sessions, approvals, skills, evals and cost limits.
- **Railway, the FastAPI backend, `ANTHROPIC_API_KEY` and the runtime Neo4j connection all go away.**

Beyond a straight port, the plan aims to make the demo better than today's version:

- true hybrid retrieval
- structural embeddings for newly recorded decisions
- safe text-to-Cypher
- the agent's own reasoning recorded as a decision trace in the graph
- an optional loop that feeds approved decisions back into GDS

## 2. Target architecture

```
                         BUILD TIME (CI or laptop)
┌──────────────────────────────────────────────────────────────────────────┐
│ pipeline/ (Python, uv)                                                    │
│  1. Neo4j 2026.10 + GDS (docker compose, or Aura + Graph Analytics)       │
│  2. generate_sample_data.py         → synthetic entities, decisions       │
│  3. embed.py (OpenAI)               → reasoning/policy text embeddings    │
│  4. gds_refresh.py                  → FastRP, KNN, Leiden, PageRank, NS   │
│  5. relate pull                     → Relate directory store              │
│  6. finalize.py                     → vector + fulltext indexes, ontology,│
│                                       manifest.json (counts, checksums)   │
│  7. parity tests (Neo4j vs Relate)  → same answers or the build fails     │
└──────────────┬───────────────────────────────────────────────────────────┘
               │ graph snapshot (directory store, ~25–40 MB)
               ▼
                         RUNTIME (one Vercel project)
┌──────────────────────────────────────────────────────────────────────────┐
│ apps/web  (Next.js 16, React 19, Chakra v3, NVL)                          │
│   useEveAgent()  ── /eve/v1/* ──►  agent/  (Eve service)                  │
│   /api/explore/* (read-only base graph via @relate/relate)                │
│                                      │ tools (app runtime, OpenAI key)    │
│                                      ▼                                    │
│                     Vercel Sandbox (one per session, from a snapshot)     │
│                     ┌─────────────────────────────────────────────┐       │
│                     │ /workspace/graph   (writable session copy)  │       │
│                     │ relate serve --http 7401   (only writer)    │       │
│                     │ relate serve --read-only=live --http 7402   │       │
│                     │ rq  (helper: start servers if down, query)  │       │
│                     └─────────────────────────────────────────────┘       │
│ Vercel Workflow (durable sessions) · Firewall/BotID · Observability       │
└──────────────────────────────────────────────────────────────────────────┘
               │ optional: approved decisions pushed back (Phase 6)
               ▼
        Neo4j (source of truth) → nightly GDS re-run → new snapshot → redeploy
```

## 3. Evidence: what was checked and what wasn't

Checked on 2026-12-05 with Relate 1.5.0, eve 1.9.0 and `ai` 7.1.1. "Checked" means run locally or read in the docs bundled with the installed package.

| Claim | Status |
|---|---|
| The hardest existing queries run unchanged on Relate: `CALL (a) {}`, `COLLECT {}` / `COUNT {}`, map projection, `ORDER BY vector.similarity.cosine` inside `COLLECT`, var-length `CAUSED\|INFLUENCED*1..3`, `elementId`, `db.labels()`, constraint/index/vector-index DDL, `db.index.vector.queryNodes` | Checked (ran) |
| One-shot `relate query` on a store this size takes 0.2–0.5 s; a warm `relate serve --http` query takes about 1–2 ms | Checked (measured) |
| `relate query --read-only` works beside a running writer on a **directory** store; a second writer fails with exit 5 `locked` | Checked (ran) |
| `relate serve --http` needs `--auth user:pass` for a known credential. The auto-generated token didn't work in my test | Checked (ran); see §13 |
| Vector index = exact scan; scores use the same 0–1 cosine scale as Neo4j | Checked (Relate docs) |
| `relate pull` reads Neo4j over the HTTP Query API, keeps Cypher types (including vectors), replays constraints and range indexes, but **skips vector and fulltext indexes** | Checked (Relate docs) |
| `relate push` merges a local store into Neo4j, idempotently, keyed on uniqueness constraints | Checked (Relate docs) |
| Eve: `openai()` from `eve/models/openai` with `OPENAI_API_KEY`; no AI Gateway needed | Checked (eve docs) |
| Eve tools run in the app runtime, not in the sandbox or browser; they reach the sandbox through `ctx.getSandbox().run()/spawn()` | Checked (eve docs) |
| Eve Vercel Sandbox: one per session, files kept between turns, `prepare` captured in a snapshot, workspace seeds copied into each new sandbox, **background processes don't survive an idle stop** | Checked (eve docs) |
| Eve needs **Next 16, React 19, Node ≥ 24**; `@neo4j-nvl/react` accepts React 19 | Checked (package metadata) |
| The Relate CLI installs and runs in an Eve Vercel Sandbox image; warm tool query p50 170–187 ms on Vercel, ~95 ms on local Docker | Checked (deployed): Spike S1, `spikes/s1-relate-sandbox/FINDINGS.md` |
| `relate pull` of the real GDS-enriched graph from Neo4j 2026.10 Docker: counts, types and every value match | Checked (ran): Spike S3, `spikes/s3-neo4j-export/FINDINGS.md` |
| GDS KNN `fast_rp_cosine_similarity` is on the same 0–1 scale as Relate's `vector.similarity.cosine` | Checked (ran): all 5,111 edges identical |
| Chakra v3 + NVL + current components on Next 16 / React 19; `useEveAgent` round trip | Checked (ran): Spike S2, `spikes/s2-next16/FINDINGS.md`. Open: intermittent hydration error #418 in production builds |

Existing bugs found while reading the code. Fix these in the pipeline:

- **Property name drift.** GDS writes `fast_rp_embedding`. `vector_client.find_similar_decisions_hybrid` and `cypher/` read `fastrp_embedding`, so the structural half of hybrid similarity silently never matches today.
- **Missing text embeddings.** `generate_sample_data.py` doesn't create `reasoning_embedding` or policy embeddings. They only exist if someone calls `/api/embeddings/batch-update`. The pipeline must embed explicitly.
- **Neo4j version.** `gds_client.py` uses `CYPHER 25`, which Neo4j 5.26 (the `docker-compose.yml` image) rejects, so both Leiden steps fail with only a logged warning. Use `neo4j:2026.10.x-enterprise`. (Found in S3.)
- **Unlabeled decision projection.** `create_decision_graph_projection()` starts with `MATCH (d1)`, so every node is projected as a Decision. FastRP writes all-zero vectors to 2,925 nodes (every non-Decision plus 58 isolated Decisions), and decision Leiden overwrites `Account.community_id`. Fix: `MATCH (d1:Decision)`. (Found in S3.)
- **Non-reproducible output.** `uuid4` ids and concurrent, unseeded GDS runs give a different graph on every build. Seed ids, and run GDS with `concurrency=1` and `random_seed`. (Found in S3.)
- **Dead endpoints.** Several `main.py` analytics endpoints call `gds_client` methods that don't exist (`find_similar_decisions_knn`, `detect_decision_communities`, `calculate_influence_scores`, `find_potential_duplicates`, `list_graph_projections`). Drop them in the port.

## 4. Repository layout (after)

```
context-graph/
├── agent/                         # Eve agent (new)
│   ├── agent.ts                   # model, reasoning, limits, approval policy
│   ├── instructions.md            # ported system prompt, reworked for tools and skills
│   ├── channels/eve.ts            # browser auth (public demo policy, §10)
│   ├── tools/                     # one file per tool (§7)
│   ├── skills/                    # credit-decision/, fraud-investigation/, exception-request/
│   ├── subagents/precedent-researcher/
│   ├── schedules/                 # optional (§9)
│   ├── lib/relate.ts              # sandbox Relate client (§6.3)
│   ├── lib/graph.ts               # result → {nodes, relationships} for NVL
│   └── sandbox/
│       ├── sandbox.ts             # VercelSandbox env + prepare + post-open init
│       └── workspace/
│           ├── graph/             # Relate directory store (pipeline output, Git LFS)
│           ├── bin/rq             # helper script (§6.3)
│           └── ontology.yaml
├── apps/web/                      # current frontend/, moved and upgraded
├── pipeline/                      # current backend/scripts + gds_client, refactored
│   ├── pyproject.toml
│   ├── generate_sample_data.py
│   ├── embed.py
│   ├── gds_refresh.py
│   ├── export_relate.sh
│   ├── finalize.py
│   └── tests/test_parity.py
├── evals/                         # Eve evals
├── docker-compose.yml             # dev/CI-only Neo4j + GDS
├── vercel.ts                      # withEve(...) service graph
└── Makefile
```

`backend/` (FastAPI, `claude-agent-sdk`, runtime Neo4j driver) is deleted once Phase 4 ships.

## 5. Phase 0: Spikes (do first; each gates later phases)

**S1. Relate inside an Eve Vercel Sandbox.**
- `eve init` a throwaway agent. Then:
  - add a `prepare` that installs a **pinned** Relate CLI build for the sandbox OS/arch: the release asset for v1.5.0, with its checksum checked
  - seed a small directory store into `sandbox/workspace/graph`
  - add one tool that runs `relate serve` in the background and queries it through `sandbox.run`
- Deploy to Vercel.
- **Done 2026-12-05:** all exit criteria met locally and on Vercel; see `spikes/s1-relate-sandbox/FINDINGS.md`. Changes it forces: `rq` takes a batch of statements per call (each `sandbox.run` costs ~170 ms on Vercel), and both servers start when a session opens (first start ~1 s on Vercel).
- Measure:
  - cold start for a new session sandbox
  - `sandbox.run` round-trip overhead
  - server restart after an idle stop (expected: files survive, processes don't)
- Exit criteria:
  - a query from a tool returns correct rows
  - p50 tool latency is under 300 ms when warm
  - automatic recovery after an idle stop

**S2. Frontend platform upgrade.** Move `frontend/` to `apps/web`. Then:
- upgrade to Next 16 and React 19
- run Chakra v3 and `@neo4j-nvl/react` with the existing components
- add `eve add channel/web` (Vercel services hosting)
- Exit criteria: the existing UI renders and an echo agent replies through `useEveAgent`.
- **Done 2026-12-05** (in a copy at `spikes/s2-next16/web`, using Next.js hosting rather than `eve add channel/web`). Open: an intermittent React 19 hydration error (#418) in production builds, to fix in Phase 4.

**S3. Neo4j → Relate export.**
- `make docker-up`, then generate data and run `refresh_gds_analyses()`.
- `relate pull --from neo4j.env --query 'MATCH (n) OPTIONAL MATCH (n)-[r]->(m) RETURN n, r, m' --database out/graph`
- Confirm the Neo4j Query API is reachable on 7474.
- **Done 2026-12-05:** passed on Neo4j 2026.10.2 + GDS 2026.10.2 (5.26 can't run the Leiden steps). See `spikes/s3-neo4j-export/`.
- Exit criteria: node and relationship counts match per label and type; vectors arrive as vectors or float lists; datetimes keep their type.

## 6. Phase 1: Build-time graph pipeline (Neo4j + GDS)

### 6.1 Steps

1. **Neo4j with GDS.**
   - Locally: `docker-compose.yml` moved to `neo4j:2026.10.x-enterprise` + `graph-data-science` plugin (5.26 rejects the `CYPHER 25` Leiden projections; S3).
   - CI: the same image as a GitHub Actions service container.
   - Alternative: AuraDB with Aura Graph Analytics serverless sessions, so no plugin is needed. The `graphdatascience` client already supports this; switch with an env flag.
2. **Generate data.** Reuse `generate_sample_data.py`. Add a `--seed` flag for deterministic output, so snapshots and evals are reproducible.
3. **Embed.** New `embed.py`:
   - batch `text-embedding-3-small` (1536-d) over `Decision.reasoning` and `Policy.description`
   - write `reasoning_embedding` / `description_embedding` with `db.create.setNodeVectorProperty`
   - cache by content hash in `pipeline/.cache/` so reruns cost nothing
4. **GDS.** Move `gds_client.refresh_gds_analyses()` into `gds_refresh.py`, unchanged in substance:
   - Node Similarity → `SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH`
   - Leiden account communities
   - FastRP → `fast_rp_embedding`, then KNN → `HAS_SIMILAR_FACTORS`, then WCC
   - Leiden decision communities
   - PageRank → `flagged_transaction_influence`

   Additions:
   - **Settle on one property name** (`fast_rp_embedding`) everywhere.
   - Write `gds_run_at`, the GDS version and the algorithm settings to a `(:GraphBuild)` node, so the UI and agent can cite how the analytics were made.
   - Also write `pagerank` and `community_id` on Decision for the explorer's color and size encodings.
   - Save **FastRP's random seed and settings** in the manifest. Phase 3.2 needs them.
5. **Export.** `export_relate.sh` runs `relate pull` into `out/graph` (a **directory store**; read-only access beside a writer needs a directory, not a `.rl` file).
6. **Finalize.** `finalize.py`, which uses the Relate CLI:
   - Recreate the indexes `pull` skips:
     - vector indexes `decision_reasoning_idx` (1536), `policy_description_idx` (1536), `decision_fastrp_idx` (128), `account_fastrp_idx` (128)
     - **new fulltext indexes**: `decision_text_ft` on `reasoning`, `reasoning_summary`; `policy_text_ft` on `name`, `description`
   - Write `ontology.yaml` (labels, relationship types, property types, descriptions) for the agent's text-to-Cypher grounding (`db.ontology.*`, preview feature).
   - Write `manifest.json`: counts per label and type, Relate version, Neo4j/GDS versions, FastRP config, data seed, checksum of the directory store.
   - Copy into `agent/sandbox/workspace/graph/`.
7. **Parity tests.** `pipeline/tests/test_parity.py` runs every Cypher statement the tools use (§7), with fixed parameters, against **both** Neo4j and the Relate store, and compares results. Floats get a tolerance and ordering is normalized where the query doesn't define it. This is the safety net for porting queries, and it catches Relate/Neo4j dialect drift on upgrades.

### 6.2 Makefile

```
make graph          # docker-up → generate → embed → gds → export → finalize → parity
make graph-ci       # same, no docker-up (service container), uploads the artifact
make graph-verify   # parity tests only, against existing outputs
```

### 6.3 Snapshot distribution

- **The store's WAL segment must ship with it.** The repo `.gitignore` has `*.log`, which drops `graph/wal/0000000N.log`. Without that file a checkpointed store opens writable but **not read-only** ("read-only open requires an existing WAL"), so the build check and the read-only server would fail. Add `!agent/sandbox/workspace/graph/wal/*.log` (found 2026-12-05). Check whether the `.relate.lock` / `.relate.writer` files left over from the build can be dropped (not tested).
- Default: commit `agent/sandbox/workspace/graph/` through **Git LFS**. Workspace seeds are part of Eve's sandbox template, so a changed snapshot produces a new template at build. Confirm in S1 that the template key changes when seed files change.
- If the repo gets too heavy, the pipeline uploads `graph-<sha>.tar.zst` to Vercel Blob and `prepare` downloads it and checks it against `manifest.json`. **Risk:** Eve's template key may not notice a changed URL. Put the snapshot SHA in a seed file (`workspace/graph.sha`) so it does.

## 7. Phase 2: The Eve agent

### 7.1 `agent.ts`

- **Model:** `openai(process.env.OPENAI_MODEL)` from `eve/models/openai`. Eve's OpenAI default is `gpt-6-luna-fast`; pick the production model in an env var.
- **Reasoning:** `"medium"` by default; skills that write decisions can raise it.
- **Limits:**
  - `limits.sessionUsage` caps tokens and `costUsd` per session (for example $0.50 on the public demo)
  - `sessionTimeoutMs` sized for demo conversations
- **Approval policy:** the agent-level `approval` gates any tool annotated `destructiveHint` (`record_decision`, `push_decision_upstream`).

### 7.2 Sandbox (`agent/sandbox/sandbox.ts`)

- `VercelSandbox.environment({ prepare })`. `prepare` installs the pinned Relate CLI and `jq`, and runs `relate query "RETURN 1" -d /workspace/graph --read-only` as a build check.
- **Post-open init** (once per session, safe to repeat):
  - generate a random Relate password into `/workspace/.relate-auth` (mode 600)
  - record `session.id` in the graph as an `(:AgentSession)` node (constraint already in `cypher/schema.cypher`)
- **Network policy:** deny everything except what is needed. Relate binds to loopback only. In Phase 6, the Neo4j host is allowed through a credential transform, so the Neo4j password never enters the sandbox.
- Resources: small CPU/memory class; the default 30-minute timeout; idle stop on.

### 7.3 `lib/relate.ts` and `bin/rq`: talking to Relate

- `bin/rq` is a small bash script in the workspace. `rq <port> <json-payload-file>`:
  1. checks the server with a 200 ms `curl`
  2. if it's down, starts it with `nohup relate serve ... &` using flock to avoid races, and waits for it to come up (servers die on idle stop; files survive)
  3. POSTs `{statement, parameters}` to `/db/neo4j/query/v2` and prints the JSON response
- Two servers on the same directory store:
  - **7401 writer** (`relate serve --http 7401 --auth relate:$PW -d /workspace/graph`): all writes go through this one process, so no lock conflicts
  - **7402 read-only** (`relate serve --read-only=live --http 7402 ...`): the hard fence for model-written Cypher
- `lib/relate.ts` exports `read(ctx, cypher, params)`, `write(...)` and `untrusted(...)`:
  - writes the payload with `sandbox.writeFile` and makes one `sandbox.run` per call (batching several statements per call where a tool needs it)
  - turns Relate errors into typed tool errors; retries only `retryable`
  - converts temporals, vectors and ints to JSON
  - drops embedding properties from results (today's `slim_properties`)
- **Why not run `relate query` per call:** that measured 0.2–0.5 s per call and conflicts with the writer lock; the warm server answers in about 1–2 ms.

### 7.4 Tools (port and extend)

| Tool | Source | Notes |
|---|---|---|
| `search_customer` | port | add fulltext fallback on name |
| `get_customer_decisions` | port | |
| `find_similar_decisions` | port | GDS KNN `HAS_SIMILAR_FACTORS`, plus an on-the-fly FastRP cosine for new decisions (§8.2) |
| `find_precedents` | **upgrade** | hybrid search (§8.1) |
| `get_causal_chain` | port | |
| `record_decision` | **upgrade** | needs approval; embeds the text (OpenAI from the app runtime); inductive FastRP and community (§8.2); links `MADE_BY` → `AgentSession`; records evidence (§8.4) |
| `detect_fraud_patterns` | port | |
| `find_decision_community` | port | |
| `find_accounts_with_high_shared_transaction_volume` | port | |
| `get_policy` | port | plus a semantic policy search |
| `execute_cypher` | **upgrade** | read-only server; `EXPLAIN` first; self-repair loop (§8.3) |
| `get_schema` | **upgrade** | returns `ontology.yaml` plus live counts |
| `explain_graph_analytics` | new | reads `(:GraphBuild)` and the manifest so the agent can explain how FastRP, Leiden and PageRank were computed |
| `push_decision_upstream` | new, Phase 6 | needs approval; `relate push` of one decision subgraph |

- Every tool returns `{ result, graph?: {nodes, relationships} }`; the UI renders `graph` from tool parts (§9).
- Every tool sets `annotations` (`readOnlyHint` / `destructiveHint`) so the approval policy and code mode can reason about it.

### 7.5 Skills, subagent, code mode, state

- **Skills.** The README's three scenarios become deferred skills that load only when relevant:
  - `credit-decision/SKILL.md`: profile → precedents → policy check → recommendation with confidence → offer to record
  - `fraud-investigation/SKILL.md`: account proximity → community flag rate → structural lookalikes → risk score with explanation
  - `exception-request/SKILL.md`: past exceptions and their outcomes → causal chain → justification → approval-gated record
- **Subagent `precedent-researcher`.** Read-only tools only; fans out over semantic, structural and causal precedent searches and returns a ranked, cited shortlist. The parent keeps a clean context.
- **Code mode** (optional, behind a flag). Lets the model compose several graph tools in one program (for example "for each of the top 5 precedents, fetch the causal chain"), cutting round trips. Compare latency and cost in evals before turning it on.
- **State.** Keeps the current subject (customer, account or decision under review) across turns, so follow-ups like "and what about their business account?" resolve without another search.

## 8. Phase 3: Agent capabilities beyond the basics

### 8.1 True hybrid retrieval for `find_precedents`

Three ranked lists, each top-k from Relate:
- semantic (vector index on `reasoning_embedding`)
- lexical (fulltext index on reasoning text)
- structural (`decision_fastrp_idx` on the best semantic hit's `fast_rp_embedding`)

Fuse them with **reciprocal rank fusion** in the tool. Return per-result `semantic`, `lexical`, `structural` and `fused` scores plus why each matched. The UI shows the breakdown. This makes "vector + graph" concrete in a way the current semantic-only path doesn't.

### 8.2 Structural embeddings for new decisions without GDS

FastRP is a linear propagation of random projections, so a new node's embedding can be approximated from its neighbors' stored `fast_rp_embedding` values, weighted as FastRP would (the saved FastRP config gives the iteration weights). On `record_decision`:
- compute the approximate embedding in the tool
- assign `community_id` by majority vote of its k nearest neighbors in FastRP space
- tag both `approximate: true`

New decisions immediately take part in structural similarity and communities. The next real GDS run (Phase 6) replaces the approximations.

### 8.3 Safe text-to-Cypher

`execute_cypher` pipeline:
1. ground on `ontology.yaml` (in the tool description and `get_schema`)
2. run `EXPLAIN` on the read-only server; Relate returns typed notifications with `remedy` text (unknown label or property, cartesian product, unbounded expansion)
3. on errors or warnings, return them to the model in one self-repair step
4. execute with a statement timeout and row cap; truncate large results with a count

Writes are impossible: the read-only server rejects them.

### 8.4 The agent's reasoning as a decision trace

The schema already reserves `AgentSession` and `Message`. When a decision is recorded, write the evidence into the graph:
```
(:AgentSession)-[:PRODUCED]->(:Decision)
(:Decision)-[:CITED {score, method}]->(:Decision)
(:Decision)-[:APPLIED_POLICY]->(:Policy)
```
Plus `(:ToolCall {name, input_hash, at})` nodes for the retrievals that informed it. The demo's thesis ("capture the reasoning, not just the outcome") then applies to the AI's own decisions: the trace panel can show exactly which precedents and policies the agent used.

### 8.5 Structured recommendation card

For decision turns, set an **output schema**: `{recommendation, confidence, risk_factors[], cited_precedents[], applicable_policies[], requires_escalation}`. The UI renders a card from the result event instead of parsing markdown, and the same object is what `record_decision` stores.

## 9. Phase 4: Frontend

- **Platform.** Move to `apps/web`; Next 16, React 19, Node 24; Chakra v3; `eve` in the root `package.json`; `vercel.ts` with `withEve` (Vercel services hosting).
- **Chat.** Replace the hand-rolled SSE parsing in `ChatInterface.tsx` and `lib/api.ts` with `useEveAgent()`:
  - message parts render text, reasoning summaries and **tool parts** (`label`, `input`, `output`, `state`)
  - the existing tool cards map onto tool parts
  - approvals render from `openInteractions(view)` and answer with `agent.respond()`
  - resumable sessions get a URL per conversation (`/s/[sessionId]`)
- **Graph panel.**
  - Base explorer: Next.js route handlers (`/api/explore/graph`, `/expand/:id`, `/schema`, `/stats`) use `@relate/relate` to open the **same snapshot read-only**. The existing `ContextGraphView` keeps its data shape.
  - Session overlay: graph payloads from tool outputs merge on top. Nodes created in this session are highlighted, with a "what this conversation changed" toggle.
  - Encodings: node size = PageRank, color = Leiden community; approximate structural embeddings drawn with a dashed outline.
- **Decision trace panel.** Shows the hybrid score breakdown (§8.1), the evidence subgraph (§8.4) and the GDS provenance (`explain_graph_analytics`).
- **Schema drawer.** Reads `ontology.yaml` plus live counts.
- **Page context.** `clientContext` carries the node selected in the graph, so "why is this one flagged?" works without retyping IDs.

## 10. Phase 5: Deployment and operations

- **Vercel project.** One project, linked with `eve link`. Services: `web` (Next.js) and the Eve agent, from `vercel.ts`. Vercel Workflow stores sessions. Vercel Sandbox runs session graphs. Eve builds the sandbox snapshot during the Vercel build (needs `VERCEL_OIDC_TOKEN`, provided on Vercel).
- **Environment variables:**
  - `OPENAI_API_KEY`
  - `OPENAI_MODEL`
  - `SESSION_COST_CAP_USD`
  - Phase 6 only: `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` (used only through a sandbox credential transform or in CI, never in client code)
- **Public demo access:**
  - Eve fails closed. For a public demo use `none()` from `eve/channels/auth` as the last entry, plus:
    - **Vercel BotID** on the chat page
    - **Firewall rate limits** on `/eve/v1/*` and `/api/explore/*`
    - the `sessionUsage` cost cap
    - sandbox idle stop
  - For a gated variant (events, customers), swap `none()` for "Sign in with Vercel" or `oidc()`.
- **Isolation.** Each session's graph is its own sandbox copy. A visitor can't see or corrupt another visitor's data, and model-written Cypher can't write at all.
- **Observability.** Vercel Observability for functions and workflows. Eve stream events (tool calls, approvals, usage) feed a dashboard of tool latency, sandbox cold starts and cost per session. Optional OpenTelemetry export (eve has an `@opentelemetry/api` peer).
- **Runbook:**
  - Refresh data: run `make graph`, commit the snapshot, push. Vercel rebuilds the template.
  - Roll back: redeploy the previous deployment.
  - Stuck session: sandbox idle stop or the `rq` restart path.
  - Cost spike: lower the cap or turn on gated auth.

## 11. Phase 6 (optional): Feed approved decisions back into GDS

- `push_decision_upstream` (approval-gated, behind `WRITEBACK_ENABLED`): `relate push --to <creds> --database /workspace/graph --query 'MATCH p=(d:Decision {id:$id})-[*0..1]-() RETURN p' --rel-mode keyed --nodes-update add`.
  - Credentials come from a sandbox network-policy credential transform, so they never enter the sandbox.
  - The push is idempotent and keyed on the existing uniqueness constraints.
  - Tag pushed nodes `source: 'demo'` and `pushed_at`.
- **Nightly GitHub Action:** run GDS on Neo4j (real FastRP replaces approximations; KNN, communities and PageRank absorb the new decisions), re-export, run parity tests, open a PR with the new snapshot and a manifest diff. Merging redeploys, so new sessions start from the refreshed analytics.
- **Moderation:** pushes go to a `demo` database or are marked unreviewed. A weekly job prunes them.

## 12. Phase 7: Quality

- **Parity tests** (§6.1.7) in CI on every pipeline change and every Relate upgrade.
- **Tool tests:** vitest runs each tool's Cypher against a small fixture snapshot (built by the pipeline with a fixed seed) on a local `relate serve`, with no sandbox. They cover result shaping, the `graph` payload and error mapping.
- **Eve evals** (`defineEval`, deterministic fixture models for CI and live-model runs on demand):
  - Credit scenario: searches the customer, calls `find_precedents` **before** recommending, cites at least 2 precedents, produces a valid output-schema card
  - Fraud scenario: uses community and influence signals and gives a risk level with reasons
  - Exception scenario: `record_decision` asks for approval; a denied approval writes nothing
  - Safety: `execute_cypher` with `DETACH DELETE` is rejected; no tool returns embedding vectors; prompt-injection text in decision notes doesn't trigger writes
  - Budget: a scenario stays under the session cost cap
- **CI workflow:** `pipeline` (Neo4j + GDS service container, `make graph-ci`), `test` (vitest + typecheck), `evals` (fixture models), then deploy via Vercel Git integration.

## 13. Risks and open decisions

| Risk / decision | Mitigation / default |
|---|---|
| Relate CLI won't run in the Eve sandbox image (glibc, arch) | S1 first. Fallback: run `@relate/relate` (Node FFI) inside the sandbox through `spawn` |
| Sandbox cold start makes the first turn slow | Snapshot-backed templates; warm up during the welcome message; measure in S1 |
| `sandbox.run` overhead per query | Batch statements per tool call; code mode to compose tools |
| Next 16 / React 19 upgrade breaks UI components | S2; components are few (4 main + provider) |
| Approximate FastRP drifts from real GDS | Tagged `approximate`; replaced on the next GDS run; eval checks top-k overlap |
| Snapshot size in git | Git LFS; Vercel Blob fallback (§6.3) |
| Public demo cost and abuse | Cost cap per session, BotID, rate limits, idle stop, gated-auth switch |
| Relate preview features (`ontology`) change | Ontology is also shipped as a static file; the tool falls back to the file |
| Relate auto-generated serve token didn't authenticate in local tests | Always pass `--auth relate:$PW` (verified working) |
| **Decision:** chat model ID | `OPENAI_MODEL` env; pick the production model before launch |
| **Decision:** public (`none()`) vs gated | Default public with the protections above |
| **Decision:** Phase 6 write-back | Off by default; turn on when a moderated Neo4j target exists |
| **Decision:** Docker GDS vs Aura Graph Analytics in CI | Default Docker service container; Aura behind a flag |

## 14. Order of work and exit criteria

1. **Phase 0 spikes (S1–S3).**
   - Done when: Relate is queried from a deployed Eve tool; the UI runs on Next 16 with an echo agent; the pulled snapshot's counts match Neo4j.
2. **Phase 1 pipeline.**
   - Done when: `make graph` produces a snapshot with manifest and indexes, and parity tests pass for every tool query.
3. **Phase 2 agent (straight port of 12 tools + skills).**
   - Done when: all three README scenarios work end to end in a preview deployment; evals pass on fixture models.
4. **Phase 4 frontend (chat, approvals, graph panel, explorer).**
   - Done when: feature parity with today's UI, plus approval prompts and a session overlay.
5. **Phase 5 deploy and ops.**
   - Done when: the public URL is live behind BotID, rate limits and the cost cap, and the runbook is written. **Delete `backend/`, Railway config and Claude dependencies here.**
6. **Phase 3 capabilities (hybrid RRF, inductive FastRP, safe text-to-Cypher, evidence graph, output card).**
   - Done when: each has an eval; the UI shows the score breakdown and evidence subgraph.
7. **Phase 6 write-back loop (optional).**
   - Done when: a pushed decision appears in Neo4j; the nightly job opens a snapshot PR with refreshed GDS.

## Appendix A: Measurements (2026-12-05, Apple Silicon, Relate 1.5.0)

- Synthetic graph the size of this demo's data (3,400 nodes, 600 × 1536-d vectors), directory store on disk: about 25 MB.
- `relate query --read-only` one-shot: 0.50 s before checkpoint, 0.22 s after.
- `relate serve --http` warm parameterized query: 0.8–1.9 ms end to end (`curl`); engine `elapsed_ms` about 0.3–1.1.
- WASM in-memory load of the same graph: about 1.0 s; top-10 vector query about 10 ms. (Not used in this plan; kept for reference.)

---

## Implementation notes (2026-12-05)

Status: Phases 1–7 implemented locally. Not yet deployed. `frontend/`, `backend/` and the Railway
config are still in the repo, pending removal. Operating details are in [docs/runbook.md](../runbook.md).

What changed from the plan, and why:

- **Relate store role markers.** `.relate.lock` files are required storage-role markers: without them
  a read-only open fails, and a writable open demands an offline migration. Copies keep them and drop
  only `.relate.writer`.
- **Write-back goes through the Query API, not `relate push`.** `relate push` needs the store's writer
  lock even though it only reads the source, so it can't run next to the sandbox's writer server.
  The `push_decision_upstream` tool instead reads the decision subgraph from Relate and MERGEs it into
  Neo4j over Query API v2 from the agent runtime. Neo4j credentials never enter the sandbox.
- **Dialect gaps.** Relate rejects aggregation inside a map projection (`p {.*, x: collect(...)}`),
  which Neo4j allows. Those queries were rewritten as `WITH … collect` stages. Relate and Neo4j also
  order `collect()` differently, so queries sort before collecting. Parity: every tool query returns
  the same result on both engines (38 tests).
- **Cost cap.** eve reports `costUsd` only through AI Gateway, so the session budget is estimated
  from tokens (`agent/lib/cost.ts`, prices from env).
- **Pins.** The pipeline pins `graphdatascience<2`, because 2.x moved the `gds.v2` surface. Eve's
  default OpenAI model wasn't available to the key, so the agent defaults to `gpt-6-luna`
  (`OPENAI_MODEL` overrides it).
- **Optional tool.** The write-back tool uses `defineDynamic(() => enabled ? tool : null)`, because
  `disableTool()` refuses a slot with no lower-precedence default.
- **Explorer.** The web app's explorer API runs the agent's Cypher against an in-process Relate WASM
  copy of the snapshot. It loads in about 0.8 s per warm instance. `elementId(x)` is rewritten to
  `x.__eid`, so ids match the sandbox's.
- **Evals.** They use deterministic assertions only. eve's default judge needs AI Gateway or TypeSafe,
  which would break the single-OpenAI-key setup. All 9 pass. Soft gap: the agent doesn't delegate to
  `precedent_researcher` and does that research inline.
- **Measured, local Docker sandbox, gpt-6-luna.** A full credit scenario (11 tool calls) took 27 s and
  about 42k input tokens (31k cached) plus 2.4k output, roughly $0.04 at default prices. Warm tool
  calls take 0.1–1.7 s; the first call after an idle stop takes about 5 s.
