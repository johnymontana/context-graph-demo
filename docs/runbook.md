# Runbook: context-graph on Relate + eve

The demo runs as one Vercel project with two services:

- **web** (`apps/web`): a Next.js app. It holds the chat UI, the graph panel, the decision trace, the
  query inspector, the Cypher console and the schema drawer. Graph browsing runs in the visitor's
  browser: a Web Worker (`apps/web/workers/graph.worker.ts`) loads the snapshot copy in
  `apps/web/public/graph/` into Relate (WASM), keeps it in OPFS (keyed by `store_sha256`) and answers
  with the agent's own Cypher. The server serves static files only; `scripts/copy-wasm.mjs` copies
  `relate_bg.wasm` to `apps/web/public/relate/` before `next dev` and `next build`.
- **agent** (`agent/`): an eve agent at `/eve/v1/*`. Each conversation gets a Vercel Sandbox, and the
  sandbox serves the snapshot with `relate serve`:
  - port 7401 is the writer, used by the tools;
  - port 7402 is read-only, used for model-written Cypher.

Neo4j is used only at build time, to generate the data and run GDS. The only runtime credential is
`OPENAI_API_KEY`.

```
make graph ─► generate ─► narrate ─► embed ─► gds ─► relate pull ─► finalize ─► agent/sandbox/workspace/graph  (sandbox snapshot)
             └──────────── Neo4j + GDS ──────────┘                          └► apps/web/public/graph/*.jsonl    (explorer copy, loaded in the browser)
```

## Local development

| Command | What runs |
| --- | --- |
| `npm run dev` | The agent alone, in the eve terminal UI (Docker sandbox) |
| `npm run dev:all` | Web and agent behind the Vercel router (`vercel dev --local`) |
| `npm run dev` + `npm run dev:web` | The agent on :2000, plus Next dev proxying `/eve/*` to it (`EVE_DEV_URL`) |
| `npm run chat -- --base http://127.0.0.1:2000 "question"` | A scripted conversation that prints tool calls, timings and token use. Add `--approve` or `--deny` to answer approvals |

Put `OPENAI_API_KEY` in `.env` (see `.env.example`). Docker must be running for the local sandbox.

## Checks

| Command | Covers | Needs |
| --- | --- | --- |
| `npm run typecheck` | Agent, evals, tests, web | — |
| `npm test` | Every tool, against local Relate servers on the committed snapshot (hash embeddings), plus the ontology review of model-written Cypher | `relate` CLI |
| `uv run --project pipeline pytest pipeline/tests/test_ontology.py` | The committed ontology is valid against the Ontology Graph Spec, and its copies agree | — |
| `npm run verify:snapshot` | The store matches `agent/sandbox/workspace/manifest.json`'s `store_sha256`, and the explorer copy (`apps/web/public/graph/manifest.json`) and the bundled `agent/lib/snapshot.generated.ts` carry the same `store_sha256`, `content_sha256` and `built_at` | — |
| `make parity` | Data parity, plus each tool query giving the same result on Neo4j and Relate | Neo4j with the pipeline data loaded, `out/graph`, `relate` |
| `uv run --project pipeline pytest pipeline/tests -q` | Ontology and narration unit tests; the parity tests skip when Neo4j, `out/graph` or `relate` is missing (`make parity` sets `PARITY_REQUIRED=1`, which fails instead) | — |
| `npm run eval` | The eve evals: real model, real sandbox, about 9 sessions, under $1 | `OPENAI_API_KEY`, Docker |

CI (`.github/workflows/ci.yml`) runs typecheck, tool tests, the snapshot check, `eve build`, the
web build, the pipeline lint and the ontology and narration tests on every PR. Evals run on demand
(`evals.yml`, Actions → Evals → Run workflow, optionally with a deployment URL and a tag); the job
fails at once if the `OPENAI_API_KEY` repository secret is missing.

## Rebuilding the graph

```bash
make graph   # docker compose up -d --wait, then generate → narrate → embed → gds → export → finalize → parity
```

Needs Docker, [`uv`](https://docs.astral.sh/uv/), the `relate` CLI (v1.5.0) and `OPENAI_API_KEY` in the
environment or `.env` (or `EMBED_MODE=hash`). `make graph` starts Neo4j itself; `make docker-down` stops it.

- The pipeline reaches Neo4j through `PIPELINE_NEO4J_*` (`URI`, `HTTP_URL`, `USERNAME`, `PASSWORD`,
  `DATABASE`, `BOLT_PORT`, `HTTP_PORT`; see `pipeline/pipeline_env.py`). The defaults match
  `docker-compose.yml` (bolt 17687, HTTP 17474, password `pipelinepassword`), so nothing needs setting.
  They are separate from `NEO4J_*`, which belong to the agent's optional write-back. `make` doesn't read
  `.env`: pass overrides on its command line (`make graph PIPELINE_NEO4J_PASSWORD=…`).
- Inputs are deterministic: `DATA_SEED`, `DATA_ANCHOR_DATE`, and GDS with `concurrency=1` and seed 42.
  Rerunning an unchanged pipeline gives the same data and features. Every `created_at` is derived from
  the entity's own event time (or the anchor date), and `GraphBuild.gds_run_at` is the anchor date, so
  nothing in the store carries the wall clock.
  - `DATA_SEED` and `DATA_ANCHOR_DATE` are environment variables only (the Makefile exports the
    defaults, 42 and `2026-11-01T00:00:00`). `generate`, `gds` and `finalize` all read them, so the data,
    `GraphBuild.gds_run_at` and `manifest.json` agree; the generator has no command-line overrides.
  - `generate` recreates the Neo4j database (`CREATE OR REPLACE DATABASE`, Enterprise) instead of
    deleting nodes. GDS FastRP seeds each node's random vector from its internal id, and ids reused after
    a delete come back in no fixed order. If the database can't be recreated, `generate` fails;
    `GENERATE_ALLOW_DETACH_DELETE=1` deletes nodes instead, at the cost of reproducible GDS results.
  - `relate pull` isn't byte-reproducible (random parquet file names, relationship order). `finalize`
    therefore compares a logical `content_sha256` with the committed manifest; when the graph is
    unchanged it keeps the committed store and `built_at`, so the rebuild produces no diff.
- `generate` also plants four laundering rings: directed cycles of 3–4 accounts whose legs are
  wire/online transfers just under $10,000, a few hours apart, in the 90 days before the anchor date.
  Three were caught: each has a pattern-match alert and a fraud decision, and the first ring's accounts
  are frozen. The fourth was never flagged, so the agent can find it with a live `MATCH TRAIL` query.
  The rings avoid the customers the evals use by name (`PROTECTED_CUSTOMERS`).
- `narrate` rewrites every decision's `reasoning` and `reasoning_summary` as a specific case note
  grounded in the decision's graph context (customer, accounts, transactions, employee, policy, alerts,
  tickets, linked decisions), using an OpenAI chat model (`NARRATIVE_MODEL`, default `gpt-6-luna`).
  - Results are cached in the committed `pipeline/data/decision_narratives.jsonl`, keyed by a hash of
    the model, prompt version and context. Only decisions whose inputs changed call the API.
  - With no API key, or `NARRATIVE_MODE=cache`, a cache miss keeps the templated text.
    `NARRATIVE_MODE=off` skips the step.
  - `NARRATIVE_MAX_USD` (default 5) stops new calls once the estimated spend reaches it. A full rewrite
    of 600 decisions costs about $2.50.
  - Failed calls or a budget stop make `narrate` exit non-zero, so the build stops instead of shipping
    templated text. Finished narratives are already cached, so a rerun only pays for the rest.
    `NARRATIVE_ALLOW_PARTIAL=1` accepts a partial run.
  - Commit the cache file with the snapshot.
- Embeddings are cached in `pipeline/.cache/embeddings.jsonl`, keyed by model and text. Only new text
  costs API calls. `EMBED_MODE=hash` skips the API entirely. The cache isn't committed (1536 floats per
  text): on a machine or CI run without it, every text is embedded again and the floats differ slightly
  from the committed ones, so `finalize` sees a changed graph even when nothing else changed. Rebuild on
  the machine that holds the cache, or treat such a diff as noise.
- `finalize` builds the graph's ontology as a [Neo4j Ontology Graph Spec](https://neo4j.com/docs/ontology-graph-spec/)
  1.1.0 document:
  - nodes with typed properties, vector dimensions, `one_of` value sets, constraints and indexes;
  - one relationship entry per (from, type, to) pattern, including the shapes `record_decision` writes;
  - descriptions from `LABEL_DOCS`, `REL_DOCS` and `PROPERTY_DOCS` (units and ranges from the generator and the data),
    `aliases` from `ALIASES` and id formats from `PATTERNS`, with counts and notes under `extensions.custom`. `finalize`
    fails if any id doesn't match its declared pattern; `test_ontology.py` fails if a node or relationship type loses
    its description or two types share an alias. When the generator adds a label, relationship or property, document
    it there.

  It validates the document against the vendored JSON Schema (`pipeline/ontology-graph-spec-1.1.0.schema.json`) and
  stores it in the snapshot with `CALL db.ontology.set()`. The sandbox servers run with `--preview ontology`, so
  `get_schema` reads it with `CALL db.ontology.get()`. `execute_cypher` reviews model-written Cypher against the bundled copy (`agent/lib/ontology.ts`): it adds the ontology's suggestion to Relate's unknown-name warnings, flags values outside `one_of`, and lets through names the ontology declares but the data doesn't have yet. The browser stores the same document in relate-wasm for the
  schema drawer and the console.
- `finalize` also writes the sandbox snapshot, `ontology.json`, `manifest.json` and
  `agent/lib/snapshot.generated.ts` (the bundled fallback). It writes the explorer copy to `apps/web/public/graph/`:
  `nodes.jsonl`, `rels.jsonl`, `manifest.json` and `ontology.json`. The browser loads these into Relate
  (WASM). Embeddings are dropped from the explorer copy except `Decision.fast_rp_embedding` (rounded to
  5 decimals), which powers similarity search in the browser. Commit all of these together.
  `verify:snapshot` catches a partial commit: a store that doesn't match its manifest, or an explorer
  copy or bundled manifest from another build.
- The rebuild workflow (`graph-nightly.yml`) is **manual only**; its schedule is off. Run it from
  Actions → "Rebuild graph snapshot" → Run workflow. It runs the same pipeline against a Neo4j service
  container and opens a PR (branch `bot/graph-snapshot`) only when the snapshot changes. It needs:
  - the `OPENAI_API_KEY` repository secret; the job fails at once without it, rather than replacing the
    real embeddings with hash vectors;
  - Settings → Actions → General → "Allow GitHub Actions to create and approve pull requests". A PR
    opened with the default token doesn't trigger CI; give `create-pull-request` a PAT or GitHub App
    token if it should.

  Its embedding cache lives in `actions/cache`. If that entry was evicted (7 days unused), the PR body
  says so, and the diff is likely float noise in the embeddings: close the PR.

## Deploying

```bash
eve link     # once: link the Vercel project
eve deploy   # builds the agent (and its sandbox template) and the web service from vercel.ts
```

Set these in the Vercel project. Only the first is required:

- `OPENAI_API_KEY` (required);
- optional `OPENAI_MODEL`;
- optional `SESSION_COST_CAP_USD` and `RESEARCHER_COST_CAP_USD`;
- optional price overrides (`OPENAI_*_USD_PER_M`);
- optional write-back settings.

### Abuse and cost controls

The demo is public, so it relies on layered controls:

1. **BotID** (temporarily off: `BOTID_ENFORCED = false` in `agent/channels/eve.ts`, so the deployed demo can be
   tested with scripted clients; set it back to `true` to restore it):
   - `apps/web/instrumentation-client.ts` attaches the challenge to `POST /eve/v1/session` and `POST /eve/v1/session/*` (eve's routes are singular).
   - `agent/channels/eve.ts` rejects POSTs that fail `checkBotId()`.
   - `EVE_PUBLIC=false` closes the agent to browsers entirely.
2. **Per-session budget**:
   - `limits.sessionUsage` in `agent/agent.ts` pauses a conversation once its estimated cost passes
     `SESSION_COST_CAP_USD` (default $0.50), or after 60k output tokens. eve then offers a budget prompt,
     and accepting it would start a new usage window, so the cap is enforced by a hook as well:
     `agent/hooks/cost-cap.ts` ends the session before any model call once the session's total (subagents
     included) is over the cap. The UI never shows the prompt's Continue button; it shows a "start a new
     conversation" message.
   - Each `precedent_researcher` subagent has its own cap, `RESEARCHER_COST_CAP_USD` (default a quarter of
     the session cap), so one parallel review can't spend several times the session cap.
   - Cost is estimated from token counts at the model's list prices (`DEFAULT_PRICES` in
     `agent/lib/cost.ts`, gpt-6-luna's), because `costUsd` is only reported through AI Gateway. The
     cap and the UI's cost display share those prices, so update them when you change `OPENAI_MODEL`.
     The `OPENAI_*_USD_PER_M` env vars override the cap's prices only.
3. **Firewall rate limit**: add one in the Vercel dashboard (Firewall → Rules), for example:
   - **If** request path starts with `/eve/v1/session` **and** method is `POST` (session creation, prewarm, messages, approvals);
   - **then** rate limit 20 requests per 10 minutes per IP, then deny for 10 minutes.
   - The production project has this rule ("Rate limit agent sessions").
4. **OpenAI project limits**: give the key its own OpenAI project with a monthly budget and a hard
   limit. That is the backstop if everything else fails.
5. **Sandbox**:
   - The network policy is deny-all once Relate is installed.
   - Model-written Cypher runs on the read-only server (port 7402) wrapped as `CALL () { … } RETURN * LIMIT 51`,
     with a 20 s statement timeout, a 64 MB expression memory limit, and an 8 MB / 30 s response cap in `bin/rq`.
     A `RETURN` without `AS` aliases can't be wrapped and is bounded only by those caps.
   - Each session gets its own copy of the snapshot, so writes never leave the session.
   - Idle sandboxes stop after 5 minutes.

### Write-back

This is optional and off by default, and only available on a gated deployment (`EVE_PUBLIC=false`): each push
needs approval, and on the public demo the approver would be an anonymous visitor. To enable it, set:

- `EVE_PUBLIC=false` and `WRITEBACK_ENABLED=true`;
- `NEO4J_QUERY_URL`, the Query API v2 URL of a moderated Neo4j;
- `NEO4J_USERNAME` and `NEO4J_PASSWORD`.

These `NEO4J_*` variables are read only by the agent; the build pipeline uses `PIPELINE_NEO4J_*`.

The `push_decision_upstream` tool then appears. It needs approval for each call and pushes only
decisions the agent recorded (`source: 'agent'`). Credentials stay in the agent runtime and never
enter the sandbox.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `MODEL_CALL_FAILED … model does not exist` | The key can't use the model. Set `OPENAI_MODEL` to one it lists (`/v1/models`) |
| First tool call of a conversation takes 3–6 s | Sandbox cold start: it was created or resumed and Relate warmed up. Later calls take 0.2–1.5 s |
| `Relate is unavailable (rq exit …)` | The server in the sandbox didn't start. Check that `prepare` installed the pinned build (`eve build` logs `Relate v1.5.0 :: {"decisions":600}`) |
| Read-only open fails: "ambiguous legacy storage role" | The store lost its `.relate.lock` role markers. Copy it with `finalize.py`, which drops only `.relate.writer` |
| "Browser graph unavailable" badge | `/relate/relate_bg.wasm` or `/graph/*.jsonl` returned 404. Check that the build ran `scripts/copy-wasm.mjs` (vercel.ts build command) and that `apps/web/public/graph/` is committed |
| Precedent `method.fusion` says "client-side" | The Relate server lacks the hybrid-search preview. `bin/rq` starts both servers with `--preview hybrid-search`; the tool falls back to client-side RRF without it |
| Parity test fails on ordering | Relate and Neo4j order `collect()` differently. Order before collecting (see `agent/lib/queries.ts`) |
| `graphdatascience` attribute errors | The pipeline pins `graphdatascience<2`, because 2.x moved the `gds.v2` API |
| `generate` stops: "CREATE OR REPLACE DATABASE failed" | The Neo4j isn't Enterprise (or the user can't manage databases). Use `docker-compose.yml`'s image, or set `GENERATE_ALLOW_DETACH_DELETE=1` and accept non-reproducible GDS results |
| `narrate` exits 1: "narration incomplete" | Some OpenAI calls failed or `NARRATIVE_MAX_USD` was reached. Rerun (finished narratives are cached), raise the budget, or set `NARRATIVE_ALLOW_PARTIAL=1` |
| `verify:snapshot` fails on `content_sha256` or `built_at` | The snapshot files come from different builds. Rerun `make export finalize` against the loaded Neo4j (or `make graph`) and commit all of its outputs together |
| Conversation ends with a budget message | `SESSION_COST_CAP_USD` was reached and `agent/hooks/cost-cap.ts` ended the session, which is working as intended. Start a new conversation |
