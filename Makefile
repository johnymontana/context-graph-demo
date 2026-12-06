# Build-time graph pipeline: Neo4j + GDS -> Relate snapshot for the agent sandbox and the explorer.
#   make graph         docker-up -> generate -> narrate -> embed -> gds -> export -> finalize -> parity
#   make graph-ci      same, against an already running Neo4j (CI service container)
#   make graph-verify  parity tests only, against the existing outputs
# The pipeline's Neo4j settings are PIPELINE_NEO4J_* (NEO4J_* belongs to the agent's optional write-back).
# DATA_SEED and DATA_ANCHOR_DATE are read from the environment by generate, gds and finalize alike.
# EMBED_MODE=hash builds without an OpenAI key (fixture embeddings; semantic search meaningless).
# Narratives come from the committed cache (pipeline/data/decision_narratives.jsonl); only decisions
# whose context changed call OpenAI. NARRATIVE_MODE=cache never calls it, NARRATIVE_MODE=off skips it.

export PIPELINE_NEO4J_BOLT_PORT ?= 17687
export PIPELINE_NEO4J_HTTP_PORT ?= 17474
export PIPELINE_NEO4J_PASSWORD  ?= pipelinepassword
export PIPELINE_NEO4J_URI       ?= bolt://127.0.0.1:$(PIPELINE_NEO4J_BOLT_PORT)
export PIPELINE_NEO4J_HTTP_URL  ?= http://127.0.0.1:$(PIPELINE_NEO4J_HTTP_PORT)
export PIPELINE_NEO4J_USERNAME  ?= neo4j
export PIPELINE_NEO4J_DATABASE  ?= neo4j
export DATA_SEED ?= 42
export DATA_ANCHOR_DATE ?= 2026-11-01T00:00:00
export EMBED_MODE ?= openai

STORE := out/graph
UV := uv run --project pipeline

.PHONY: graph graph-ci graph-verify docker-up docker-down generate narrate embed gds export finalize parity test

graph: docker-up graph-ci

graph-ci: generate narrate embed gds export finalize parity

docker-up:
	docker compose up -d --wait neo4j

docker-down:
	docker compose down

generate:
	$(UV) python pipeline/generate_sample_data.py

narrate:
	$(UV) python pipeline/narrate.py

embed:
	$(UV) python pipeline/embed.py

gds:
	$(UV) python pipeline/gds_refresh.py

export:
	pipeline/export_relate.sh $(STORE)

# PARITY_REQUIRED: a missing Neo4j or store fails the build instead of skipping the parity tests.
parity:
	PARITY_REQUIRED=1 $(UV) pytest pipeline/tests -q

finalize:
	$(UV) python pipeline/finalize.py --store $(STORE)

graph-verify: parity

test:
	npm test
