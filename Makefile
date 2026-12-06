# Build-time graph pipeline: Neo4j + GDS -> Relate snapshot for the agent sandbox and the explorer.
#   make graph         docker-up -> generate -> narrate -> embed -> gds -> export -> finalize -> parity
#   make graph-ci      same, against an already running Neo4j (CI service container)
#   make graph-verify  parity tests only, against the existing outputs
# EMBED_MODE=hash builds without an OpenAI key (fixture embeddings; semantic search meaningless).
# Narratives come from the committed cache (pipeline/data/decision_narratives.jsonl); only decisions
# whose context changed call OpenAI. NARRATIVE_MODE=cache never calls it, NARRATIVE_MODE=off skips it.

NEO4J_BOLT_PORT ?= 17687
NEO4J_HTTP_PORT ?= 17474
NEO4J_PASSWORD  ?= pipelinepassword
export NEO4J_URI      ?= bolt://127.0.0.1:$(NEO4J_BOLT_PORT)
export NEO4J_HTTP_URL ?= http://127.0.0.1:$(NEO4J_HTTP_PORT)
export NEO4J_USERNAME ?= neo4j
export NEO4J_PASSWORD
export NEO4J_DATABASE ?= neo4j
export DATA_SEED ?= 42
export EMBED_MODE ?= openai

STORE := out/graph
UV := uv run --project pipeline

.PHONY: graph graph-ci graph-verify docker-up docker-down generate narrate embed gds export finalize parity test

graph: docker-up graph-ci

graph-ci: generate narrate embed gds export finalize parity

docker-up:
	NEO4J_PASSWORD=$(NEO4J_PASSWORD) docker compose up -d --wait neo4j

docker-down:
	docker compose down

generate:
	$(UV) python pipeline/generate_sample_data.py --seed $(DATA_SEED)

narrate:
	$(UV) python pipeline/narrate.py

embed:
	$(UV) python pipeline/embed.py

gds:
	$(UV) python pipeline/gds_refresh.py

export:
	pipeline/export_relate.sh $(STORE)

parity:
	$(UV) pytest pipeline/tests -q

finalize:
	$(UV) python pipeline/finalize.py --store $(STORE)

graph-verify: parity

test:
	npm test
