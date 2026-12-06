#!/usr/bin/env bash
# Pull the whole Neo4j graph (after GDS) into a Relate directory store.
#   pipeline/export_relate.sh OUT_DIR
# Uses PIPELINE_NEO4J_HTTP_URL (default http://127.0.0.1:17474), PIPELINE_NEO4J_USERNAME, PIPELINE_NEO4J_PASSWORD
# (default pipelinepassword) and PIPELINE_NEO4J_DATABASE: the docker-compose.yml defaults.
# A directory store (not .rl) is required: the sandbox serves it read-only beside a writer.
set -euo pipefail
OUT=${1:?usage: export_relate.sh OUT_DIR}
ENV_FILE=$(mktemp)
trap 'rm -f "$ENV_FILE"' EXIT
chmod 600 "$ENV_FILE"
printf 'NEO4J_URI=%s\nNEO4J_USERNAME=%s\nNEO4J_PASSWORD=%s\nNEO4J_DATABASE=%s\n' \
  "${PIPELINE_NEO4J_HTTP_URL:-http://127.0.0.1:${PIPELINE_NEO4J_HTTP_PORT:-17474}}" "${PIPELINE_NEO4J_USERNAME:-neo4j}" \
  "${PIPELINE_NEO4J_PASSWORD:-pipelinepassword}" "${PIPELINE_NEO4J_DATABASE:-neo4j}" > "$ENV_FILE"
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
relate pull --from "$ENV_FILE" \
  --query 'MATCH (n) OPTIONAL MATCH (n)-[r]->(m) RETURN n, r, m' \
  --database "$OUT"
