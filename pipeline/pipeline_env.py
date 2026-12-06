"""Build-time settings shared by the pipeline scripts.

The pipeline talks to the local Neo4j + GDS from docker-compose.yml through PIPELINE_NEO4J_* variables, not
NEO4J_*: in the agent, NEO4J_USERNAME / NEO4J_PASSWORD (with NEO4J_QUERY_URL) are the optional write-back
credentials, and a .env holding those must never point the build at another database. The defaults match
docker-compose.yml and the Makefile, so the scripts work against `make docker-up` with no configuration.

DATA_ANCHOR_DATE (the snapshot's logical "now") and DATA_SEED are read from the environment by every step
that uses them (generate, gds, finalize), so the data, GraphBuild.gds_run_at and manifest.json agree.

These read the environment when called, so call them after load_dotenv().
"""

from __future__ import annotations

import os

DEFAULT_ANCHOR_DATE = "2026-11-01T00:00:00"
DEFAULT_SEED = 42


def neo4j_bolt() -> tuple[str, tuple[str, str], str]:
    """(bolt URI, (user, password), database) of the build-time Neo4j."""
    uri = os.getenv("PIPELINE_NEO4J_URI") or f"bolt://127.0.0.1:{os.getenv('PIPELINE_NEO4J_BOLT_PORT', '17687')}"
    auth = (os.getenv("PIPELINE_NEO4J_USERNAME", "neo4j"), os.getenv("PIPELINE_NEO4J_PASSWORD", "pipelinepassword"))
    return uri, auth, os.getenv("PIPELINE_NEO4J_DATABASE", "neo4j")


def anchor_date() -> str:
    return os.getenv("DATA_ANCHOR_DATE", DEFAULT_ANCHOR_DATE)


def data_seed() -> int:
    return int(os.getenv("DATA_SEED", str(DEFAULT_SEED)))


def flag(name: str) -> bool:
    """True when the variable is 1/true/yes (any case)."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}
