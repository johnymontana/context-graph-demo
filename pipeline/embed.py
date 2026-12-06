"""Embed decision reasoning and policy descriptions with OpenAI (build time only).

Writes `Decision.reasoning_embedding` and `Policy.description_embedding` (1536-d float lists).
Results are cached by content hash in `pipeline/.cache/embeddings.jsonl`, so reruns only pay for
new or changed text.

EMBED_MODE=hash skips OpenAI and writes deterministic pseudo-embeddings derived from the text.
Use it for CI and test fixtures where no API key is available; semantic search over them is
meaningless, but every shape and index behaves as in production.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
log = logging.getLogger("embed")

MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
DIMENSIONS = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
MODE = os.getenv("EMBED_MODE", "openai")
CACHE = Path(__file__).parent / ".cache" / "embeddings.jsonl"
BATCH = 100

TARGETS = [
    # label, text expression, property
    ("Decision", "d.reasoning", "reasoning_embedding"),
    ("Policy", "coalesce(d.name, '') + ': ' + coalesce(d.description, '')", "description_embedding"),
]


def key(text: str) -> str:
    return hashlib.sha256(f"{MODEL}:{DIMENSIONS}:{text}".encode()).hexdigest()


def load_cache() -> dict[str, list[float]]:
    if not CACHE.exists():
        return {}
    out = {}
    with CACHE.open() as f:
        for line in f:
            row = json.loads(line)
            out[row["k"]] = row["v"]
    return out


def hash_embedding(text: str) -> list[float]:
    rng = random.Random(hashlib.sha256(text.encode()).digest())
    v = [rng.gauss(0, 1) for _ in range(DIMENSIONS)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def embed_openai(texts: list[str]) -> list[list[float]]:
    from openai import OpenAI

    client = OpenAI()
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        chunk = texts[i : i + BATCH]
        resp = client.embeddings.create(model=MODEL, input=chunk, dimensions=DIMENSIONS)
        out.extend(item.embedding for item in resp.data)
        log.info("embedded %s/%s", min(i + BATCH, len(texts)), len(texts))
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD", "password")),
    )
    db = os.getenv("NEO4J_DATABASE", "neo4j")
    cache = load_cache() if MODE == "openai" else {}
    stats = {"mode": MODE, "model": MODEL if MODE == "openai" else "hash", "dimensions": DIMENSIONS}

    for label, text_expr, prop in TARGETS:
        rows = driver.execute_query(
            f"MATCH (d:{label}) WHERE {text_expr} IS NOT NULL RETURN d.id AS id, {text_expr} AS text ORDER BY d.id",
            database_=db,
        ).records
        texts = [r["text"] for r in rows]
        if MODE == "hash":
            vectors = [hash_embedding(t) for t in texts]
            fresh = len(texts)
        else:
            missing = sorted({t for t in texts if key(t) not in cache})
            if missing:
                new = embed_openai(missing)
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                with CACHE.open("a") as f:
                    for t, v in zip(missing, new):
                        cache[key(t)] = v
                        f.write(json.dumps({"k": key(t), "v": v}) + "\n")
            vectors = [cache[key(t)] for t in texts]
            fresh = len(missing)
        driver.execute_query(
            f"UNWIND $rows AS row MATCH (d:{label} {{id: row.id}}) SET d.{prop} = row.v",
            {"rows": [{"id": r["id"], "v": v} for r, v in zip(rows, vectors)]},
            database_=db,
        )
        stats[label] = {"embedded": len(rows), "new": fresh}
        log.info("%s.%s: %s nodes (%s newly embedded)", label, prop, len(rows), fresh)

    driver.close()
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
