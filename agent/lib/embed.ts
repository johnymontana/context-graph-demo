// Text embeddings for query-time search and new decisions. Runs in the agent runtime (not the
// sandbox), calling OpenAI directly with OPENAI_API_KEY: the same model and dimensions the
// pipeline used, so query vectors are comparable with the snapshot's.
//
// EMBED_MODE=hash returns deterministic pseudo-embeddings (tests and offline evals).

import { createHash } from "node:crypto";

export const EMBEDDING_MODEL = process.env.OPENAI_EMBEDDING_MODEL ?? "text-embedding-3-small";
export const EMBEDDING_DIMENSIONS = 1536;

const cache = new Map<string, number[]>();

export function hashEmbedding(text: string, dims = EMBEDDING_DIMENSIONS): number[] {
  // xorshift seeded from sha256(text); Box-Muller to gaussian; L2-normalised.
  const seed = createHash("sha256").update(text).digest();
  let s = seed.readUInt32LE(0) || 1;
  const rnd = () => {
    s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return (s + 1) / 4294967297;
  };
  const v = Array.from({ length: dims }, () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd()));
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}

export async function embed(text: string, signal?: AbortSignal): Promise<number[]> {
  const key = text.trim();
  const hit = cache.get(key);
  if (hit) return hit;
  let vec: number[];
  if (process.env.EMBED_MODE === "hash" || !process.env.OPENAI_API_KEY) {
    vec = hashEmbedding(key);
  } else {
    const res = await fetch("https://api.openai.com/v1/embeddings", {
      method: "POST",
      headers: { Authorization: `Bearer ${process.env.OPENAI_API_KEY}`, "Content-Type": "application/json" },
      body: JSON.stringify({ model: EMBEDDING_MODEL, input: key, dimensions: EMBEDDING_DIMENSIONS }),
      signal,
    });
    if (!res.ok) throw new Error(`embedding request failed: HTTP ${res.status}`);
    vec = ((await res.json()) as { data: { embedding: number[] }[] }).data[0].embedding;
  }
  if (cache.size > 500) cache.clear();
  cache.set(key, vec);
  return vec;
}
