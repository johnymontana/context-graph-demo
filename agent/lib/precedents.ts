// Hybrid precedent retrieval (plan §8.1): three ranked lists fused with reciprocal rank fusion.
//   semantic   - vector index over Decision.reasoning_embedding (OpenAI)
//   lexical    - fulltext index over reasoning text
//   structural - vector index over Decision.fast_rp_embedding (GDS FastRP), anchored on the best
//                semantic hit that has graph structure
import { embed } from "./embed";
import { fuzzyQuery } from "./lucene";
import * as Q from "./queries";
import { type Relate, WRITER_PORT } from "./relate";

export const RRF_K = 60;

export type RankedHit = { id: string; score: number; rank: number };
export type FusedPrecedent = {
  id: string;
  fused: number;
  semantic?: { score: number; rank: number };
  lexical?: { score: number; rank: number };
  structural?: { score: number; rank: number };
  why: string[];
  decision?: Record<string, unknown>;
};

const ranked = (rows: Record<string, unknown>[]): RankedHit[] =>
  rows.map((r, i) => ({ id: String(r.id), score: Number(r.score), rank: i + 1 }));

export function rrf(lists: Record<"semantic" | "lexical" | "structural", RankedHit[]>, k = RRF_K): FusedPrecedent[] {
  const byId = new Map<string, FusedPrecedent>();
  for (const [method, hits] of Object.entries(lists) as [keyof typeof lists, RankedHit[]][]) {
    for (const h of hits) {
      const p = byId.get(h.id) ?? { id: h.id, fused: 0, why: [] };
      p.fused += 1 / (k + h.rank);
      p[method] = { score: round(h.score), rank: h.rank };
      byId.set(h.id, p);
    }
  }
  for (const p of byId.values()) {
    p.fused = round(p.fused, 5);
    if (p.semantic) p.why.push(`similar reasoning (#${p.semantic.rank}, cosine ${p.semantic.score})`);
    if (p.lexical) p.why.push(`shares key terms (#${p.lexical.rank})`);
    if (p.structural) p.why.push(`similar graph position (#${p.structural.rank}, FastRP ${p.structural.score})`);
  }
  return [...byId.values()].sort((a, b) => b.fused - a.fused || a.id.localeCompare(b.id));
}

const round = (x: number, d = 4) => Math.round(x * 10 ** d) / 10 ** d;

export async function findPrecedents(
  relate: Relate,
  opts: { scenario: string; category?: string | null; limit: number; perList?: number; signal?: AbortSignal },
) {
  const k = opts.perList ?? 20;
  const category = opts.category ?? null;
  const embedding = await embed(opts.scenario, opts.signal);
  const lex = fuzzyQuery(opts.scenario, false) || opts.scenario;
  // One sandbox round trip for the two independent searches.
  const [sem, lexical] = await relate.batch(WRITER_PORT, [
    { statement: Q.PRECEDENTS_SEMANTIC, parameters: { k: k + 10, embedding, category } },
    { statement: Q.PRECEDENTS_LEXICAL, parameters: { k, text: lex, category } },
  ]);
  const semantic = ranked(sem.rows.slice(0, k));
  // Anchor the structural search on the best semantic hit that has a non-zero FastRP vector.
  let structural: RankedHit[] = [];
  let anchor: string | null = null;
  for (const hit of semantic.slice(0, 5)) {
    const rows = await relate.read(Q.PRECEDENTS_STRUCTURAL, { anchor: hit.id, k, category });
    if (rows.length) {
      anchor = hit.id;
      structural = ranked(rows);
      break;
    }
  }
  const fused = rrf({ semantic, lexical: ranked(lexical.rows), structural }).slice(0, opts.limit);
  const details = await relate.read(Q.DECISIONS_BY_ID, { ids: fused.map((f) => f.id) });
  const byId = new Map(details.map((r) => [String((r.decision as any).id), r.decision as Record<string, unknown>]));
  for (const f of fused) f.decision = byId.get(f.id);
  return {
    precedents: fused,
    method: {
      fusion: `reciprocal rank fusion, k=${RRF_K}`,
      lists: { semantic: semantic.length, lexical: lexical.rows.length, structural: structural.length },
      structural_anchor: anchor,
      category,
    },
  };
}
