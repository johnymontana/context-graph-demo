// Hybrid precedent retrieval (plan §8.1), fused inside Relate.
//   semantic   - vector index over Decision.reasoning_embedding (OpenAI)
//   lexical    - fulltext index over the reasoning text
//   structural - vector index over Decision.fast_rp_embedding (GDS FastRP), anchored on the best
//                semantic hit that has graph structure
// The three lists come from native SEARCH clauses (exact top-k) and explain why each precedent
// matched; one `SEARCH ... COMBINE (...) USING WRRF` statement does the fusion in the engine.
// If the server lacks the hybrid-search preview, the same lists are fused here with RRF.
import { embed } from "./embed";
import { fuzzyQuery } from "./lucene";
import type { Progress } from "./progress";
import * as Q from "./queries";
import { type Relate, RelateError, WRITER_PORT } from "./relate";

export const RRF_K = 60;

export type RankedHit = { id: string; score: number; rank: number; eid?: string };
export type FusedPrecedent = {
  id: string;
  fused: number;
  semantic?: { score: number; rank: number };
  lexical?: { score: number; rank: number };
  structural?: { score: number; rank: number };
  why: string[];
  decision?: Record<string, unknown>;
};
type Lists = Record<"semantic" | "lexical" | "structural", RankedHit[]>;

const ranked = (rows: Record<string, unknown>[]): RankedHit[] =>
  rows.map((r, i) => ({ id: String(r.id), score: Number(r.score), rank: i + 1, eid: r.eid ? String(r.eid) : undefined }));

/** Client-side reciprocal rank fusion: the fallback when the engine can't fuse. */
export function rrf(lists: Lists, k = RRF_K): FusedPrecedent[] {
  const byId = new Map<string, FusedPrecedent>();
  for (const [method, hits] of Object.entries(lists) as [keyof Lists, RankedHit[]][]) {
    for (const h of hits) {
      const p = byId.get(h.id) ?? { id: h.id, fused: 0, why: [] };
      p.fused += 1 / (k + h.rank);
      byId.set(h.id, p);
    }
  }
  return explain([...byId.values()].map((p) => ({ ...p, fused: round(p.fused, 5) })), lists)
    .sort((a, b) => b.fused - a.fused || a.id.localeCompare(b.id));
}

/** Adds per-method ranks and the human-readable reasons from the three lists. */
function explain(fused: FusedPrecedent[], lists: Lists): FusedPrecedent[] {
  const index = Object.fromEntries(
    (Object.keys(lists) as (keyof Lists)[]).map((m) => [m, new Map(lists[m].map((h) => [h.id, h]))]),
  ) as Record<keyof Lists, Map<string, RankedHit>>;
  return fused.map((p) => {
    const out: FusedPrecedent = { ...p, why: [] };
    for (const m of ["semantic", "lexical", "structural"] as const) {
      const h = index[m].get(p.id);
      if (h) out[m] = { score: round(h.score), rank: h.rank };
    }
    if (out.semantic) out.why.push(`similar reasoning (#${out.semantic.rank}, cosine ${out.semantic.score})`);
    if (out.lexical) out.why.push(`shares key terms (#${out.lexical.rank})`);
    if (out.structural) out.why.push(`similar graph position (#${out.structural.rank}, FastRP ${out.structural.score})`);
    if (!out.why.length) out.why.push("ranked by the engine's fused score");
    return out;
  });
}

const round = (x: number, d = 4) => Math.round(x * 10 ** d) / 10 ** d;

export async function findPrecedents(
  relate: Relate,
  opts: { scenario: string; category?: string | null; limit: number; perList?: number; signal?: AbortSignal },
  emit: (p: Progress) => void = () => {},
) {
  const category = opts.category ?? null;
  // Exact search is cheap, so filter by category after a wider pull rather than per index.
  const k = opts.perList ?? (category ? 60 : 20);
  emit({ phase: "Embedding the scenario", step: 1, of: 4 });
  const embedding = await embed(opts.scenario, opts.signal);
  const text = fuzzyQuery(opts.scenario, false) || opts.scenario;

  emit({ phase: "Searching vector and fulltext indexes", step: 2, of: 4 });
  const [sem, lex] = await relate.batch(WRITER_PORT, [
    { statement: Q.PRECEDENTS_SEMANTIC, parameters: { k, embedding, category } },
    { statement: Q.PRECEDENTS_LEXICAL, parameters: { k, text, category } },
  ]);
  const semantic = ranked(sem.rows).slice(0, 20);
  const lexical = ranked(lex.rows).slice(0, 20);
  // Anchor the structural list on the best semantic hit that has a non-zero FastRP vector.
  const anchor = (sem.rows.slice(0, 5).find((r) => r.has_structure)?.id as string | undefined) ?? null;
  emit({
    phase: `Fusing ${anchor ? 3 : 2} ranked lists in Relate (WRRF)`,
    step: 3,
    of: 4,
    detail: `${semantic.length} semantic · ${lexical.length} lexical${anchor ? " · structural anchor found" : ""}`,
    highlight: [...semantic.slice(0, 8), ...lexical.slice(0, 8)].map((h) => h.eid!).filter(Boolean),
  });

  let structural: RankedHit[] = [];
  let fused: FusedPrecedent[];
  let fusion: string;
  const params = { k, embedding, text, category, anchor, pool: Math.max(60, k * 2), limit: opts.limit };
  try {
    const [hybrid, struct] = await relate.batch(WRITER_PORT, [
      { statement: anchor ? Q.PRECEDENTS_HYBRID : Q.PRECEDENTS_HYBRID_TEXT, parameters: params },
      ...(anchor ? [{ statement: Q.PRECEDENTS_STRUCTURAL, parameters: { anchor, k, category } }] : []),
    ]);
    structural = struct ? ranked(struct.rows).slice(0, 20) : [];
    fused = explain(
      hybrid.rows.map((r) => ({ id: String(r.id), fused: round(Number(r.fused), 5), why: [] })),
      { semantic, lexical, structural },
    );
    fusion = "in-engine: Relate SEARCH ... COMBINE (...) USING WRRF";
  } catch (e) {
    // Older servers (or no hybrid-search preview): fuse the lists here.
    if (!(e instanceof RelateError)) throw e;
    if (anchor) structural = ranked(await relate.read(Q.PRECEDENTS_STRUCTURAL, { anchor, k, category })).slice(0, 20);
    fused = rrf({ semantic, lexical, structural }).slice(0, opts.limit);
    fusion = `client-side reciprocal rank fusion, k=${RRF_K} (engine fusion unavailable: ${e.code})`;
  }

  emit({ phase: `Loading ${fused.length} precedents`, step: 4, of: 4 });
  const details = await relate.read(Q.DECISIONS_BY_ID, { ids: fused.map((f) => f.id) });
  const byId = new Map(details.map((r) => [String((r.decision as any).id), r.decision as Record<string, unknown>]));
  for (const f of fused) f.decision = byId.get(f.id);
  return {
    precedents: fused,
    method: {
      fusion,
      exact: "vector top-k is an exact scan in Relate: no approximate-index recall loss",
      lists: { semantic: semantic.length, lexical: lexical.length, structural: structural.length },
      structural_anchor: anchor,
      category,
    },
  };
}
