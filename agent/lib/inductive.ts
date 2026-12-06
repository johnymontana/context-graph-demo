// Structural embeddings for decisions recorded in a session, without GDS (plan §8.2).
//
// FastRP builds each embedding by propagating random projections over the graph and summing the
// normalised intermediate results with the iteration weights (here [0, 0, 1, 1]). A new node's
// embedding is therefore well approximated by propagating its neighbours' final embeddings one
// more step: the normalised mean of the neighbour vectors. Community is a majority vote of the
// k nearest decisions in FastRP space. Both are tagged approximate; the next GDS run replaces them.

export function approximateFastRP(neighbours: number[][]): number[] | null {
  const vs = neighbours.filter((v) => v.length && v.some((x) => x !== 0));
  if (!vs.length) return null;
  const dim = vs[0].length;
  const sum = new Array<number>(dim).fill(0);
  for (const v of vs) {
    const n = Math.hypot(...v) || 1;
    for (let i = 0; i < dim; i++) sum[i] += v[i] / n;
  }
  const norm = Math.hypot(...sum) || 1;
  return sum.map((x) => x / norm);
}

export function majorityCommunity(neighbours: { community_id: unknown; score: number }[]): number | null {
  const votes = new Map<number, number>();
  for (const n of neighbours) {
    if (n.community_id == null) continue;
    const c = Number(n.community_id);
    votes.set(c, (votes.get(c) ?? 0) + n.score);
  }
  let best: number | null = null;
  let bestScore = -Infinity;
  for (const [c, s] of votes) if (s > bestScore || (s === bestScore && c < (best ?? Infinity))) [best, bestScore] = [c, s];
  return best;
}

/** Cosine on Relate's rebounded scale [0,1], matching GDS KNN's fast_rp_cosine_similarity. */
export function rebounded(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return (1 + dot / (Math.sqrt(na) * Math.sqrt(nb) || 1)) / 2;
}
