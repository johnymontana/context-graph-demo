import { describe, expect, it } from "vitest";
import { approximateFastRP, majorityCommunity, rebounded } from "../agent/lib/inductive";
import { fuzzyQuery } from "../agent/lib/lucene";
import { rrf } from "../agent/lib/precedents";
import { parseRq } from "../agent/lib/relate";
import { graphFrom, slimProperties } from "../agent/lib/graph";
import { decisionIdFor } from "../agent/lib/record";
import { estimateCostUsd } from "../agent/lib/cost";

describe("rrf", () => {
  it("rewards agreement across lists", () => {
    const fused = rrf({
      semantic: [{ id: "a", score: 0.9, rank: 1 }, { id: "b", score: 0.8, rank: 2 }],
      lexical: [{ id: "b", score: 3, rank: 1 }],
      structural: [{ id: "c", score: 0.95, rank: 1 }],
    });
    expect(fused[0].id).toBe("b");
    expect(fused[0].semantic?.rank).toBe(2);
    expect(fused[0].why).toHaveLength(2);
  });
});

describe("inductive FastRP", () => {
  it("is the normalised mean direction and ignores zero vectors", () => {
    const v = approximateFastRP([[1, 0], [0, 2], [0, 0]])!;
    expect(v[0]).toBeCloseTo(Math.SQRT1_2);
    expect(v[1]).toBeCloseTo(Math.SQRT1_2);
    expect(approximateFastRP([[0, 0]])).toBeNull();
  });
  it("majority community is score-weighted with a stable tie-break", () => {
    expect(majorityCommunity([{ community_id: 5, score: 0.9 }, { community_id: 3, score: 0.5 }, { community_id: 3, score: 0.5 }])).toBe(3);
    expect(majorityCommunity([{ community_id: 7, score: 1 }, { community_id: 2, score: 1 }])).toBe(2);
  });
  it("rebounded cosine matches Relate/GDS scale", () => {
    expect(rebounded([1, 0], [1, 0])).toBe(1);
    expect(rebounded([1, 0], [0, 1])).toBe(0.5);
  });
});

describe("helpers", () => {
  it("parseRq splits batched responses", () => {
    const out = parseRq('#rq started=1 start_ms=900\n#rs status=200 query_ms=3\n{"data":{"fields":["x"],"values":[[1]]}}\n#rs status=400 query_ms=1\n{"errors":[{"code":"42N06","message":"bad\\n#rs x"}]}\n');
    expect(out).toHaveLength(2);
    expect(out[0].body.data.values[0][0]).toBe(1);
    expect(out[1].body.errors[0].code).toBe("42N06");
  });
  it("fuzzyQuery escapes Lucene syntax and drops stop words", () => {
    expect(fuzzyQuery('Jesica "Noris" AND (x)')).toBe("Jesica~ Noris~");
    expect(fuzzyQuery("wire transfer", false)).toBe("wire transfer");
  });
  it("slimProperties drops embeddings and shortens", () => {
    const s = slimProperties({ fast_rp_embedding: [1], long: "x".repeat(400), list: Array.from({ length: 12 }, (_, i) => i) });
    expect(s.fast_rp_embedding).toBeUndefined();
    expect(String(s.long).length).toBeLessThan(310);
    expect((s.list as unknown[]).length).toBe(11);
  });
  it("graphFrom drops dangling relationships", () => {
    const g = graphFrom([
      { elementId: "n1", labels: ["A"], properties: {} },
      { elementId: "r1", type: "T", startNodeElementId: "n1", endNodeElementId: "n9", properties: {} },
    ]);
    expect(g.nodes).toHaveLength(1);
    expect(g.relationships).toHaveLength(0);
  });
  it("decision ids are stable per call and UUID-shaped", () => {
    expect(decisionIdFor("c1")).toBe(decisionIdFor("c1"));
    expect(decisionIdFor("c1")).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-a[0-9a-f]{3}-[0-9a-f]{12}$/);
  });
  it("cost estimate uses tokens when costUsd is absent", () => {
    expect(estimateCostUsd({ inputTokens: 1_000_000, cacheReadTokens: 0, outputTokens: 0 })).toBeCloseTo(1.25);
    expect(estimateCostUsd({ inputTokens: 1, cacheReadTokens: 0, outputTokens: 1, costUsd: 0.3 })).toBe(0.3);
  });
});
