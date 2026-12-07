import { describe, expect, it } from "vitest";
import { approximateFastRP, majorityCommunity, rebounded } from "../agent/lib/inductive";
import { fuzzyQuery } from "../agent/lib/lucene";
import { rrf } from "../agent/lib/precedents";
import { parseRq } from "../agent/lib/relate";
import { graphFrom, slimProperties, slimRows } from "../agent/lib/graph";
import { decisionIdFor } from "../agent/lib/record";
import { costUsd, DEFAULT_PRICES, estimateCostUsd, overResearcherCap, overSessionCap, researcherCapUsd, sessionCapUsd } from "../agent/lib/cost";
import { codeOnly, runUntrusted, withRowCap } from "../agent/lib/cypher";
import { emptySessionView, foldEvents, usage } from "eve/events";
import costCap from "../agent/hooks/cost-cap";
import researcherCap from "../agent/subagents/precedent_researcher/hooks/cost-cap";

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
    expect(estimateCostUsd({ inputTokens: 1_000_000, cacheReadTokens: 0, outputTokens: 0 })).toBeCloseTo(DEFAULT_PRICES.input);
    expect(estimateCostUsd({ inputTokens: 1, cacheReadTokens: 0, outputTokens: 1, costUsd: 0.3 })).toBe(0.3);
  });
  it("cost charges cached input at the cached rate, and the browser and the cap agree", () => {
    const u = { inputTokens: 32_591, cacheReadTokens: 22_232, outputTokens: 2_120 };
    // 10,359 fresh × $0.10 + 22,232 cached × $0.01 + 2,120 output × $0.50, per million tokens
    expect(costUsd(u)).toBeCloseTo(0.0023, 4);
    expect(estimateCostUsd(u)).toBeCloseTo(costUsd(u), 10);
    expect(costUsd(u, { input: 1, cachedInput: 1, output: 1 })).toBeCloseTo(0.034711, 6);
  });
  it("slimRows drops embeddings everywhere but keeps node shape", () => {
    const rows = slimRows([
      { d: { elementId: "n1", labels: ["Decision"], properties: { id: "x", reasoning_embedding: [1, 2] } } },
      { m: { id: "y", fast_rp_embedding: [1] }, v: Array.from({ length: 128 }, () => 0.5), small: [1, 2] },
    ]) as any[];
    expect(rows[0].d).toEqual({ elementId: "n1", labels: ["Decision"], properties: { id: "x" } });
    expect(rows[1]).toEqual({ m: { id: "y" }, v: "[vector: 128 floats]", small: [1, 2] });
  });
});

// ---------- cost cap (agent.ts limits + hooks/cost-cap.ts) ----------

const at = new Date().toISOString();
/** A session view whose usage is the given model runs; `delegated` ones are a subagent's (owner callId). */
function viewWith(runs: { input: number; output: number; delegated?: boolean }[]) {
  const events = [{ type: "session.started", data: {} }, ...runs.map((r) => ({
    type: "usage.recorded",
    data: {
      kind: "model",
      ...(r.delegated ? { owner: { callId: "call-research" } } : {}),
      usage: { inputTokens: r.input, outputTokens: r.output, cacheReadTokens: 0, cacheWriteTokens: 0 },
    },
  }))].map((e, i) => ({ ...e, meta: { position: { line: i + 1, index: 0 }, at, endOfLine: true } }));
  return foldEvents(emptySessionView(), events as any);
}

function runHook(handler: any, event: unknown, view: unknown) {
  const ended: string[] = [];
  handler(event, { view, end: (reason: string) => ended.push(reason), cancel: () => undefined });
  return ended;
}

describe("cost cap", () => {
  it("trips at the session cap on total usage, including a subagent's", () => {
    expect(overSessionCap({ inputTokens: 1_000_000, cacheReadTokens: 0, outputTokens: 1_000 })).toBe(false); // ~$0.10
    expect(overSessionCap({ inputTokens: 5_000_000, cacheReadTokens: 0, outputTokens: 1_000 })).toBe(true); // ~$0.50
    expect(overSessionCap({ inputTokens: 0, cacheReadTokens: 0, outputTokens: 60_000 })).toBe(true);
    expect(researcherCapUsd()).toBeCloseTo(sessionCapUsd() / 4);
    expect(overResearcherCap({ inputTokens: 1_000_000, cacheReadTokens: 0, outputTokens: 1_000 })).toBe(false); // ~$0.10
    expect(overResearcherCap({ inputTokens: 1_300_000, cacheReadTokens: 0, outputTokens: 1_000 })).toBe(true); // ~$0.13
    expect(overResearcherCap({ inputTokens: 0, cacheReadTokens: 0, outputTokens: 15_000 })).toBe(true);
  });

  it("ends the session before a model call once total usage is over the cap (accepting the budget prompt can't buy more)", () => {
    const handler = (costCap.events as any)["model.requested"];
    const event = { type: "model.requested", data: { owner: { turnId: "t1" }, runId: "r2" } };
    expect(runHook(handler, event, viewWith([{ input: 1_250_000, output: 1_000 }]))).toEqual([]); // ~$0.13
    // The parent's own runs are under the cap; the delegated researcher's usage pushes the total over.
    const over = viewWith([{ input: 1_250_000, output: 1_000 }, { input: 3_750_000, output: 5_000, delegated: true }]); // ~$0.50
    expect(usage(over).total.inputTokens).toBe(5_000_000);
    expect(runHook(handler, event, over)).toHaveLength(1);
  });

  it("a researcher ends instead of passing a budget prompt up to the parent", () => {
    const opened = (researcherCap.events as any)["interaction.opened"];
    const budget = { type: "interaction.opened", data: { interactionId: "i1", subject: {}, request: { kind: "budget", prompt: "" } } };
    const approval = { type: "interaction.opened", data: { interactionId: "i2", subject: {}, request: { kind: "approval", prompt: "" } } };
    expect(runHook(opened, budget, viewWith([]))).toHaveLength(1);
    expect(runHook(opened, approval, viewWith([]))).toEqual([]);
    const requested = (researcherCap.events as any)["model.requested"];
    expect(runHook(requested, {}, viewWith([{ input: 1_300_000, output: 1_000 }]))).toHaveLength(1); // ~$0.13
    expect(runHook(requested, {}, viewWith([{ input: 100_000, output: 500 }]))).toEqual([]); // ~$0.01
  });
});

// ---------- custom Cypher: keyword pre-filter and server-side row cap ----------

const neverCalled = { queries: [], untrusted: async () => { throw new Error("must not reach the server"); } } as any;

describe("custom Cypher pre-filter", () => {
  it("treats a comment as a word break, so writes can't hide behind one", async () => {
    for (const q of ["MATCH (n) DETACH/**/DELETE n", "MATCH (n) DETACH/* x */DELETE n", "MATCH (n)//\nSET n.x = 1"]) {
      expect((await runUntrusted(neverCalled, q, {})).status).toBe("rejected");
    }
  });

  it("reads strings before comments: // inside a string, quotes inside a comment", () => {
    expect(codeOnly("MATCH (p) WHERE p.url = 'http://x' DETACH DELETE p")).toMatch(/DETACH DELETE p$/);
    expect(codeOnly("RETURN 1 // it's fine\nDELETE")).toMatch(/\nDELETE$/);
    expect(codeOnly('RETURN "a/*b" AS x /* \'q */ , 2')).toBe(`RETURN "____" AS x ${" ".repeat(8)} , 2`);
    expect(codeOnly("RETURN 'SET' AS s")).not.toMatch(/SET/);
  });

  it("keeps offsets, so positions in the code map back to the statement", () => {
    const q = "MATCH (n) // note\nWHERE n.name = 'a;b' RETURN n; /* end */";
    expect(codeOnly(q)).toHaveLength(q.length);
  });
});

describe("withRowCap", () => {
  it("wraps reads in a LIMITed subquery, keeping CYPHER options outside", () => {
    expect(withRowCap("MATCH (n) RETURN n")).toBe("CALL () {\nMATCH (n) RETURN n\n} RETURN * LIMIT 51");
    expect(withRowCap("CYPHER 25 MATCH (n) RETURN n;")).toBe("CYPHER 25 CALL () {\nMATCH (n) RETURN n\n} RETURN * LIMIT 51");
    expect(withRowCap("MATCH (n) RETURN n // trailing")).toMatch(/\/\/ trailing\n\} RETURN \* LIMIT 51$/);
    expect(withRowCap("CALL db.index.fulltext.queryNodes('x', 'y') YIELD node RETURN node.id AS id")).toMatch(/^CALL \(\) \{/);
  });

  it("leaves statements that can't run in a subquery as written", () => {
    expect(withRowCap("SHOW INDEXES")).toBeNull();
    expect(withRowCap("CALL db.labels()")).toBeNull();
    expect(withRowCap("CALL db.labels() YIELD label")).toBeNull();
    expect(withRowCap("USE neo4j MATCH (n) RETURN n")).toBeNull();
  });
});
