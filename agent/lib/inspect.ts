// Query inspection, shared by the agent (Relate over HTTP in the sandbox) and the web app (Relate
// WASM in a browser worker). Every statement a tool runs is logged with its plan, engine timings and
// notifications, so the UI can show exactly how Relate answered. The log rides on the tool output
// for the UI only: toModelOutput (lib/graph.ts modelView) never passes it to the model.

export type PlanNode = {
  op: string;
  details?: string;
  estRows?: number | null;
  rows?: number | null;
  ms?: number | null;
  dbHits?: number | null;
  children: PlanNode[];
};

export type InspectNotification = {
  code: string;
  title?: string;
  description: string;
  severity: string;
  category?: string;
  remedy?: string;
};

export type QueryLogEntry = {
  /** Order within the tool call, from 1. */
  seq: number;
  statement: string;
  parameters: Record<string, unknown>;
  /** writer (tool-authored), read-only (model-written Cypher) or browser (WASM). */
  server: "writer" | "read-only" | "browser";
  mode: "run" | "profile" | "explain";
  rows: number;
  engineMs?: number;
  roundTripMs?: number;
  notifications: InspectNotification[];
  plan?: PlanNode;
  error?: { code: string; message: string };
};

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const round = (v: number | null, d = 3) => (v === null ? null : Math.round(v * 10 ** d) / 10 ** d);

/** Query API v2 plan (`queryPlan` / `profiledQueryPlan`, Neo4j-shaped) to PlanNode. */
export function fromQueryApiPlan(p: any): PlanNode | undefined {
  if (!p || typeof p !== "object" || typeof p.operatorType !== "string") return undefined;
  const a = p.arguments ?? {};
  return {
    op: p.operatorType.replace(/@\w+$/, ""),
    details: typeof a.Details === "string" ? a.Details : undefined,
    estRows: num(a.EstimatedRows),
    rows: num(p.rows ?? p.records),
    ms: round(num(p.time)),
    dbHits: num(p.dbHits),
    children: (p.children ?? []).map(fromQueryApiPlan).filter(Boolean) as PlanNode[],
  };
}

/** relate-wasm plan (`relate.plan/v1`) to PlanNode. */
export function fromWasmPlan(p: any): PlanNode | undefined {
  const node = p?.root ?? p;
  if (!node || typeof node.operator !== "string") return undefined;
  const walk = (n: any): PlanNode => ({
    op: n.operator,
    details: n.details ?? undefined,
    estRows: num(n.estimated_rows),
    rows: num(n.actual?.rows),
    ms: round(num(n.actual?.time_ms)),
    dbHits: num(n.actual?.db_hits),
    children: (n.children ?? []).map(walk),
  });
  return walk(node);
}

/** Parameters as the UI should see them: vectors collapsed, long strings cut. */
export function slimParams(params: Record<string, unknown> = {}): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(params)) {
    if (Array.isArray(v) && v.length > 24 && v.every((x) => typeof x === "number")) out[k] = `[vector: ${v.length} floats]`;
    else if (Array.isArray(v) && v.length > 40) out[k] = [...v.slice(0, 40), `…(+${v.length - 40})`];
    else if (typeof v === "string" && v.length > 400) out[k] = v.slice(0, 400) + "…";
    else out[k] = v;
  }
  return out;
}

export function slimNotifications(list: any[] | undefined): InspectNotification[] {
  return (list ?? []).slice(0, 12).map((n) => ({
    code: String(n.code ?? ""),
    title: n.title ?? undefined,
    description: String(n.description ?? ""),
    severity: String(n.severity ?? "INFORMATION"),
    category: n.category ?? undefined,
    remedy: n.remedy ?? undefined,
  }));
}

/** True for statements that may be wrapped in PROFILE: reads only, no EXPLAIN/PROFILE prefix. */
export function profilable(statement: string): boolean {
  const s = statement.replace(/\/\/.*$/gm, "").trim();
  if (/^(EXPLAIN|PROFILE|CYPHER)\b/i.test(s)) return false;
  return !/\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP)\b/i.test(s.replace(/'(?:\\.|[^'\\])*'/g, "''"));
}
