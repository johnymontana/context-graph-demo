// Relate client for tools. In the deployed agent, statements run inside the session's sandbox
// through bin/rq (one sandbox.run per call, batched). For tests and local tooling, set
// RELATE_HTTP_URL (and optionally RELATE_HTTP_RO_URL / RELATE_HTTP_AUTH) to talk to a
// `relate serve --http` directly.

import type { RuntimeSandboxSession } from "eve/sandbox";
import { fromQueryApiPlan, type PlanNode, profilable, type QueryLogEntry, slimNotifications, slimParams } from "./inspect";

export const WRITER_PORT = 7401;
export const READ_ONLY_PORT = 7402;
export type Port = typeof WRITER_PORT | typeof READ_ONLY_PORT;

export type Params = Record<string, unknown>;
export type Statement = { statement: string; parameters?: Params };
export type Row = Record<string, unknown>;

export type Notification = {
  code: string;
  title?: string;
  description: string;
  severity: string;
  category?: string;
  /** Relate's suggested fix; the ontology review appends its own. */
  remedy?: string;
};

export type QueryResult = {
  rows: Row[];
  fields: string[];
  notifications: Notification[];
  engineMs?: number;
  plan?: PlanNode;
};

export type BatchTiming = { roundTripMs: number; serverStarted: boolean; serverStartMs: number };

export class RelateError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly retryable = false,
  ) {
    super(message);
    this.name = "RelateError";
  }
}

type RawResponse = { status: number; body: any };

export type ExecOptions = {
  /** Run the statements in one managed transaction: all commit, or none (stops at the first failure). */
  transaction?: boolean;
};

export interface Transport {
  exec(port: Port, statements: Statement[], opts?: ExecOptions): Promise<{ responses: RawResponse[]; timing: BatchTiming }>;
}

type Sandbox = Pick<RuntimeSandboxSession, "run">;

export function sandboxTransport(sandbox: Sandbox): Transport {
  return {
    async exec(port, statements, opts = {}) {
      const t0 = performance.now();
      const payload = statements.map((s) => JSON.stringify({ statement: s.statement, parameters: s.parameters ?? {} }));
      const env: Record<string, string> = { RQ_PAYLOAD: payload.join("\n"), ...(opts.transaction ? { RQ_TX: "1" } : {}) };
      const res = await sandbox.run({ command: `bash bin/rq ${port}`, env });
      const roundTripMs = Math.round(performance.now() - t0);
      if (res.exitCode !== 0) {
        throw new RelateError(`Relate is unavailable (rq exit ${res.exitCode}): ${(res.stderr || res.stdout).slice(0, 500)}`,
          "unavailable", true);
      }
      return { responses: parseRq(res.stdout), timing: { roundTripMs, ...parseHeader(res.stdout) } };
    },
  };
}

function parseHeader(stdout: string) {
  const m = stdout.match(/^#rq started=(\d) start_ms=(\d+)/m);
  return { serverStarted: m?.[1] === "1", serverStartMs: Number(m?.[2] ?? 0) };
}

/** Splits rq output into one response per statement. JSON bodies never contain a raw newline + "#rs ". */
export function parseRq(stdout: string): RawResponse[] {
  const out: RawResponse[] = [];
  const parts = stdout.split(/^#rs /m).slice(1);
  for (const part of parts) {
    const nl = part.indexOf("\n");
    const status = Number(part.slice(0, nl).match(/status=(\d+)/)?.[1] ?? 0);
    const text = part.slice(nl + 1).trim();
    let body: any;
    try {
      body = text ? JSON.parse(text) : {};
    } catch {
      body = { errors: [{ code: "bad_response", message: text.slice(0, 300) }] };
    }
    out.push({ status, body });
  }
  return out;
}

export function httpTransport(opts: { writerUrl: string; readOnlyUrl?: string; auth?: string }): Transport {
  const auth = "Basic " + Buffer.from(opts.auth ?? "relate:relate").toString("base64");
  return {
    async exec(port, statements, execOpts = {}) {
      const base = port === READ_ONLY_PORT ? (opts.readOnlyUrl ?? opts.writerUrl) : opts.writerUrl;
      const url = `${base}/db/neo4j/query/v2`;
      const headers = { "Content-Type": "application/json", Accept: "application/json", Authorization: auth };
      const t0 = performance.now();
      const responses: RawResponse[] = [];
      // Same protocol as bin/rq with RQ_TX=1: the first statement opens the transaction.
      let tx: string | undefined;
      for (const s of statements) {
        const target = execOpts.transaction ? `${url}/tx${tx ? `/${tx}` : ""}` : url;
        const r = await fetch(target, {
          method: "POST",
          headers,
          body: JSON.stringify({ statement: s.statement, parameters: s.parameters ?? {} }),
        });
        const body: any = await r.json().catch(() => ({}));
        responses.push({ status: r.status, body });
        if (!execOpts.transaction) continue;
        if (r.status >= 400 || body?.errors?.length) {
          if (tx) await fetch(`${url}/tx/${tx}`, { method: "DELETE", headers }).catch(() => undefined);
          tx = undefined;
          break;
        }
        tx ??= body?.transaction?.id;
        if (!tx) throw new RelateError("no transaction id in the Query API response", "unavailable");
      }
      if (tx) {
        const r = await fetch(`${url}/tx/${tx}/commit`, { method: "POST", headers });
        if (r.status >= 300) throw new RelateError(`commit failed (HTTP ${r.status}): ${(await r.text()).slice(0, 400)}`, "commit_failed");
      }
      return { responses, timing: { roundTripMs: Math.round(performance.now() - t0), serverStarted: false, serverStartMs: 0 } };
    },
  };
}

const RETRYABLE = /Transient|unavailable|LockClient|Deadlock|50[23]/i;

function toResult(r: RawResponse): QueryResult {
  const err = r.body?.errors?.[0];
  if (err || r.status >= 400) {
    const code = String(err?.code ?? `http_${r.status}`);
    throw new RelateError(String(err?.message ?? `HTTP ${r.status}`), code, RETRYABLE.test(code));
  }
  const fields: string[] = r.body?.data?.fields ?? [];
  const rows: Row[] = (r.body?.data?.values ?? []).map((vals: unknown[]) =>
    Object.fromEntries(fields.map((f, i) => [f, vals[i]])),
  );
  return {
    rows,
    fields,
    notifications: r.body?.notifications ?? [],
    engineMs: r.body?.timings?.elapsed_ms,
    plan: fromQueryApiPlan(r.body?.profiledQueryPlan ?? r.body?.queryPlan),
  };
}

export type BatchOptions = ExecOptions & {
  /** Run reads as PROFILE (the default) so the query log carries the executed plan; writes never are. */
  profile?: boolean;
};

export class Relate {
  lastTiming?: BatchTiming;
  /** Every statement this client ran, for the UI's query inspector. One client per tool call. */
  readonly queries: QueryLogEntry[] = [];
  constructor(private readonly transport: Transport) {}

  /** Runs statements in order on one server; stops at the first failure. Retries once if retryable.
   * With `transaction`, the statements commit together or not at all. */
  async batch(port: Port, statements: Statement[], opts: BatchOptions = {}): Promise<QueryResult[]> {
    const profiled = statements.map((s) => (opts.profile ?? true) && profilable(s.statement));
    const sent = statements.map((s, i) => (profiled[i] ? { ...s, statement: `PROFILE ${s.statement}` } : s));
    for (let attempt = 0; ; attempt++) {
      try {
        const { responses, timing } = await this.transport.exec(port, sent, { transaction: opts.transaction });
        this.lastTiming = timing;
        const results: QueryResult[] = [];
        for (let i = 0; i < Math.min(responses.length, statements.length); i++) {
          try {
            const res = toResult(responses[i]);
            results.push(res);
            this.log(port, statements[i], profiled[i], timing, statements.length, { res });
          } catch (e) {
            this.log(port, statements[i], profiled[i], timing, statements.length, { error: e });
            throw e;
          }
        }
        if (responses.length !== statements.length) {
          // rq stops on a curl failure; treat missing responses as a transient failure.
          throw new RelateError(`expected ${statements.length} responses, got ${responses.length}`, "unavailable", true);
        }
        return results;
      } catch (e) {
        if (attempt === 0 && e instanceof RelateError && e.retryable && port === READ_ONLY_PORT) continue;
        throw e;
      }
    }
  }

  private log(port: Port, s: Statement, profiled: boolean, timing: BatchTiming, n: number,
    out: { res?: QueryResult; error?: unknown }) {
    const err = out.error as { code?: string; message?: string } | undefined;
    this.queries.push({
      seq: this.queries.length + 1,
      statement: s.statement.trim(),
      parameters: slimParams(s.parameters),
      server: port === WRITER_PORT ? "writer" : "read-only",
      mode: profiled ? "profile" : /^\s*EXPLAIN\b/i.test(s.statement) ? "explain" : "run",
      rows: out.res?.rows.length ?? 0,
      engineMs: out.res?.engineMs === undefined ? undefined : Math.round(out.res.engineMs * 1000) / 1000,
      roundTripMs: Math.round(timing.roundTripMs / Math.max(1, n)),
      notifications: slimNotifications(out.res?.notifications),
      plan: out.res?.plan,
      error: err ? { code: String(err.code ?? "error"), message: String(err.message ?? err).slice(0, 600) } : undefined,
    });
  }

  /** Trusted, tool-authored read (served by the writer so it sees this session's writes immediately). */
  async read(statement: string, parameters: Params = {}): Promise<Row[]> {
    return (await this.batch(WRITER_PORT, [{ statement, parameters }], { profile: true }))[0].rows;
  }

  async write(statement: string, parameters: Params = {}): Promise<Row[]> {
    return (await this.batch(WRITER_PORT, [{ statement, parameters }]))[0].rows;
  }

  /** Model-written Cypher: always the read-only server, which rejects writes. */
  async untrusted(statement: string, parameters: Params = {}): Promise<QueryResult> {
    return (await this.batch(READ_ONLY_PORT, [{ statement, parameters }], { profile: true }))[0];
  }
}

type ToolCtx = { getSandbox: () => Promise<Sandbox> };

export async function relateFor(ctx: ToolCtx): Promise<Relate> {
  const url = process.env.RELATE_HTTP_URL;
  if (url) {
    return new Relate(
      httpTransport({ writerUrl: url, readOnlyUrl: process.env.RELATE_HTTP_RO_URL, auth: process.env.RELATE_HTTP_AUTH }),
    );
  }
  return new Relate(sandboxTransport(await ctx.getSandbox()));
}
