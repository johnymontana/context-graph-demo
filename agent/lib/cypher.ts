// Safe text-to-Cypher (plan §8.3): EXPLAIN on the read-only server, review the statement against the graph's
// ontology (Neo4j Ontology Graph Spec; see ontology.ts), hand warnings back to the model for one repair step,
// execute with a server-side row cap.
import { slimNotifications } from "./inspect";
import { reviewWithOntology } from "./ontology";
import type { Notification, Relate } from "./relate";

export const ROW_CAP = 50;

// Fast, friendly rejection before touching the server. The read-only server is the real fence.
const WRITE = /\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b|\bCALL\s+(db\.(create|index\.fulltext\.create|ontology\.(set|drop|apply))|dbms\.|apoc\.)/i;

export type CypherOutcome =
  | { status: "rejected"; reason: string }
  | { status: "needs_repair"; notifications: Notification[]; hint: string }
  | { status: "error"; code: string; message: string; hint: string }
  | { status: "ok"; rows: Record<string, unknown>[]; row_count: number; truncated: boolean; notifications: Notification[]; ontology_notes?: Notification[] };

// Strings, quoted identifiers and comments in one left-to-right scan, so whichever starts first wins:
// `'http://x'` stays a string and `// it's` stays a comment.
const LEXEMES = /'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:``|[^`])*`|\/\/[^\n]*|\/\*[\s\S]*?\*\//g;

/** The statement with string contents blanked and comments turned into spaces, keeping every offset
 * (so DETACH, an empty block comment, DELETE still reads as two words). Quoted identifiers stay as written. */
export function codeOnly(cypher: string): string {
  return cypher.replace(LEXEMES, (m) => {
    if (m.startsWith("//") || m.startsWith("/*")) return m.replace(/[^\n]/g, " ");
    if (m.startsWith("`")) return m;
    return m[0] + "_".repeat(m.length - 2) + m[0];
  });
}

const CYPHER_PREFIX = /^\s*CYPHER(?:\s+(?:\d+(?:\.\d+)?|[\w.]+\s*=\s*\w+))*\s+/i;

/** The statement as a subquery with an outer LIMIT, so Relate stops at ROW_CAP + 1 rows instead of
 * building and sending the whole result (RETURN * lists the columns alphabetically). Null when the
 * statement can't run inside CALL { }: SHOW, USE and TERMINATE commands and standalone procedure calls
 * (CALL proc() without RETURN). Those, and statements returning an expression without AS, run as
 * written, bounded by the read-only server's timeout and bin/rq's response-size cap. */
export function withRowCap(cypher: string): string | null {
  const code = codeOnly(cypher);
  const prefix = code.match(CYPHER_PREFIX)?.[0] ?? "";
  const rest = code.slice(prefix.length);
  if (/^\s*(SHOW|USE|TERMINATE)\b/i.test(rest)) return null;
  if (/^\s*CALL\s+[\w`]/i.test(rest) && !/\bRETURN\b/i.test(rest)) return null;
  const end = code.match(/;\s*$/)?.index ?? cypher.length;
  // Newlines around the body: a trailing // comment must not swallow the closing brace.
  return `${cypher.slice(0, prefix.length)}CALL () {\n${cypher.slice(prefix.length, end).trim()}\n} RETURN * LIMIT ${ROW_CAP + 1}`;
}

export async function runUntrusted(
  relate: Relate,
  cypher: string,
  parameters: Record<string, unknown>,
  opts: { acceptWarnings?: boolean } = {},
): Promise<CypherOutcome> {
  const code = codeOnly(cypher);
  if (WRITE.test(code)) {
    return { status: "rejected", reason: "Only read queries are allowed: the graph is read-only for custom Cypher. Use record_decision to write." };
  }
  const lead = code.match(/^\s*(EXPLAIN|PROFILE)\b\s*/i);
  if (lead) cypher = cypher.slice(lead[0].length);
  try {
    const plan = await relate.untrusted(`EXPLAIN ${cypher}`, parameters);
    const review = reviewWithOntology(cypher, parameters, plan.notifications);
    // Show the reviewed notifications (ontology remedies included) on the EXPLAIN entry of the query log.
    const explain = relate.queries[relate.queries.length - 1];
    if (explain) {
      const others = plan.notifications.filter((n) => n.severity !== "WARNING");
      explain.notifications = slimNotifications([...review.warnings, ...review.info, ...others]);
    }
    const warnings = review.warnings;
    if (warnings.length && !opts.acceptWarnings) {
      return {
        status: "needs_repair",
        notifications: warnings,
        hint: "Fix the query using the remedies (from Relate's EXPLAIN and the graph's ontology), or call again with " +
          "accept_warnings=true if the warning is intended.",
      };
    }
    const capped = withRowCap(cypher);
    let res;
    try {
      res = await relate.untrusted(capped ?? cypher, parameters);
    } catch (e: any) {
      // A returned expression without AS (RETURN d.id) can't be a subquery column. Run the statement
      // as written instead, bounded by the read-only server's timeout and bin/rq's size cap, and drop
      // the wrapper's failed attempt from the query log.
      if (!capped || !/NoExpressionAlias/.test(String(e?.message))) throw e;
      relate.queries.pop();
      res = await relate.untrusted(cypher, parameters);
    }
    const rows = res.rows.slice(0, ROW_CAP);
    return {
      status: "ok",
      rows,
      row_count: rows.length,
      truncated: res.rows.length > ROW_CAP,
      notifications: res.notifications,
      ...(review.info.length ? { ontology_notes: review.info } : {}),
    };
  } catch (e: any) {
    const msg = String(e?.message ?? e);
    const hint = /ResultTooLarge|QueryTimeout|timed out|timeout/i.test(msg)
        ? "Return fewer and smaller columns (never *_embedding), aggregate, or LIMIT the rows, then retry once."
        : /read.?only|not allowed|write/i.test(msg)
          ? "Writes are rejected by the read-only server."
          : "Fix the syntax or names (see get_schema) and retry once.";
    return { status: "error", code: String(e?.code ?? "error"), message: msg.slice(0, 800), hint };
  }
}
