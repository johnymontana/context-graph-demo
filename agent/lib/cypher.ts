// Safe text-to-Cypher (plan §8.3): ground on the ontology, EXPLAIN on the read-only server,
// hand warnings back to the model for one repair step, execute with a row cap.
import type { Notification, Relate } from "./relate";

export const ROW_CAP = 50;

// Fast, friendly rejection before touching the server. The read-only server is the real fence.
const WRITE = /\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b|\bCALL\s+(db\.(create|index\.fulltext\.create|ontology\.(set|drop|apply))|dbms\.|apoc\.)/i;

export type CypherOutcome =
  | { status: "rejected"; reason: string }
  | { status: "needs_repair"; notifications: Notification[]; hint: string }
  | { status: "error"; code: string; message: string; hint: string }
  | { status: "ok"; rows: Record<string, unknown>[]; row_count: number; truncated: boolean; notifications: Notification[] };

const stripComments = (q: string) => q.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
const stripStrings = (q: string) => q.replace(/'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"/g, "''");

export async function runUntrusted(
  relate: Relate,
  cypher: string,
  parameters: Record<string, unknown>,
  opts: { acceptWarnings?: boolean } = {},
): Promise<CypherOutcome> {
  const code = stripStrings(stripComments(cypher));
  if (WRITE.test(code)) {
    return { status: "rejected", reason: "Only read queries are allowed: the graph is read-only for custom Cypher. Use record_decision to write." };
  }
  if (/^\s*(EXPLAIN|PROFILE)\b/i.test(code)) cypher = cypher.replace(/^\s*(EXPLAIN|PROFILE)\s+/i, "");
  try {
    const plan = await relate.untrusted(`EXPLAIN ${cypher}`, parameters);
    const warnings = plan.notifications.filter((n) => n.severity === "WARNING");
    if (warnings.length && !opts.acceptWarnings) {
      return {
        status: "needs_repair",
        notifications: warnings,
        hint: "Fix the query using the remedies (check names against get_schema), or call again with accept_warnings=true if the warning is intended.",
      };
    }
    const res = await relate.untrusted(cypher, parameters);
    return {
      status: "ok",
      rows: res.rows.slice(0, ROW_CAP),
      row_count: res.rows.length,
      truncated: res.rows.length > ROW_CAP,
      notifications: res.notifications,
    };
  } catch (e: any) {
    const msg = String(e?.message ?? e);
    const readOnly = /read.?only|not allowed|write/i.test(msg);
    return {
      status: "error",
      code: String(e?.code ?? "error"),
      message: msg.slice(0, 800),
      hint: readOnly ? "Writes are rejected by the read-only server." : "Fix the syntax or names (see get_schema) and retry once.",
    };
  }
}
