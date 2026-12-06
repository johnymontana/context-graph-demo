// Per-session memory: the subject under review (so follow-ups resolve without another search)
// and the retrievals made this session (written as evidence when a decision is recorded).
import { createHash } from "node:crypto";
import { defineState } from "eve/context";

export type Subject = { kind: "customer" | "account" | "decision"; id: string; name?: string };
export type Retrieval = { id: string; name: string; input_hash: string; at: string; decision_ids: string[] };

export const subject = defineState<Subject | null>("context-graph.subject", () => null);
export const retrievals = defineState<Retrieval[]>("context-graph.retrievals", () => []);

export const hashInput = (input: unknown) =>
  createHash("sha256").update(JSON.stringify(input)).digest("hex").slice(0, 16);

/** Never let state bookkeeping fail a tool (e.g. in unit tests there is no eve context). */
export function safely(fn: () => void) {
  try {
    fn();
  } catch {
    /* no eve context */
  }
}

export function setSubject(s: Subject) {
  safely(() => subject.update(() => s));
}

export function currentSubject(): Subject | null {
  try {
    return subject.get();
  } catch {
    return null;
  }
}

export function noteRetrieval(callId: string | undefined, name: string, input: unknown, decisionIds: string[]) {
  if (!callId) return;
  safely(() =>
    retrievals.update((rs) =>
      [...rs, { id: callId, name, input_hash: hashInput(input), at: new Date().toISOString(), decision_ids: decisionIds }].slice(-40),
    ),
  );
}

export function sessionRetrievals(): Retrieval[] {
  try {
    return retrievals.get();
  } catch {
    return [];
  }
}
