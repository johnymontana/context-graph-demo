import { inject } from "vitest";
import { httpTransport, Relate } from "../agent/lib/relate";

const urls = inject("relate");
process.env.RELATE_HTTP_URL = urls.writer;
process.env.RELATE_HTTP_RO_URL = urls.readOnly;
process.env.RELATE_HTTP_AUTH = "relate:test";
process.env.EMBED_MODE = "hash";

export const relate = () => new Relate(httpTransport({ writerUrl: urls.writer, readOnlyUrl: urls.readOnly, auth: "relate:test" }));

let seq = 0;
export const ctx = (over: Record<string, unknown> = {}) =>
  ({
    callId: `call-${Date.now()}-${seq++}`,
    toolName: "test",
    session: { id: "test-session" },
    abortSignal: new AbortController().signal,
    getSandbox: async () => {
      throw new Error("no sandbox in tests");
    },
    ...over,
  }) as any;

type AnyTool = { inputSchema: { parse: (x: unknown) => any }; execute: (i: any, c: any) => Promise<any>; toModelOutput?: (o: any) => any };

/** Validate input like eve does (defaults applied), then run. */
export async function call(tool: unknown, input: unknown, c = ctx()) {
  const t = tool as AnyTool;
  return t.execute(t.inputSchema.parse(input), c);
}

export const modelSees = (tool: unknown, output: unknown) => (tool as AnyTool).toModelOutput!(output);

export async function one<T = Record<string, unknown>>(cypher: string, params: Record<string, unknown> = {}): Promise<T> {
  const rows = await relate().read(cypher, params);
  if (!rows.length) throw new Error(`no rows: ${cypher}`);
  return rows[0] as T;
}
