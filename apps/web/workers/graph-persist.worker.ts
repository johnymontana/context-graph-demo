/// <reference lib="webworker" />
// Writes the OPFS copy of the graph in the background on a first visit, so the next visit reopens
// it instantly. The graph worker answers from memory meanwhile.
import { initWasm, isComplete, loadSnapshot, PREVIEW, RelateDb } from "./load-snapshot";

declare const self: DedicatedWorkerGlobalScope;

self.onmessage = async (ev: MessageEvent<{ key: string }>) => {
  const t0 = performance.now();
  try {
    await initWasm();
    const db = await RelateDb.open(`opfs://${ev.data.key}`, false, PREVIEW);
    if (!isComplete(db)) {
      db.reset();
      await loadSnapshot(db);
    }
    db.free();
    self.postMessage({ ok: true, ms: Math.round(performance.now() - t0) });
  } catch (e) {
    self.postMessage({ ok: false, error: e instanceof Error ? e.message : String(e) });
  }
};
