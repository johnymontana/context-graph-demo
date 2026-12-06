"use client";
// Page-side handle to the in-browser graph engine (workers/graph.worker.ts): one worker per tab,
// promise-based calls, and a subscribable load status for the "running in your browser" badge.
// A console query that runs too long, or one that traps the WebAssembly instance, replaces the
// worker; the OPFS copy makes the restart cheap.

import { useSyncExternalStore } from "react";
import type { QueryLogEntry } from "../../../agent/lib/inspect";
import type { GraphData } from "./api";

export type { EngineStatus } from "../workers/graph.worker";
import type { EngineStatus } from "../workers/graph.worker";

export type ConsoleResult = {
  rows: Record<string, unknown>[];
  columns: string[];
  truncated?: boolean;
  graph: GraphData;
  inspect: QueryLogEntry;
};

/** How long a console query may run before the engine is restarted. */
export const CONSOLE_TIMEOUT_MS = 20_000;

type Pending = { resolve: (v: any) => void; reject: (e: Error) => void; timer?: ReturnType<typeof setTimeout> };

let worker: Worker | undefined;
let seq = 0;
const pending = new Map<number, Pending>();
let status: EngineStatus = { state: "idle" };
const listeners = new Set<() => void>();

function setStatus(s: EngineStatus) {
  status = s;
  listeners.forEach((l) => l());
}

function settle(id: number): Pending | undefined {
  const p = pending.get(id);
  pending.delete(id);
  if (p?.timer) clearTimeout(p.timer);
  return p;
}

function rejectAll(message: string) {
  for (const id of [...pending.keys()]) settle(id)?.reject(new Error(message));
}

/** Replaces the worker; every call still waiting is rejected with `message`. */
function restart(message: string) {
  worker?.terminate();
  worker = undefined;
  rejectAll(message);
  setStatus({ state: "loading", phase: "Restarting the graph engine" });
  ensure();
}

function ensure(): Worker {
  if (worker) return worker;
  const w = new Worker(new URL("../workers/graph.worker.ts", import.meta.url), { type: "module" });
  worker = w;
  if (status.state === "idle" || status.state === "error") setStatus({ state: "loading", phase: "Starting" });
  w.onmessage = (ev) => {
    if (w !== worker) return;
    const m = ev.data;
    if (m.type === "status") {
      setStatus(m.status);
      if (status.state === "ready" && status.persistKey) persist(status.persistKey);
    } else if (m.type === "result") {
      const p = settle(m.id);
      if (m.ok) p?.resolve(m.value);
      else if (m.trap && status.state === "ready") {
        p?.reject(new Error("The graph engine crashed on that query and has been restarted. Try a smaller query."));
        restart("The graph engine crashed and is restarting. Try again in a moment.");
      } else if (m.trap) {
        p?.reject(new Error(m.error));
        fail(w, m.error); // Trapped while loading: a restart would trap again.
      } else p?.reject(new Error(m.error));
    }
  };
  w.onerror = (e) => fail(w, e.message || "The graph worker failed to start.");
  return w;
}

/** The worker is unusable: fail everything waiting on it; the next call starts a fresh one. */
function fail(w: Worker, error: string) {
  if (w !== worker) return;
  w.terminate();
  worker = undefined;
  rejectAll(`Browser graph unavailable: ${error}`);
  setStatus({ state: "error", error });
}

/** First visit: write the OPFS copy in a second worker once the page is idle, so the next visit opens instantly. */
let persisting = false;
function persist(key: string) {
  if (persisting) return;
  persisting = true;
  const start = () => {
    const w = new Worker(new URL("../workers/graph-persist.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (ev) => {
      if (ev.data.ok) setStatus({ ...status, persisted: true, persistKey: undefined });
      else console.warn("graph cache not written:", ev.data.error);
      w.terminate();
    };
    w.postMessage({ key });
  };
  if ("requestIdleCallback" in window) requestIdleCallback(start, { timeout: 15_000 });
  else setTimeout(start, 3_000);
}

export function call<T>(op: string, args?: unknown, opts: { timeoutMs?: number } = {}): Promise<T> {
  const w = ensure();
  const id = ++seq;
  return new Promise<T>((resolve, reject) => {
    const { timeoutMs } = opts;
    const timer = timeoutMs
      ? setTimeout(() => {
          settle(id)?.reject(new Error(
            `The query ran for more than ${Math.round(timeoutMs / 1000)} s and was stopped, and the graph engine is restarting. ` +
            "Add a LIMIT or narrow the pattern.",
          ));
          restart("The graph engine was restarted after a query timed out. Try again in a moment.");
        }, timeoutMs)
      : undefined;
    pending.set(id, { resolve, reject, timer });
    w.postMessage({ id, op, args });
  });
}

export const engineStarted = () => status.state !== "idle";

/** Starts loading the engine. The page decides when: at once on large screens, on demand on small ones. */
export function startGraphEngine() {
  if (typeof window !== "undefined") ensure();
}

export function useGraphEngineStatus(): EngineStatus {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => status,
    () => status,
  );
}

export const runCypher = (statement: string, params: Record<string, unknown> = {}) =>
  call<ConsoleResult>("run", { statement, params }, { timeoutMs: CONSOLE_TIMEOUT_MS });
