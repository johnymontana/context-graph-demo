"use client";
// Page-side handle to the in-browser graph engine (workers/graph.worker.ts): one worker per tab,
// promise-based calls, and a subscribable load status for the "running in your browser" badge.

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

let worker: Worker | undefined;
let seq = 0;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();
let status: EngineStatus = { state: "loading", phase: "Starting" };
const listeners = new Set<() => void>();

function ensure(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("../workers/graph.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === "status") {
      status = m.status;
      listeners.forEach((l) => l());
      if (status.state === "ready" && status.persistKey) persist(status.persistKey);
    } else if (m.type === "result") {
      const p = pending.get(m.id);
      pending.delete(m.id);
      if (m.ok) p?.resolve(m.value);
      else p?.reject(new Error(m.error));
    }
  };
  worker.onerror = (e) => {
    status = { state: "error", error: e.message || "graph worker failed" };
    listeners.forEach((l) => l());
  };
  return worker;
}

/** First visit: write the OPFS copy in a second worker so the next visit opens instantly. */
let persisting = false;
function persist(key: string) {
  if (persisting) return;
  persisting = true;
  const w = new Worker(new URL("../workers/graph-persist.worker.ts", import.meta.url), { type: "module" });
  w.onmessage = (ev) => {
    if (ev.data.ok) {
      status = { ...status, persisted: true, persistKey: undefined };
      listeners.forEach((l) => l());
    } else console.warn("graph cache not written:", ev.data.error);
    w.terminate();
  };
  w.postMessage({ key });
}

export function call<T>(op: string, args?: unknown): Promise<T> {
  const w = ensure();
  const id = ++seq;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ id, op, args });
  });
}

/** Start loading as early as possible (the page calls this on mount). */
export function startGraphEngine() {
  if (typeof window !== "undefined") ensure();
}

export function useGraphEngineStatus(): EngineStatus {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      startGraphEngine();
      return () => listeners.delete(l);
    },
    () => status,
    () => status,
  );
}

export const runCypher = (statement: string, params: Record<string, unknown> = {}) =>
  call<ConsoleResult>("run", { statement, params });
