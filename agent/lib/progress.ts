// Turns a callback-style progress reporter into an async iterable, so a library function can report
// phases while a streaming tool (`async *execute`) yields them as eve `call.progress` snapshots.

export type Progress = {
  /** Short present-tense phase for the activity label, e.g. "Fusing 3 ranked lists in Relate". */
  phase: string;
  step?: number;
  of?: number;
  /** Element ids the phase touched, so the graph panel can light them up while the call runs. */
  highlight?: string[];
  /** Extra detail for the timeline, e.g. counts. */
  detail?: string;
};

export type ProgressEvent<T> = { progress: Progress } | { done: T };

export async function* withProgress<T>(run: (emit: (p: Progress) => void) => Promise<T>): AsyncGenerator<ProgressEvent<T>> {
  const queue: ProgressEvent<T>[] = [];
  let wake: (() => void) | undefined;
  let failure: { error: unknown } | undefined;
  let finished = false;
  const push = (e: ProgressEvent<T>) => {
    queue.push(e);
    wake?.();
  };
  run((progress) => push({ progress }))
    .then((done) => push({ done }))
    .catch((error) => {
      failure = { error };
      wake?.();
    })
    .finally(() => {
      finished = true;
      wake?.();
    });
  while (true) {
    if (queue.length) {
      const e = queue.shift()!;
      yield e;
      if ("done" in e) return;
      continue;
    }
    if (failure) throw failure.error;
    if (finished) return;
    await new Promise<void>((r) => (wake = r));
    wake = undefined;
  }
}
