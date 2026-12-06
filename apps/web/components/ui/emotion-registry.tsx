"use client";

import createCache, { type EmotionCache } from "@emotion/cache";
import { CacheProvider } from "@emotion/react";
import { useServerInsertedHTML } from "next/navigation";
import { useState } from "react";

// Collects the styles Emotion generates during server rendering and emits them in <head> via
// useServerInsertedHTML. Without this, Emotion inlines <style> tags in the body, which shifts the
// server HTML relative to the client tree (next-themes' script lands where a <style> was) and
// React reports a hydration mismatch.
export function EmotionRegistry({ children }: { children: React.ReactNode }) {
  const [registry] = useState(() => {
    const cache: EmotionCache = createCache({ key: "css" });
    // compat makes <Global> styles go through cache.insert on the server instead of rendering inline.
    cache.compat = true;
    const insert = cache.insert.bind(cache);
    let pending: string[] = [];
    cache.insert = (...args) => {
      const serialized = args[1];
      if (cache.inserted[serialized.name] === undefined) pending.push(serialized.name);
      return insert(...args);
    };
    const flush = () => {
      const names = pending;
      pending = [];
      return names;
    };
    return { cache, flush };
  });

  useServerInsertedHTML(() => {
    const names = registry.flush();
    if (names.length === 0) return null;
    let styles = "";
    for (const name of names) {
      const css = registry.cache.inserted[name];
      if (typeof css === "string") styles += css;
    }
    return (
      <style
        key={names.join(" ")}
        data-emotion={`${registry.cache.key} ${names.join(" ")}`}
        dangerouslySetInnerHTML={{ __html: styles }}
      />
    );
  });

  return <CacheProvider value={registry.cache}>{children}</CacheProvider>;
}
