import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    globalSetup: ["test/global-setup.ts"],
    testTimeout: 30_000,
    hookTimeout: 60_000,
    // One shared Relate writer: run files serially so writes in one file are visible predictably.
    fileParallelism: false,
  },
});
