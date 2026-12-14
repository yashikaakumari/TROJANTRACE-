import { defineConfig, devices } from "@playwright/test";

import { DASHBOARD_URL } from "./e2e/stack";

export default defineConfig({
  testDir: "e2e",
  testIgnore: "demo.spec.ts",
  globalSetup: "./e2e/global-setup.ts",
  globalTeardown: "./e2e/global-teardown.ts",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: Boolean(process.env.CI),
  reporter: [["list"]],
  timeout: 30_000,
  use: {
    baseURL: DASHBOARD_URL,
    trace: "off",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
