import { defineConfig, devices } from "@playwright/test";

/**
 * The demo recording (deploy/demo/record.sh), run on demand against the
 * Compose stack, never in CI. TLS errors are ignored only because Chromium
 * does not read Caddy's private CA from a file; deploy/smoke.sh checks the
 * certificate chain against that CA on the same stack.
 */
const size = { width: 1280, height: 800 };

export default defineConfig({
  testDir: "e2e",
  testMatch: "demo.spec.ts",
  outputDir: "demo-results",
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  timeout: 180_000,
  use: {
    ...devices["Desktop Chrome"],
    baseURL: process.env.TT_DEMO_URL ?? "https://localhost:8443",
    ignoreHTTPSErrors: true,
    viewport: size,
    video: { mode: "on", size },
    launchOptions: { slowMo: 250 },
    trace: "off",
  },
});
