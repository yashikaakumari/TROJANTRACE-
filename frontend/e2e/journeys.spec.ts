import { readFileSync } from "node:fs";

import { expect, test, type Page } from "@playwright/test";

import { STATE_FILE, type Stack } from "./stack";

const stack = (): Stack => JSON.parse(readFileSync(STATE_FILE, "utf-8")) as Stack;

/** Fail a test on any console error or page error, which includes CSP violations. */
function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

/** The sidebar, so a nav link is not confused with a link of the same name in the page. */
const nav = (page: Page) => page.getByRole("navigation", { name: "Main" });

async function signIn(page: Page, token: string): Promise<void> {
  await page.goto("/login");
  await page.getByLabel("API token").fill(token);
  await page.getByRole("button", { name: "Sign in" }).click();
}

test.describe("Journey A: is this model safe to build on?", () => {
  test("registry, passport, integrity, comparison and evidence", async ({ page }) => {
    const errors = watchErrors(page);
    const { tokens, model } = stack();
    await signIn(page, tokens.admin);
    await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
    await expect(page.getByTestId("role")).toHaveText("admin");
    await expect(page.getByTestId("model-count")).toHaveText("1");
    await expect(page.getByTestId("log-status")).toHaveText("Intact");

    await nav(page).getByRole("link", { name: "Registry" }).click();
    await page.getByRole("link", { name: model.name }).click();
    await expect(page.getByRole("heading", { name: model.name })).toBeVisible();
    await page.getByRole("link", { name: "1.1", exact: true }).click();
    await expect(page.getByTestId("digest")).toHaveText(model.digests["1.1"] ?? "");
    await expect(page.getByTestId("events")).toContainText("model_version_registered");
    await expect(page.getByTestId("events")).toContainText("reviewed by e2e");
    await expect(page.getByText("README.md")).toBeVisible();

    await page.getByRole("link", { name: `All versions of ${model.name}` }).click();
    await page.getByLabel("From").selectOption("1.0");
    await page.getByLabel("To").selectOption("1.1");
    await page.getByRole("button", { name: "Compare" }).click();
    await expect(page.getByTestId("compare-verdict")).toContainText("The versions differ");
    await expect(page.getByRole("heading", { name: "Changed (1)" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Added (1)" })).toBeVisible();

    await nav(page).getByRole("link", { name: "Log integrity" }).click();
    await expect(page.getByTestId("verify-result")).toHaveText("The log is intact.");

    await nav(page).getByRole("link", { name: "Dataset poisoning forensics" }).click();
    await expect(page.getByText("Research grade.")).toBeVisible();
    await expect(page.getByRole("heading", { name: "Where these numbers come from" })).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test.describe("Journey B: a backdoor was found, can it be repaired?", () => {
  test("repair arms with before, after and stability", async ({ page }) => {
    const errors = watchErrors(page);
    await signIn(page, stack().tokens.viewer);
    await expect(page.getByTestId("role")).toHaveText("viewer");
    await nav(page).getByRole("link", { name: "All results" }).click();
    await expect(page.getByRole("main").getByRole("heading", { name: "Evidence", exact: true })).toBeVisible();
    await page.getByRole("main").getByRole("link", { name: "Model repair (H2)" }).click();
    await expect(page.getByRole("heading", { name: "Model repair (H2)" })).toBeVisible();
    const table = page.getByTestId("repair-table");
    await expect(table.locator("tbody tr")).toHaveCount(20);
    const unlearn = table.locator("tr", { hasText: "m3-phrase" }).filter({ hasText: "unlearn_flagged" });
    await expect(unlearn.locator("td").nth(3)).toHaveText("0.00");
    await expect(page.getByRole("heading", { name: "Limitations" })).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test.describe("Journey C: did an update break anything?", () => {
  test("monitoring policies with delay and false alarms", async ({ page }) => {
    const errors = watchErrors(page);
    await signIn(page, stack().tokens.viewer);
    await nav(page).getByRole("link", { name: "Continuous monitoring (H3)" }).click();
    const table = page.getByTestId("policy-table");
    await expect(table.locator("tbody tr")).toHaveCount(4);
    await expect(table.locator("tr", { hasText: "data_aware" })).toContainText("6 of 6");
    await expect(page.getByRole("heading", { name: "What this says about H3" })).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test.describe("Sessions and permissions", () => {
  test("a wrong token is refused", async ({ page }) => {
    await signIn(page, "tt_not-a-real-token-at-all");
    await expect(page.getByRole("main").getByRole("alert")).toContainText("did not accept that token");
    expect(await page.context().cookies()).toEqual([]);
  });

  test("the session cookie is out of reach of page scripts", async ({ page }) => {
    await signIn(page, stack().tokens.viewer);
    await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
    const [cookie] = await page.context().cookies();
    expect(cookie?.httpOnly).toBe(true);
    expect(cookie?.sameSite).toBe("Strict");
    expect(await page.evaluate(() => document.cookie)).toBe("");
  });

  test("a role without a permission sees the refusal", async ({ page }) => {
    await signIn(page, stack().tokens.worker);
    await expect(page.getByTestId("role")).toHaveText("worker");
    await page.goto("/models");
    await expect(page.getByRole("main").getByRole("alert")).toContainText("Your role does not allow this.");
    await page.goto("/evidence/M11");
    await expect(page.getByRole("main").getByRole("alert")).toContainText("lacks permission evidence:read");
  });

  test("signing out clears the session", async ({ page }) => {
    await signIn(page, stack().tokens.viewer);
    await page.getByRole("button", { name: "Sign out" }).click();
    await expect(page.getByText("You are signed out.")).toBeVisible();
    expect(await page.context().cookies()).toEqual([]);
    await page.goto("/models");
    await expect(page).toHaveURL(/\/login/);
  });

  test("pages carry a strict content security policy", async ({ request }) => {
    const response = await request.get("/login");
    const policy = response.headers()["content-security-policy"] ?? "";
    expect(policy).toContain("script-src 'self' 'nonce-");
    expect(policy).toContain("frame-ancestors 'none'");
    expect(response.headers()["x-powered-by"]).toBeUndefined();
  });

  test("a cross-site login post is refused", async ({ request }) => {
    const response = await request.post("/session", { form: { token: stack().tokens.admin } });
    expect(response.status()).toBe(403);
  });
});
