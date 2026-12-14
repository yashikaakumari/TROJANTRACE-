import { expect, test, type Page } from "@playwright/test";

/**
 * The demo video: journeys A, B and C against the Compose stack, recorded by
 * deploy/demo/record.sh. Every number on screen comes from the API. The
 * captions are added in the browser for the viewer of the video only.
 */

function token(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set; run deploy/demo/record.sh`);
  return value;
}

const nav = (page: Page) => page.getByRole("navigation", { name: "Main" });

/** A caption bar at the bottom of the page, set through the CSSOM so the page's CSP still holds. */
async function caption(page: Page, text: string, seconds = 3): Promise<void> {
  await page.evaluate((value) => {
    let bar = document.getElementById("demo-caption");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "demo-caption";
      bar.style.cssText =
        "position:fixed;left:0;right:0;bottom:0;z-index:9999;padding:14px 24px;" +
        "background:rgba(15,23,42,.92);color:#f8fafc;font:600 18px/1.4 system-ui,sans-serif;";
      document.body.appendChild(bar);
    }
    bar.textContent = value;
  }, text);
  await page.waitForTimeout(seconds * 1000);
}

async function signIn(page: Page, value: string): Promise<void> {
  await page.goto("/login");
  await caption(page, "TrojanTrace X behind Caddy with HTTPS. Sign in with an API token.", 2);
  await page.getByLabel("API token").pressSequentially(value.slice(0, 12), { delay: 40 });
  await page.getByLabel("API token").fill(value);
  await page.getByRole("button", { name: "Sign in" }).click();
}

async function scrollTo(page: Page, name: string): Promise<void> {
  await page.getByRole("heading", { name }).scrollIntoViewIfNeeded();
}

test("demo: journeys A, B and C", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  // Journey A: is this model safe to build on?
  await signIn(page, token("TT_DEMO_ADMIN_TOKEN"));
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
  await caption(page, "Journey A: is this model safe to build on? The overview reads the registry and the signed passport log.", 4);
  await nav(page).getByRole("link", { name: "Registry" }).click();
  await page.getByRole("link", { name: "demo-lora" }).click();
  await caption(page, "A registered model and its versions. The files are benign placeholders.", 3);
  await page.getByRole("link", { name: "1.1", exact: true }).click();
  await expect(page.getByTestId("digest")).toBeVisible();
  await caption(page, "The Model Health Passport: content digest, files and the append-only event history.", 4);
  await page.getByTestId("events").scrollIntoViewIfNeeded();
  await caption(page, "Every event is hash chained and signed.", 3);
  await page.getByRole("link", { name: "All versions of demo-lora" }).click();
  await page.getByLabel("From").selectOption("1.0");
  await page.getByLabel("To").selectOption("1.1");
  await page.getByRole("button", { name: "Compare" }).click();
  await expect(page.getByTestId("compare-verdict")).toContainText("The versions differ");
  await caption(page, "Comparing two versions file by file: one file changed, one was added.", 4);
  await nav(page).getByRole("link", { name: "Log integrity" }).click();
  await expect(page.getByTestId("verify-result")).toHaveText("The log is intact.");
  await caption(page, "The API re-verifies the whole log: hashes, chain and signatures.", 3);
  await nav(page).getByRole("link", { name: "Dataset poisoning forensics" }).click();
  await caption(page, "Published research results come straight from the repository's result files.", 4);
  await scrollTo(page, "Where these numbers come from");
  await caption(page, "Each page says which runs produced its numbers.", 3);

  // Journey B: a backdoor was found, can it be repaired?
  await page.getByRole("button", { name: "Sign out" }).click();
  await signIn(page, token("TT_DEMO_VIEWER_TOKEN"));
  await expect(page.getByTestId("role")).toHaveText("viewer");
  await caption(page, "Journey B: a backdoor was found, can it be repaired? Signed in as a read-only viewer.", 4);
  await nav(page).getByRole("link", { name: "All results" }).click();
  await expect(page.getByRole("main").getByRole("heading", { name: "Evidence", exact: true })).toBeVisible();
  await page.getByRole("main").getByRole("link", { name: "Model repair (H2)" }).click();
  await expect(page.getByTestId("repair-table")).toBeVisible();
  await caption(page, "Repair arms: attack success before and after repair and after a stability check, and clean accuracy retained, averaged over seeds.", 5);
  await page.getByTestId("repair-table").scrollIntoViewIfNeeded();
  await caption(page, "Benign backdoor targets only; the table is the M11 result file as published.", 4);
  await scrollTo(page, "Limitations");
  await caption(page, "The limits of the evidence are stated next to the numbers.", 3);

  // Journey C: did an update break anything?
  await nav(page).getByRole("link", { name: "Continuous monitoring (H3)" }).click();
  await expect(page.getByTestId("policy-table")).toBeVisible();
  await caption(page, "Journey C: did an update break anything? Monitoring policies compared on detection delay and false alarms.", 5);
  await page.getByTestId("policy-table").scrollIntoViewIfNeeded();
  await caption(page, "From the M12 result file: which policy catches a poisoned update, and how fast.", 4);
  await scrollTo(page, "What this says about H3");
  await caption(page, "TrojanTrace X: detection, forensics, repair and trust, with every number traceable.", 4);

  expect(errors).toEqual([]);
});
