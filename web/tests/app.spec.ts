import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
const reply = {
  id: "response-1",
  decision: "answer",
  mode: "openai",
  answer: "Passwords must not be shared. [S1]",
  direct_answer: [{ text: "Passwords must not be shared.", citations: ["S1"] }],
  explanation: [
    { text: "The rule applies to faculty and staff.", citations: ["S1"] },
  ],
  next_steps: [
    {
      text: "Review the source and contact the responsible office.",
      citations: [],
    },
  ],
  contact: null,
  limited_notice: null,
  sources: [
    {
      id: "S1",
      title: "Acceptable Use Policy for Faculty & Staff",
      url: "https://www.wm.edu/offices/ce/policies/",
      sections: ["Passwords"],
      pages: [],
      excerpt: "Passwords must not be shared.",
      office: "IT",
      effective_date: null,
      updated_date: "June 1, 2024",
      reviewed_date: null,
      retrieved_at: "2026-12-15",
    },
  ],
};
test.beforeEach(async ({ page }) => {
  await page.route("**/api/health", (route) =>
    route.fulfill({
      json: {
        status: "ready",
        model: "test-fixture",
        mode: "openai",
        message: "Connected",
        corpus_notice: "Frozen corpus; limited coverage.",
      },
    }),
  );
});
test("desktop conversation, citations, follow-ups, feedback, history and clearing", async ({
  page,
}) => {
  const requests: any[] = [];
  await page.route("**/api/chat", async (route) => {
    requests.push(route.request().postDataJSON());
    await route.fulfill({
      json: { ...reply, id: `response-${requests.length}` },
    });
  });
  await page.goto("/");
  await page
    .getByRole("button", {
      name: "I'm on the faculty. Can I share my W&M password with a colleague?",
      exact: true,
    })
    .click();
  await page
    .getByRole("button", { name: "Send question", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Direct answer", exact: true }),
  ).toBeVisible();
  await page.locator("summary").click();
  await expect(page.getByText("June 1, 2024", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Open official source" }),
  ).toHaveAttribute("href", "https://www.wm.edu/offices/ce/policies/");
  await page
    .getByRole("button", { name: "Helpful answer", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Helpful answer", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await page.getByLabel("Ask a policy question").fill("What about students?");
  await page.getByLabel("Ask a policy question").press("Enter");
  await expect(
    page.getByRole("heading", { name: "Direct answer", exact: true }),
  ).toHaveCount(2);
  expect(requests[1].history).toHaveLength(1);
  const accessibility = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(
    accessibility.violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => ({
        target: n.target,
        summary: n.failureSummary,
      })),
    })),
  ).toEqual([]);
  await page.getByLabel("Save history on this device").check();
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Direct answer", exact: true }),
  ).toHaveCount(2);
  await page
    .getByRole("button", { name: "Clear all conversations", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Clear conversations", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "A little clarity goes a long way." }),
  ).toBeVisible();
  expect(
    await page.evaluate(() =>
      localStorage.getItem("policyqa-conversations-v1"),
    ),
  ).toBeNull();
});
test("mobile topics, keyboard entry, errors, and no horizontal overflow", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/api/chat", (route) =>
    route.fulfill({
      status: 503,
      json: { detail: "The model is unavailable. Please retry." },
    }),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "Housing & residence" }).click();
  await page
    .getByRole("button", {
      name: "How do I request a housing exception?",
      exact: true,
    })
    .click();
  await page.getByRole("button", { name: "Send question" }).click();
  await expect(page.getByRole("alert")).toContainText("unavailable");
  await expect(page.getByLabel("Ask a policy question")).toHaveValue(
    "How do I request a housing exception?",
  );
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  const accessibility = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(
    accessibility.violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => ({
        target: n.target,
        summary: n.failureSummary,
      })),
    })),
  ).toEqual([]);
  await page.screenshot({ path: "test-results/mobile.png", fullPage: true });
});
test("welcome accessibility and setup dialog", async ({ page }) => {
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "A little clarity goes a long way." }),
  ).toBeVisible();
  const accessibility = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(
    accessibility.violations.map((v) => ({
      id: v.id,
      nodes: v.nodes.map((n) => ({
        target: n.target,
        summary: n.failureSummary,
      })),
    })),
  ).toEqual([]);
  await page.screenshot({ path: "test-results/desktop.png", fullPage: true });
  await page.getByRole("button", { name: "Privacy & about this tool" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  const dialogCheck = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(dialogCheck.violations.map((v) => v.id)).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).not.toBeVisible();
});
