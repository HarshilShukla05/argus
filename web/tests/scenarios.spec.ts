import { expect, test, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import type { Frame } from "../src/protocol";

async function start(page: Page) {
  await page.goto("/projects/argus/demo/?test");
  await page.getByRole("button", { name: "Start demo" }).click();
  await page.waitForFunction(() => (window as any).mounted || (window as any).startError);
  expect(await page.evaluate(() => (window as any).startError)).toBeUndefined();
}

test("CPython and browser agree on all fields for all four scenarios", async ({ page }) => {
  await start(page);
  for (const name of ["one_on_one", "mob", "hug", "crowd"]) {
    const browser = await page.evaluate((scenario) => (window as any).mounted.test.scenario(scenario) as Promise<Frame[]>, name);
    const expected = (await readFile(new URL(`./reference/${name}.jsonl`, import.meta.url), "utf8")).trim().split("\n").map((s) => JSON.parse(s));
    let max = 0;
    let field = "";
    function compare(actual: any, native: any, path: string) {
      if (typeof native === "number") {
        if (typeof actual !== "number") throw new Error(`Expected number at ${path}`);
        const difference = Math.abs(actual - native);
        if (difference > max) { max = difference; field = path; }
      } else if (native && typeof native === "object") {
        if (!actual || JSON.stringify(Object.keys(actual)) !== JSON.stringify(Object.keys(native))) {
          throw new Error(`Different fields at ${path}`);
        }
        for (const key of Object.keys(native)) compare(actual[key], native[key], `${path}.${key}`);
      } else if (native !== actual) throw new Error(`${path}: ${native} != ${actual}`);
    }
    compare(browser, expected, name);
    console.log(`${name}: ${browser.length} frames, max absolute difference ${max} (${field})`);
    expect(max, field).toBeLessThanOrEqual(1e-6);
  }
});

test("mounts after Start, steps, plays mob to the end, releases focus, and mounts again", async ({ page }) => {
  const requests: string[] = [];
  page.on("request", (req) => requests.push(req.url()));
  await page.goto("/projects/argus/demo/?test");
  expect(requests.filter((url) => url.includes("/demos/argus/"))).toEqual([]);
  await page.getByRole("button", { name: "Start demo" }).click();
  const play = page.getByRole("button", { name: "Play", exact: true });
  await expect(play).toBeEnabled({ timeout: 25000 });
  await page.getByRole("button", { name: "Step", exact: true }).click();
  await expect(page.locator(".clock")).toContainText("0.07 s");
  await page.getByLabel("Speed").selectOption("2");
  await play.click();
  await expect(page.getByRole("button", { name: "Replay", exact: true })).toBeVisible();
  const frame = await page.evaluate(() => (window as any).mounted.test.frame() as Frame);
  expect(frame.frame).toBe(89);
  expect(frame.scene.pattern).toBe("MOB_ASSAULT");
  await page.keyboard.press("Escape");
  expect(await page.evaluate(() => document.activeElement?.id)).toBe("demo");
  const metrics = await page.evaluate(() => ({
    firstFrameMs: (window as any).firstFrameAt - (window as any).startedAt,
    crossOriginIsolated,
    ...(window as any).mounted.test.startup(),
  }));
  console.log(JSON.stringify(metrics));
  expect(metrics.crossOriginIsolated).toBe(false);
  await page.getByRole("button", { name: "Close demo" }).click();
  await expect(page.locator("#demo")).toBeEmpty();
  await page.getByRole("button", { name: "Start demo" }).click();
  await expect(play).toBeEnabled({ timeout: 25000 });
  expect(requests.every((url) => new URL(url).origin === new URL(page.url()).origin)).toBe(true);
});
