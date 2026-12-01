import { expect, test } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import type { LiveFrame } from "../src/video";

const localVideo = process.env.ARGUS_TEST_VIDEO;
test("analyzes a local file without uploading it", async ({ page }) => {
  test.skip(!localVideo, "Set ARGUS_TEST_VIDEO to a local, decodable two-person video of at least five seconds.");
  const requests: { url: string; method: string }[] = [];
  const errors: string[] = [];
  page.on("request", (req) => requests.push({ url: req.url(), method: req.method() }));
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("console", (event) => { if (["error", "warning"].includes(event.type())) console.log(event.text()); });
  await page.goto("/projects/argus/demo/?test");
  await page.getByRole("button", { name: "Start demo" }).click();
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeEnabled({ timeout: 35000 });
  expect(requests.some((req) => req.url.includes("/pose/"))).toBe(false);
  await page.getByLabel("Open local video").setInputFiles(localVideo!);
  const stop = page.getByRole("button", { name: "Back to scenarios" });
  await expect(stop).toBeVisible({ timeout: 40000 });
  const run = await page.evaluate(() => (window as any).mounted.test.live() as LiveFrame[]);
  console.log(await page.locator(".status").textContent());
  console.log(`Backend: ${run[0]?.metrics.backend}; analyzed samples: ${run.length}`);
  expect(run.length).toBeGreaterThan(3);
  expect(run.some(({ frame }) => frame.pairs.length > 0)).toBe(true);
  const observed = run.map(({ frame }) => frame.t);
  expect(observed).toEqual([...observed].sort((a, b) => a - b));
  const tracePath = process.env.ARGUS_BROWSER_TRACE;
  if (tracePath) await writeFile(tracePath, JSON.stringify(run, null, 2));
  await stop.click();
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeVisible();
  expect(errors).toEqual([]);
  expect(requests.filter((req) => !req.url.startsWith("blob:"))
    .every((req) => req.method === "GET" && new URL(req.url).origin === new URL(page.url()).origin)).toBe(true);
});

test("requests a webcam only on click and stops every track when closed", async ({ context, page }) => {
  await context.grantPermissions(["camera"]);
  await page.addInitScript(() => {
    const state = (window as any).cameraTest = { calls: 0, track: null };
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      state.calls++;
      const stream = await get(constraints);
      state.track = stream.getVideoTracks()[0];
      return stream;
    };
  });
  await page.goto("/projects/argus/demo/?test");
  await page.getByRole("button", { name: "Start demo" }).click();
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeEnabled({ timeout: 35000 });
  expect(await page.evaluate(() => (window as any).cameraTest.calls)).toBe(0);
  await page.getByRole("button", { name: "Use camera" }).click();
  await expect(page.getByText("Video stays on this device. Nothing is uploaded.")).toBeVisible();
  await expect.poll(() => page.evaluate(() => (window as any).mounted.test.live().length), { timeout: 30000 }).toBeGreaterThan(1);
  expect(await page.evaluate(() => (window as any).cameraTest.calls)).toBe(1);
  await page.getByRole("button", { name: "Close demo" }).click();
  expect(await page.evaluate(() => (window as any).cameraTest.track.readyState)).toBe("ended");
  await expect(page.locator("#demo")).toBeEmpty();
});

test("records real inference through the browser webcam API for an optional camera feed file", async ({ page, context }) => {
  test.skip(!process.env.ARGUS_CAMERA_VIDEO, "Set ARGUS_CAMERA_VIDEO to a locally licensed Y4M video.");
  await context.grantPermissions(["camera"]);
  await page.goto("/projects/argus/demo/?test");
  await page.getByRole("button", { name: "Start demo" }).click();
  await page.getByRole("button", { name: "Use camera" }).click({ timeout: 35000 });
  await expect.poll(() => page.evaluate(() => (window as any).mounted.test.live().length), { timeout: 33000 }).toBeGreaterThan(10);
  const duration = Number(process.env.ARGUS_CAMERA_SECONDS || 12);
  await page.waitForTimeout(duration * 1000);
  const run = await page.evaluate(() => (window as any).mounted.test.live() as LiveFrame[]);
  const cues = run.filter(({ frame }) => frame.pairs.some((pair) => pair.strike));
  console.log(`Analyzed ${run.length} camera observations. ${cues.length} observations contain a geometric cue.`);
  expect(run.some(({ frame }) => frame.pairs.length)).toBe(true);
  const destination = process.env.ARGUS_CAMERA_TRACE;
  if (destination) await writeFile(destination, JSON.stringify(run, null, 2));
  if (cues.length) await expect(page.locator(".recent")).toContainText("Latest projection");
  await page.getByRole("button", { name: "Stop video" }).click();
});
