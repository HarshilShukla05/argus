import { chromium } from "playwright";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const destination = resolve(process.argv[2] || ".cache/capture");
await mkdir(destination, { recursive: true });
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
const base = `http://127.0.0.1:${process.env.ARGUS_TEST_PORT || 8731}/projects/argus/demo/`;
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  await page.goto(`${base}?test`);
  await page.getByRole("button", { name: "Start demo" }).click();
  await page.getByRole("button", { name: "Play", exact: true }).waitFor({ timeout: 40000 });
  const play = page.getByRole("button", { name: "Play", exact: true });
  await page.getByLabel("Speed").selectOption("0.5");
  const cdp = await page.context().newCDPSession(page);
  const frames = [];
  const acknowledgements = [];
  cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    frames.push({ jpeg: Buffer.from(data, "base64"), time: metadata.timestamp });
    acknowledgements.push(cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {}));
  });
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 86, maxWidth: 1200, maxHeight: 800 });
  await page.waitForTimeout(1000);
  await play.click();
  await page.waitForFunction(() => window.mounted.test.frame().scene.pattern === "MOB_ASSAULT");
  await page.screenshot({ path: resolve(destination, "poster.jpg"), type: "jpeg", quality: 94 });
  await page.getByRole("button", { name: "Replay", exact: true }).waitFor();
  await page.waitForTimeout(1300);
  await cdp.send("Page.stopScreencast");
  await Promise.all(acknowledgements);
  frames.sort((a, b) => a.time - b.time);
  const concat = [];
  let elapsed = 0;
  for (const [index, frame] of frames.entries()) {
    const name = `frame-${String(index).padStart(4, "0")}.jpg`;
    await writeFile(resolve(destination, name), frame.jpeg);
    const duration = Math.max(0.01, (frames[index + 1]?.time ?? frame.time + 1.2) - frame.time);
    concat.push(`file '${name}'`, `duration ${duration.toFixed(5)}`);
    elapsed += duration;
    if (index === frames.length - 1) concat.push(`file '${name}'`);
  }
  await writeFile(resolve(destination, "capture.txt"), concat.join("\n") + "\n");
  console.log(`${frames.length} Chromium frames, ${elapsed.toFixed(2)} seconds`);
  for (const [width, theme] of [[1440, "dark"], [1440, "light"], [375, "dark"], [375, "light"]]) {
    await page.setViewportSize({ width, height: 920 });
    await page.goto(`${base}?test&${theme}`);
    await page.getByRole("button", { name: "Start demo" }).click();
    await page.getByRole("button", { name: "Play", exact: true }).click({ timeout: 30000 });
    await page.waitForFunction(() => window.mounted.test.frame().scene.pattern === "MOB_ASSAULT");
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.screenshot({ path: resolve(destination, `check-${width}-${theme}.png`), fullPage: true });
  }
} finally {
  await browser.close();
}
