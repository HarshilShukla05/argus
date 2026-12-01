import { defineConfig } from "@playwright/test";
const port = Number(process.env.ARGUS_TEST_PORT || 8731);
export default defineConfig({
  testDir: "./tests",
  timeout: 65000,
  workers: 1,
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    browserName: "chromium",
    launchOptions: {
      executablePath: process.env.CHROMIUM,
      args: [
        "--use-fake-device-for-media-stream",
        ...(process.env.ARGUS_CAMERA_VIDEO ? [`--use-file-for-fake-video-capture=${process.env.ARGUS_CAMERA_VIDEO}`] : []),
        ...(process.env.ARGUS_SOFTWARE_WEBGPU ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader"] : []),
      ],
    },
  },
  webServer: { command: "node tests/server.mjs", port, reuseExistingServer: true },
});
