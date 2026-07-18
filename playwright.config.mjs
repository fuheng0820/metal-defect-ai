import { defineConfig, devices } from "@playwright/test";

const previewUrl = process.env.MATERIALINSPECT_PREVIEW_URL || "http://127.0.0.1:8000";
const previewUser = process.env.MATERIALINSPECT_PREVIEW_USER || "";
const previewPassword = process.env.MATERIALINSPECT_PREVIEW_PASSWORD || "";
const executablePath = process.env.MATERIALINSPECT_PLAYWRIGHT_EXECUTABLE_PATH || "";

export default defineConfig({
  testDir: "./tests",
  outputDir: "test-results",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 15 * 60 * 1000,
  expect: {
    timeout: 10_000,
  },
  reporter: [
    ["line"],
    ["html", { outputFolder: "playwright-report", open: "never" }],
  ],
  use: {
    baseURL: previewUrl,
    headless: true,
    viewport: { width: 1440, height: 1000 },
    httpCredentials:
      previewUser && previewPassword
        ? { username: previewUser, password: previewPassword, send: "always" }
        : undefined,
    trace: "on",
    screenshot: "off",
    video: "off",
    actionTimeout: 15_000,
    navigationTimeout: 45_000,
    launchOptions: executablePath ? { executablePath } : undefined,
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
});
