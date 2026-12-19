import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests",
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8000",
    channel: process.env.CI ? undefined : "chrome",
    headless: true,
  },
  reporter: "list",
});
