import fs from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";
import { writeAuditSummary } from "../scripts/browser_audit_report.mjs";

const rootDirectory = process.cwd();
const layoutPath = path.join(rootDirectory, "frontend", "src", "components", "Layout.js");
const screenshotsDirectory = path.join(rootDirectory, "test-results", "screenshots");
const requiredEnvironmentVariables = [
  "MATERIALINSPECT_PREVIEW_URL",
  "MATERIALINSPECT_PREVIEW_USER",
  "MATERIALINSPECT_PREVIEW_PASSWORD",
];

function extractNavigationRoutes(source) {
  const routes = [];
  for (const collectionName of ["dailyItems", "managementItems"]) {
    const collection = source.match(
      new RegExp(`const\\s+${collectionName}\\s*=\\s*\\[([\\s\\S]*?)\\];`),
    );
    if (!collection) throw new Error(`Navigation collection not found: ${collectionName}`);
    for (const match of collection[1].matchAll(/\[\s*["']([^"']+)["']\s*,/g)) {
      routes.push(match[1]);
    }
  }
  return [...new Set(routes)];
}

function safeFileName(route, index) {
  return `${String(index + 1).padStart(2, "0")}-${route
    .replaceAll(/[^a-zA-Z0-9_-]+/g, "-")
    .toLowerCase()}.png`;
}

function isStaticResource(response) {
  const resourceType = response.request().resourceType();
  const pathname = new URL(response.url()).pathname.toLowerCase();
  return (
    ["script", "stylesheet", "image", "font"].includes(resourceType) ||
    pathname === "/favicon.ico" ||
    /\.(?:css|js|mjs|png|jpe?g|gif|svg|ico|webp|woff2?|ttf|otf|map)$/.test(pathname)
  );
}

test("audit every MaterialInspect navigation page", async ({ page }, testInfo) => {
  const layoutSource = fs.readFileSync(layoutPath, "utf8");
  const routes = extractNavigationRoutes(layoutSource);
  const targetUrl = process.env.MATERIALINSPECT_PREVIEW_URL || null;
  const missingVariables = requiredEnvironmentVariables.filter((name) => !process.env[name]);
  const issues = [];
  const pages = [];
  const issueKeys = new Set();
  let activeRoute = null;
  let navigationTransition = false;
  let intentionalNavigationAborts = 0;

  const addIssue = (issue) => {
    const normalized = {
      timestamp: new Date().toISOString(),
      route: activeRoute,
      ...issue,
    };
    const key = [
      normalized.category,
      normalized.route,
      normalized.status,
      normalized.url,
      normalized.message,
    ].join("|");
    if (!issueKeys.has(key)) {
      issueKeys.add(key);
      issues.push(normalized);
    }
  };

  page.on("pageerror", (error) => {
    addIssue({ category: "javascript-pageerror", message: error.message });
  });
  page.on("console", (message) => {
    if (message.type() === "error") {
      addIssue({ category: "console-error", message: message.text() });
    }
  });
  page.on("requestfailed", (request) => {
    const errorText = request.failure()?.errorText || "Request failed without an error message.";
    if (
      navigationTransition &&
      request.method() === "GET" &&
      errorText === "net::ERR_ABORTED"
    ) {
      intentionalNavigationAborts += 1;
      return;
    }
    addIssue({
      category: "failed-request",
      url: request.url(),
      message: errorText,
    });
  });
  page.on("response", (response) => {
    if (response.status() < 400) return;
    const responseUrl = new URL(response.url());
    if (responseUrl.pathname.startsWith("/api/")) {
      addIssue({ category: "api-error-response", status: response.status(), url: response.url() });
    } else if (response.status() === 404 && isStaticResource(response)) {
      addIssue({ category: "static-resource-404", status: 404, url: response.url() });
    } else if (response.request().resourceType() === "document") {
      addIssue({ category: "page-load-failure", status: response.status(), url: response.url() });
    }
  });

  if (missingVariables.length) {
    for (const variableName of missingVariables) {
      addIssue({
        category: "missing-github-actions-secret",
        message: `${variableName} is not configured.`,
      });
    }
  } else {
    fs.mkdirSync(screenshotsDirectory, { recursive: true });

    for (const [index, route] of routes.entries()) {
      activeRoute = route;
      navigationTransition = true;
      const startedAt = Date.now();
      const screenshotName = safeFileName(route, index);
      const screenshotPath = path.join(screenshotsDirectory, screenshotName);
      let httpStatus = null;
      let loaded = false;
      let horizontalOverflow = false;
      let overflowPixels = 0;
      let overflowElements = [];

      try {
        const response = await page.goto(`/#/${encodeURIComponent(route)}`, {
          waitUntil: "domcontentloaded",
        });
        httpStatus = response?.status() ?? 200;
        await page.locator("#page-root").waitFor({ state: "visible" });
        await page.waitForFunction(() => document.querySelector("#page-root")?.childElementCount > 0);
        await page.waitForLoadState("networkidle", { timeout: 8_000 }).catch(() => {});

        const pageState = await page.locator("#page-root").evaluate((root) => ({
          childElementCount: root.childElementCount,
          text: root.innerText.slice(0, 2_000),
        }));
        loaded =
          pageState.childElementCount > 0 &&
          !/页面加载失败|page load failed/i.test(pageState.text);
        if (!loaded) {
          addIssue({
            category: "page-load-failure",
            url: page.url(),
            message: "The route rendered an empty page or the application load-failure panel.",
          });
        }

        const overflow = await page.evaluate(() => {
          const documentElement = document.documentElement;
          const viewportWidth = documentElement.clientWidth;
          const overflowPixels = Math.max(0, documentElement.scrollWidth - viewportWidth);
          const elements = [...document.querySelectorAll("body *")]
            .map((element) => {
              const rectangle = element.getBoundingClientRect();
              return {
                tag: element.tagName.toLowerCase(),
                id: element.id || null,
                className: typeof element.className === "string" ? element.className : null,
                left: Math.round(rectangle.left),
                right: Math.round(rectangle.right),
              };
            })
            .filter((element) => element.right > viewportWidth + 2 || element.left < -2)
            .slice(0, 10);
          return { overflowPixels, elements };
        });
        overflowPixels = overflow.overflowPixels;
        overflowElements = overflow.elements;
        horizontalOverflow = overflowPixels > 2;
        if (horizontalOverflow) {
          addIssue({
            category: "horizontal-overflow",
            url: page.url(),
            message: `${overflowPixels}px overflow; elements=${JSON.stringify(overflowElements)}`,
          });
        }
      } catch (error) {
        addIssue({ category: "page-load-failure", url: page.url(), message: error.message });
      } finally {
        await page.screenshot({ path: screenshotPath, fullPage: true }).catch((error) => {
          addIssue({
            category: "screenshot-failure",
            url: page.url(),
            message: error.message,
          });
        });
        navigationTransition = false;
      }

      pages.push({
        route,
        url: page.url(),
        httpStatus,
        loaded,
        horizontalOverflow,
        overflowPixels,
        overflowElements,
        durationMs: Date.now() - startedAt,
        screenshot: `test-results/screenshots/${screenshotName}`,
      });
    }
  }

  activeRoute = null;
  const summary = {
    generatedAt: new Date().toISOString(),
    targetUrl,
    navigationSource: "frontend/src/components/Layout.js",
    browser: testInfo.project.name,
    viewport: { width: 1440, height: 1000 },
    pages,
    issues,
    totals: {
      pagesExpected: routes.length,
      pagesAudited: pages.length,
      issues: issues.length,
      pageErrors: issues.filter((issue) => issue.category === "javascript-pageerror").length,
      consoleErrors: issues.filter((issue) => issue.category === "console-error").length,
      apiErrors: issues.filter((issue) => issue.category === "api-error-response").length,
      failedRequests: issues.filter((issue) => issue.category === "failed-request").length,
      static404s: issues.filter((issue) => issue.category === "static-resource-404").length,
      loadFailures: issues.filter((issue) => issue.category === "page-load-failure").length,
      horizontalOverflows: issues.filter((issue) => issue.category === "horizontal-overflow").length,
      intentionalNavigationAborts,
    },
    passed: !issues.length && pages.length === routes.length,
  };
  writeAuditSummary(summary, rootDirectory);

  expect(routes.length, "Layout.js must expose navigation routes").toBeGreaterThan(0);
  expect(pages.length, "Every Layout.js navigation route must be audited").toBe(routes.length);
  expect(issues, JSON.stringify(issues, null, 2)).toEqual([]);
});
