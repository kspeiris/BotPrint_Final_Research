"""Real Chromium audit for every dashboard route in live research mode.

Start `npm run start:live` before running this script. It records screenshots,
console errors and failed requests under benchmarks/dashboard.
"""
import json
import pathlib
from playwright.sync_api import sync_playwright


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks" / "dashboard"
ROUTES = [
    ("overview", "Security overview"),
    ("sessions", "Live sessions"),
    ("detections", "Bot detection"),
    ("coordination", "Coordination analysis"),
    ("fingerprints", "Behavioural fingerprints"),
    ("models", "Model evaluation"),
    ("performance", "System performance"),
    ("dataset", "Dataset quality"),
    ("sdk", "SDK integration"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    page_errors, request_failures = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1000})
        page = context.new_page()
        page.set_default_timeout(10000)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("requestfailed", lambda request: request_failures.append(
            {"url": request.url, "failure": request.failure}))
        page.goto("http://localhost:5173", wait_until="networkidle")
        page.get_by_role("button", name="View live data").click()
        page.get_by_text("Backend connected").first.wait_for()
        results = []
        for route, title in ROUTES:
            page.locator(f'nav a[href="#{route}"]').click()
            page.wait_for_function("title => document.querySelector('h1')?.textContent === title", arg=title)
            page.wait_for_timeout(1200 if route in {"models", "performance", "dataset"} else 250)
            assert page.locator(".page-body").inner_text().strip(), route
            page.screenshot(path=str(OUT / f"live_{route}.png"), full_page=True)
            results.append({"route": route, "title": title, "screenshot": str(OUT / f"live_{route}.png")})
        page.get_by_role("button", name="Show original demo").click()
        page.get_by_text("Demo mode").first.wait_for()
        page.get_by_role("button", name="View live data").click()
        page.get_by_text("Backend connected").first.wait_for()
        page.get_by_label("Switch colour theme").click()
        assert page.locator("html").get_attribute("data-theme") == "light"
        page.get_by_label("Switch colour theme").click()
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto("http://localhost:5173/#overview", wait_until="networkidle")
        page.get_by_role("button", name="Show original demo").wait_for()
        page.screenshot(path=str(OUT / "live_mobile_overview.png"), full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.set_viewport_size({"width": 1440, "height": 1000})
        context.close()
        browser.close()
    report = {"routes": results, "page_errors": page_errors, "request_failures": request_failures}
    (OUT / "LIVE_ALL_PAGES_REPORT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if page_errors or request_failures:
        raise SystemExit("browser errors or failed requests detected")


if __name__ == "__main__":
    main()
