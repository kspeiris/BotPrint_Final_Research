"""Browser smoke audit for the isolated BotPrint-Selenium Vite application."""
from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "audits" / "final_application_verification"
SCREENSHOTS = OUT / "screenshots"


def main() -> None:
    errors: list[str] = []
    failed_requests: list[dict[str, str | None]] = []
    results: dict = {"url": "http://127.0.0.1:5175", "pages": [], "human_flow": {}, "generator": {}, "dataset": {}}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page = context.new_page()
        page.set_default_timeout(12000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda request: failed_requests.append({"url": request.url, "failure": request.failure}))
        page.on("dialog", lambda dialog: dialog.accept())
        page.goto(results["url"], wait_until="networkidle")
        page.screenshot(path=str(SCREENSHOTS / "selenium_overview_desktop.png"), full_page=True)
        for route, label in [("overview", "Overview"), ("human", "Human collection"), ("generator", "Bot generator"), ("dataset", "Dataset explorer"), ("settings", "Settings")]:
            page.get_by_role("button", name=label).click()
            page.get_by_text(label, exact=True).first.wait_for()
            results["pages"].append({"route": route, "title": label, "rendered": True})
            page.screenshot(path=str(SCREENSHOTS / f"selenium_{route}.png"), full_page=True)

        page.get_by_role("button", name="Human collection").click()
        page.get_by_role("button", name="Start human collection").click()
        page.get_by_label("Participant label").fill("audit-fictional-session")
        page.get_by_label("Display name").fill("Fictional Audit User")
        page.get_by_label("Email address").fill("audit@example.test")
        page.get_by_label("Research topic").select_option("web")
        page.get_by_label("Comments").fill("fictional audit text")
        page.mouse.move(360, 420)
        page.mouse.move(620, 520)
        page.get_by_role("button", name="Submit demo form").click()
        page.get_by_label("I agree this is a demo interaction.").check()
        page.get_by_role("button", name="Submit demo form").click()
        page.mouse.wheel(0, 700)
        page.wait_for_timeout(700)
        page.get_by_role("button", name="Complete research session").click()
        page.wait_for_timeout(500)
        stored = page.evaluate("JSON.parse(localStorage.getItem('botprint-events-v2') || '[]')")
        serialized = json.dumps(stored)
        results["human_flow"] = {
            "completed": True,
            "events_in_local_archive": len(stored),
            "event_types": sorted({event.get("eventType") for event in stored}),
            "contains_typed_fixture_text": "Fictional Audit User" in serialized or "audit@example.test" in serialized or "fictional audit text" in serialized,
            "session_count": len({event.get("sessionId") for event in stored}),
        }
        page.get_by_role("button", name="Bot generator").click()
        page.get_by_label("Bot behaviour profile").select_option(label="MimicBot")
        page.get_by_label("Target test URL").fill("http://127.0.0.1:5175")
        with page.expect_download() as download_info:
            page.get_by_role("button", name="Download script").click()
        download = download_info.value
        results["generator"] = {"profile": "MimicBot", "script_downloaded": bool(download.suggested_filename)}
        with page.expect_download() as zip_info:
            page.get_by_role("button", name="Build ZIP package").click()
        zip_download = zip_info.value
        results["generator"]["zip_downloaded"] = bool(zip_download.suggested_filename)
        page.get_by_role("button", name="Dataset explorer").click()
        page.get_by_placeholder("Search session, event, page...").fill("keypress")
        results["dataset"] = {"search_rendered": True, "visible_text": page.locator(".content").inner_text()[:500]}
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(results["url"], wait_until="networkidle")
        page.screenshot(path=str(SCREENSHOTS / "selenium_overview_mobile.png"), full_page=True)
        results["mobile_no_horizontal_overflow"] = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        context.close()
        browser.close()
    results["console_errors"] = errors
    results["request_failures"] = failed_requests
    results["remote_collector_note"] = "The plain Vite app has no /api/collect function; local archive and retry behaviour were exercised, so failed collector requests are expected and remote delivery is BLOCKED without Apps Script/Netlify."
    (OUT / "selenium_ui_verification.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
