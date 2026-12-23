"""One-session local transport diagnostic for the Phase 4 collector."""

import asyncio
import json
import os

from playwright.async_api import async_playwright


async def main() -> None:
    demo = os.getenv("BOTPRINT_DEMO", "http://127.0.0.1:5174")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        errors: list[str] = []
        requests: list[dict[str, object]] = []
        responses: list[dict[str, object]] = []

        page.on("pageerror", lambda error: errors.append(str(error)))

        async def capture(request) -> None:
            if "/api/events" not in request.url:
                return
            try:
                payload = json.loads(request.post_data or "{}")
                requests.append({"url": request.url, "events": len(payload.get("events", []))})
            except (TypeError, ValueError):
                requests.append({"url": request.url, "events": None})

        page.on("request", capture)
        page.on(
            "response",
            lambda response: responses.append(
                {"url": response.url, "status": response.status}
            )
            if "/api/events" in response.url
            else None,
        )
        await page.goto(demo, wait_until="domcontentloaded", timeout=10000)
        await page.wait_for_function("typeof BotPrint === 'object'", timeout=5000)
        await page.locator("#consent").check()
        await page.locator("#start").click()
        await page.locator('[data-screen="catalog"]').click()
        await page.locator('[data-screen="details"]').click()
        await page.locator('[data-screen="practice"]').click()
        await page.get_by_label("Fictional typing practice").press_sequentially(
            "sunny fictional weather", delay=12
        )
        await page.mouse.move(300, 300)
        await page.mouse.wheel(0, 500)
        await page.wait_for_timeout(500)
        await page.locator("#finish").click()
        await page.wait_for_timeout(3000)
        print(json.dumps({
            "status": await page.evaluate("BotPrint.getStatus()"),
            "requests": requests,
            "responses": responses,
            "page_errors": errors,
        }, indent=2))
        await page.close()
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
