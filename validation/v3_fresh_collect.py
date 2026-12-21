"""Collect a fresh held-out V3 workload with the standalone SDK.

The generated manifest is ground truth metadata. It is written beside the
raw event database and is never sent to feature extraction or inference.
"""
from __future__ import annotations

import asyncio
import json
import random
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

from research_engine.service import ResearchService

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "v3_fresh"
SDK = (ROOT / "sdk" / "dist" / "botprint.js").read_text()
TASKS = [
    ["#catalog", "#item-a", "#practice", "#catalog", "#item-b"],
    ["#details", "#item-b", "#catalog", "#practice", "#item-c"],
    ["#practice", "#catalog", "#item-c", "#details", "#item-a"],
    ["#catalog", "#item-a", "#details", "#practice", "#catalog"],
]
PROFILES = ("fast", "random", "mimic")


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def workload_page():
    return """<!doctype html><html><body>
      <nav><button id='catalog'>Catalog</button><button id='details'>Details</button><button id='practice'>Practice</button></nav>
      <main><button id='item-a'>Item A</button><button id='item-b'>Item B</button><button id='item-c'>Item C</button>
      <textarea data-botprint-typing='true' aria-label='Fictional typing practice'></textarea></main>
      <script src='/sdk.js' data-site-id='fresh-v3'></script>
    </body></html>"""


def make_plan():
    plan = []
    for matched_pair in range(12):
        profile = PROFILES[matched_pair % len(PROFILES)]
        task_variant = matched_pair % len(TASKS)
        for coordinated in (False, True):
            for bot in range(5):
                plan.append({
                    "session_index": len(plan),
                    "matched_pair_id": f"fresh-pair-{matched_pair:02d}",
                    "experimental_group_id": f"fresh-group-{matched_pair:02d}" if coordinated else None,
                    "true_class": "Coordinated Bot" if coordinated else "Individual Bot",
                    "profile": profile,
                    "task_variant": task_variant,
                    "seed": 881300000 + matched_pair * 100 + bot + (10000 if coordinated else 0),
                    "coordination_mechanism": "five barrier checkpoints with bounded post-barrier jitter" if coordinated else "independent task scheduler",
                    "status": "pending",
                    "session_id": None,
                    "checkpoints": [],
                })
    return plan


async def run_session(browser, row, service, barrier):
    rng = random.Random(row["seed"])
    context = await browser.new_context(viewport={"width": 1280, "height": 900})
    page = await context.new_page()

    async def route(route):
        url = route.request.url
        if url == "http://localhost:5174/":
            await route.fulfill(content_type="text/html", body=workload_page())
        elif url == "http://localhost:5174/sdk.js":
            await route.fulfill(content_type="application/javascript", body=SDK)
        elif url == "http://localhost:8010/api/events":
            payload = route.request.post_data_json
            await route.fulfill(json=service.ingest(payload.get("events", [])))
        else:
            await route.abort()

    try:
        await page.route("**/*", route)
        await page.goto("http://localhost:5174/")
        row["session_id"] = await page.evaluate(
            "BotPrint.start({consent:true,endpoint:'http://localhost:8010/api/events',pages:['home','catalog','details','practice']}).sessionId")
        await asyncio.sleep(rng.uniform(0.01, 0.25))
        for checkpoint, selector in enumerate(TASKS[row["task_variant"]]):
            base_delay = {"fast": 0.03, "random": rng.uniform(0.07, 0.25), "mimic": rng.triangular(0.12, 0.42, 0.19)}[row["profile"]]
            await asyncio.sleep(base_delay)
            checkpoint_record = {"index": checkpoint, "arrive_ms": time.time_ns() / 1_000_000}
            if row["true_class"] == "Coordinated Bot":
                await barrier.wait()
                await asyncio.sleep(rng.uniform(0.0, 0.12))
            else:
                await asyncio.sleep(rng.uniform(0.0, 0.16))
            checkpoint_record["release_ms"] = time.time_ns() / 1_000_000
            row["checkpoints"].append(checkpoint_record)
            await page.click(selector)
        await page.focus("textarea")
        for _ in range(7 + row["task_variant"]):
            await asyncio.sleep({"fast": 0.025, "random": rng.uniform(0.04, 0.18), "mimic": rng.triangular(0.08, 0.24, 0.13)}[row["profile"]])
            await page.keyboard.press("a")
        row["receipt"] = await page.evaluate("BotPrint.finish()")
        row["status"] = "finished"
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = str(exc)
    finally:
        await context.close()


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = make_plan()
    save("manifest.json", plan)
    service = ResearchService(db_path=OUT / "events.sqlite")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        save("environment.json", {"chromium": browser.version, "model_sha256": None,
                                  "sdk": "sdk/dist/botprint.js", "sessions": len(plan)})
        for start in range(0, len(plan), 10):
            batch = plan[start:start + 10]
            coordinated = [row for row in batch if row["true_class"] == "Coordinated Bot"]
            barrier = asyncio.Barrier(len(coordinated))
            await asyncio.gather(*(run_session(browser, row, service, barrier) for row in batch))
            save("manifest.json", plan)
            print(f"{start + len(batch)}/120", flush=True)
        await browser.close()
    save("collection_summary.json", {
        "assigned": len(plan), "finished": sum(row["status"] == "finished" for row in plan),
        "failed": [row for row in plan if row["status"] == "failed"],
        "events": sum(len(value) for value in service.sessions.values()),
    })


if __name__ == "__main__":
    asyncio.run(main())
