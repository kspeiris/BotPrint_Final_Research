"""Collect the untouched final automated workload with real Chromium + SDK.

Ground-truth assignment metadata is written to manifest.json but is never sent
to the SDK or ResearchService. The receiver is an in-process ResearchService
backed by a new SQLite database, matching the prior validation collection
design while measuring real browser and SDK event delivery.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

from research_engine.service import ResearchService

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "validation" / "final_independent"
SDK = (ROOT / "sdk" / "dist" / "botprint.js").read_text()
ORIGIN = "http://localhost:5174"
PROFILES = ("Fast", "Random", "Mimic")
JITTERS = ("tight", "moderate", "delayed", "offset")
TASKS = (
    ("home", "catalog", "details", "practice", "catalog"),
    ("home", "details", "catalog", "practice", "details"),
    ("home", "practice", "catalog", "details", "catalog"),
    ("home", "catalog", "practice", "details", "practice"),
    ("home", "details", "practice", "catalog", "details"),
    ("home", "practice", "details", "catalog", "practice"),
)
GROUP_SIZES = (2,) * 6 + (3,) * 4 + (5,) * 6 + (8,) * 4 + (4,)
RUN_COUNT = 6
BASE_SEED = 561700000


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workload_page():
    return """<!doctype html><html><head><meta charset='utf-8'><title>BotPrint final validation</title></head><body>
      <nav><button id='home'>Home</button><button id='catalog'>Catalog</button><button id='details'>Details</button><button id='practice'>Practice</button></nav>
      <main><button id='item-a'>Item A</button><button id='item-b'>Item B</button><button id='item-c'>Item C</button>
      <textarea data-botprint-typing='true' aria-label='Fictional typing practice'></textarea></main>
      <script src='/sdk.js' data-site-id='final-validation'></script>
    </body></html>"""


def make_plan():
    """Create the fixed 90 coordinated + 90 independent assignment manifest."""
    coordinated = []
    for group_index, size in enumerate(GROUP_SIZES):
        group_id = f"final-coordinated-{group_index:02d}"
        run_id = f"run-{group_index % RUN_COUNT:02d}"
        profile = PROFILES[group_index % len(PROFILES)]
        task_variant = group_index % len(TASKS)
        jitter = JITTERS[group_index % len(JITTERS)]
        for member in range(size):
            matched_id = f"final-match-{group_index:02d}-{member:02d}"
            coordinated.append({
                "true_class": "Coordinated Bot", "experimental_group_id": group_id,
                "matched_control_id": matched_id, "matched_pair_id": matched_id,
                "run_id": run_id, "profile": profile, "task_variant": task_variant,
                "group_size": size, "jitter_condition": jitter,
                "coordination_mechanism": "per-group five-checkpoint barrier with bounded post-barrier jitter",
                "seed": BASE_SEED + group_index * 1000 + member,
            })
    independent = []
    for row in coordinated:
        independent.append({
            "true_class": "Individual Bot", "experimental_group_id": None,
            "matched_control_id": row["matched_control_id"], "matched_pair_id": row["matched_pair_id"],
            "run_id": row["run_id"], "profile": row["profile"], "task_variant": row["task_variant"],
            "group_size": row["group_size"], "jitter_condition": row["jitter_condition"],
            "coordination_mechanism": "independent scheduler with matched profile/task and no shared barrier",
            "seed": row["seed"] + 500000,
        })
    plan = []
    for row in coordinated + independent:
        row.update({"session_index": len(plan), "status": "pending", "session_id": None,
                    "checkpoints": [], "receipt": None, "events_observed": None})
        plan.append(row)
    return plan


def delay_for(profile, rng, jitter, coordinated=False):
    base = {
        "Fast": 0.035,
        "Random": rng.uniform(0.07, 0.25),
        "Mimic": rng.triangular(0.12, 0.42, 0.19),
    }[profile]
    if jitter == "tight":
        return base * (0.85 + rng.random() * 0.20)
    if jitter == "moderate":
        return base + rng.uniform(0.0, 0.08)
    if jitter == "delayed":
        return base + rng.uniform(0.08, 0.25)
    # Offset conditions deliberately vary session starts and post-barrier delay.
    return base + rng.uniform(0.0, 0.16 if coordinated else 0.28)


async def run_session(browser, row, service, barriers):
    rng = random.Random(row["seed"])
    context = await browser.new_context(viewport={"width": 1280, "height": 900})
    page = await context.new_page()

    async def route(route):
        url = route.request.url
        if url == ORIGIN + "/":
            await route.fulfill(content_type="text/html", body=workload_page())
        elif url == ORIGIN + "/sdk.js":
            await route.fulfill(content_type="application/javascript", body=SDK)
        elif url == ORIGIN + "/api/events":
            payload = route.request.post_data_json
            await route.fulfill(json=service.ingest(payload.get("events", [])))
        else:
            await route.abort()

    try:
        await page.route("**/*", route)
        await page.goto(ORIGIN + "/")
        row["session_id"] = await page.evaluate(
            "BotPrint.start({consent:true,endpoint:'http://localhost:5174/api/events',pages:['home','catalog','details','practice']}).sessionId")
        await asyncio.sleep(rng.uniform(0.01, 0.18) + (0.12 if row["jitter_condition"] == "offset" else 0.0))
        selectors = TASKS[row["task_variant"]]
        barrier = barriers.get(row["experimental_group_id"])
        for checkpoint, target in enumerate(selectors):
            await asyncio.sleep(delay_for(row["profile"], rng, row["jitter_condition"], bool(barrier)))
            checkpoint_record = {"index": checkpoint, "arrive_ms": time.time_ns() / 1_000_000}
            if barrier is not None:
                await barrier.wait()
                if row["jitter_condition"] == "tight":
                    await asyncio.sleep(rng.uniform(0.0, 0.018))
                elif row["jitter_condition"] == "moderate":
                    await asyncio.sleep(rng.uniform(0.0, 0.07))
                elif row["jitter_condition"] == "delayed":
                    await asyncio.sleep(rng.uniform(0.04, 0.18))
                else:
                    await asyncio.sleep(rng.uniform(0.0, 0.12))
            else:
                await asyncio.sleep(rng.uniform(0.0, 0.16 if row["jitter_condition"] != "delayed" else 0.3))
            checkpoint_record["release_ms"] = time.time_ns() / 1_000_000
            row["checkpoints"].append(checkpoint_record)
            await page.click(f"#{target}")
        await page.focus("textarea")
        for _ in range(7 + row["task_variant"] % 3):
            await asyncio.sleep(delay_for(row["profile"], rng, row["jitter_condition"]) * 0.7)
            await page.keyboard.press("a")
        row["receipt"] = await page.evaluate("BotPrint.finish()")
        await page.wait_for_function("BotPrint.getStatus().status === 'ended'", timeout=5000)
        row["status"] = "finished"
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = str(exc)
    finally:
        if row["session_id"]:
            row["events_observed"] = len(service.sessions.get(row["session_id"], []))
        await context.close()


async def collect(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty validation directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    plan = make_plan()
    save(out / "workload_specification.json", {
        "assigned_sessions": 180, "independent_sessions": 90, "coordinated_sessions": 90,
        "coordinated_group_sizes": {"2": 6, "3": 4, "4": 1, "5": 6, "8": 4},
        "profiles": list(PROFILES), "jitter_conditions": list(JITTERS),
        "run_count": RUN_COUNT, "new_seed_base": BASE_SEED,
        "ground_truth_separate_from_inputs": True,
    })
    save(out / "manifest.json", plan)
    service = ResearchService(db_path=out / "events.sqlite")
    model_path = service.model_path
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        save(out / "environment.json", {
            "chromium": browser.version, "python": sys.version,
            "platform": platform.platform(), "sdk": "sdk/dist/botprint.js",
            "model_sha256": sha256(model_path), "origin": ORIGIN,
            "collection_mode": "real Chromium contexts with in-process local receiver",
        })
        barriers = {row["experimental_group_id"]: asyncio.Barrier(row["group_size"])
                    for row in plan if row["experimental_group_id"]}
        for run_id in sorted({row["run_id"] for row in plan}):
            batch = [row for row in plan if row["run_id"] == run_id]
            await asyncio.gather(*(run_session(browser, row, service, barriers) for row in batch))
            save(out / "manifest.json", plan)
            print(f"{run_id}: {len(batch)} sessions; failures={sum(row['status'] == 'failed' for row in plan)}", flush=True)
        await browser.close()
    save(out / "collection_summary.json", {
        "assigned": len(plan), "finished": sum(row["status"] == "finished" for row in plan),
        "failed": [row for row in plan if row["status"] == "failed"],
        "sessions_with_events": sum(bool(service.sessions.get(row["session_id"], [])) for row in plan),
        "events": sum(len(events) for events in service.sessions.values()),
        "acknowledgement_failures": sum(1 for row in plan if row.get("status") == "failed"),
        "primary_evaluation_ready": all(row["status"] == "finished" for row in plan),
    })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps({"output": str(asyncio.run(collect(args.output)))}, indent=2))


if __name__ == "__main__":
    main()
