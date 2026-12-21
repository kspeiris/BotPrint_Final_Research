"""Reproducible local coordination demonstration.

This creates a separate SQLite database, drives multiple real Chromium pages
through the standalone SDK, and runs the frozen research detector. It never
touches validation/final_independent_01 or the normal research-service DB.

The demo is intentionally descriptive: a no-candidate result is reported as a
miss/insufficient evidence state, not converted into a fabricated success.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

from playwright.sync_api import sync_playwright


ROOT = pathlib.Path(__file__).resolve().parents[1]


def get_json(url: str):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def wait_for(url: str):
    for _ in range(60):
        try:
            return get_json(url)
        except Exception:
            time.sleep(.2)
    raise RuntimeError(f"service did not become ready: {url}")


def run(output: pathlib.Path, backend_port: int, demo_url: str, group_size: int):
    output.mkdir(parents=True, exist_ok=True)
    temp_root = pathlib.Path(tempfile.mkdtemp(prefix="botprint-coordination-demo-"))
    db_path = temp_root / "coordination_demo.sqlite"
    log_path = output / "backend.log"
    command = [sys.executable, "-m", "research_engine.server", "--port", str(backend_port),
               "--db", str(db_path), "--research-demo"]
    with log_path.open("w") as log:
        backend = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    pages = []
    browser = None
    result = None
    page_errors = []
    try:
        health = wait_for(f"http://127.0.0.1:{backend_port}/api/health")
        if not health.get("research_demo_enabled"):
            raise RuntimeError("research mode was not enabled")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 900, "height": 700})
            for _ in range(group_size):
                page = context.new_page()
                page.on("pageerror", lambda error: page_errors.append(str(error)))
                page.goto(demo_url, wait_until="networkidle")
                page.wait_for_function("typeof BotPrint !== 'undefined'")
                pages.append(page)
            endpoint = f"http://127.0.0.1:{backend_port}/api/events"
            for page in pages:
                page.evaluate("""endpoint => BotPrint.start({
                    consent: true,
                    siteId: 'coordination-demo',
                    endpoint,
                    pages: ['home', 'catalog', 'details', 'practice'],
                    initialPage: 'home',
                    flushIntervalMs: 250,
                    batchSize: 20
                })""", endpoint)
            for _ in range(4):
                for page in pages:
                    page.evaluate("BotPrint.navigate('catalog')")
                    page.locator("#screen button").first.click()
                for page in pages:
                    page.evaluate("BotPrint.navigate('details')")
                    page.locator("#screen button").first.click()
                time.sleep(.18)
            for page in pages:
                page.locator("[data-screen='practice']").click()
                page.locator("textarea[data-botprint-typing='true']").press_sequentially("abcd", delay=15)
            for page in pages:
                page.evaluate("BotPrint.finish()")
            for page in pages:
                page.wait_for_function("BotPrint.getStatus().status === 'ended'")
            statuses = [page.evaluate("BotPrint.getStatus()") for page in pages]
            context.close()
            browser = None
        snapshot = get_json(f"http://127.0.0.1:{backend_port}/api/research/coordination")
        result = {
            "mode": "ACTUAL_CHROMIUM_COORDINATION_DEMONSTRATION",
            "database": str(db_path),
            "backend_port": backend_port,
            "group_size": group_size,
            "statuses": statuses,
            "page_errors": page_errors,
            "research": snapshot,
            "detected_groups": len(snapshot.get("groups", [])),
            "accepted_edges": len(snapshot.get("edges", [])),
            "result": "candidate_group_detected" if snapshot.get("groups") else "no_candidate_group_detected",
            "limitation": "Functional demonstration only; not an independent accuracy experiment."
        }
        (output / "result.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        if browser:
            try:
                browser.close()
            except Exception:
                pass
        backend.terminate()
        try:
            backend.wait(timeout=5)
        except subprocess.TimeoutExpired:
            backend.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path,
                        default=ROOT / "benchmarks" / "dashboard" / f"coordination_demo_{uuid.uuid4().hex[:8]}")
    parser.add_argument("--backend-port", type=int, default=8011)
    parser.add_argument("--demo-url", default="http://localhost:5174")
    parser.add_argument("--group-size", type=int, default=3)
    args = parser.parse_args()
    if args.group_size < 2 or args.group_size > 8:
        parser.error("--group-size must be between 2 and 8")
    print(json.dumps(run(args.output, args.backend_port, args.demo_url, args.group_size), indent=2))


if __name__ == "__main__":
    main()
