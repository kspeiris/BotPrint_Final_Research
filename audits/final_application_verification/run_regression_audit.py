"""Run the repository's existing regression/build suites and archive outputs."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "audits" / "final_application_verification"
LOGS = OUT / "logs"


def command(name: str, argv: list[str], cwd: pathlib.Path = ROOT) -> dict:
    started = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    completed = subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True)
    elapsed = (time.perf_counter() - started) * 1000
    log = LOGS / f"{name}.log"
    log.write_text(
        f"$ {' '.join(argv)}\n\nSTDOUT\n{completed.stdout}\nSTDERR\n{completed.stderr}",
        encoding="utf-8",
    )
    return {
        "name": name,
        "command": argv,
        "cwd": str(cwd),
        "returncode": completed.returncode,
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "elapsed_ms": round(elapsed, 2),
        "log": str(log),
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
    }


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    commands: list[tuple[str, list[str], pathlib.Path]] = [
        ("npm_test", ["npm", "test"], ROOT),
        ("npm_build", ["npm", "run", "build"], ROOT),
        ("selenium_npm_build", ["npm", "run", "build", "--prefix", "BotPrint-Selenium"], ROOT),
        ("research_engine_tests", [py, "-m", "unittest", "discover", "-s", "tests/research_engine", "-v"], ROOT),
        ("feature_recovery_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/tests", "-v"], ROOT),
        ("phase_2a_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_2a/tests", "-v"], ROOT),
        ("phase_2b_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_2b/tests", "-v"], ROOT),
        ("phase_3_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_3/tests", "-v"], ROOT),
        ("phase_4_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_4/tests", "-v"], ROOT),
        ("phase_4a_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_4a/tests", "-v"], ROOT),
        ("phase_4b_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_4b/tests", "-v"], ROOT),
        ("phase_4c_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_4c/tests", "-v"], ROOT),
        ("phase_5_tests", [py, "-m", "unittest", "discover", "-s", "experiments/feature_expansion/phase_5/tests", "-v"], ROOT),
    ]
    results = [command(name, argv, cwd) for name, argv, cwd in commands]
    payload = {
        "status": "PASS" if all(item["status"] == "PASS" for item in results) else "FAIL",
        "results": results,
    }
    (OUT / "test_execution_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
