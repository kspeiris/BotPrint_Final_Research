"""Dependency-light executor for the Phase 4A audit notebook.

The environment used for the research artefacts does not require Jupyter. This
executor runs the notebook's small verification cells and records the result;
the numerical diagnostics themselves are produced by diagnostic_runner.py.
"""
from __future__ import annotations

import json
import platform
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "Phase_4A_Failure_Analysis.ipynb"
REPORT = HERE / "reports/notebook_execution.json"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    namespace = {"platform": platform}
    executed = 0
    errors = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            value = exec(compile(source, f"Phase_4A_Failure_Analysis.ipynb[cell {index}]", "exec"), namespace)
            cell["execution_count"] = executed + 1
            cell["outputs"] = [{"output_type": "execute_result", "execution_count": executed + 1, "data": {"text/plain": [repr(value)]}, "metadata": {}, "execution_count": executed + 1}]
            executed += 1
        except Exception as exc:  # pragma: no cover - surfaced in report
            errors.append({"cell": index, "error": repr(exc), "traceback": traceback.format_exc()})
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, sort_keys=False) + "\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"status": "PASS" if not errors else "FAIL", "notebook": str(NOTEBOOK.relative_to(HERE)), "executed_code_cells": executed, "errors": errors, "executor": "dependency-light Python cell executor", "python": platform.python_version()}, indent=2) + "\n")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
