"""Small dependency-free executor for the Phase 4 audit notebook."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "Phase_4_Independent_Validation.ipynb"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    namespace = {"__name__": "__main__"}
    execution_count = 0
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        execution_count += 1
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec("\n".join(cell["source"]), namespace, namespace)
        cell["execution_count"] = execution_count
        text = output.getvalue()
        cell["outputs"] = [{"name": "stdout", "output_type": "stream", "text": text}] if text else []
    notebook["metadata"]["execution"] = {"executor": "experiments/feature_expansion/phase_4/execute_notebook.py", "status": "executed"}
    NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n")
    (HERE / "reports" / "notebook_execution.json").write_text(json.dumps({"status": "executed", "cells_executed": execution_count, "executor": "dependency-free Phase 4 executor"}, indent=2) + "\n")
    print(json.dumps({"status": "executed", "cells_executed": execution_count}, indent=2))


if __name__ == "__main__":
    main()
