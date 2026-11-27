"""Execute the supplied real-data tutorial on a compute node before serving it."""
import json
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from cs163_rfi import paths
from cs163_rfi.real_scaling import sha256, write_json


def main():
    source = paths.REPO_ROOT / "notebooks/week_04/starter_real_data.ipynb"
    executed = paths.REPO_ROOT / "executed_notebooks/starter_real_data.ipynb"
    report = paths.RESULTS_DIR / "starter_real_data/execution.json"
    notebook = nbformat.read(source, as_version=4)
    started = time.perf_counter()
    try:
        NotebookClient(
            notebook, timeout=600, kernel_name="rfi-starter",
            resources={"metadata": {"path": str(paths.REPO_ROOT)}},
            store_widget_state=False,
        ).execute()
    except Exception as error:
        write_json(report, {"passed": False, "error": str(error)})
        raise
    finally:
        executed.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, executed)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in cells)
    assert not any(o.output_type == "error" for c in cells for o in c.outputs)
    write_json(report, {
        "passed": True, "code_cells": len(cells),
        "seconds": time.perf_counter() - started,
        "notebook_sha256": sha256(source),
        "rendered_outputs": "executed_notebooks/starter_real_data.ipynb (private)",
    })
    print(json.dumps(json.loads(report.read_text())), flush=True)


if __name__ == "__main__":
    main()
