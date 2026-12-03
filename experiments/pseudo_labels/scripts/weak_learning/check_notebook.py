"""Execute the aggregate-only review notebook without starting training."""
import datetime
import json
import os
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from cs163_rfi import paths
from cs163_rfi.real_scaling import sha256, write_json

source=paths.REPO_ROOT/'notebooks/week_05/weak_pseudo_learning.ipynb'
notebook=nbformat.read(source,as_version=4);began=time.perf_counter()
NotebookClient(notebook,timeout=180,kernel_name=os.environ.get('RFI_REVIEW_KERNEL','python3'),
    resources={'metadata':{'path':str(paths.REPO_ROOT)}}).execute()
code=[c for c in notebook.cells if c.cell_type=='code']
assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code)
folder=paths.REPO_ROOT/'executed_notebooks';folder.mkdir(exist_ok=True)
nbformat.write(notebook,folder/'weak_pseudo_learning.ipynb')
write_json(paths.RESULTS_DIR/'weak_pseudo_v1/notebook_execution.json',dict(passed=True,code_cells=len(code),
    source_sha256=sha256(source),seconds=time.perf_counter()-began,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    content='Saved aggregate metrics and plots only; no raw frames, human boxes or training execution.'))
print('Review notebook executes without errors.',flush=True)
