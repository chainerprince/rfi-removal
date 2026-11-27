"""Save aggregate reports, durable small backups and an executed review notebook."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import nbformat
from nbclient import NotebookClient
import pandas as pd
from cs163_rfi import paths
from cs163_rfi.real_scaling import sha256,write_json

public=paths.RESULTS_DIR/'injection_depth_v1';private=paths.CHECKPOINT_DIR/'injection_depth_v1'
verification=json.loads((public/'verification.json').read_text());assert verification['passed'] and verification['trials_verified']==9
for seed in [163,164,165]:
    rescored=json.loads((public/f'rescoring_seed_{seed}.json').read_text())
    assert rescored['passed'] and rescored['fingerprint']==verification['fingerprint'] and len(rescored['records'])==3
subprocess.run([os.sys.executable,str(paths.REPO_ROOT/'scripts/depth_experiment/verify_completed.py')],check=True)
frame=pd.read_csv(private/'resolved_manifest.csv')
frame.groupby(['split','family']).size().rename('images').reset_index().to_csv(public/'data_family_counts.csv',index=False)
work=Path(os.environ['RFI_WORK_ROOT']);backup=work/'injection-depth-v1-backup';backup.mkdir(mode=0o700,parents=True,exist_ok=True);backup.chmod(0o700)
count=0
for seed in [163,164,165]:
    for source in (private/f'seed_{seed}').glob('*/best.pt'):
        if source.parent.name.startswith('interrupted_'):continue
        destination=work/'checkpoints'/paths.NAME/'injection_depth_v1'/source.relative_to(private)
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination);assert sha256(source)==sha256(destination);count+=1
assert count==9
for name in ['resolved_manifest.csv','audit.json']:
    shutil.copy2(private/name,backup/name);assert sha256(private/name)==sha256(backup/name)
archive=backup/'source-and-aggregate-results.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    items=['src/cs163_rfi/injection_depth.py','scripts/depth_experiment','tests/test_injection_depth.py','slurm/run_injection_depth.sh','slurm/rescore_injection_depth.sh','notebooks/week_08','results/injection_depth_v1']
    for name in items:tar.add(paths.REPO_ROOT/name,arcname=name,filter=lambda info:None if '__pycache__' in info.name else info)
    source=Path(os.environ['RFI_DEPTH_NOTEBOOK']);tar.add(source,arcname='provided_model_depth_notebook.ipynb')
write_json(public/'checkpoint_backup.json',dict(passed=True,checkpoint_files_verified=count,private_archive_sha256=sha256(archive)))
source=paths.REPO_ROOT/'notebooks/week_08/injection_model_depth.ipynb';notebook=nbformat.read(source,as_version=4);started=time.perf_counter()
try:
    NotebookClient(notebook,timeout=300,kernel_name='rfi-starter',resources={'metadata':{'path':str(paths.REPO_ROOT)}},store_widget_state=False).execute()
finally:
    destination=paths.REPO_ROOT/'executed_notebooks/RFI_injection_model-depth_experiment_executed.ipynb'
    destination.parent.mkdir(exist_ok=True);nbformat.write(notebook,destination)
cells=[c for c in notebook.cells if c.cell_type=='code']
assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in cells)
write_json(public/'notebook_execution.json',dict(passed=True,code_cells=len(cells),seconds=time.perf_counter()-started,
    source_sha256=sha256(source),output='executed_notebooks/RFI_injection_model-depth_experiment_executed.ipynb',
    contains='Aggregate results only; private per-sample diagnostics remain on HPC',training_ran_via='Original run_grid in Slurm, three independent seeds'))
write_json(public/'complete.json',dict(passed=True,fingerprint=verification['fingerprint'],trials=9,test_evaluated=False,
    notebook_verified=True,checkpoint_backups_verified=True,independent_train_validation_rescoring=True,all_plateau_reached=verification['all_plateau_reached']))
subprocess.run([os.sys.executable,str(paths.REPO_ROOT/'scripts/depth_experiment/progress.py')],check=True)
print('All nine depth trials, aggregate figures, checkpoint backups and executed notebook are saved and verified.',flush=True)
