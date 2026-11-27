"""Record hardware and library versions for one independent scaling allocation."""
import importlib.metadata as metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import torch
from cs163_rfi import paths

torch.set_num_threads(1)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True)
assert torch.cuda.is_available()
job=os.environ['SLURM_JOB_ID']
root=paths.RESULTS_DIR/'real_polarisation_scaling'/'allocations'/job
root.mkdir(parents=True,exist_ok=True)
record=dict(job=job,training_images=int(os.environ['RFI_TRAIN_SIZE']),node=platform.node(),
    gpu=torch.cuda.get_device_name(),python=platform.python_version(),platform=platform.platform(),
    torch=torch.__version__,cuda_runtime=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),torch_threads=torch.get_num_threads(),
    parameter_dtype=str(torch.get_default_dtype()),cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
record['nvidia_driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10).splitlines()[0]
(root/'environment.json').write_text(json.dumps(record,indent=2))
packages={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata.get('Name')}
(root/'packages.json').write_text(json.dumps(packages,indent=2,sort_keys=True))
print(json.dumps(record),flush=True)
