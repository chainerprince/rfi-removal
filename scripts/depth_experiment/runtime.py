"""Record known runtime fields without copying environment variables or credentials."""
import importlib.metadata
import os
import platform
import socket
import subprocess
import torch
from cs163_rfi import paths
from cs163_rfi.real_scaling import write_json
seed=int(os.environ['RFI_DEPTH_SEED'])
write_json(paths.RESULTS_DIR/f'injection_depth_v1/runtime_seed_{seed}.json',dict(
    seed=seed,job_id=os.environ.get('SLURM_JOB_ID'),node=socket.gethostname(),python=platform.python_version(),
    gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines(),
    packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','matplotlib']}))
