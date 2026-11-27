"""Real injection + full-frame two-polarisation GPU throughput check."""
import json,os,time,platform,subprocess
import importlib.metadata as metadata
from pathlib import Path
import numpy as np
import torch
from dsa110_rfi import simulate_recording
from cs163_rfi.models import SegmentationModel
root=Path(os.environ['RFI_WORK_ROOT']);root.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(163)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True)
start=time.perf_counter()
rec=simulate_recording(seed=[163,999999],rfi='radar',split='train',antennas=10,bad_antennas='ignore')
injection_seconds=time.perf_counter()-start
assert rec['metadata']['background']['split']=='train'
assert rec['metadata']['generator']['split']=='train'
assert rec['power'].shape==(4096,10,384,2)
valid=~rec['ignore_mask'];truth=rec['rfi_mask']
a=int(np.argmax((truth&valid).sum(axis=(0,2,3))))
x=np.ascontiguousarray(rec['power'][:,a].transpose(2,0,1),dtype=np.float32)
y=np.ascontiguousarray(truth[:,a].transpose(2,0,1),dtype=np.float32)
v=np.ascontiguousarray(valid[:,a].transpose(2,0,1))
mean=x.reshape(2,-1).mean(1)[:,None,None];std=x.reshape(2,-1).std(1)[:,None,None]
x=(x-mean)/np.maximum(std,1e-6)
assert torch.cuda.is_available(),'A GPU is required for this benchmark.'
model=SegmentationModel(8,False,in_channels=2,out_channels=2).cuda()
assert sum(p.numel() for p in model.parameters())==26522
x=torch.from_numpy(x)[None].cuda();y=torch.from_numpy(y)[None].cuda();v=torch.from_numpy(v)[None].cuda()
opt=torch.optim.Adam(model.parameters(),lr=3e-4)
def step(train):
 with torch.set_grad_enabled(train):
  z=model(x);assert z.shape==y.shape
  loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none')[v].mean()
  assert torch.isfinite(loss)
  if train:opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 return float(loss.detach())
for _ in range(3):step(True)
times={}
for train in [True,False]:
 torch.cuda.synchronize();start=time.perf_counter()
 for _ in range(10):step(train)
 torch.cuda.synchronize();times['train' if train else 'inference']=(time.perf_counter()-start)/10
state=model.state_dict();clone=SegmentationModel(8,False,2,2).cuda();clone.load_state_dict(state)
with torch.no_grad():assert torch.equal(model(x),clone(x))
result={'background_pool':'train','gpu':torch.cuda.get_device_name(),'python':platform.python_version(),'torch':torch.__version__,
        'injection_seconds_per_recording':injection_seconds,'seconds_per_image':times,
        'input_shape':list(x.shape),'parameters':26522,'pol_label_disagreement_pixels':int((truth[...,0]!=truth[...,1]).sum()),
        'valid_pixels':int(v.sum()),'positive_valid_pixels':int((y.bool()&v).sum()),'checkpoint_reload_exact':True,
        'estimated_training_hours_40_epochs':40*(3800*times['train']+5*100*times['inference'])/3600,
        'estimate_note':'GPU compute only; excludes loader, full validation histograms, queue and preparation.'}
result.update(cuda_runtime=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
              parameter_dtype=str(next(model.parameters()).dtype),platform=platform.platform(),
              deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
              cudnn_deterministic=torch.backends.cudnn.deterministic,
              cudnn_benchmark=torch.backends.cudnn.benchmark,
              cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
              matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
try:
 result['nvidia_driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True,timeout=10).splitlines()[0]
except (OSError,subprocess.SubprocessError):result['nvidia_driver']='unavailable'
out=root/'repo/results/real_polarisation_scaling';out.mkdir(parents=True,exist_ok=True)
packages={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata.get('Name')}
(out/'environment_packages.json').write_text(json.dumps(packages,indent=2,sort_keys=True))
result['slurm_job_id']=os.environ.get('SLURM_JOB_ID','manual')
result['node']=platform.node()
allocation=out/'allocations'/result['slurm_job_id'];allocation.mkdir(parents=True,exist_ok=True)
(allocation/'environment.json').write_text(json.dumps(result,indent=2))
(allocation/'environment_packages.json').write_text(json.dumps(packages,indent=2,sort_keys=True))
completed=[n for n in [100,200,500,1000,2000] if (out/f'n_{n:04d}'/'result.json').exists()]
(allocation/'completed_before_training.json').write_text(json.dumps(completed))
(out/'environment.json').write_text(json.dumps(result,indent=2))
(root/'benchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
