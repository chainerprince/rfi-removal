"""Full-resolution GPU gate; uses training labels only and never opens test masks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import importlib.util
import importlib.metadata
import platform
import numpy as np
import torch
from cs163_rfi import paths
from cs163_rfi.capacity_models import CapacitySegmentationModel as ContextSegmentationModel
from cs163_rfi.capacity_pseudo import folders, recipe, setup_torch
from cs163_rfi.real_scaling import sha256, write_json
from cs163_rfi.weak_data import HumanDataset, assert_isolation, fit_normalization, raw_view, local_power, antenna_mean
from cs163_rfi.weak_learning import loss_on_valid
from cs163_rfi.capacity_training import train_stage

setup_torch()
assert torch.cuda.is_available()
data,output,checkpoints=folders()
protocol=json.loads((data/'protocol_private.json').read_text());assert_isolation(protocol)
frozen=recipe(data,output,Path(os.environ['RFI_MODEL_REFERENCE']))
spec=importlib.util.spec_from_file_location('scientific_checks',paths.REPO_ROOT/'tests/test_weak_pseudo.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
assert result.wasSuccessful() and not result.skipped
capacity_spec=importlib.util.spec_from_file_location('capacity_checks',paths.REPO_ROOT/'tests/test_capacity_learning.py')
capacity_module=importlib.util.module_from_spec(capacity_spec);capacity_spec.loader.exec_module(capacity_module)
capacity_result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(capacity_module))
assert capacity_result.wasSuccessful() and not capacity_result.skipped
for name,digest in protocol['cache_file_sha256'].items():assert sha256(data/name)==digest
training=[v for v in protocol['human'] if v['split']=='train']
assert fit_normalization(data,training)==protocol['normalization']
# Independently decode nibble voltages, then average all antennas on real native blocks.
for item in training[:3]:
    raw=raw_view(paths.UNLABELLED_DIR/(item['block']+'.raw.npy'))
    assert np.array_equal(local_power(raw,item['antenna']),np.load(data/item['power']))
    total=np.zeros((4096,384,2),np.float64)
    for ant in range(96):
        codes=raw[:,ant].transpose(0,2,1,3).reshape(4096,384,2).astype(np.int16)
        re=codes&15;im=codes>>4;re[re>=8]-=16;im[im>=8]-=16
        total+=re*re+im*im
    expected=(total/96).astype(np.float32).transpose(2,0,1)
    assert np.array_equal(expected,np.load(data/item['context']))
    del raw,total,expected
human=HumanDataset(data,protocol,'train');x,y,valid=(v[None].cuda() for v in human[0])
checks=[]
for skips in [False,True]:
    torch.manual_seed(163);torch.cuda.reset_peak_memory_stats()
    model=ContextSegmentationModel(skips).cuda();count=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);losses=[];began=time.perf_counter()
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True);z=model(x);assert z.shape==(1,2,4096,384)
        loss=loss_on_valid(z,y,valid);assert torch.isfinite(loss)
        loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step();losses.append(float(loss.detach()))
    assert min(losses[-5:])<losses[0],'Native training did not decrease the training loss.'
    with torch.no_grad():
        model.eval();clone=ContextSegmentationModel(skips).cuda();clone.load_state_dict(model.state_dict());clone.eval()
        assert torch.equal(model(x),clone(x))
    checks.append(dict(architecture='unet' if skips else 'cnn',parameters=count,initial_loss=losses[0],final_loss=losses[-1],seconds_per_step=(time.perf_counter()-began)/20,peak_bytes=torch.cuda.max_memory_allocated()))
    del model,clone,optimizer;torch.cuda.empty_cache()
small_train=HumanDataset(data,protocol,'train');small_train.items=small_train.items[:2]
small_val=HumanDataset(data,protocol,'val')
small_val.items=sorted(small_val.items,key=lambda v:not any(f['decision']=='rfi' for f in v['labels']))[:2]
trial_root=data/'preflight-artifacts'
for architecture in ['cnn','unet']:
    args=dict(architecture=architecture,branch='preflight',round_index=0,
        run=trial_root/architecture/'results',checkpoint_dir=trial_root/architecture/'checkpoints',
        fingerprint=frozen['fingerprint'],human=small_train,validation=small_val,
        device=torch.device('cuda'),epochs=2,workers=0)
    result_stage=train_stage(**args)
    assert result_stage['epochs']==2 and result_stage['optimizer_updates']==4
    assert train_stage(**args)==result_stage
write_json(output/'preflight.json',dict(passed=True,fingerprint=frozen['fingerprint'],tests=result.testsRun+capacity_result.testsRun,
    cache_files_checked=len(protocol['cache_file_sha256']),native_blocks_checked=3,input_shape=list(x.shape),
    output_shape=[1,2,4096,384],gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(),native_training=checks))
write_json(output/'runtime.json',dict(python=platform.python_version(),platform=platform.platform(),
    packages={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','scipy','scikit-learn','matplotlib']},
    gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines(),
    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
    tf32_cudnn=torch.backends.cudnn.allow_tf32))
print('All preflight gates passed.',flush=True)
