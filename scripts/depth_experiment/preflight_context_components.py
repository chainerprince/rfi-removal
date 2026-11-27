"""Native-resolution checks for the new diagnostic; no saved model is changed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import numpy as np
import pandas as pd
import torch
from cs163_rfi import paths, injection_depth as original, context_diagnosis as ablation, depth_ablation as frozen_module
from cs163_rfi.real_scaling import sha256,write_json

torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
root=paths.CHECKPOINT_DIR/'injection_depth_v1'
frame=pd.read_csv(root/'resolved_manifest.csv');frame=frame[frame.split=='train']
metadata=json.loads((ablation.cache_root()/'parameters.json').read_text())
assert metadata['source_sha256']==sha256(frozen_module.__file__)
state=torch.load(root/'seed_163/plain8_w16_seed163/best.pt',map_location='cpu',weights_only=False)
norm=state['normalization'];row=frame.iloc[:1]
base=ablation.Images(row,metadata,norm,False,False)[0]
reference=original.Images(row,norm)[0]
assert all(torch.equal(a,b) for a,b in zip(base,reference))
results=[]
for arm,(robust,context) in ablation.ARMS.items():
    dataset=ablation.Images(row,metadata,norm,robust,context)
    dataset.local_capacity=(arm=='robust_local_capacity')
    x,y,v=(a[None].cuda() for a in dataset[0]);assert torch.isfinite(x).all()
    model=ablation.build_component(arm).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    first=None;losses=[]
    for i in range(3):
        optimizer.zero_grad(set_to_none=True);z=model(x)
        assert z.shape==y.shape
        loss=original.masked_loss(z,y,v);assert torch.isfinite(loss)
        loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step();losses.append(float(loss.detach()))
    assert losses[-1]<losses[0]
    results.append(dict(arm=arm,input_shape=list(x.shape),losses=losses))
    del model,optimizer,x,y,v;torch.cuda.empty_cache()
out=paths.RESULTS_DIR/'injection_context_components_v1';out.mkdir(parents=True,exist_ok=True)
write_json(out/'preflight.json',dict(passed=True,original_inputs_match_exactly=True,source_sha256=sha256(ablation.__file__),checks=results,
    gpu=torch.cuda.get_device_name(),normalization_label_free=True,test_used=False))
print('Native-resolution forward/backward, input parity, finite gradients and loss decrease passed.',flush=True)
