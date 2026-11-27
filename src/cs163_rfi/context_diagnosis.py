"""Component controls for the frozen normalization/context follow-up."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from . import paths, injection_depth as original
from .context_models import AxialContext
from . import depth_ablation as frozen_module
from .real_scaling import average_precision, sha256, write_json

ARMS = {'robust_antenna_only': (True, True), 'robust_axial_only': (True, False),
        'robust_local_capacity': (True, True)}



class Images(frozen_module.Images):
    def __getitem__(self,index):
        x,y,v=super().__getitem__(index)
        if getattr(self,'local_capacity',False):x[1]=x[0]
        return x,y,v


cache_root=frozen_module.cache_root
ContextCNN=frozen_module.ContextCNN


class LocalMix(AxialContext):
    """Same parameter count as axial context; strictly local feature fusion."""
    def forward(self,z):
        return z+self.mix(torch.cat([z,z,z],dim=1))


def build_component(arm):
    if arm=='robust_antenna_only':
        model=original.PlainCNN(8,16)
        model.features[0]=nn.Conv2d(2,16,3,padding=1)
        return model
    if arm=='robust_axial_only':
        model=ContextCNN();model.features[0]=nn.Conv2d(1,16,3,padding=1)
        return model
    if arm=='robust_local_capacity':
        model=ContextCNN()
        # Preserve identical initialized tensors to full-context model.
        local=LocalMix(16);local.load_state_dict(model.context.state_dict());model.context=local
        return model
    raise ValueError(arm)


evaluate=frozen_module.evaluate

def run(arm):
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    seed=163;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    robust,context=ARMS[arm];private=paths.CHECKPOINT_DIR/'injection_context_components_v1'/arm
    public=paths.RESULTS_DIR/'injection_context_components_v1'/arm
    private.mkdir(parents=True,exist_ok=True);public.mkdir(parents=True,exist_ok=True)
    if (public/'metrics.json').exists():return
    metadata=json.loads((cache_root()/'parameters.json').read_text())
    assert metadata['dataset_catalog_sha256']==sha256(paths.INJECTION_DATA_DIR/'dataset.csv')
    assert metadata['source_sha256']==sha256(Path(frozen_module.__file__))
    gate=json.loads((paths.RESULTS_DIR/'injection_depth_ablation_v1/preflight.json').read_text())
    assert gate['passed'] and gate['source_sha256']==metadata['source_sha256']
    assert gate['gpu']==torch.cuda.get_device_name()
    component_gate=json.loads((paths.RESULTS_DIR/'injection_context_components_v1/preflight.json').read_text())
    assert component_gate['passed'] and component_gate['source_sha256']==sha256(Path(__file__))
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(frozen/'resolved_manifest.csv')
    norm=torch.load(frozen/'seed_163/plain8_w16_seed163/best.pt',map_location='cpu',weights_only=False)['normalization']
    datasets={s:Images(frame[frame.split==s],metadata,norm,robust,context) for s in ['train','validation']}
    sampler=torch.Generator().manual_seed(seed)
    loader=DataLoader(datasets['train'],batch_size=1,shuffle=True,generator=sampler,num_workers=0)
    for dataset in datasets.values():dataset.local_capacity=(arm=='robust_local_capacity')
    model=build_component(arm).cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    history=[];best=-float('inf');anchor=-float('inf');stale=0;start=1
    last=private/'last.pt'
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for k,v in values.items():
                if isinstance(v,torch.Tensor):values[k]=v.cuda()
        history=state['history'];best=state['best'];anchor=state['anchor'];stale=state['stale'];start=state['epoch']+1
        sampler.set_state(state['sampler']);torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    config=dict(arm=arm,seed=seed,robust_normalization=robust,axial_pooling=(arm=='robust_axial_only'),retained_antenna_mean=(arm=='robust_antenna_only'),
        antenna_counts=sorted(set(metadata['retained_good_antennas'].values())),feed='B',train_images=len(datasets['train']),validation_images=len(datasets['validation']),
        source_sha256=sha256(Path(__file__)),parent_source_sha256=metadata['source_sha256'],dataset_catalog_sha256=metadata['dataset_catalog_sha256'],
        epochs=100,min_epochs=20,patience=10,min_delta=.001,learning_rate=3e-4,loss='Unweighted valid-pixel BCE',test_used=False,
        purpose='Single-seed component controls: antenna only, axial only, parameter-matched strictly local control. Compare frozen robust_context arm.',
        normalization=metadata['normalization'],parameters=sum(p.numel() for p in model.parameters()))
    write_json(public/'config.json',config)
    if not (start>20 and stale>=10):
        for epoch in range(start,101):
            model.train();total=0.;pixels=0
            for x,y,v in loader:
                x,y,v=x.cuda(),y.cuda(),v.cuda();optimizer.zero_grad(set_to_none=True)
                loss=original.masked_loss(model(x),y,v)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();optimizer.step();n=int(v.sum());total+=float(loss.detach())*n;pixels+=n
            val=evaluate(model,datasets['validation'],'cuda')
            if val['ap']>best:
                best=val['ap'];torch.save(dict(model=model.state_dict(),epoch=epoch,validation=val,config=config),private/'best.pt')
            if val['ap']>anchor+.001:anchor=val['ap'];stale=0
            else:stale+=1
            history.append(dict(epoch=epoch,online_train_bce=total/pixels,**{'validation_'+k:v for k,v in val.items()}))
            pd.DataFrame(history).to_csv(public/'history.csv',index=False)
            state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,anchor=anchor,stale=stale,epoch=epoch,
                sampler=sampler.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(state,private/'last.tmp');os.replace(private/'last.tmp',last)
            print(arm,epoch,val,flush=True)
            if epoch>=20 and stale>=10:break
    best_state=torch.load(private/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(best_state['model'])
    write_json(public/'metrics.json',dict(config=config,best_epoch=best_state['epoch'],epochs_run=len(history),
        train=evaluate(model,datasets['train'],'cuda'),validation=evaluate(model,datasets['validation'],'cuda'),
        checkpoint_sha256=sha256(private/'best.pt')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=list(ARMS))
    action=parser.parse_args().action
    run(action)
