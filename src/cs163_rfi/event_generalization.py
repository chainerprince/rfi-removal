"""Background-disjoint familiar-event versus unseen-event generalization diagnostic."""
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

ARMS = {'robust_local_event_holdout': (True, False)}



Images=frozen_module.Images
evaluate=frozen_module.evaluate
cache_root=frozen_module.cache_root


def event_holdout(frame,seed=163):
    frame=frame[frame.split.isin(['train','validation'])].copy()
    events={}
    for folder in frame.recording_path.unique():
        metadata=json.loads((Path(folder)/'recording.json').read_text())
        events[str(metadata['background']['id'])]=str(metadata['background']['event'])
    frame['event']=frame.background_id.astype(str).map(events)
    assert frame.event.notna().all()
    rng=np.random.default_rng(seed);reserved=set()
    development=frame[frame.split=='train']
    for event,group in development.groupby('event',sort=True):
        backgrounds=sorted(group.background_id.unique())
        if len(backgrounds)<2:continue
        count=max(1,int(round(.2*len(backgrounds))))
        chosen=rng.choice(backgrounds,size=min(count,len(backgrounds)-1),replace=False)
        reserved.update(chosen.tolist())
    frame.loc[(frame.split=='train') & frame.background_id.isin(reserved),'split']='familiar_holdout'
    train=frame[frame.split=='train'];familiar=frame[frame.split=='familiar_holdout'];unseen=frame[frame.split=='validation']
    assert len(familiar)>0 and len(train)>0 and len(unseen)>0
    assert set(familiar.event)<=set(train.event)
    assert not set(train.event)&set(unseen.event)
    assert not set(familiar.event)&set(unseen.event)
    for a,b in [(train,familiar),(train,unseen),(familiar,unseen)]:
        assert not set(a.background_id)&set(b.background_id)
        assert not set(a.recording_id)&set(b.recording_id)
    return frame


def run(arm):
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    seed=163;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    robust,context=ARMS[arm];private=paths.CHECKPOINT_DIR/'injection_event_generalization_v1'/arm
    public=paths.RESULTS_DIR/'injection_event_generalization_v1'/arm
    private.mkdir(parents=True,exist_ok=True);public.mkdir(parents=True,exist_ok=True)
    if (public/'metrics.json').exists():return
    metadata=json.loads((cache_root()/'parameters.json').read_text())
    assert metadata['dataset_catalog_sha256']==sha256(paths.INJECTION_DATA_DIR/'dataset.csv')
    assert metadata['source_sha256']==sha256(Path(frozen_module.__file__))
    gate=json.loads((paths.RESULTS_DIR/'injection_depth_ablation_v1/preflight.json').read_text())
    assert gate['passed'] and gate['source_sha256']==metadata['source_sha256']
    assert gate['gpu']==torch.cuda.get_device_name()
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=event_holdout(pd.read_csv(frozen/'resolved_manifest.csv'))
    frame.to_csv(private/'resolved_manifest.csv',index=False)
    norm=torch.load(frozen/'seed_163/plain8_w16_seed163/best.pt',map_location='cpu',weights_only=False)['normalization']
    datasets={s:Images(frame[frame.split==s],metadata,norm,robust,context) for s in ['train','validation','familiar_holdout']}
    sampler=torch.Generator().manual_seed(seed)
    loader=DataLoader(datasets['train'],batch_size=1,shuffle=True,generator=sampler,num_workers=0)
    model=original.PlainCNN(8,16).cuda()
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
    config=dict(arm=arm,seed=seed,robust_normalization=robust,axial_pooling=False,retained_antenna_mean=False,
        antenna_counts=sorted(set(metadata['retained_good_antennas'].values())),feed='B',train_images=len(datasets['train']),validation_images=len(datasets['validation']),
        source_sha256=sha256(Path(__file__)),parent_source_sha256=metadata['source_sha256'],dataset_catalog_sha256=metadata['dataset_catalog_sha256'],
        epochs=100,min_epochs=20,patience=10,min_delta=.001,learning_rate=3e-4,loss='Unweighted valid-pixel BCE',test_used=False,
        purpose='Local CNN trained with background-block-disjoint familiar-event holdout; original validation is unseen-event holdout and checkpoint-selection set.',split_counts={s:dict(images=len(f),recordings=f.recording_id.nunique(),backgrounds=f.background_id.nunique(),events=f.event.nunique()) for s,f in frame.groupby('split')},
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
        train=evaluate(model,datasets['train'],'cuda'),validation=evaluate(model,datasets['validation'],'cuda'),familiar_holdout=evaluate(model,datasets['familiar_holdout'],'cuda'),
        checkpoint_sha256=sha256(private/'best.pt')))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=list(ARMS))
    action=parser.parse_args().action
    run(action)
