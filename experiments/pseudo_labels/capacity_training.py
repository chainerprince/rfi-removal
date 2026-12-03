"""Unchanged weak-learning stage algorithm with an explicit larger-model factory.

The original experiment modules are preserved. Shared loss, loaders, calibration
and evaluation are imported rather than changed.
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .capacity_models import CapacitySegmentationModel
from .real_scaling import SEED, average_precision, atomic_checkpoint, sha256, write_json
from .weak_learning import calibration, cycle, evaluate, loss_on_valid, make_loader, set_order


def build_model(architecture, device):
    if architecture not in ['cnn', 'unet']:
        raise ValueError('Unknown architecture.')
    return CapacitySegmentationModel(use_skips=architecture == 'unet').to(device)


def load_model(checkpoint, architecture, device, fingerprint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert state['fingerprint'] == fingerprint and state['architecture'] == architecture
    model = build_model(architecture, device)
    model.load_state_dict(state['model'], strict=True)
    return model, state


def train_stage(*,architecture,branch,round_index,run,checkpoint_dir,fingerprint,
                human,validation,device,epochs,workers=2,parent=None,pseudo=None,
                pseudo_enabled=False,pseudo_weight=.25,baseline=False,calibration_settings=None):
    """One fixed-budget round; human-only controls use identical human orders/update counts."""
    run,checkpoint_dir=Path(run),Path(checkpoint_dir)
    run.mkdir(parents=True,exist_ok=True);checkpoint_dir.mkdir(parents=True,exist_ok=True)
    if (run/'result.json').exists():
        result=json.loads((run/'result.json').read_text());assert result['fingerprint']==fingerprint
        return result
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED)
    model=build_model(architecture,device);optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    parent_hash=sha256(parent) if parent is not None else None
    if parent is not None:
        state=torch.load(parent,map_location='cpu',weights_only=False)
        assert state['fingerprint']==fingerprint and state['architecture']==architecture
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    train_batches=make_loader(human,SEED,workers,True)
    val_batches=make_loader(validation,SEED+1,workers)
    pseudo_batches=make_loader(pseudo,SEED+2,workers,True) if pseudo is not None and pseudo_enabled else None
    # Controls receive the same epoch length as SSL even though they do not load pseudo masks.
    steps=max(len(human),len(pseudo) if pseudo is not None else 0)
    history=[];best=-1.;best_epoch=0;anchor=-1.;anchor_epoch=0;start=1;updates=0
    if (checkpoint_dir/'last.pt').exists():
        state=torch.load(checkpoint_dir/'last.pt',map_location='cpu',weights_only=False)
        assert state['fingerprint']==fingerprint and state['parent_sha256']==parent_hash
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];best_epoch=state['best_epoch']
        anchor=state['anchor'];anchor_epoch=state['anchor_epoch'];start=state['epoch']+1;updates=state['updates']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    stopped=baseline and history and history[-1]['epoch']>=20 and history[-1]['epoch']-anchor_epoch>=10
    for epoch in ([] if stopped else range(start,epochs+1)):
        began=time.perf_counter();order_seed=SEED+round_index*10000+epoch
        set_order(train_batches,order_seed)
        if pseudo_batches is not None:set_order(pseudo_batches,order_seed+1000000)
        human_iter=cycle(train_batches);pseudo_iter=cycle(pseudo_batches) if pseudo_batches is not None else None
        model.train();loss_sum=0.;pseudo_sum=0.
        for _ in range(steps):
            x,y,valid=(v.to(device) for v in next(human_iter))
            optimizer.zero_grad(set_to_none=True)
            human_loss=loss_on_valid(model(x),y,valid)
            loss=human_loss;pseudo_loss=None
            if pseudo_iter is not None:
                px,py,pv=(v.to(device) for v in next(pseudo_iter))
                pseudo_loss=loss_on_valid(model(px),py,pv,balanced=True)
                loss=loss+pseudo_weight*pseudo_loss
            assert torch.isfinite(loss)
            loss.backward();optimizer.step();updates+=1
            loss_sum+=float(human_loss.detach())
            if pseudo_loss is not None:pseudo_sum+=float(pseudo_loss.detach())
        ph,nh,_=evaluate(model,val_batches,device);ap=average_precision(ph.sum(0),nh.sum(0))
        assert ap is not None and np.isfinite(ap)
        history.append(dict(epoch=epoch,human_loss=loss_sum/steps,pseudo_loss=pseudo_sum/steps,
                            validation_ap=ap,optimizer_updates=updates,seconds=time.perf_counter()-began))
        common=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),architecture=architecture,
                    branch=branch,round=round_index,epoch=epoch,validation_ap=ap,
                    fingerprint=fingerprint,parent_sha256=parent_hash,updates=updates)
        if ap>best:
            best=ap;best_epoch=epoch;atomic_checkpoint(checkpoint_dir/'best.pt',common)
        if ap>anchor+.001:anchor=ap;anchor_epoch=epoch
        atomic_checkpoint(checkpoint_dir/'last.pt',dict(**common,history=history,best=best,best_epoch=best_epoch,
            anchor=anchor,anchor_epoch=anchor_epoch,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        write_json(run/'status.json',dict(state='training',epoch=epoch,best_epoch=best_epoch,validation_ap=best))
        print(f'{architecture} {branch} round={round_index} epoch={epoch} val_box_AP={ap:.6f} seconds={history[-1]["seconds"]:.1f}',flush=True)
        if baseline and epoch>=20 and epoch-anchor_epoch>=10:
            stopped=True;break
    pd.DataFrame(history).to_csv(run/'history.csv',index=False)
    selected,state=load_model(checkpoint_dir/'best.pt',architecture,device,fingerprint)
    ph,nh,_=evaluate(selected,val_batches,device)
    reproduced=average_precision(ph.sum(0),nh.sum(0));assert abs(reproduced-best)<1e-10
    cuts=calibration(ph,nh,**(calibration_settings or {}))
    np.savez_compressed(run/'validation_histograms.npz',positive=ph,negative=nh)
    write_json(run/'calibration.json',cuts)
    result=dict(architecture=architecture,branch=branch,round=round_index,best_epoch=best_epoch,
        epochs=len(history),validation_ap=best,fingerprint=fingerprint,
        parent_sha256=parent_hash,checkpoint_sha256=sha256(checkpoint_dir/'best.pt'),
        optimizer_updates=updates,updates_at_selected_checkpoint=state['updates'],steps_per_epoch=steps,
        pseudo_enabled=bool(pseudo_enabled),pseudo_weight=pseudo_weight if pseudo_enabled else 0,
        stopping_reason='validation_plateau' if stopped else 'fixed_epoch_budget',
        calibration=cuts,parameter_count=sum(p.numel() for p in selected.parameters()))
    write_json(run/'result.json',result);write_json(run/'status.json',dict(state='complete',**result))
    return result
