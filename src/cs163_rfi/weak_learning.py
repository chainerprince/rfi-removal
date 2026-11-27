"""Training/evaluation primitives for partially annotated feeds and confident pseudo masks."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler
from .context_models import ContextSegmentationModel
from .real_scaling import BINS, SEED, average_precision, atomic_checkpoint, best_cut, histograms, metrics, sha256, write_json
from .weak_data import HumanDataset, unpack_masks


def calibration(positive, negative, *, precision=.9, fallback_precision=.8, min_support=128, negative_fnr=.05):
    """Validation-box precision gate for positives; <=5% positive-tail gate for negatives."""
    ph, nh = positive.sum(0), negative.sum(0)
    assert ph.sum()>0, 'Validation must contain annotated positive pixels.'
    tp = np.cumsum(ph[::-1])[::-1]; fp = np.cumsum(nh[::-1])[::-1]
    p = np.divide(tp, tp+fp, out=np.zeros(BINS), where=(tp+fp)>0)
    used_precision=precision
    allowed = (p >= precision) & (tp >= min_support)
    if not allowed.any() and fallback_precision is not None:
        assert 0<fallback_precision<=precision
        used_precision=fallback_precision
        allowed=(p>=fallback_precision)&(tp>=min_support)
    if allowed.any():
        support = tp[allowed].max()
        pos = int(np.flatnonzero(allowed & (tp == support))[-1])
    else:
        pos = BINS
    missed = np.cumsum(ph)
    cap = min(pos-1, int(.1*(BINS-1)))
    allowed_negative = np.flatnonzero((missed <= negative_fnr*ph.sum()) & (np.arange(BINS) <= cap))
    neg = int(allowed_negative[-1]) if len(allowed_negative) else -1
    return dict(positive_cut=pos, negative_cut=neg, bins=BINS,
                validation_positive_precision=float(p[pos]) if pos < BINS else None,
                validation_positive_support=int(tp[pos]) if pos < BINS else 0,
                requested_precision=precision, precision_target_used=used_precision,
                maximum_negative_false_negative_fraction=negative_fnr,
                evaluation_cut=best_cut(ph, nh))


def consensus(first, second, first_cut, second_cut, policy='intersection'):
    """Accept high/high positives and low/low negatives; other pixels remain unlabelled."""
    quantize = lambda x: np.floor(np.clip(x.astype(np.float64),0,1)*(BINS-1)).astype(np.int32)
    a, b = quantize(first), quantize(second)
    assert a.shape==b.shape, 'Teacher predictions must be aligned.'
    high_a, high_b = a >= first_cut['positive_cut'], b >= second_cut['positive_cut']
    if policy == 'intersection':positive = high_a & high_b
    elif policy == 'union':positive = high_a | high_b
    else:raise ValueError('Unknown consensus policy.')
    negative = (a <= first_cut['negative_cut']) & (b <= second_cut['negative_cut'])
    assert not (positive & negative).any()
    return positive, positive | negative


def loss_on_valid(logits, target, valid, *, balanced=False):
    """Unannotated feeds/disagreements have exactly zero gradient."""
    if not bool(valid.any()):return logits.sum()*0
    values = torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
    if not balanced:return values[valid].mean()
    parts = [values[valid & (target == label)].mean() for label in [0,1] if bool((valid & (target == label)).any())]
    return torch.stack(parts).mean()


def make_loader(dataset, seed, workers=2, shuffle=False):
    sampler = RandomSampler(dataset,generator=torch.Generator().manual_seed(seed)) if shuffle else None
    return DataLoader(dataset,batch_size=1,sampler=sampler,num_workers=workers,pin_memory=True,
                      persistent_workers=workers>0,generator=torch.Generator().manual_seed(seed+1701))


def set_order(batches, seed):
    if batches.sampler is not None and hasattr(batches.sampler,'generator'):
        batches.sampler.generator.manual_seed(seed)


def cycle(batches):
    while True:
        yield from batches


def evaluate(model, batches, device, *, by_date=False):
    model.eval();positive=np.zeros((2,BINS),np.int64);negative=positive.copy();groups={}
    with torch.no_grad():
        for i,(x,y,valid) in enumerate(batches):
            probability=model(x.to(device)).sigmoid().cpu().numpy()
            ph,nh=histograms(probability,y.numpy().astype(bool),valid.numpy())
            positive+=ph;negative+=nh
            if by_date:
                key=batches.dataset.items[i]['group']
                pair=groups.setdefault(key,[np.zeros_like(ph),np.zeros_like(nh)])
                pair[0]+=ph;pair[1]+=nh
    return positive,negative,groups


class PseudoDataset(HumanDataset):
    def __init__(self,data,protocol,manifest):
        super().__init__(data,protocol,'train')
        self.items=manifest['items']

    def __getitem__(self,index):
        item=self.items[index];target,valid=unpack_masks(self.data/item['pseudo_mask'])
        return self.input(item),torch.from_numpy(target.astype(np.float32)),torch.from_numpy(valid)


def build_model(architecture, device):
    assert architecture in ['cnn','unet']
    return ContextSegmentationModel(use_skips=architecture=='unet').to(device)


def load_model(checkpoint, architecture, device, fingerprint):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['fingerprint']==fingerprint and state['architecture']==architecture
    model=build_model(architecture,device);model.load_state_dict(state['model'],strict=True)
    return model,state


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
