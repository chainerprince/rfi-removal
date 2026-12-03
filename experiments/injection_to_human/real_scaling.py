"""Two-polarisation scaling on the supplied real-background injection dataset.

One image = one recording/antenna with both feeds. Background and RFI-template
observing events use the same canonical train/val/test assignment. Ignored pixels contribute to neither loss nor scores.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler
from . import paths
from .models import SegmentationModel

BINS = 65536
SIZES = (100, 200, 500, 1000, 2000)
SEED = 163


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def winner():
    reference=paths.REPO_ROOT/'results/reference/grid_24.csv'
    row=pd.read_csv(reference).sort_values('pixel_ap',ascending=False).iloc[0]
    return dict(architecture=str(row.architecture),base_channels=int(row.base_channels),
                loss=str(row.loss),learning_rate=float(row.learning_rate),
                source='results/reference/grid_24.csv',source_sha256=sha256(reference),
                historical_validation_ap=float(row.pixel_ap))


def raw_image(data, item):
    root=Path(data)/item['path'];ant=item['antenna']
    p=np.load(root/'power.npy',mmap_mode='r',allow_pickle=False)
    if p.shape[0]!=4096 or p.shape[2:]!=(384,2):raise ValueError(f'Unexpected shape: {p.shape}')
    power=np.ascontiguousarray(p[:,ant].transpose(2,0,1),dtype=np.float32)
    def mask(name):
        packed=np.load(root/name,mmap_mode='r',allow_pickle=False)[:,ant]
        return np.ascontiguousarray(np.unpackbits(packed,axis=1,count=384).transpose(2,0,1),dtype=bool)
    truth=mask('rfi_mask.npy');valid=~mask('ignore_mask.npy')
    assert power.shape==truth.shape==valid.shape==(2,4096,384)
    assert np.isfinite(power).all() and (power>=0).all()
    return power,truth,valid


def assert_source_isolation(sources):
    # A real observation must not be a background in one split and an RFI
    # template in another. Separate category checks alone miss that leakage.
    joint={split:set(groups['event'])|set(groups.get('rfi_event',set())) for split,groups in sources.items()}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not joint[a]&joint[b],f'cross-domain event leakage: {a}/{b}'
    for a,b in [('train','val'),('train','test'),('val','test')]:
        for group in sources[a]:
            assert not sources[a][group]&sources[b][group],f'{group} leakage: {a}/{b}'


def select_images(pools,counts=None,seed=SEED):
    counts=counts or {'train':2000,'val':100,'test':100}
    selections={}
    for offset,s in enumerate(['train','val','test']):
        order=np.random.default_rng(seed+offset).permutation(len(pools[s]))
        assert len(order)>=counts[s],f'Need {counts[s]} paired images in {s}.'
        selections[s]=[pools[s][i] for i in order[:counts[s]]]
        assert len({(x['sample_id'],x['antenna']) for x in selections[s]})==counts[s]
    return selections


def prepare(data, output):
    data=Path(data);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists():
        protocol=json.loads((output/'protocol.json').read_text())
        assert protocol['dataset_csv_sha256']==sha256(data/'dataset.csv'),'Dataset catalog changed.'
        assert protocol['grid_winner']==winner(),'Grid reference changed.'
        assert protocol['version']>=2,'Use a joint-source-isolated experiment.'
        assert_source_isolation({s:{k:set(v) for k,v in groups.items()} for s,groups in protocol['source_isolation'].items()})
        return protocol
    table=pd.read_csv(data/'dataset.csv')
    assert set(table.split)=={'train','val','test'}
    pools={s:[] for s in ['train','val','test']}
    sources={s:{'background':set(),'event':set(),'rfi_event':set(),'rfi_line':set()} for s in pools}
    audit=[]
    for row in table.itertuples():
        metadata=json.loads((data/row.path/'recording.json').read_text())
        assert metadata['background']['split']==row.split
        assert metadata['generator']['split']==row.split
        assert metadata['generator']['bad_antennas']=='ignore'
        sources[row.split]['background'].add(metadata['background']['id'])
        sources[row.split]['event'].add(metadata['background']['event'])
        for event in metadata['events']:
            source=event.get('source',{})
            for key in ['event','train_event']:
                if key in source:sources[row.split]['rfi_event'].add(str(source[key]))
            if 'line_mhz' in source:sources[row.split]['rfi_line'].add(f"{source['line_mhz']:.2f}")
        shape=metadata['shape'];assert shape[0]==4096 and shape[2:]==[384,2]
        files={name:sha256(data/row.path/name) for name in ['power.npy','rfi_mask.npy','ignore_mask.npy','recording.json']}
        audit.append({'sample_id':int(row.sample_id),'path':row.path,'sha256':files})
        for a in range(shape[1]):
            pools[row.split].append(dict(sample_id=int(row.sample_id),path=row.path,antenna=a,
                 antenna_index=int(metadata['antenna_index'][a]),background=metadata['background']['id'],
                 event=metadata['background']['event'],split=row.split))
    assert_source_isolation(sources)
    selections=select_images(pools)
    # Sanity-check every selected image; no rejection/redrawing based on label prevalence.
    stats={}
    for s,items in selections.items():
        positives=np.zeros(2,np.int64);valids=positives.copy();disagreement=0
        for item in items:
            _,truth,valid=raw_image(data,item)
            positives+=(truth&valid).sum((1,2));valids+=valid.sum((1,2))
            disagreement+=int(((truth[0]!=truth[1])&valid[0]&valid[1]).sum())
        assert (valids>0).all() and (positives>0).all(),f'Undefined AP in {s}; inspect this fixed split.'
        stats[s]={'images':len(items),'valid_pixels_per_pol':valids.tolist(),
                  'positive_pixels_per_pol':positives.tolist(),'valid_pol_disagreement_pixels':disagreement}
    protocol=dict(version=2,seed=SEED,training_sizes=list(SIZES),validation_images=100,test_images=100,
       dataset_csv_sha256=sha256(data/'dataset.csv'),grid_winner=winner(),
       implementation_sha256={name:sha256(Path(__file__).with_name(name)) for name in ['models.py','real_scaling.py']},selections=selections,statistics=stats,
       source_isolation={s:{k:sorted(v) for k,v in groups.items()} for s,groups in sources.items()},
       sampling='Uniform paired images without replacement within canonical event-aligned pools; nested training prefixes.',
       source_split_policy='RFI-template event assignments define background assignments; background-only events retain their original pool.',
       source_alignment_sha256=sha256(output/'source_alignment.json') if (output/'source_alignment.json').exists() else None,
       model='Two-input/two-output version of the original grid winner, trained from scratch.',
       normalization='Per-feed mean/std from valid negative pixels of this training subset only.',
       selection='Highest validation pooled pixel AP; minimum 20 epochs; patience 10 for AP improvement >0.001; maximum 100 epochs.',
       threshold='One global cutoff maximizing validation pooled F1, frozen before test.',
       ignore_policy='Ignore masks excluded from loss, normalization and metrics; bad antennas ignored by generator.',
       test_scope='Injected held-out development test, not the separately hand-labelled real-data test.',
       seeds_note='One training seed per size; this initial overnight experiment does not estimate seed variability.')
    write_json(output/'data_integrity.json',audit)
    write_json(output/'protocol.json',protocol)
    return protocol


class PairedDataset(Dataset):
    def __init__(self,data,items,normalization):
        self.data=data;self.items=items
        self.mean=np.asarray(normalization['mean'],np.float32)[:,None,None]
        self.std=np.asarray(normalization['std'],np.float32)[:,None,None]
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        x,y,valid=raw_image(self.data,self.items[i])
        x=(x-self.mean)/self.std
        assert np.isfinite(x).all()
        return torch.from_numpy(x),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(valid)


def normalization(data,items):
    counts=np.zeros(2,np.int64);sums=np.zeros(2);squares=np.zeros(2)
    for item in items:
        x,y,v=raw_image(data,item)
        for p in range(2):
            values=x[p][v[p]&~y[p]].astype(np.float64)
            counts[p]+=len(values);sums[p]+=values.sum();squares[p]+=(values*values).sum()
    assert (counts>0).all()
    mean=sums/counts;std=np.sqrt(np.maximum(squares/counts-mean*mean,0))
    assert np.isfinite(std).all() and (std>0).all()
    return dict(mean=mean.tolist(),std=std.tolist(),negative_pixels=counts.tolist())


def masked_bce(logits,target,valid):
    assert logits.shape==target.shape==valid.shape
    assert valid.dtype==torch.bool and bool(valid.any())
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')[valid].mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite masked BCE.')
    return loss


def histograms(probability,target,valid):
    q=np.floor(np.clip(probability.astype(np.float64),0,1)*(BINS-1)).astype(np.int64)
    ph=np.zeros((2,BINS),np.int64);nh=ph.copy()
    for p in range(2):
        ph[p]=np.bincount(q[:,p][valid[:,p]&target[:,p]],minlength=BINS)
        nh[p]=np.bincount(q[:,p][valid[:,p]&~target[:,p]],minlength=BINS)
    return ph,nh


def average_precision(ph,nh):
    total=int(ph.sum())
    if not total:return None
    tp=np.cumsum(ph[::-1]);fp=np.cumsum(nh[::-1]);den=tp+fp
    precision=np.divide(tp,den,out=np.zeros_like(tp,dtype=float),where=den>0)
    return float(np.dot(ph[::-1]/total,precision))


def best_cut(ph,nh):
    tp=np.r_[np.cumsum(ph[::-1])[::-1],0];fp=np.r_[np.cumsum(nh[::-1])[::-1],0]
    den=ph.sum()+tp+fp;f1=np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0)
    return int(np.flatnonzero(f1==f1.max())[-1])


def metrics(ph,nh,cut):
    tp=int(ph[cut:].sum());fp=int(nh[cut:].sum());fn=int(ph.sum())-tp;tn=int(nh.sum())-fp
    divide=lambda a,b:a/b if b else None
    return dict(ap=average_precision(ph,nh),tp=tp,fp=fp,fn=fn,tn=tn,
         precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),f1=divide(2*tp,2*tp+fp+fn),fpr=divide(fp,fp+tn))


def loader(dataset,shuffle,seed,workers):
    sampler=RandomSampler(dataset,generator=torch.Generator().manual_seed(seed)) if shuffle else None
    return DataLoader(dataset,batch_size=1,sampler=sampler,num_workers=workers,
          generator=torch.Generator().manual_seed(seed+17),pin_memory=True,persistent_workers=workers>0)


def epoch(model,batches,device,optimizer=None):
    model.train(optimizer is not None);total=0.;pixels=0
    ph=np.zeros((2,BINS),np.int64);nh=ph.copy()
    for x,y,valid in batches:
        x,y,valid=(a.to(device,non_blocking=True) for a in (x,y,valid))
        with torch.set_grad_enabled(optimizer is not None):
            z=model(x);loss=masked_bce(z,y,valid)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        count=int(valid.sum());total+=float(loss.detach())*count;pixels+=count
        if optimizer is None:
            a,b=histograms(z.detach().sigmoid().cpu().numpy(),y.cpu().numpy().astype(bool),valid.cpu().numpy())
            ph+=a;nh+=b
    assert pixels>0
    return total/pixels,ph,nh


def atomic_checkpoint(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(value,tmp);tmp.replace(path)


def train(data,output,n,workers=2,max_epochs=100):
    protocol=json.loads((Path(output)/'protocol.json').read_text());assert n in SIZES
    assert protocol['dataset_csv_sha256']==sha256(Path(data)/'dataset.csv')
    assert protocol['implementation_sha256']=={name:sha256(Path(__file__).with_name(name)) for name in ['models.py','real_scaling.py']},'Implementation changed after split freeze.'
    run=Path(output)/f'n_{n:04d}';run.mkdir(exist_ok=True)
    ckpt=paths.CHECKPOINT_DIR/run.resolve().relative_to(paths.RESULTS_DIR.resolve());ckpt.mkdir(parents=True,exist_ok=True)
    if (run/'result.json').exists():return json.loads((run/'result.json').read_text())
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(),'Use a GPU allocation.'
    device=torch.device('cuda');selected=protocol['selections'];items=selected['train'][:n]
    norm_file=run/'normalization.json'
    norm=json.loads(norm_file.read_text()) if norm_file.exists() else normalization(data,items)
    write_json(norm_file,norm)
    sets={s:PairedDataset(data,items if s=='train' else selected[s],norm) for s in ['train','val','test']}
    batches={s:loader(ds,s=='train',SEED+(s!='train'),workers) for s,ds in sets.items()}
    config=protocol['grid_winner'];assert config['loss']=='bce'
    model=SegmentationModel(config['base_channels'],config['architecture']=='unet',2,2).to(device)
    assert sum(p.numel() for p in model.parameters())==26522
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    fingerprint=sha256(Path(output)/'protocol.json');history=[];best=-1.;anchor=-1.;anchor_epoch=0;start=1;best_epoch=0
    if (ckpt/'last.pt').exists():
        state=torch.load(ckpt/'last.pt',map_location='cpu',weights_only=False)
        assert state['protocol_sha256']==fingerprint and state['normalization']==norm
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];anchor=state['anchor'];anchor_epoch=state['anchor_epoch'];best_epoch=state['best_epoch'];start=state['epoch']+1
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        batches['train'].generator.set_state(state['loader_rng'])
    status='validation_plateau' if history and history[-1]['epoch']>=20 and history[-1]['epoch']-anchor_epoch>=10 else 'budget_exhausted_not_converged'
    for e in ([] if status=='validation_plateau' else range(start,max_epochs+1)):
        batches['train'].sampler.generator.manual_seed(SEED+e)
        began=time.perf_counter();train_loss,_,_=epoch(model,batches['train'],device,optimizer)
        val_loss,ph,nh=epoch(model,batches['val'],device)
        ap=average_precision(ph.sum(0),nh.sum(0));assert ap is not None and np.isfinite(ap)
        history.append(dict(epoch=e,train_loss=train_loss,validation_loss=val_loss,validation_ap=ap,seconds=time.perf_counter()-began))
        if ap>best:
            best=ap;best_epoch=e;atomic_checkpoint(ckpt/'best.pt',{'model':model.state_dict(),'epoch':e,'validation_ap':ap,'normalization':norm,'protocol_sha256':fingerprint})
        if ap>anchor+.001:anchor=ap;anchor_epoch=e
        status='validation_plateau' if e>=20 and e-anchor_epoch>=10 else 'budget_exhausted_not_converged'
        atomic_checkpoint(ckpt/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,anchor=anchor,anchor_epoch=anchor_epoch,best_epoch=best_epoch,epoch=e,normalization=norm,protocol_sha256=fingerprint,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),loader_rng=batches['train'].generator.get_state()))
        pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        write_json(run/'status.json',dict(status=status,epoch=e,best_epoch=best_epoch,best_validation_ap=best))
        print(f'n={n} epoch={e} train={train_loss:.6f} val_AP={ap:.6f} seconds={history[-1]["seconds"]:.1f}',flush=True)
        if status=='validation_plateau':break
    if status!='validation_plateau':
        print(f'n={n}: epoch cap reached; saved for resumption; no test evaluation.',flush=True)
        return dict(status=status,images=n)
    best_state=torch.load(ckpt/'best.pt',map_location=device,weights_only=False);model.load_state_dict(best_state['model'])
    _,vph,vnh=epoch(model,batches['val'],device)
    reproduced=average_precision(vph.sum(0),vnh.sum(0));assert abs(reproduced-best)<1e-10,'Checkpoint validation AP mismatch.'
    cut=best_cut(vph.sum(0),vnh.sum(0))
    write_json(run/'frozen_selection.json',dict(cut=cut,bins=BINS,checkpoint_sha256=sha256(ckpt/'best.pt'),validation_ap=reproduced,best_epoch=best_epoch))
    _,tph,tnh=epoch(model,batches['test'],device)
    np.savez_compressed(run/'histograms.npz',validation_positive=vph,validation_negative=vnh,test_positive=tph,test_negative=tnh)
    result=dict(status=status,training_images=n,best_epoch=best_epoch,epochs=len(history),validation_ap=best,cut=cut,
                test_pooled=metrics(tph.sum(0),tnh.sum(0),cut),test_per_polarisation=[metrics(tph[p],tnh[p],cut) for p in range(2)],
                total_epoch_seconds=sum(h['seconds'] for h in history),protocol_sha256=fingerprint)
    write_json(run/'result.json',result);return result


def summarize(output):
    output=Path(output);rows=[]
    for n in SIZES:
        run=output/f'n_{n:04d}';result_file=run/'result.json';status_file=run/'status.json'
        if result_file.exists():
            result=json.loads(result_file.read_text())
            rows.append(dict(training_images=n,status=result['status'],best_epoch=result['best_epoch'],epochs=result['epochs'],validation_ap=result['validation_ap'],**{'test_'+k:v for k,v in result['test_pooled'].items()}))
        else:
            state=json.loads(status_file.read_text()) if status_file.exists() else {}
            rows.append(dict(training_images=n,status=state.get('status','not_started'),best_epoch=state.get('best_epoch'),epochs=state.get('epoch')))
    pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
    write_json(output/'summary.json',rows)
    print(json.dumps(rows,indent=2),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','train','all','summary'])
    parser.add_argument('--data',type=Path,default=paths.INJECTION_DATA_DIR)
    parser.add_argument('--output',type=Path,default=paths.RESULTS_DIR/'real_polarisation_scaling')
    parser.add_argument('--size',type=int,choices=SIZES);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--max-epochs',type=int,default=100)
    parser.add_argument('--sizes',nargs='+',type=int,choices=SIZES,default=list(SIZES))
    args=parser.parse_args()
    if args.command=='summary':
        summarize(args.output);return
    if args.data is None:parser.error('Set RFI_INJECTION_DATA_DIR or --data.')
    if args.command in ['prepare','all']:prepare(args.data,args.output)
    if args.command in ['train','all']:
        if args.command=='train' and args.size is None:parser.error('Provide --size.')
        for n in args.sizes if args.command=='all' else [args.size]:train(args.data,args.output,n,args.workers,args.max_epochs)


if __name__=='__main__':main()
