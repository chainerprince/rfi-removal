"""Controlled normalization/context follow-up; leaves the original depth study frozen."""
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
from .real_scaling import average_precision, sha256, write_json

ARMS = {'robust_plain': (True, False), 'global_context': (False, True),
        'robust_context': (True, True)}


def robust_parameters(power):
    """Label-free per-image location/scale; power remains in the linear domain.

    uint8 histograms provide exact NumPy-linear percentile interpolation without
    sorting millions of pixels. A one-quantization-unit floor handles flat images.
    """
    a=np.asarray(power)
    if a.dtype != np.uint8:
        raise ValueError('Expected native uint8 power')
    counts=np.bincount(a.ravel(),minlength=256)
    cumulative=np.cumsum(counts)
    def quantile(q):
        position=q*(a.size-1); low=int(np.floor(position)); high=int(np.ceil(position))
        x=np.searchsorted(cumulative,low,side='right')
        y=np.searchsorted(cumulative,high,side='right')
        return float(x+(position-low)*(y-x))
    return dict(mean=quantile(.5),std=max((quantile(.75)-quantile(.25))/1.3489795003921634,1.))


def cache_root():
    return paths.CHECKPOINT_DIR/'injection_depth_ablation_v1/cache'


def prepare():
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(frozen/'resolved_manifest.csv')
    frame=frame[frame.split.isin(['train','validation'])].copy()
    cache=cache_root();cache.mkdir(parents=True,exist_ok=True)
    parameters={}; context_parameters={}; counts={}
    for recording,group in frame.groupby('recording_id',sort=False):
        folder=Path(group.recording_path.iloc[0])
        power=np.load(folder/'power.npy',mmap_mode='r')
        ants=sorted(group.antenna.unique().tolist())
        assert len(ants)==len(group) and group.pol.nunique()==1 and int(group.pol.iloc[0])==0
        # All retained good antennas; never substitute for the unavailable 96-axis data.
        mean=power[:,:,:,0][:,ants,:].astype(np.float32).mean(axis=1)
        assert mean.shape==(power.shape[0],power.shape[2])
        destination=cache/f'context_{int(recording)}.npy'
        if not destination.exists(): np.save(destination,mean,allow_pickle=False)
        else: assert np.array_equal(np.load(destination,mmap_mode='r'),mean)
        q=np.percentile(mean,[25,50,75])
        context_parameters[str(int(recording))]=dict(mean=float(q[1]),std=max(float((q[2]-q[0])/1.3489795003921634),1.))
        counts[str(int(recording))]=len(ants)
        for row in group.itertuples():
            parameters[row.sample_id]=robust_parameters(power[:,row.antenna,:,0])
    payload=dict(dataset_catalog_sha256=sha256(paths.INJECTION_DATA_DIR/'dataset.csv'),
        parameters=parameters,context_parameters=context_parameters,retained_good_antennas=counts,
        normalization='Per-image/feed median and IQR/1.3489795, linear power, scale floor one stored power unit; no labels or valid masks used',
        original_source_sha256=sha256(Path(original.__file__)),source_sha256=sha256(Path(__file__)))
    write_json(cache/'parameters.json',payload)
    print('Prepared label-free transforms and retained-good-antenna context.',flush=True)


class Images(Dataset):
    def __init__(self,frame,metadata,global_norm,robust,context):
        self.rows=list(frame.itertuples());self.metadata=metadata
        self.norm=global_norm;self.robust=robust;self.context=context
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];p,y,v=original.read_arrays(row)
        norm=self.metadata['parameters'][row.sample_id] if self.robust else self.norm
        channels=[((p-norm['mean'])/norm['std']).astype(np.float32)]
        if self.context:
            mean=np.load(cache_root()/f'context_{int(row.recording_id)}.npy',mmap_mode='r')
            norm=self.metadata['context_parameters'][str(int(row.recording_id))] if self.robust else self.norm
            channels.append(((mean-norm['mean'])/norm['std']).astype(np.float32))
        return torch.from_numpy(np.stack(channels)),torch.from_numpy(y.astype(np.float32)[None]),torch.from_numpy(v[None])


class ContextCNN(nn.Module):
    """Eight full-resolution convolutions plus axial pooling and antenna-mean input."""
    def __init__(self):
        super().__init__();layers=[]
        for i in range(8):layers.extend([nn.Conv2d(2 if i==0 else 16,16,3,padding=1),nn.ReLU()])
        self.features=nn.Sequential(*layers);self.context=AxialContext(16);self.output=nn.Conv2d(16,1,1)
    def forward(self,x):return self.output(self.context(self.features(x)))


@torch.no_grad()
def evaluate(model,dataset,device):
    model.eval();h=np.zeros((2,65536),np.int64);sums=np.zeros(2,np.float64)
    for x,y,v in dataset:
        z=model(x[None].to(device))[0,0];truth=y[0].numpy().astype(bool);valid=v[0].numpy()
        losses=nn.functional.binary_cross_entropy_with_logits(z,y[0].to(device),reduction='none')
        for j,mask in enumerate([truth&valid,(~truth)&valid]):
            sums[j]+=losses[torch.from_numpy(mask).to(device)].double().sum().item()
        h+=original.histogram(z.sigmoid().cpu().numpy(),truth,valid)
    counts=h.sum(axis=1)
    return dict(ap=average_precision(h[0],h[1]),bce=float(sums.sum()/counts.sum()),
        positive_bce=float(sums[0]/counts[0]),background_bce=float(sums[1]/counts[1]))


def run(arm):
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    seed=163;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    robust,context=ARMS[arm];private=paths.CHECKPOINT_DIR/'injection_depth_ablation_v1'/arm
    public=paths.RESULTS_DIR/'injection_depth_ablation_v1'/arm
    private.mkdir(parents=True,exist_ok=True);public.mkdir(parents=True,exist_ok=True)
    if (public/'metrics.json').exists():return
    metadata=json.loads((cache_root()/'parameters.json').read_text())
    assert metadata['dataset_catalog_sha256']==sha256(paths.INJECTION_DATA_DIR/'dataset.csv')
    assert metadata['source_sha256']==sha256(Path(__file__))
    gate=json.loads((paths.RESULTS_DIR/'injection_depth_ablation_v1/preflight.json').read_text())
    assert gate['passed'] and gate['source_sha256']==metadata['source_sha256']
    assert gate['gpu']==torch.cuda.get_device_name()
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(frozen/'resolved_manifest.csv')
    norm=torch.load(frozen/'seed_163/plain8_w16_seed163/best.pt',map_location='cpu',weights_only=False)['normalization']
    datasets={s:Images(frame[frame.split==s],metadata,norm,robust,context) for s in ['train','validation']}
    sampler=torch.Generator().manual_seed(seed)
    loader=DataLoader(datasets['train'],batch_size=1,shuffle=True,generator=sampler,num_workers=0)
    model=(ContextCNN() if context else original.PlainCNN(8,16)).cuda()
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
    config=dict(arm=arm,seed=seed,robust_normalization=robust,axial_pooling=context,retained_antenna_mean=context,
        antenna_counts=sorted(set(metadata['retained_good_antennas'].values())),feed='B',train_images=len(datasets['train']),validation_images=len(datasets['validation']),
        source_sha256=metadata['source_sha256'],dataset_catalog_sha256=metadata['dataset_catalog_sha256'],
        epochs=100,min_epochs=20,patience=10,min_delta=.001,learning_rate=3e-4,loss='Unweighted valid-pixel BCE',test_used=False,
        purpose='Single-seed 2x2 diagnostic; global/plain comparator is frozen original plain8 seed163; no population-level causal claim',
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare',*ARMS])
    action=parser.parse_args().action
    prepare() if action=='prepare' else run(action)
