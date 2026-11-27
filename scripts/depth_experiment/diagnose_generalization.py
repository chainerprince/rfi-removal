"""Independently reproduce train/validation AP from saved weights and native arrays."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cs163_rfi import paths
from cs163_rfi import injection_depth as reference
from cs163_rfi.real_scaling import average_precision,sha256,write_json


def direct(row,norm):
    folder=Path(row.recording_path);ant=int(row.antenna);pol=int(row.pol)
    stored=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
    power=np.ascontiguousarray(stored[:,ant,:,pol],dtype=np.float32)
    def unpack(name):
        packed=np.load(folder/name,mmap_mode='r',allow_pickle=False)[:,ant,:,pol]
        return np.unpackbits(packed,axis=1,count=power.shape[1]).astype(bool)
    truth=unpack('rfi_mask.npy');valid=~unpack('ignore_mask.npy')
    x=((power-norm['mean'])/norm['std']).astype(np.float32)
    return torch.from_numpy(x[None]),truth,valid


def run(seed):
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    root=paths.CHECKPOINT_DIR/'injection_depth_v1';out=paths.RESULTS_DIR/'injection_depth_v1'
    recipe=json.loads((out/'recipe.json').read_text());gate=json.loads((out/'preflight.json').read_text())
    assert torch.cuda.get_device_name()==gate['gpu'] and torch.__version__==gate['torch'] and torch.backends.cudnn.version()==gate['cudnn']
    assert sha256(Path(reference.__file__))==recipe['implementation_sha256']
    audit=json.loads((root/'audit.json').read_text())
    frame=pd.read_csv(root/'resolved_manifest.csv');records=[]
    for arm in recipe['settings']['ARMS']:
        trial=root/f'seed_{seed}'/f"{arm['name']}_seed{seed}"
        metrics=json.loads((trial/'metrics.json').read_text());state=torch.load(trial/'best.pt',map_location='cpu',weights_only=False)
        assert state['seed']==seed and state['arm']==arm
        norm=state['normalization'];model=reference.build_model(arm).cuda();model.load_state_dict(state['model'],strict=True);model.eval()
        measured={}
        for split in ['train','validation']:
            selected=frame[frame.split==split];hist=np.zeros((2,65536),np.int64)
            loss_sums=np.zeros(2,np.float64); families={}
            with torch.no_grad():
                for index,row in enumerate(selected.itertuples(),1):
                    x,y,v=direct(row,norm)
                    if index in [1,len(selected)]:
                        a,b,c=reference.read_arrays(row)
                        expected=((a-norm['mean'])/norm['std']).astype(np.float32)
                        assert np.array_equal(x[0].numpy(),expected) and np.array_equal(y,b) and np.array_equal(v,c)
                    logits=model(x[None].cuda())[0,0]
                    losses=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(y.astype(np.float32)).cuda(),reduction='none')
                    for j,mask in enumerate([y&v,(~y)&v]):
                        loss_sums[j]+=losses[torch.from_numpy(mask).cuda()].double().sum().item()
                    p=logits.sigmoid().cpu().numpy()
                    q=np.floor(np.clip(p.astype(np.float64),0,1)*65535).astype(np.int64)
                    h=np.stack([np.bincount(q[y&v],minlength=65536),np.bincount(q[(~y)&v],minlength=65536)])
                    hist+=h
                    families.setdefault(row.family,np.zeros_like(hist))[:]+=h
            assert int(hist.sum())==audit['counts'][split]['valid_pixels']
            assert int(hist[0].sum())==audit['counts'][split]['positive_pixels']
            ap=average_precision(hist[0],hist[1]);target=metrics['train_ap'] if split=='train' else metrics['ap']
            assert ap is not None and abs(ap-target)<1e-10, f'{arm["name"]} {seed} {split}: rescore AP mismatch'
            if split=='validation':
                with np.load(trial/'validation/score_histograms.npz') as original:assert np.array_equal(hist,original['pooled'])
            counts=hist.sum(axis=1)
            measured[split]=dict(bce=float(loss_sums.sum()/counts.sum()),positive_bce=float(loss_sums[0]/counts[0]),background_bce=float(loss_sums[1]/counts[1]),family={k:dict(ap=average_precision(h[0],h[1]),positive_pixels=int(h[0].sum()),valid_pixels=int(h.sum())) for k,h in families.items()},ap=ap,stored_ap=target,absolute_difference=abs(ap-target),valid_pixels=int(hist.sum()),positive_pixels=int(hist[0].sum()))
            print(f'Rescored {arm["name"]} seed {seed} {split}: AP {ap:.9f} reproduced.',flush=True)
        records.append(dict(arm=arm['name'],seed=seed,checkpoint_sha256=sha256(trial/'best.pt'),**measured))
        del model;torch.cuda.empty_cache()
    (out/'generalization_review').mkdir(parents=True,exist_ok=True)
    write_json(out/'generalization_review'/f'diagnostics_seed_{seed}.json',dict(passed=True,fingerprint=recipe['fingerprint'],records=records,
        independent_native_decoder=True,validation_histograms_match_exactly=True,test_evaluated=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);run(p.parse_args().seed)
