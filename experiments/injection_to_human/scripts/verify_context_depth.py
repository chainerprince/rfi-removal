"""Independently decode native arrays and reproduce completed depth-study AP."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cs163_rfi import paths, context_depth
from cs163_rfi.real_scaling import sha256, write_json, average_precision


def normalize(a):
    q=np.percentile(a,[25,50,75])
    return ((a-float(q[1]))/max(float((q[2]-q[0])/1.3489795003921634),1.)).astype(np.float32)


@lru_cache(maxsize=1)
def context(folder,pol,antennas):
    power=np.load(Path(folder)/'power.npy',mmap_mode='r',allow_pickle=False)
    return normalize(power[:,:,:,pol][:,list(antennas),:].astype(np.float32).mean(axis=1))


def direct(row,antennas):
    folder=Path(row.recording_path);a=int(row.antenna);p=int(row.pol)
    power=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
    if power.dtype!=np.uint8 or power.ndim!=4 or power.shape[-1]!=2:
        raise ValueError('Expected frozen native uint8 time/antenna/frequency/feed power.')
    # The official load_sample returns float32, even though storage is uint8.
    # Match its cast before normalization; reversing that order changes rounding.
    local=normalize(power[:,a,:,p].astype(np.float32))
    def unpack(name):
        packed=np.load(folder/name,mmap_mode='r',allow_pickle=False)[:,a,:,p]
        return np.unpackbits(packed,axis=1,count=power.shape[2]).astype(bool)
    return np.stack([local,context(str(folder),p,tuple(antennas))]),unpack('rfi_mask.npy'),~unpack('ignore_mask.npy')


def main():
    context_depth.setup();recipe,datasets=context_depth.inputs()
    public=paths.RESULTS_DIR/'context_depth_v1';private=paths.CHECKPOINT_DIR/'context_depth_v1'
    recipe_sha=sha256(public/'recipe.json')
    audit_file=paths.CHECKPOINT_DIR/'injection_depth_v1/audit.json'
    audit=json.loads(audit_file.read_text())
    # Integrity checks may hash test files; no test predictions select a model.
    for name,info in audit['inventory'].items():
        if sha256(paths.INJECTION_DATA_DIR/name)!=info['sha256']:
            raise ValueError('Frozen native input changed: '+name)
    frame=pd.read_csv(paths.CHECKPOINT_DIR/'injection_depth_v1/resolved_manifest.csv')
    ants={int(k):tuple(sorted(g.antenna.astype(int).unique())) for k,g in frame.groupby('recording_id')}
    records=[]
    for depth in [2,4]:
        run=private/f'depth_{depth}';folder=public/f'depth_{depth}'
        metrics=json.loads((folder/'metrics.json').read_text())
        state=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
        last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        digest=sha256(run/'best.pt')
        history=pd.read_csv(folder/'history.csv')
        if metrics['recipe_sha256']!=recipe_sha or metrics['checkpoint_sha256']!=digest:
            raise ValueError('Completed metrics/checkpoint recipe differs.')
        if (state['config']['depth']!=depth or state['config']['test_used']
            or state['config']['recipe_sha256']!=recipe_sha or last['recipe_sha256']!=recipe_sha):
            raise ValueError('Checkpoint training configuration differs.')
        if len(history)!=last['epoch'] or len(last['history'])!=last['epoch']:
            raise ValueError('Epoch history bookkeeping differs.')
        saved_history=pd.DataFrame(last['history'])
        if (list(history.columns)!=list(saved_history.columns)
            or not np.allclose(history.to_numpy(),saved_history.to_numpy(),rtol=0,atol=1e-12)
            or history.epoch.tolist()!=list(range(1,last['epoch']+1))):
            raise ValueError('Published curves differ from saved epoch history.')
        if abs(history.loc[history.epoch==state['epoch'],'validation_ap'].iloc[0]-state['validation']['ap'])>1e-12:
            raise ValueError('Selected epoch does not match its saved validation AP.')
        if abs(float(history.validation_ap.max())-state['validation']['ap'])>1e-12:
            raise ValueError('Best checkpoint does not maximize validation AP.')
        anchor=-float('inf');stale=0
        for epoch in last['history']:
            if epoch['validation_ap']>anchor+.001:anchor=epoch['validation_ap'];stale=0
            else:stale+=1
        if stale!=last['stale'] or abs(anchor-last['anchor_ap'])>1e-12:
            raise ValueError('Independent patience reconstruction differs.')
        if abs(state['validation']['ap']-metrics['validation']['ap'])>1e-12:
            raise ValueError('Saved validation AP differs between checkpoint and metrics.')
        if last['epoch']<20 or (last['stale']<10 and last['epoch']!=100):
            raise ValueError('Run did not meet its declared stopping rule.')
        model=context_depth.model(depth).cuda();model.load_state_dict(state['model'],strict=True);model.eval()
        measured={}
        for split in ['train','validation']:
            rows=list(frame[frame.split==split].itertuples());hist=np.zeros((2,65536),np.int64)
            with torch.inference_mode():
                for i,row in enumerate(rows):
                    x,y,v=direct(row,ants[int(row.recording_id)])
                    if i in [0,len(rows)-1]:
                        xx,yy,vv=datasets[split][i]
                        if not (np.array_equal(x,xx.numpy()) and np.array_equal(y,yy[0].numpy()) and np.array_equal(v,vv[0].numpy())):
                            raise ValueError('Independent decoder differs from the canonical loader.')
                    prob=model(torch.from_numpy(x[None]).cuda()).sigmoid()[0,0].cpu().numpy()
                    q=np.floor(np.clip(prob.astype(np.float64),0,1)*65535).astype(np.int64)
                    hist[0]+=np.bincount(q[y&v],minlength=65536)
                    hist[1]+=np.bincount(q[(~y)&v],minlength=65536)
            counts=audit['counts'][split]
            if int(hist.sum())!=counts['valid_pixels'] or int(hist[0].sum())!=counts['positive_pixels']:
                raise ValueError('Independent valid/positive pixel counts differ.')
            ap=average_precision(hist[0],hist[1]);expected=metrics[split]['ap']
            if abs(ap-expected)>1e-10:raise ValueError(f'Depth {depth} {split}: independent AP mismatch {ap} vs {expected}')
            measured[split]=dict(ap=ap,stored_ap=expected,absolute_difference=abs(ap-expected),images=len(rows),
                valid_pixels=int(hist.sum()),positive_pixels=int(hist[0].sum()))
            print(f'Independent depth {depth} {split} AP reproduced: {ap:.9f}',flush=True)
        if sha256(run/'best.pt')!=digest:raise ValueError('Checkpoint changed during rescore.')
        records.append(dict(depth=depth,checkpoint_sha256=digest,best_epoch=state['epoch'],epochs_run=last['epoch'],
            plateau_reached=last['stale']>=10,capped_without_plateau=last['stale']<10,**measured))
        del model;torch.cuda.empty_cache()
    write_json(public/'verification.json',dict(passed=True,recipe_sha256=recipe_sha,records=records,
        native_arrays_rechecked=len(audit['inventory']),original_inventory_sha256=sha256(audit_file),
        independent_native_decoder=True,test_predictions_used=False,implementation_sha256=sha256(__file__)))


if __name__=='__main__':main()
