"""Label-conditioned power separability: does held-out RFI look weaker locally?"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cs163_rfi import paths, depth_ablation as ablation
from cs163_rfi.real_scaling import average_precision,write_json


def quantile(h,q):
    return int(np.searchsorted(np.cumsum(h),q*h.sum(),side='left'))


def auc(h):
    positive,negative=h.astype(np.float64)
    if positive.sum()==0 or negative.sum()==0:return None
    return float(np.dot(positive,np.cumsum(negative)-negative/2)/(positive.sum()*negative.sum()))


def run():
    frame=pd.read_csv(paths.CHECKPOINT_DIR/'injection_depth_v1/resolved_manifest.csv')
    frame=frame[frame.split.isin(['train','validation'])]
    hist={};rows=[]
    for recording,group in frame.groupby('recording_id',sort=False):
        folder=Path(group.recording_path.iloc[0]);power=np.load(folder/'power.npy',mmap_mode='r')
        truth=np.load(folder/'rfi_mask.npy',mmap_mode='r');ignored=np.load(folder/'ignore_mask.npy',mmap_mode='r')
        mean=np.load(ablation.cache_root()/f'context_{int(recording)}.npy',mmap_mode='r')
        counts=len(group);assert counts==10
        mean_q=np.rint(mean*10).astype(np.int64)
        per_record={}
        for row in group.itertuples():
            p=power[:,row.antenna,:,0]
            y=np.unpackbits(truth[:,row.antenna,:,0],axis=1,count=p.shape[1]).astype(bool)
            valid=~np.unpackbits(ignored[:,row.antenna,:,0],axis=1,count=p.shape[1]).astype(bool)
            for feature,score,bins in [('local_power',p,256),('antenna_mean',mean_q,2551)]:
                h=np.stack([np.bincount(score[y&valid],minlength=bins),np.bincount(score[(~y)&valid],minlength=bins)])
                hist.setdefault((row.split,row.family,feature),np.zeros_like(h))[:]+=h
                per_record.setdefault(feature,np.zeros_like(h))[:]+=h
        for feature,h in per_record.items():
            step=1 if feature=='local_power' else .1
            for label in (0,1):
                values=h[label];n=int(values.sum())
                if not n:continue
                rows.append(dict(split=group.split.iloc[0],family=group.family.iloc[0],feature=feature,label='RFI' if label==0 else 'background',pixels=n,
                    mean=float(np.dot(np.arange(len(values))*step,values)/n),q25=quantile(values,.25)*step,median=quantile(values,.5)*step,q75=quantile(values,.75)*step))
    out=paths.RESULTS_DIR/'generalization_diagnosis_v1/power_separability';out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for split in ['train','validation']:
        for feature,bins in [('local_power',256),('antenna_mean',2551)]:
            selected={family:h for (s,family,f),h in hist.items() if s==split and f==feature}
            selected['ALL']=sum(selected.values(),start=np.zeros((2,bins),np.int64))
            for family,h in selected.items():
                step=1 if feature=='local_power' else .1
                reports.append(dict(split=split,family=family,feature=feature,ap=average_precision(h[0],h[1]),roc_auc=auc(h),
                    positive_pixels=int(h[0].sum()),negative_pixels=int(h[1].sum()),
                    positive_mean=float(np.dot(np.arange(bins)*step,h[0])/h[0].sum()) if h[0].sum() else None,
                    negative_mean=float(np.dot(np.arange(bins)*step,h[1])/h[1].sum()),
                    positive_median=quantile(h[0],.5)*step if h[0].sum() else None,negative_median=quantile(h[1],.5)*step))
    pd.DataFrame(reports).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'recording_distribution_summaries.csv',index=False)
    np.savez_compressed(out/'class_conditional_histograms.npz',**{'|'.join(k):h for k,h in hist.items()})
    write_json(out/'verification.json',dict(passed=True,images=len(frame),recordings=frame.recording_id.nunique(),
        feature_definitions=dict(local_power='Stored uint8 power',antenna_mean='Mean of ten retained-good-antenna power inputs; no labels used'),
        purpose='Descriptive input-label separability, not a trained detector or proof of the spatial classifier Bayes limit',test_used=False))
    print(pd.DataFrame(reports).query("family=='ALL'").to_string(index=False),flush=True)

if __name__=='__main__':run()
