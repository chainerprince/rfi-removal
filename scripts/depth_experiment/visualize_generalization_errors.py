"""Illustrative held-out errors at equal validation background-FPR budgets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from cs163_rfi import paths, injection_depth as ref, depth_ablation as ablation
from cs163_rfi.real_scaling import average_precision,sha256,write_json


def run():
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(frozen/'resolved_manifest.csv');frame=frame[frame.split=='validation']
    metadata=json.loads((ablation.cache_root()/'parameters.json').read_text())
    trial=[frozen/'seed_163/plain8_w16_seed163',paths.CHECKPOINT_DIR/'injection_depth_ablation_v1/global_context']
    models=[];norms=[];hist=[];perrecord=[];expected=[]
    for i,folder in enumerate(trial):
        state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        model=ref.PlainCNN(8,16) if i==0 else ablation.ContextCNN()
        model.load_state_dict(state['model'],strict=True);models.append(model.cuda().eval())
        norms.append(state['normalization'] if i==0 else norms[0])
        file=folder/'metrics.json' if i==0 else paths.RESULTS_DIR/'injection_depth_ablation_v1/global_context/metrics.json'
        scores=json.loads(file.read_text());expected.append(scores['ap'] if i==0 else scores['validation']['ap'])
        dataset=ablation.Images(frame,metadata,norms[i],False,i==1)
        h=np.zeros((2,65536),np.int64);records={}
        with torch.no_grad():
            for row,(x,y,v) in zip(dataset.rows,dataset):
                p=model(x[None].cuda()).sigmoid()[0,0].cpu().numpy()
                a=ref.histogram(p,y[0].numpy().astype(bool),v[0].numpy())
                h+=a;records.setdefault(int(row.recording_id),np.zeros_like(h))[:]+=a
        assert abs(average_precision(h[0],h[1])-expected[i])<1e-10
        hist.append(h);perrecord.append(records)
    cuts=[ref.calibrate(h,.001) for h in hist]
    gains=[];remaining=[];clean=[]
    for recording,h in perrecord[0].items():
        a=average_precision(h[0],h[1]);g=perrecord[1][recording];b=average_precision(g[0],g[1])
        if a is not None and h[0].sum()>=100:
            gains.append((b-a,recording));remaining.append((b,recording))
        elif h[0].sum()==0 and frame[frame.recording_id==recording].family.iloc[0]=='clean':clean.append((float(g[1,cuts[1]:].sum()/g[1].sum()),recording))
    chosen=[('large_gain_'+str(i+1),r) for i,(_,r) in enumerate(sorted(gains,reverse=True)[:2])]
    if remaining:chosen.append(('remaining_failure',min(remaining)[1]))
    if clean:chosen.append(('clean_false_positives',max(clean)[1]))
    out=paths.RESULTS_DIR/'generalization_diagnosis_v1/qualitative';out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for purpose,recording in chosen:
        row=frame[frame.recording_id==recording].sort_values('antenna').iloc[:1]
        item=next(row.itertuples());power,truth,valid=ref.read_arrays(item)
        mean=np.load(ablation.cache_root()/f'context_{recording}.npy',mmap_mode='r')
        probabilities=[];errors=[];metrics=[]
        for i,model in enumerate(models):
            x,_,_=ablation.Images(row,metadata,norms[i],False,i==1)[0]
            with torch.no_grad():p=model(x[None].cuda()).sigmoid()[0,0].cpu().numpy()
            pred=np.floor(p.astype(np.float64)*65535)>=cuts[i]
            error=np.zeros_like(truth,dtype=np.float32);error[(~pred)&truth&valid]=1;error[pred&(~truth)&valid]=2
            error[~valid]=np.nan;errors.append(error)
            probabilities.append(np.where(valid,p,np.nan))
            tp=int((pred&truth&valid).sum());fp=int((pred&(~truth)&valid).sum());pos=int((truth&valid).sum());neg=int(((~truth)&valid).sum())
            metrics.append(dict(recall=tp/pos if pos else None,fpr=fp/neg,ap=average_precision(*ref.histogram(p,truth,valid))))
        arrays=[np.log1p(power),np.log1p(mean),np.where(valid,truth.astype(float),np.nan),*probabilities,*errors]
        # Native single-sample impulses disappear when rasterized into narrow panels.
        # Explicit display-only temporal pooling preserves rare targets/errors.
        width=int(np.ceil(power.shape[0]/256))
        def display(a,mode):
            pad=(-a.shape[0])%width
            b=np.pad(a.astype(float),((0,pad),(0,0)),constant_values=np.nan).reshape(-1,width,a.shape[1])
            finite=np.isfinite(b)
            if mode=='mean':
                count=finite.sum(1);return np.divide(np.where(finite,b,0).sum(1),count,out=np.full(count.shape,np.nan),where=count>0)
            if mode=='errors':
                result=(b==1).any(1).astype(float)+2*(b==2).any(1).astype(float)
                result[~finite.any(1)]=np.nan;return result
            result=np.where(finite,b,-np.inf).max(1);result[~np.isfinite(result)]=np.nan;return result
        arrays=[display(a,'mean' if j<2 else 'errors' if j>=5 else 'max') for j,a in enumerate(arrays)]
        titles=['Local antenna power','10-antenna mean power','Ground truth','Local CNN score','Context CNN score','Local: FN red / FP cyan','Context: FN red / FP cyan']
        fig,axes=plt.subplots(1,7,figsize=(20,4),layout='constrained')
        vmax=float(np.quantile(np.log1p(power),.995))
        for j,(ax,a,title) in enumerate(zip(axes,arrays,titles)):
            cmap=ListedColormap(['black','red','cyan','yellow']) if j>=5 else plt.get_cmap('magma' if j<2 else 'viridis').copy()
            cmap.set_bad('lightgray')
            ax.imshow(a.T,aspect='auto',origin='lower',interpolation='nearest',cmap=cmap,vmin=0,vmax=vmax if j<2 else 3 if j>=5 else 1,extent=[0,power.shape[0],0,power.shape[1]])
            ax.set(title=title,xlabel='Time sample')
        axes[0].set_ylabel('Frequency channel')
        identity=hashlib.sha256(str(recording).encode()).hexdigest()[:12]
        fig.suptitle(f'{purpose}; {item.family}; recording {identity}; first retained good antenna. Display bins {width} time samples: power mean, truth/score max, any error (yellow=both). Thresholds use native pixels; pooled validation FPR ≤ 0.001.')
        fig.savefig(out/f'{purpose}.png',dpi=150);plt.close(fig)
        reports.append(dict(purpose=purpose,recording_hash=identity,family=item.family,strength=item.reference_power_ratio,local=metrics[0],context=metrics[1]))
    write_json(out/'selection_and_metrics.json',dict(original_and_context_ap_reproduced=True,validation_ap=expected,cuts=cuts,
        selection='Illustrative extremes selected using held-out recording AP gains, worst remaining AP, and clean-recording FPR; not a representative sample. First retained good antenna displayed.',
        display_policy='At most 256 temporal display bins; power mean, truth/score max, errors any. Native-resolution metrics unchanged.',error_colors=dict(false_negative='red',false_positive='cyan',both_in_display_bin='yellow',ignored='lightgray'),cases=reports,
        checkpoint_sha256=[sha256(p/'best.pt') for p in trial],test_used=False))
    print('Saved held-out error panels and selection/threshold evidence.',flush=True)

if __name__=='__main__':run()
