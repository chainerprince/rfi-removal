"""Read-only validation inference; private worst-case FP/FN panels at a fixed baseline cutoff."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from cs163_rfi.pseudo_learning import folders,setup_torch
from cs163_rfi.real_scaling import BINS,sha256,write_json,histograms,average_precision,metrics
from cs163_rfi.weak_data import HumanDataset
from cs163_rfi.weak_learning import load_model


def draw(case,folder,architecture,rnd,kind,cut):
    new=case['new_fp'] if kind=='FP' else case['new_fn']
    tiles=new.reshape(8,512,3,128).sum((1,3));i,j=np.unravel_index(tiles.argmax(),tiles.shape)
    t0,f0=int(i*512),int(j*128);sl=np.s_[t0:t0+512,f0:f0+128]
    fig=plt.figure(figsize=(16,6.5),layout='constrained');grid=fig.add_gridspec(2,5,height_ratios=[1,1.25])
    full=fig.add_subplot(grid[0,:]);power=case['power'];logpower=np.log1p(power.astype(np.float32))
    assert np.isfinite(logpower).all()
    vmax=float(np.percentile(logpower,99.5));assert np.isfinite(vmax) and vmax>0
    full.imshow(logpower[::4].T,origin='lower',aspect='auto',extent=[0,4096,0,384],vmin=0,vmax=vmax,cmap='gray')
    for x0,y0,x1,y1 in case['boxes']:full.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='yellow',lw=.8))
    full.add_patch(Rectangle((t0,f0),512,128,fill=False,edgecolor='cyan',lw=2))
    full.set(title='Full validation frame (time display stride 4): yellow = human boxes; cyan = displayed crop',xlabel='Native time index',ylabel='Frequency channel index')
    change=np.zeros_like(case['truth'],np.uint8);change[case['new_fp']]=1;change[case['new_fn']]=2
    arrays=[logpower[sl],case['truth'][sl],case['base'][sl],case['student'][sl],change[sl]]
    titles=['Measured power (log scale)','Human filled-box label',f"Baseline prediction\nFP={case['base_fp']:,}; FN={case['base_fn']:,}",f"Trained student prediction\nFP={case['student_fp']:,}; FN={case['student_fn']:,}",'New errors vs baseline\nred = added FP; blue = added FN']
    for col,(array,title) in enumerate(zip(arrays,titles)):
        ax=fig.add_subplot(grid[1,col]);kwargs=dict(origin='lower',aspect='auto',extent=[t0,t0+512,f0,f0+128],interpolation='nearest')
        if col==0:ax.imshow(array.T,cmap='gray',vmin=0,vmax=vmax,**kwargs)
        elif col==4:ax.imshow(array.T,cmap=ListedColormap(['#202020','#ef4444','#60a5fa']),vmin=0,vmax=2,**kwargs)
        else:ax.imshow(array.T,cmap='gray',vmin=0,vmax=1,**kwargs)
        ax.set(title=title,xlabel='Time index');ax.tick_params(labelsize=8)
    fig.suptitle(f'{architecture.upper()} round {rnd}: largest added-{kind} validation example (not representative)\n'
        f"Same fixed baseline cutoff {cut/(BINS-1):.5f}; whole-frame counts: added FP {case['new_fp'].sum():,}, resolved FP {case['resolved_fp']:,}; "
        f"added FN {case['new_fn'].sum():,}, resolved FN {case['resolved_fn']:,}\n"
        'Errors are relative to coarse filled-box labels, not independent pixel truth. White masks = flagged pixels.',fontsize=10)
    path=folder/f'{architecture}_round_{rnd}_added_{kind}.png';fig.savefig(path,dpi=150);plt.close(fig)
    return dict(file=path.name,validation_ordinal=case['ordinal'],feed=case['feed'],crop_time=[t0,t0+512],crop_channel=[f0,f0+128],
                added_fp=int(case['new_fp'].sum()),added_fn=int(case['new_fn'].sum()))


setup_torch();assert torch.cuda.is_available()
data,output,checkpoints=folders();private=data/'error_visualizations';private.mkdir(mode=0o700,exist_ok=True)
protocol=json.loads((data/'protocol_private.json').read_text());dataset=HumanDataset(data,protocol,'val')
recipe=json.loads((output/'recipe.json').read_text());fingerprint=recipe['fingerprint']
selection=json.loads((output/'selection_frozen.json').read_text());device='cuda';summary=[];examples=[]
for architecture in ['cnn','unet']:
    baseline=next(r for r in selection['records'] if r['architecture']==architecture and r['branch']=='baseline')
    baseline_result=json.loads((output/baseline['relative']/'result.json').read_text());cut=baseline_result['calibration']['evaluation_cut']
    base_file=checkpoints/baseline['relative']/'best.pt';assert sha256(base_file)==baseline['checkpoint_sha256']
    base_model,_=load_model(base_file,architecture,device,fingerprint);base_model.eval()
    for rnd in [1,2]:
        record=next(r for r in selection['records'] if r['architecture']==architecture and r['branch']=='ssl' and r['round']==rnd)
        file=checkpoints/record['relative']/'best.pt';assert sha256(file)==record['checkpoint_sha256']
        student,_=load_model(file,architecture,device,fingerprint);student.eval()
        hist={name:[np.zeros((2,BINS),np.int64),np.zeros((2,BINS),np.int64)] for name in ['baseline','student']}
        totals=dict(added_fp=0,added_fn=0,resolved_fp=0,resolved_fn=0);best={};maxima={'FP':0,'FN':0}
        with torch.no_grad():
            for ordinal,item in enumerate(dataset.items,1):
                x,y,valid=dataset[ordinal-1];truth=y.numpy().astype(bool);v=valid.numpy()
                a=base_model(x[None].to(device)).sigmoid().cpu().numpy();b=student(x[None].to(device)).sigmoid().cpu().numpy()
                for name,p in [('baseline',a),('student',b)]:
                    ph,nh=histograms(p,truth[None],v[None]);hist[name][0]+=ph;hist[name][1]+=nh
                qa=np.floor(a[0].astype(np.float64)*(BINS-1))>=cut;qb=np.floor(b[0].astype(np.float64)*(BINS-1))>=cut
                power=np.load(data/item['power'])
                for feed in range(2):
                    if not v[feed].any():continue
                    t=truth[feed];va=v[feed];pa=qa[feed];pb=qb[feed]
                    fp=(~t)&pb&(~pa)&va;fn=t&(~pb)&pa&va
                    rfp=int(((~t)&pa&(~pb)&va).sum());rfn=int((t&(~pa)&pb&va).sum())
                    totals['added_fp']+=int(fp.sum());totals['added_fn']+=int(fn.sum());totals['resolved_fp']+=rfp;totals['resolved_fn']+=rfn
                    for kind,error in [('FP',fp),('FN',fn)]:
                        count=int(error.sum())
                        if count>maxima[kind]:
                            maxima[kind]=count;best[kind]=dict(ordinal=ordinal,feed=feed,power=power[feed].copy(),truth=t.copy(),base=pa.copy(),student=pb.copy(),
                                new_fp=fp.copy(),new_fn=fn.copy(),resolved_fp=rfp,resolved_fn=rfn,
                                base_fp=int(((~t)&pa&va).sum()),base_fn=int((t&(~pa)&va).sum()),
                                student_fp=int(((~t)&pb&va).sum()),student_fn=int((t&(~pb)&va).sum()),boxes=next(f['boxes'] for f in item['labels'] if f['pol']==feed))
        measured={}
        for name,expected in [('baseline',baseline['validation_ap']),('student',record['validation_ap'])]:
            ph,nh=hist[name];ap=average_precision(ph.sum(0),nh.sum(0));assert abs(ap-expected)<1e-10
            measured[name]=metrics(ph.sum(0),nh.sum(0),cut)
        for kind,case in best.items():examples.append(dict(architecture=architecture,round=rnd,error_type=kind,**draw(case,private,architecture,rnd,kind,cut)))
        summary.append(dict(architecture=architecture,round=rnd,cut=cut,threshold_policy='same frozen baseline-validation F1 cutoff for both models',
            baseline=measured['baseline'],student=measured['student'],**totals))
        print(f'{architecture} round {rnd}: inference AP reproduced; FP/FN panels saved.',flush=True)
        del student
    del base_model
write_json(output/'student_error_comparison.json',dict(split='validation only',label_type='filled human box proxy',comparison=summary))
write_json(private/'examples.json',dict(selection='Maximum newly introduced FP/FN count across all 20 validation inputs, then highest-density native crop',examples=examples))
html='<html><meta charset="utf-8"><title>Validation error comparisons</title><h1>Validation errors: baseline vs trained students</h1><p>Worst-case examples; coarse filled-box labels; fixed baseline threshold. These examples are selected to expose errors, not to estimate typical performance.</p>'
for e in examples:html+=f'<h2>{e["architecture"].upper()} round {e["round"]}: added {e["error_type"]}</h2><img style="width:100%" src="{e["file"]}">'
(private/'index.html').write_text(html+'</html>')
print('Read-only validation diagnostics complete; no training or test-set access.',flush=True)
