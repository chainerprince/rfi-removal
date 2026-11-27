"""Reproduce power-separability plots and family-mixture standardization."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def ap(hist):
    positive,negative=hist.astype(float);total=positive.sum()
    if total==0:return None
    tp=np.cumsum(positive[::-1]);fp=np.cumsum(negative[::-1])
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
    return float(np.dot(positive[::-1]/total,precision))


def summarize(root):
    summary={};curves={}
    with np.load(root/'class_conditional_histograms.npz') as archive:
        for feature,bins in [('local_power',256),('antenna_mean',2551)]:
            groups={s:{k.split('|')[1]:archive[k] for k in archive.files if k.startswith(s+'|') and k.endswith('|'+feature)} for s in ['train','validation']}
            train=np.zeros((2,bins),float);validation=np.zeros_like(train)
            for family,h in groups['validation'].items():
                source=groups['train'].get(family)
                if source is None or any(h[j].sum()>0 and source[j].sum()==0 for j in (0,1)):continue
                for j in (0,1):
                    if source[j].sum():train[j]+=source[j]*(h[j].sum()/source[j].sum())
                validation+=h
            summary[feature]=dict(family_and_class_standardized_training_ap=ap(train),matched_validation_ap=ap(validation),positive_coverage=float(validation[0].sum()/sum(h[0].sum() for h in groups['validation'].values())))
            for split in groups:curves[(feature,split)]=sum(groups[split].values(),start=np.zeros((2,bins),np.int64))
        for split in ['train','validation']:
            families={k.split('|')[1]:int(archive[k][0].sum()) for k in archive.files if k.startswith(split+'|') and k.endswith('|local_power')}
            total=sum(families.values());summary[split+'_positive_family_fractions']={k:v/total for k,v in families.items()}
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for split,color in [('train','tab:blue'),('validation','tab:orange')]:
        h=curves[('local_power',split)]
        for i,label,style in [(0,'RFI','-'),(1,'background','--')]:
            axes[0].step(np.arange(256),np.cumsum(h[i])/h[i].sum(),where='post',color=color,linestyle=style,label=split+' '+label)
        for ax,feature in zip(axes[1:],['local_power','antenna_mean']):
            p,n=curves[(feature,split)].astype(float)
            tp=np.r_[0,np.cumsum(p[::-1])/p.sum()];fp=np.r_[0,np.cumsum(n[::-1])/n.sum()]
            auc=float(np.dot(p,np.cumsum(n)-n/2)/(p.sum()*n.sum()))
            ax.plot(fp,tp,label=f'{split}: AUC {auc:.3f}',color=color)
    axes[0].set(xlim=(0,25),xlabel='Stored pixel power',ylabel='Class-conditional CDF',title='RFI versus background power');axes[0].legend(fontsize=7)
    for ax,title in zip(axes[1:],['Raw local-power ROC','Antenna-mean-power ROC']):
        ax.plot([0,1],[0,1],color='gray',linestyle=':');ax.set(xlabel='False-positive rate',ylabel='True-positive rate',title=title);ax.legend(fontsize=8)
    fig.savefig(root/'input_separability.png',dpi=170);plt.close(fig)
    (root/'family_standardized_power.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);summarize(parser.parse_args().root)
