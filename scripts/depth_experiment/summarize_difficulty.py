"""Plot learned-model difficulty evidence from completed independent rescoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(root):
    arms=['original_global_plain','global_context','robust_context']
    families=['carrier','mixed','radar','impulse'];matrix=[];rows=[]
    for family in families:
        values=[]
        for arm in arms:
            d=json.loads((root/'difficulty'/arm/'summary.json').read_text())
            for split in ['train','validation']:
                value=d['scores'][split]['family_ap'][family]
                values.append(value);rows.append(dict(family=family,arm=arm,split=split,ap=value))
        matrix.append(values)
    pd.DataFrame(rows).to_csv(root/'family_comparison.csv',index=False)
    records=pd.read_csv(root/'difficulty/original_global_plain/per_recording.csv')
    labels=[]
    for family in families:
        group=records[(records.family==family)&(records.split=='validation')]
        labels.append(f'{family}\n{len(group)} validation recording{'s' if len(group)!=1 else ''}; {int(group.positive_pixels.sum()):,} positives')
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    a=np.array(matrix);im=ax.imshow(a,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xticks(range(6),['Local\ntrain','Local\nvalidation','Context\ntrain','Context\nvalidation','Robust\ncontext\ntrain','Robust\ncontext\nvalidation'])
    for i in range(4):
        for j in range(6):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='black' if a[i,j]>.65 else 'white')
    ax.set_title('Pixel AP by interference family (seed 163; validation cases are limited)')
    fig.colorbar(im,ax=ax,label='Pixel AP');fig.savefig(root/'family_comparison.png',dpi=170);plt.close(fig)
    summary=[]
    for arm in arms:
        d=json.loads((root/'difficulty'/arm/'summary.json').read_text())
        summary.append(dict(arm=arm,train_ap=d['scores']['train']['ap'],validation_ap=d['scores']['validation']['ap'],standardized_train_ap=d['standardized_training_ap'],matched_validation_ap=d['matched_validation_ap'],positive_coverage=d['validation_positive_coverage']))
    pd.DataFrame(summary).to_csv(root/'difficulty_standardization.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);summarize(p.parse_args().root)
