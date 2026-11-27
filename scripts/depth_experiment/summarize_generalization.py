"""Summarize matched-checkpoint loss diagnostics; no training or model selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(root):
    out=root/'generalization_review'
    rows=[]; families=[]
    for seed in (163,164,165):
        diagnostic=json.loads((out/f'diagnostics_seed_{seed}.json').read_text())
        assert diagnostic['passed'] and diagnostic['validation_histograms_match_exactly']
        for record in diagnostic['records']:
            for split in ('train','validation'):
                d=record[split]
                rows.append(dict(seed=seed,arm=record['arm'],split=split,**{k:v for k,v in d.items() if k!='family'}))
                for family,metrics in d['family'].items():
                    families.append(dict(seed=seed,arm=record['arm'],split=split,family=family,**metrics))
    frame=pd.DataFrame(rows);frame.to_csv(out/'matched_checkpoint_metrics.csv',index=False)
    pd.DataFrame(families).to_csv(out/'family_metrics.csv',index=False)
    summary=frame.groupby(['arm','split'])[['ap','bce','positive_bce','background_bce']].agg(['mean','std'])
    summary.to_csv(out/'summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for split,color in [('train','tab:blue'),('validation','tab:orange')]:
        selected=frame[frame.split==split]
        for ax,metric,title in zip(axes,['bce','positive_bce','background_bce'],['Mean BCE: all valid pixels','BCE: RFI-positive pixels','BCE: background pixels']):
            grouped=selected.groupby('arm')[metric].agg(['mean','std'])
            ax.errorbar([2,4,8],grouped['mean'],yerr=grouped['std'],marker='o',capsize=3,label=split,color=color)
            ax.set(title=title,xlabel='Convolution depth',xticks=[2,4,8],ylabel='BCE (lower is better)')
            ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Same saved checkpoint, evaluation mode; mean ± SD across 3 seeds')
    fig.savefig(out/'matched_checkpoint_losses.png',dpi=180);plt.close(fig)
    print(summary.to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    summarize(parser.parse_args().root)
