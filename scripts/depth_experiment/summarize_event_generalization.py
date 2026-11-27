"""Plot the completed familiar/unseen-event diagnostic, with matching coverage."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(root):
    data=json.loads((root/'difficulty/event_holdout/summary.json').read_text())
    assert data['original_scores_reproduced'] and data['test_used'] is False
    scores=data['scores'];matched=data['familiar_template_control']
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    labels=['Training','Familiar-event\nholdout','Unseen-event\nvalidation']
    values=[scores[s]['ap'] for s in ['train','familiar_holdout','validation']]
    bars=axes[0].bar(labels,values,color=['tab:blue','tab:green','tab:orange'])
    for bar,value in zip(bars,values):axes[0].text(bar.get_x()+bar.get_width()/2,value+.02,f'{value:.3f}',ha='center')
    labels=['Familiar-event\nholdout','Unseen-event\nvalidation']
    values=[matched['standardized_familiar_ap'],matched['matched_unseen_ap']]
    bars=axes[1].bar(labels,values,color=['tab:green','tab:orange'])
    for bar,value in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,value+.02,f'{value:.3f}',ha='center')
    for ax in axes:ax.set(ylim=(0,1),ylabel='Pixel AP');ax.grid(axis='y',alpha=.2)
    axes[0].set_title('Raw scores: same saved local CNN')
    axes[1].set_title(f"Matched family/strength/class mixture\n{matched['validation_positive_coverage']:.1%} of validation positives covered")
    fig.suptitle('Background blocks and recordings held out; seed 163\nMatched familiar subset excludes unseen measured-template events; source factors remain confounded.',fontsize=10)
    fig.savefig(root/'event_generalization.png',dpi=170);plt.close(fig)
    rows=[dict(split=s,ap=scores[s]['ap'],positive_pixels=scores[s]['positive_pixels'],valid_pixels=scores[s]['valid_pixels']) for s in ['train','familiar_holdout','familiar_no_unseen_templates','validation']]
    pd.DataFrame(rows).to_csv(root/'event_generalization.csv',index=False)
    support={}
    folder=root/'difficulty/event_holdout'
    with np.load(folder/'validation_cells.npz') as validation:
        for split in ['train','familiar_holdout','familiar_no_unseen_templates']:
            included=[];excluded=[]
            with np.load(folder/(split+'_cells.npz')) as source:
                for key in validation.files:
                    h=validation[key]
                    usable=key in source.files and not any(h[j].sum()>0 and source[key][j].sum()==0 for j in (0,1))
                    (included if usable else excluded).append(dict(cell=key,positive_pixels=int(h[0].sum()),negative_pixels=int(h[1].sum())))
            support[split]=dict(included=included,excluded=excluded)
    (folder/'matching_support_audit.json').write_text(json.dumps(support,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);summarize(p.parse_args().root)
