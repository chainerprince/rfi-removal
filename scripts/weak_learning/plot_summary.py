"""Plot frozen test trajectories and the validation-selected comparison."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths

root=paths.RESULTS_DIR/'weak_pseudo_v1'
table=pd.read_csv(root/'test_comparison.csv');chosen=pd.read_csv(root/'selected_comparison.csv')
fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
colors={'cnn':'tab:blue','unet':'tab:orange'}
for architecture,color in colors.items():
    baseline=table[(table.architecture==architecture)&(table.branch=='baseline')]
    for branch,style,label in [('ssl','o-','pseudo-label rounds'),('control','s--','human-only continuation')]:
        curve=pd.concat([baseline,table[(table.architecture==architecture)&(table.branch==branch)]]).sort_values('round')
        axes[0].plot(curve['round'],curve.pixel_ap_box_proxy,style,color=color,label=f'{architecture.upper()}: {label}')
rounds=sorted(table['round'].unique())
upper=min(1,max(.5,float(table.pixel_ap_box_proxy.max())+.05))
axes[0].set(xticks=rounds,xticklabels=['Baseline' if r==0 else f'{100*r} pseudo inputs' for r in rounds],
    ylabel='Held-out test pixel AP (filled-box proxy)',ylim=(0,upper),title='Fixed checkpoint trajectory; no test-based selection')
axes[0].tick_params(axis='x',labelsize=9);axes[0].legend(fontsize=8,loc='upper left');axes[0].grid(alpha=.2)
for i,row in chosen.iterrows():
    error=np.array([[row.gain-row.lower95],[row.upper95-row.gain]])
    axes[1].bar(i,row.gain,color=colors[row.architecture],width=.5,yerr=error,capsize=6)
    axes[1].text(i,row.gain-.012,f'{row.gain:+.3f}',ha='center',va='top',fontsize=11,
        bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
axes[1].axhline(0,color='black',lw=.8)
axes[1].set(xticks=range(len(chosen)),xticklabels=chosen.architecture.str.upper(),
    ylabel='Selected SSL pathway minus human-only test AP',ylim=(min(-.1,float(chosen.lower95.min())-.04),max(.02,float(chosen.upper95.max())+.04)),
    title=('Validation retained both round-0 baselines' if (chosen.selected_ssl_round==0).all() else 'Validation-selected SSL checkpoints')+'\nError bars: paired date-bootstrap 95% interval')
axes[1].grid(axis='y',alpha=.2)
fig.suptitle(f'{max(rounds)} pseudo-label rounds: comparison with matched human-only continuation\n33 test inputs, 10 unseen dates; coarse human boxes; one seed',fontsize=12)
fig.savefig(root/'summary.png',dpi=180)
