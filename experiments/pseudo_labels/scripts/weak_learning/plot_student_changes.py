"""Compare actual trained students, not just the retained teacher, with their baseline."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths
root=paths.RESULTS_DIR/'weak_pseudo_v1'
table=pd.read_csv(root/'test_comparison.csv');rows=[]
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,architecture in zip(axes,['cnn','unet']):
    base=table[(table.architecture==architecture)&(table.branch=='baseline')].iloc[0]
    values=[];last=[]
    for r in [1,2]:
        row=table[(table.architecture==architecture)&(table.branch=='ssl')&(table['round']==r)].iloc[0]
        h=pd.read_csv(root/row.relative/'history.csv')
        values.append(row.validation_ap);last.append(h.validation_ap.iloc[-1])
        rows.append(dict(architecture=architecture,round=r,baseline_validation_ap=base.validation_ap,
            best_student_validation_ap=row.validation_ap,last_student_validation_ap=float(h.validation_ap.iloc[-1]),
            best_delta_ap=row.validation_ap-base.validation_ap,
            best_relative_change_percent=100*(row.validation_ap/base.validation_ap-1)))
    x=np.arange(2);ax.bar(x-.17,values,.34,label='Best student within round',color='tab:blue')
    ax.bar(x+.17,last,.34,label='Last-epoch student',color='tab:orange')
    ax.axhline(base.validation_ap,color='black',ls='--',label=f'Frozen parent AP = {base.validation_ap:.4f}')
    for i,v in enumerate(values):ax.text(i-.17,v+.006,f'{v:.4f}\nΔ {v-base.validation_ap:+.4f}',ha='center',fontsize=9)
    ax.set(xticks=x,xticklabels=['Round 1: 100 inputs','Round 2: 200 inputs'],ylim=(0,.37),ylabel='Validation pixel AP (filled-box proxy)',title=architecture.upper())
    ax.legend(fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.2)
fig.suptitle('Actual trained students changed; the retained baseline teacher did not\nBoth rounds started from the original best baseline checkpoint',fontsize=12)
fig.savefig(root/'student_degradation_bars.png',dpi=180)
pd.DataFrame(rows).to_csv(root/'student_degradation.csv',index=False)

# Thresholded metrics complement AP; they do not have to move in the same direction.
error_file=root/'student_error_comparison.json'
if error_file.exists():
    comparisons=json.loads(error_file.read_text())['comparison'];counts=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for row,architecture in enumerate(['cnn','unet']):
        records=[r for r in comparisons if r['architecture']==architecture]
        for col,metric in enumerate(['fp','fn']):
            ax=axes[row,col];x=np.array([r['round'] for r in records])
            ax.bar(x-.16,[r['baseline'][metric] for r in records],.32,label='Baseline',color='gray')
            ax.bar(x+.16,[r['student'][metric] for r in records],.32,label='Trained student',color='tab:red' if metric=='fp' else 'tab:blue')
            ax.set(title=f'{architecture.upper()}: '+('false-positive pixels' if metric=='fp' else 'false-negative pixels'),xticks=x,xlabel='Pseudo-label round',ylabel='Validation pixel count')
            ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
            counts.extend(dict(architecture=architecture,round=r['round'],metric=metric,baseline=r['baseline'][metric],student=r['student'][metric],added=r['added_'+metric],resolved=r['resolved_'+metric]) for r in records)
    fig.suptitle('At each architecture’s fixed baseline threshold: more false alarms, fewer misses overall\nCounts use coarse filled-box labels; score calibration affects these thresholded metrics.',fontsize=11)
    fig.savefig(root/'student_fp_fn_bars.png',dpi=180)
    pd.DataFrame(counts).to_csv(root/'student_fp_fn_counts.csv',index=False)
