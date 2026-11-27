"""Plot saved round scores and per-stage losses/AP; never train or change selection."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths

import os
root=paths.RESULTS_DIR/os.environ['RFI_CAPACITY_RUN_NAME']
selection=json.loads((root/'selection_frozen.json').read_text())
table=pd.read_csv(root/'test_comparison.csv')
colors={'ssl':'tab:blue','control':'tab:orange','baseline':'tab:green'}
labels={'ssl':'Pseudo-label training','control':'Human-only control','baseline':'Supervised baseline'}
rounds=sorted(int(r) for r in table['round'].unique())
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for row,architecture in enumerate(['cnn','unet']):
    baseline=table[(table.architecture==architecture)&(table.branch=='baseline')]
    for column,(metric,title) in enumerate([('validation_ap','Validation AP (selection metric)'),('pixel_ap_box_proxy','Test AP (evaluated after selection froze)')]):
        ax=axes[row,column]
        for branch,style in [('ssl','o-'),('control','s--')]:
            curve=pd.concat([baseline,table[(table.architecture==architecture)&(table.branch==branch)]]).sort_values('round')
            ax.plot(curve['round'],curve[metric],style,color=colors[branch],label=labels[branch])
        if column==0 and selection['teacher_policy']=='best_teacher':
            curve=pd.concat([baseline,table[(table.architecture==architecture)&(table.branch=='ssl')]]).sort_values('round')
            ax.plot(curve['round'],np.maximum.accumulate(curve[metric]),':',color='black',label='Retained best SSL teacher')
        ax.set(title=f'{architecture.upper()}: {title}',xlabel='Pseudo-label iteration (0 = baseline)',
               ylabel='Pixel AP against filled human boxes',xticks=rounds,ylim=(0,1))
        ax.grid(alpha=.25);ax.legend(fontsize=8)
fig.suptitle(f"Larger models: {selection['teacher_policy']}; 100 added pseudo inputs per round\nEach point is the validation-best checkpoint within that stage; one seed",fontsize=12)
fig.savefig(root/'round_learning_curves.png',dpi=180)
plt.close(fig)

records={r['checkpoint_sha256']:r for r in selection['records']}
histories=[];diagnostics=[]
for architecture in ['cnn','unet']:
    fig,axes=plt.subplots(len(rounds),3,figsize=(14,3.1*len(rounds)),layout='constrained',squeeze=False)
    for row,round_index in enumerate(rounds):
        branches=['baseline'] if round_index==0 else ['ssl','control']
        parent_labels=[]
        for branch in branches:
            record=next(r for r in selection['records'] if r['architecture']==architecture and r['branch']==branch and r['round']==round_index)
            run=root/record['relative'];history=pd.read_csv(run/'history.csv');result=json.loads((run/'result.json').read_text())
            assert np.isfinite(history.select_dtypes('number')).all().all()
            assert len(history)==result['epochs'] and abs(history.validation_ap.max()-result['validation_ap'])<1e-12
            parent=records.get(result['parent_sha256'])
            if parent:
                parent_result=json.loads((root/parent['relative']/'result.json').read_text())
                parent_label=f"{parent['branch']} round {parent['round']}, epoch {parent_result['best_epoch']}"
            else:parent_label='random initialization'
            parent_labels.append(f"{'SSL' if branch=='ssl' else 'Control'} parent: {parent['branch']} r{parent['round']} e{parent_result['best_epoch']}" if parent else 'Random initialization')
            h=history.assign(architecture=architecture,branch=branch,round=round_index,parent=parent_label,
                total_objective=history.human_loss+result['pseudo_weight']*history.pseudo_loss)
            histories.append(h)
            diagnostics.append(dict(architecture=architecture,branch=branch,round=round_index,
                parent=parent_label,first_human_loss=float(history.human_loss.iloc[0]),last_human_loss=float(history.human_loss.iloc[-1]),
                first_pseudo_loss=float(history.pseudo_loss.iloc[0]),last_pseudo_loss=float(history.pseudo_loss.iloc[-1]),
                best_validation_ap=result['validation_ap'],best_epoch=result['best_epoch'],last_validation_ap=float(history.validation_ap.iloc[-1])))
            axes[row,0].plot(history.epoch,history.human_loss,'o-',ms=3,color=colors[branch],label='SSL human term' if branch=='ssl' else labels[branch])
            if branch=='ssl':
                axes[row,0].plot(history.epoch,h.total_objective,':',color='tab:purple',label='SSL total objective')
            if branch=='ssl':axes[row,1].plot(history.epoch,history.pseudo_loss,'o-',ms=3,color=colors[branch],label='Unweighted pseudo BCE')
            axes[row,2].plot(history.epoch,history.validation_ap,'o-',ms=3,color=colors[branch],label=labels[branch])
            axes[row,2].scatter([result['best_epoch']],[result['validation_ap']],marker='*',s=160,color=colors[branch],edgecolors='black',zorder=5)
        if round_index==0:axes[row,1].text(.5,.5,'No pseudo-label loss\nin the supervised baseline',ha='center',va='center',transform=axes[row,1].transAxes)
        else:
            baseline=table[(table.architecture==architecture)&(table.branch=='baseline')].validation_ap.iloc[0]
            axes[row,2].axhline(baseline,color='gray',ls=':',label='Best baseline AP')
        titles=['Training BCE / total objective','Pseudo-label training BCE','Validation pixel AP (star = best)']
        for col,ax in enumerate(axes[row]):
            ax.set_title(f'Round {round_index}: {titles[col]}',fontsize=10)
            ax.set(xlabel='Epoch within this stage',ylabel='AP' if col==2 else 'BCE')
            ax.grid(alpha=.25)
            if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
            if col==2:
                maximum=float(table[table.architecture==architecture].validation_ap.max())
                ax.set_ylim(0,min(1.,max(.1,1.1*maximum)))
        axes[row,0].set_yscale('log')
        axes[row,0].set_ylabel('Training objective (log scale)')
        if round_index:
            axes[row,1].set_title(f'Round {round_index}: pseudo-label BCE\n'+'\n'.join(parent_labels),fontsize=9)
        else:axes[row,1].set_axis_off()
    fig.suptitle(f'{architecture.upper()}: unsmoothed recorded training curves\nEpochs restart each stage; pseudo loss enters total loss with weight 0.25. Validation BCE was not logged.',fontsize=12)
    fig.savefig(root/f'{architecture}_training_curves.png',dpi=180)
    plt.close(fig)
pd.concat(histories,ignore_index=True).to_csv(root/'learning_history.csv',index=False)
(root/'learning_curve_diagnostics.json').write_text(json.dumps(dict(all_recorded_values_finite=True,stages=diagnostics),indent=2)+'\n')
print('Saved round AP curves, CNN/U-Net epoch curves and combined recorded history.')
