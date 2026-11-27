"""Collect diagnosis controls without treating incomplete runs as final results."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths
from cs163_rfi.real_scaling import write_json

out=paths.RESULTS_DIR/'generalization_diagnosis_v1';out.mkdir(parents=True,exist_ok=True)
base=paths.RESULTS_DIR/'injection_depth_v1'
d=json.loads((base/'generalization_review/diagnostics_seed_163.json').read_text())
r=next(x for x in d['records'] if x['arm']=='plain8_w16')
baseline_metadata=json.loads((base/'seed_163/plain8_w16_seed163/metrics.json').read_text())
rows=[dict(arm='original_global_plain',source='injection_depth_v1',best_epoch=baseline_metadata['best_epoch'],parameters=baseline_metadata['parameters'],**{s+'_'+k:r[s][k] for s in ['train','validation'] for k in ['ap','bce','positive_bce','background_bce']})]
missing=[];curves={}
old=pd.read_csv(base/'seed_163/plain8_w16_seed163/history.csv');curves['original_global_plain']=old
for group,arms in [('injection_depth_ablation_v1',['robust_plain','global_context','robust_context']),('injection_context_components_v1',['robust_antenna_only','robust_axial_only','robust_local_capacity'])]:
    for arm in arms:
        folder=paths.RESULTS_DIR/group/arm
        if (folder/'history.csv').exists():curves[arm]=pd.read_csv(folder/'history.csv')
        if not (folder/'metrics.json').exists():missing.append(arm);continue
        m=json.loads((folder/'metrics.json').read_text())
        assert m['config']['seed']==163 and m['config']['test_used'] is False
        assert m['config']['train_images']==2000 and m['config']['validation_images']==200
        rows.append(dict(arm=arm,source=group,best_epoch=m['best_epoch'],parameters=m['config']['parameters'],**{s+'_'+k:m[s][k] for s in ['train','validation'] for k in ['ap','bce','positive_bce','background_bce']}))
table=pd.DataFrame(rows);table['ap_gap']=table.train_ap-table.validation_ap
table.to_csv(out/'completed_comparisons.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
names={'original_global_plain':'Original\nlocal','robust_plain':'Robust\nlocal','global_context':'Global norm.\n+ context','robust_context':'Robust\n+ context','robust_antenna_only':'Antenna\nonly','robust_axial_only':'Axial\nonly','robust_local_capacity':'Local param.\ncontrol'}
x=np.arange(len(table))
for index,split in enumerate(['train','validation']):axes[0].bar(x+(index-.5)*.36,table[split+'_ap'],width=.36,label=split)
axes[0].set_xticks(x,[names[a] for a in table.arm],fontsize=8);axes[0].set_ylim(0,1)
axes[0].set(ylabel='Pixel AP',title='Completed runs: same-checkpoint scores');axes[0].tick_params(axis='x',rotation=0);axes[0].legend()
for arm,h in curves.items():axes[1].plot(h.epoch,h.validation_ap,label=names[arm].replace('\n',' '))
axes[1].set(xlabel='Epoch',ylabel='Validation pixel AP',title='Validation histories (all runs complete)' if not missing else 'Histories (unfinished runs may be included)');axes[1].legend(fontsize=7)
fig.savefig(out/'diagnosis_comparison.png',dpi=170);plt.close(fig)
verification=json.loads((paths.RESULTS_DIR/'injection_depth_ablation_v1/context_cache_verification.json').read_text())
assert verification['passed']
write_json(out/'status.json',dict(complete=not missing,missing_arms=missing,verified_label_free_context=True,seed=163,test_used=False,
    interpretation='Single-seed controlled diagnostic. Context components and a parameter-matched local control separate candidate mechanisms; unseen-event claims require further evidence.'))
print(table.to_string(index=False),flush=True)
