"""Collect the completed single-seed normalization/context diagnostic."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths
from cs163_rfi.real_scaling import write_json

root=paths.RESULTS_DIR/'injection_depth_ablation_v1';old=paths.RESULTS_DIR/'injection_depth_v1'
original=json.loads((old/'generalization_review/diagnostics_seed_163.json').read_text())
baseline=next(r for r in original['records'] if r['arm']=='plain8_w16')
rows=[dict(arm='global_plain',**{s+'_'+k:baseline[s][k] for s in ['train','validation'] for k in ['ap','bce','positive_bce','background_bce']})]
missing=[]
for arm in ['robust_plain','global_context','robust_context']:
    file=root/arm/'metrics.json'
    if not file.exists():missing.append(arm);continue
    data=json.loads(file.read_text())
    rows.append(dict(arm=arm,best_epoch=data['best_epoch'],**{s+'_'+k:data[s][k] for s in ['train','validation'] for k in ['ap','bce','positive_bce','background_bce']}))
table=pd.DataFrame(rows);table['ap_gap']=table.train_ap-table.validation_ap
table['validation_ap_change_from_original']=table.validation_ap-baseline['validation']['ap']
table.to_csv(root/'comparison.csv',index=False)
write_json(root/'status.json',dict(complete=not missing,missing_arms=missing,test_used=False,seed=163,
    caveat='One-seed diagnostic, not a replicated population-level result. Context combines axial pooling and retained-good-antenna mean.'))
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for split in ['train','validation']:axes[0].plot(table.arm,table[split+'_ap'],marker='o',label=split)
axes[0].set(ylabel='Pixel AP',title='Same-checkpoint train/validation AP');axes[0].legend();axes[0].tick_params(axis='x',rotation=25)
for arm in ['global_plain','robust_plain','global_context','robust_context']:
    file=old/'seed_163/plain8_w16_seed163/history.csv' if arm=='global_plain' else root/arm/'history.csv'
    if file.exists():
        h=pd.read_csv(file);axes[1].plot(h.epoch,h.validation_ap,label=arm)
axes[1].set(xlabel='Epoch',ylabel='Validation pixel AP',title='Validation histories (seed 163)');axes[1].legend(fontsize=8)
fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
print(table.to_string(index=False),flush=True)
