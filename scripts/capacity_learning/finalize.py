"""Compare both completed policies and execute an aggregate-only review notebook."""
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import nbformat
from nbclient import NotebookClient
from cs163_rfi import paths
from cs163_rfi.real_scaling import sha256,write_json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

runs={'best_teacher':paths.RESULTS_DIR/'weak_capacity_best_v1','latest_student':paths.RESULTS_DIR/'weak_capacity_latest_v1'}
root=paths.RESULTS_DIR/'weak_capacity_v1';root.mkdir(parents=True,exist_ok=True)
rows=[];selected_rows=[];selections={};protocols=[];recipes={}
for policy,folder in runs.items():
    verification=json.loads((folder/'verification.json').read_text());assert verification['passed']
    selection=json.loads((folder/'selection_frozen.json').read_text());assert selection['teacher_policy']==policy and not selection['test_used_for_selection']
    selections[policy]=selection
    recipes[policy]=json.loads((folder/'recipe.json').read_text());assert recipes[policy]['config']['teacher_policy']==policy
    protocols.append(recipes[policy]['data_sha256'])
    t=pd.read_csv(folder/'test_comparison.csv');t['teacher_policy']=policy;rows.append(t)
    selected=pd.read_csv(folder/'selected_comparison.csv');selected['teacher_policy']=policy;selected_rows.append(selected)
assert len(set(protocols))==1
left=dict(recipes['best_teacher']['config']);right=dict(recipes['latest_student']['config']);left.pop('teacher_policy');right.pop('teacher_policy');assert left==right
assert recipes['best_teacher']['implementation_sha256']==recipes['latest_student']['implementation_sha256']
# Policy rules cannot differ before the second round. Check actual tensors and masks.
def equal(x,y):
    if isinstance(x,torch.Tensor):return isinstance(y,torch.Tensor) and torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(v,w) for v,w in zip(x,y))
    return x==y
for architecture in ['cnn','unet']:
    for branch,round_index in [('baseline',0),('ssl',1),('control',1)]:
        states=[]
        for folder in runs.values():
            states.append(torch.load(paths.CHECKPOINT_DIR/folder.name/architecture/branch/f'round_{round_index:02d}'/'best.pt',map_location='cpu',weights_only=False))
        a,b=states
        assert a['epoch']==b['epoch'] and a['validation_ap']==b['validation_ap']
        assert equal(a['model'],b['model']) and equal(a['optimizer'],b['optimizer'])
data_root=paths.CHECKPOINTS_ROOT.parent/'data'
manifests={policy:json.loads((data_root/policy/'pseudo/round_01/manifest.json').read_text()) for policy in runs}
assert [i['key'] for i in manifests['best_teacher']['items']]==[i['key'] for i in manifests['latest_student']['items']]
for a,b in zip(manifests['best_teacher']['items'],manifests['latest_student']['items']):
    with np.load(data_root/'best_teacher'/a['pseudo_mask']) as x,np.load(data_root/'latest_student'/b['pseudo_mask']) as y:
        assert set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x.files)
table=pd.concat(rows,ignore_index=True);table.to_csv(root/'comparison.csv',index=False)
pd.concat(selected_rows,ignore_index=True).to_csv(root/'selected_comparison.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for row,(policy,folder) in enumerate(runs.items()):
    t=table[table.teacher_policy==policy]
    for col,metric in enumerate(['validation_ap','pixel_ap_box_proxy']):
        ax=axes[row,col]
        for architecture,color in [('cnn','tab:blue'),('unet','tab:orange')]:
            baseline=t[(t.architecture==architecture)&(t.branch=='baseline')]
            for branch,style in [('ssl','o-'),('control','s--')]:
                curve=pd.concat([baseline,t[(t.architecture==architecture)&(t.branch==branch)]]).sort_values('round')
                ax.plot(curve['round'],curve[metric],style,color=color,label=f'{architecture.upper()} {branch}')
        ax.set(title=f'{policy}: {"validation" if col==0 else "test after selection"}',xlabel='Pseudo-label round',ylabel='Pixel AP against human boxes',xticks=[0,1,2,3],ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Larger axial-context models; identical frozen data and matching human-only controls; one seed')
fig.savefig(root/'round_comparison.png',dpi=180);plt.close(fig)
# Conservative new-model comparison with the original completed conservative run.
old=pd.read_csv(paths.RESULTS_DIR/'weak_pseudo_v1/test_comparison.csv');old['capacity']='original base8, two conv/block';old['teacher_policy']='best_teacher'
new=table[table.teacher_policy=='best_teacher'].copy();new['capacity']='larger base16, four conv/block'
pd.concat([old,new],ignore_index=True).to_csv(root/'capacity_comparison.csv',index=False)
write_json(root/'comparison_verification.json',dict(passed=True,identical_frozen_data=True,identical_nonpolicy_configuration=True,baseline_model_and_optimizer_tensors_identical=True,first_round_student_and_control_tensors_identical=True,first_round_pseudo_masks_identical=True,teacher_parent_rules_verified_per_run=True,metric='pixel AP against filled human boxes (proxy)',one_training_seed=True))
source=paths.REPO_ROOT/'notebooks/week_09/weak_capacity_learning.ipynb';nb=nbformat.read(source,as_version=4);began=time.perf_counter()
NotebookClient(nb,timeout=300,kernel_name=os.environ.get('RFI_KERNEL_NAME','python3'),resources={'metadata':{'path':str(paths.REPO_ROOT)}},store_widget_state=False).execute()
code=[c for c in nb.cells if c.cell_type=='code'];assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in code)
dest=paths.REPO_ROOT/'executed_notebooks/weak_capacity_learning.ipynb';dest.parent.mkdir(parents=True,exist_ok=True);nbformat.write(nb,dest)
write_json(root/'notebook_execution.json',dict(passed=True,code_cells=len(code),source_sha256=sha256(source),seconds=time.perf_counter()-began))
write_json(root/'complete.json',dict(passed=True,policies=list(runs),executed_notebook='executed_notebooks/weak_capacity_learning.ipynb'))
print('Both larger-model protocols, comparison and executed notebook verified.',flush=True)
