"""Independent final audit: frozen inputs, histories, mask counts and sklearn AP."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi.capacity_pseudo import folders, recipe, ARCHITECTURES
from cs163_rfi.real_scaling import BINS, sha256, write_json
from cs163_rfi.weak_data import HumanDataset, assert_isolation, unpack_masks
from cs163_rfi.capacity_pseudo import setup_torch
from cs163_rfi.capacity_training import load_model
from cs163_rfi.weak_learning import calibration
import os

def independent_ap(positive,negative):
    # One weighted observation per occupied score bin and class: preserves every tie.
    scores=np.arange(BINS,dtype=np.float64)/(BINS-1)
    weights=np.concatenate([positive,negative]);keep=weights>0
    truth=np.concatenate([np.ones(BINS),np.zeros(BINS)])
    return float(average_precision_score(truth[keep],np.tile(scores,2)[keep],sample_weight=weights[keep]))

data,output,checkpoints=folders()
frozen=recipe(data,output,Path(os.environ['RFI_MODEL_REFERENCE']));fingerprint=frozen['fingerprint']
p=json.loads((data/'protocol_private.json').read_text());assert_isolation(p)
for name,digest in p['cache_file_sha256'].items():assert sha256(data/name)==digest
for name,digest in p['annotation_sha256'].items():assert sha256(data/'human_snapshot'/f'{int(name):04d}.json')==digest
selection=json.loads((output/'selection_frozen.json').read_text());selection_hash=sha256(output/'selection_frozen.json')
assert selection['fingerprint']==fingerprint and selection['test_used_for_selection'] is False
expected={s:np.zeros((2,2),np.int64) for s in ['train','val','test']}
for item in p['human']:
    y,v=unpack_masks(data/item['mask']);assert not (y&~v).any()
    feeds={f['pol'] for f in item['labels']}
    for feed in range(2):
        assert bool(v[feed].all())==(feed in feeds)
        assert feed in feeds or not v[feed].any()
    expected[item['split']][:,0]+=(y&v).sum((1,2));expected[item['split']][:,1]+=(~y&v).sum((1,2))
by_key={};verified=0
for record in selection['records']:
    run=output/record['relative'];ckpt=checkpoints/record['relative']/'best.pt'
    result=json.loads((run/'result.json').read_text());history=pd.read_csv(run/'history.csv')
    assert result['fingerprint']==fingerprint and sha256(ckpt)==record['checkpoint_sha256']==result['checkpoint_sha256']
    model,state=load_model(ckpt,record['architecture'],'cpu',fingerprint)
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    assert state['epoch']==result['best_epoch']==int(history.loc[history.validation_ap.idxmax(),'epoch'])
    assert abs(history.validation_ap.max()-result['validation_ap'])<1e-12
    assert len(history)==result['epochs'] and np.isfinite(history.select_dtypes('number')).all().all()
    assert history.epoch.tolist()==list(range(1,len(history)+1))
    assert result['parameter_count']==sum(p.numel() for p in model.parameters())
    if record['round']==0:
        anchor=-1.;anchor_epoch=0
        for index,row in enumerate(history.itertuples(),1):
            if row.validation_ap>anchor+.001:anchor=row.validation_ap;anchor_epoch=index
            plateau=index>=20 and index-anchor_epoch>=10
            if index<len(history):assert not plateau
        assert len(history)<=frozen['config']['baseline_epochs']
        assert plateau or len(history)==frozen['config']['baseline_epochs']
        assert result['stopping_reason']==('validation_plateau' if plateau else 'fixed_epoch_budget')
    n=max(sum(v['split']=='train' for v in p['human']),record['round']*100)
    assert result['steps_per_epoch']==n and result['optimizer_updates']==len(history)*n
    assert state['updates']==result['best_epoch']*n
    if record['round']>0:assert result['epochs']==10
    with np.load(run/'validation_histograms.npz') as z:
        ph,nh=z['positive'],z['negative']
        assert np.array_equal(np.stack([ph.sum(1),nh.sum(1)],1),expected['val'])
        assert abs(independent_ap(ph.sum(0),nh.sum(0))-result['validation_ap'])<1e-12
        c=frozen['config'];assert calibration(ph,nh,precision=c['pseudo_precision'],fallback_precision=c['pseudo_precision_fallback'],min_support=c['pseudo_min_positive_pixels'],negative_fnr=c['negative_false_negative_fraction'])==result['calibration']
    measured=json.loads((run/'test_result.json').read_text())
    assert measured['selection_sha256']==selection_hash and measured['checkpoint_sha256']==sha256(ckpt)
    with np.load(run/'test_histograms.npz') as z:
        ph,nh=z['positive'],z['negative']
        assert np.array_equal(np.stack([ph.sum(1),nh.sum(1)],1),expected['test'])
        assert np.array_equal(z['date_positive'].sum(0),ph) and np.array_equal(z['date_negative'].sum(0),nh)
        assert abs(independent_ap(ph.sum(0),nh.sum(0))-measured['pooled']['ap'])<1e-12
        for feed in range(2):assert abs(independent_ap(ph[feed],nh[feed])-measured['per_feed'][feed]['ap'])<1e-12
    by_key[(record['architecture'],record['branch'],record['round'])]=(record,result)
    verified+=1
for a in ARCHITECTURES:
    baseline=by_key[(a,'baseline',0)][0]
    for branch,target in [('ssl','teachers'),('control','human_controls')]:
        choices=[baseline]+[r for r in selection['records'] if r['architecture']==a and r['branch']==branch]
        best=choices[-1] if frozen['config']['teacher_policy']=='latest_student' else max(choices,key=lambda r:r['validation_ap']);assert selection[target][a]==best
        parent=baseline
        for r in choices[1:]:
            result=by_key[(a,branch,r['round'])][1]
            assert result['parent_sha256']==parent['checkpoint_sha256']
            if frozen['config']['teacher_policy']=='latest_student' or r['validation_ap']>parent['validation_ap']:parent=r
cfg=frozen['config'];rounds=selection['rounds_completed']
assert 1<=rounds<=cfg['max_rounds'] and len(selection['trajectory'])==rounds
anchor=float(np.mean([by_key[(a,'baseline',0)][0]['validation_ap'] for a in ARCHITECTURES]));stale=0
for rnd in range(1,rounds+1):
    teacher_scores=[]
    for a in ARCHITECTURES:
        available=[r for r in selection['records'] if r['architecture']==a and r['round']<=rnd and r['branch'] in ['baseline','ssl']]
        teacher=available[-1] if cfg['teacher_policy']=='latest_student' else max(available,key=lambda r:r['validation_ap'])
        teacher_scores.append(teacher['validation_ap'])
    pair_mean=float(np.mean(teacher_scores))
    if pair_mean>anchor+cfg['min_ap_improvement']:anchor=pair_mean;stale=0
    else:stale+=1
    trajectory=selection['trajectory'][rnd-1]
    assert trajectory['round']==rnd and abs(trajectory['teacher_pair_validation_ap']-pair_mean)<1e-12
    assert trajectory['consecutive_nonimproving_rounds']==stale
    if rnd<rounds:assert stale<cfg['patience_rounds']
assert selection['stop_reason']==('validation_plateau' if stale>=cfg['patience_rounds'] else 'predeclared_round_budget')
assert stale>=cfg['patience_rounds'] or rounds==cfg['max_rounds']
for rnd in range(1,selection['rounds_completed']+1):
    m=json.loads((data/'pseudo'/f'round_{rnd:02d}'/'manifest.json').read_text())
    assert m['fingerprint']==fingerprint
    assert [v['key'] for v in m['items']]==[v['key'] for v in p['candidates'][:100*rnd]]
    positives=np.zeros(2,np.int64);valid=np.zeros(2,np.int64)
    for item in m['items']:
        assert sha256(data/item['pseudo_mask'])==item['pseudo_sha256']
        y,v=unpack_masks(data/item['pseudo_mask']);assert not (y&~v).any()
        positives+=y.sum((1,2));valid+=v.sum((1,2))
    assert positives.tolist()==m['positive_pixels_per_feed'] and valid.tolist()==m['valid_pixels_per_feed']
    assert m['training_enabled']==(positives.sum()>=128)
    # Recreate actual stored pseudo masks from their frozen teachers on native inputs.
    setup_torch();device='cuda' if torch.cuda.is_available() else 'cpu'
    teacher_models={}
    for a in ARCHITECTURES:
        candidates=[r for r in selection['records'] if r['architecture']==a and r['checkpoint_sha256']==m['teachers'][a]]
        assert len(candidates)==1
        available=[r for r in selection['records'] if r['architecture']==a and r['round']<rnd and r['branch'] in ['baseline','ssl']]
        expected_teacher=available[-1] if frozen['config']['teacher_policy']=='latest_student' else max(available,key=lambda r:r['validation_ap'])
        assert candidates[0]==expected_teacher
        teacher_models[a],_=load_model(checkpoints/candidates[0]['relative']/'best.pt',a,device,fingerprint)
        teacher_models[a].eval()
    reader=HumanDataset(data,p,'train')
    with torch.no_grad():
        for item in m['items'][:3]:
            x=reader.input(item)[None].to(device)
            q={a:np.floor(np.clip(teacher_models[a](x).sigmoid().cpu().numpy()[0].astype(np.float64),0,1)*(BINS-1)).astype(np.int64) for a in ARCHITECTURES}
            pos=(q['cnn']>=m['calibration']['cnn']['positive_cut'])&(q['unet']>=m['calibration']['unet']['positive_cut'])
            neg=(q['cnn']<=m['calibration']['cnn']['negative_cut'])&(q['unet']<=m['calibration']['unet']['negative_cut'])
            y,v=unpack_masks(data/item['pseudo_mask'])
            assert np.array_equal(pos,y) and np.array_equal(pos|neg,v)
    del teacher_models
    for a in ARCHITECTURES:
        ssl=by_key[(a,'ssl',rnd)][1];control=by_key[(a,'control',rnd)][1]
        assert ssl['optimizer_updates']==control['optimizer_updates']
        assert ssl['pseudo_enabled']==m['training_enabled'] and not control['pseudo_enabled']
        if not m['training_enabled'] and ssl['parent_sha256']==control['parent_sha256']:
            left=torch.load(checkpoints/by_key[(a,'ssl',rnd)][0]['relative']/'best.pt',map_location='cpu',weights_only=False)['model']
            right=torch.load(checkpoints/by_key[(a,'control',rnd)][0]['relative']/'best.pt',map_location='cpu',weights_only=False)['model']
            assert all(torch.equal(left[k],right[k]) for k in left)
write_json(output/'verification.json',dict(passed=True,fingerprint=fingerprint,stages_verified=verified,
    cached_files_verified=len(p['cache_file_sha256']),selection_sha256=selection_hash,
    independent_metric='sklearn weighted average_precision_score over all occupied score bins',
    baseline_and_round_stopping_independently_reproduced=True,
    split_counts={s:v.tolist() for s,v in expected.items()},test_used_for_selection=False))
print('Independent final verification passed.',flush=True)
