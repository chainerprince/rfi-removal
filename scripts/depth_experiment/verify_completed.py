"""Independent count audit of every completed arm; reads saved validation reports only."""
import json
import numpy as np
import pandas as pd
from cs163_rfi import paths
from cs163_rfi.real_scaling import write_json


def verify():
    public=paths.RESULTS_DIR/'injection_depth_v1';private=paths.CHECKPOINT_DIR/'injection_depth_v1'
    counts=json.loads((private/'audit.json').read_text())['counts']['validation'];checked=0
    for seed in [163,164,165]:
        for arm in ['plain2_w16','plain4_w16','plain8_w16']:
            trial=private/f'seed_{seed}'/f'{arm}_seed{seed}'
            m=json.loads((trial/'metrics.json').read_text());cut=m['cut']
            with np.load(trial/'validation/score_histograms.npz') as z:
                h=z['pooled'];family=sum((z[name] for name in z.files if name.startswith('family_')),np.zeros_like(h))
                assert np.array_equal(family,h)
            tp=int(h[0,cut:].sum());fp=int(h[1,cut:].sum());fn=int(h[0,:cut].sum());tn=int(h[1,:cut].sum())
            assert tp+fp+fn+tn==counts['valid_pixels'] and tp+fn==counts['positive_pixels']
            rows=pd.read_csv(trial/'validation/per_sample.csv')
            assert len(rows)==counts['images'] and rows.sample_id.is_unique and set(rows.split)=={'validation'}
            assert (rows[['tp','fp','fn','tn']]>=0).all().all()
            assert rows[['tp','fp','fn','tn']].sum().tolist()==[tp,fp,fn,tn]
            for group in ['family','background_id']:
                report=pd.read_csv(trial/f'validation/by_{group}.csv')
                assert report[['tp','fp','fn','tn']].sum().tolist()==[tp,fp,fn,tn]
            precision=tp/(tp+fp) if tp+fp else None
            assert (precision is None and m['precision'] is None) or abs(precision-m['precision'])<1e-12
            assert abs(tp/(tp+fn)-m['recall'])<1e-12 and abs(fp/(fp+tn)-m['fpr'])<1e-12
            assert np.isfinite(m['train_ap']) and 0<=m['train_ap']<=1
            checked+=1
    write_json(public/'confusion_count_verification.json',dict(passed=True,trials_verified=checked,
        per_sample_family_background_counts_match_histograms=True,precision_recall_fpr_reproduced=True,test_evaluated=False))
    print('All nine trials: independent confusion counts, precision, recall and FPR verified.',flush=True)

if __name__=='__main__':verify()
