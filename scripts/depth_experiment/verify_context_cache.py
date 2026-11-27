"""Verify all derived antenna context from power only; no truth is read."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from cs163_rfi import paths, depth_ablation as experiment
from cs163_rfi.real_scaling import sha256,write_json

frame=pd.read_csv(paths.CHECKPOINT_DIR/'injection_depth_v1/resolved_manifest.csv')
frame=frame[frame.split.isin(['train','validation'])]
metadata=json.loads((experiment.cache_root()/'parameters.json').read_text())
assert metadata['source_sha256']==sha256(experiment.__file__)
checked=0;images=0;contexts={};backgrounds={}
for recording,group in frame.groupby('recording_id'):
    assert group.split.nunique()==1 and group.background_id.nunique()==1
    row=group.iloc[0];p=np.load(Path(row.recording_path)/'power.npy',mmap_mode='r')
    ants=sorted(group.antenna.unique())
    # Sum separate physical antenna slices in float64, independent of vectorized indexing.
    expected=np.zeros((p.shape[0],p.shape[2]),np.float64)
    for ant in ants:expected+=p[:,int(ant),:,0]
    expected=(expected/len(ants)).astype(np.float32)
    saved=np.load(experiment.cache_root()/f'context_{int(recording)}.npy',mmap_mode='r')
    assert np.array_equal(saved,expected)
    for item in group.itertuples():
        q=np.percentile(p[:,item.antenna,:,0],[25,50,75])
        actual=metadata['parameters'][item.sample_id]
        assert actual['mean']==float(q[1]) and actual['std']==max(float((q[2]-q[0])/1.3489795003921634),1.)
        images+=1
    split=row.split;contexts.setdefault(split,set()).add(int(recording));backgrounds.setdefault(split,set()).add(row.background_id);checked+=1
assert not contexts['train']&contexts['validation'] and not backgrounds['train']&backgrounds['validation']
write_json(paths.RESULTS_DIR/'injection_depth_ablation_v1/context_cache_verification.json',dict(passed=True,recordings=checked,images=images,
    input_source='power.npy only; no label/mask input',independent_antenna_sum_matches_exactly=True,all_image_percentiles_match=True,
    recording_and_background_splits_disjoint=True,source_sha256=metadata['source_sha256']))
print('All power-only context and normalization caches verified.',flush=True)
