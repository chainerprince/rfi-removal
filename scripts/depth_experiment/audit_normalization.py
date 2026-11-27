"""Measure clean-background scale variation by physical antenna and polarization."""
import json
import numpy as np
import pandas as pd
from cs163_rfi import paths
from cs163_rfi.real_scaling import write_json


def run():
    root=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(root/'resolved_manifest.csv')
    norm=json.loads((root/'audit.json').read_text())['normalization']
    rows=[]
    # Restrict to certified clean train/validation recordings; never inspect test.
    clean=frame[(frame.family=='clean') & frame.split.isin(['train','validation'])]
    for row in clean.itertuples():
        folder=paths.INJECTION_DATA_DIR/row.recording_path
        power=np.load(folder/'power.npy',mmap_mode='r')
        ignored=np.load(folder/'ignore_mask.npy',mmap_mode='r')
        for pol in (0,1):
            p=power[:,row.antenna,:,pol].astype(np.float64)
            valid=~np.unpackbits(ignored[:,row.antenna,:,pol],axis=1,count=p.shape[1]).astype(bool)
            a=p[valid]
            rows.append(dict(split=row.split,station_index=int(row.station_index),pol=pol,
                pixels=a.size,total=float(a.sum()),squares=float(np.square(a).sum()),
                image_mean=float(a.mean()),image_std=float(a.std())))
    table=pd.DataFrame(rows)
    grouped=table.groupby(['split','station_index','pol'])[['pixels','total','squares']].sum().reset_index()
    grouped['mean']=grouped.total/grouped.pixels
    grouped['std']=np.sqrt(np.maximum(grouped.squares/grouped.pixels-grouped['mean']**2,0))
    out=paths.RESULTS_DIR/'injection_depth_v1/generalization_review'
    grouped[['split','station_index','pol','pixels','mean','std']].to_csv(out/'clean_antenna_polarization_stats.csv',index=False)
    summary={}
    for (split,pol),group in table.groupby(['split','pol']):
        summary[f'{split}_pol{pol}']=dict(images=len(group),mean_range=[float(group.image_mean.min()),float(group.image_mean.max())],std_range=[float(group.image_std.min()),float(group.image_std.max())],
            mean_quantiles=group.image_mean.quantile([.1,.5,.9]).tolist(),std_quantiles=group.image_std.quantile([.1,.5,.9]).tolist())
    write_json(out/'normalization_audit.json',dict(current_policy='Single global clean-training scalar for feed B, pooled over all antennas',saved_normalization=norm,
        clean_image_summary=summary,limitation='12 clean recordings only; descriptive, not a causal ablation. Feed A was not used by depth models.'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
