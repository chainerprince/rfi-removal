"""Read-only loader alignment and independent raw-score AP audit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from cs163_rfi import paths, injection_depth as ref
from cs163_rfi.real_scaling import sha256, write_json
from diagnose_generalization import direct


def run():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    root=paths.CHECKPOINT_DIR/'injection_depth_v1'
    out=paths.RESULTS_DIR/'injection_depth_v1/generalization_review'
    recipe=json.loads((out.parent/'recipe.json').read_text())
    assert sha256(Path(ref.__file__))==recipe['implementation_sha256']
    frame=pd.read_csv(root/'resolved_manifest.csv')
    # Rebuild manifest from catalog/metadata, including split and antenna validation.
    native=ref.native_index(paths.INJECTION_DATA_DIR,recipe['settings']['POL'],recipe['settings']['ANTENNAS'])
    columns=['sample_id','recording_id','recording_path','background_id','split','family','pol','antenna','n_time','n_channels']
    pd.testing.assert_frame_equal(frame[columns].astype(str).reset_index(drop=True),native[columns].astype(str).reset_index(drop=True))
    trial=root/'seed_163/plain8_w16_seed163'
    state=torch.load(trial/'best.pt',map_location='cpu',weights_only=False)
    norm=state['normalization']; model=ref.build_model(state['arm']).cuda()
    model.load_state_dict(state['model'],strict=True); model.eval()
    records=[]
    for split in ['train','validation']:
        scores=[];labels=[];logits_sample=[];checked=0
        clean_count=0;clean_sum=0.;clean_squares=0.
        rng=np.random.default_rng(56103)
        with torch.no_grad():
            for row in frame[frame.split==split].itertuples():
                x,y,v=direct(row,norm)
                p,truth,valid=ref.read_arrays(row)
                assert np.array_equal(y,truth) and np.array_equal(v,valid)
                assert np.array_equal(x[0].numpy(),((p-norm['mean'])/norm['std']).astype(np.float32))
                # Independent direct array versus training Dataset adapter, including tensor dimensions.
                xx,yy,vv=ref.Images(pd.DataFrame([row._asdict()]),norm)[0]
                assert torch.equal(x,xx) and np.array_equal(yy[0].numpy(),y) and np.array_equal(vv[0].numpy(),v)
                checked+=1
                z=model(x[None].cuda())[0,0]
                prob=z.sigmoid().cpu().numpy().ravel();z=z.cpu().numpy().ravel()
                chosen=rng.choice(np.flatnonzero(v.ravel()),size=8192,replace=False)
                scores.append(prob[chosen]); logits_sample.append(z[chosen]);labels.append(y.ravel()[chosen])
                if row.family=='clean':
                    a=p[v].astype(np.float64);clean_count+=a.size;clean_sum+=a.sum();clean_squares+=np.square(a).sum()
        score=np.concatenate(scores);target=np.concatenate(labels);logit=np.concatenate(logits_sample)
        q=np.floor(score.astype(np.float64)*65535)
        record=dict(split=split,images_checked=checked,sampled_pixels=len(target),sampled_positive_pixels=int(target.sum()),
                    sampling='8192 uniformly selected valid pixels per image; fixed seed; audit only',
                    raw_probability_ap=float(average_precision_score(target,score)),
                    raw_logit_ap=float(average_precision_score(target,logit)),
                    binned_ap=float(average_precision_score(target,q)),
                    clean_power_mean=float(clean_sum/clean_count),clean_power_std=float(np.sqrt(clean_squares/clean_count-(clean_sum/clean_count)**2)))
        records.append(record); print(json.dumps(record),flush=True)
    write_json(out/'implementation_audit.json',dict(passed=True,all_train_validation_images_aligned=True,
        rebuilt_manifest_matches=True,seed=163,arm=state['arm'],records=records,test_used=False))

if __name__=='__main__':run()
