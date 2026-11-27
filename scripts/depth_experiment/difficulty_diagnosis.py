"""Read-only difficulty-matched AP and error analysis of saved checkpoints."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cs163_rfi import paths, injection_depth as ref, depth_ablation as ablation, context_diagnosis as components
from cs163_rfi.real_scaling import average_precision,sha256,write_json


def weighted_ap(ph,nh):
    total=ph.sum()
    if total<=0:return None
    tp=np.cumsum(ph[::-1]);fp=np.cumsum(nh[::-1]);precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0)
    return float(np.dot(ph[::-1]/total,precision))


def cell(row):
    strength=float(row.reference_power_ratio)
    level='unknown' if not np.isfinite(strength) else ['<0.1','0.1-1','1-10','>=10'][int(np.searchsorted([.1,1,10],strength,side='right'))]
    return str(row.family)+'|'+level


def run(arm):
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    frozen=paths.CHECKPOINT_DIR/'injection_depth_v1'
    frame=pd.read_csv(frozen/'resolved_manifest.csv')
    out=paths.RESULTS_DIR/'generalization_diagnosis_v1/difficulty'/arm;out.mkdir(parents=True,exist_ok=True)
    original=arm=='original_global_plain'
    event_probe=arm=='event_holdout'
    component_probe=arm in components.ARMS
    trial=frozen/'seed_163/plain8_w16_seed163' if original else paths.CHECKPOINT_DIR/'injection_depth_ablation_v1'/arm
    if component_probe:trial=paths.CHECKPOINT_DIR/'injection_context_components_v1'/arm
    if event_probe:
        trial=paths.CHECKPOINT_DIR/'injection_event_generalization_v1/robust_local_event_holdout'
        frame=pd.read_csv(trial/'resolved_manifest.csv')
        source_events={}
        for r in frame.drop_duplicates('recording_id').itertuples():
            m=json.loads((Path(r.recording_path)/'recording.json').read_text());events=set()
            for e in m['events']:
                source=e.get('source',{})
                if isinstance(source,dict):events.update(str(source[k]) for k in ['event','train_event'] if k in source)
            source_events[int(r.recording_id)]=events
        known=set().union(*(source_events[int(r.recording_id)] for r in frame[frame.split=='train'].drop_duplicates('recording_id').itertuples()))
        familiar=frame[frame.split=='familiar_holdout'].copy()
        # Separate the few familiar-background recordings with unseen measured templates.
        seen=familiar[familiar.recording_id.map(lambda r:source_events[int(r)]<=known)].copy()
        seen['split']='familiar_no_unseen_templates'
        frame=pd.concat([frame,seen],ignore_index=True)
    state=torch.load(trial/'best.pt',map_location='cpu',weights_only=False)
    if original:model=ref.PlainCNN(8,16);norm=state['normalization'];robust=False;context=False
    else:
        public_trial=paths.RESULTS_DIR/'injection_event_generalization_v1/robust_local_event_holdout' if event_probe else paths.RESULTS_DIR/'injection_depth_ablation_v1'/arm
        if component_probe:public_trial=paths.RESULTS_DIR/'injection_context_components_v1'/arm
        assert (public_trial/'metrics.json').exists(),'Only evaluate completed trials'
        config=state['config'];robust=config['robust_normalization'];context=config['retained_antenna_mean']
        model=ablation.ContextCNN() if context else ref.PlainCNN(8,16)
        if component_probe:
            model=components.build_component(arm);context=(arm!='robust_axial_only')
        norm=torch.load(frozen/'seed_163/plain8_w16_seed163/best.pt',map_location='cpu',weights_only=False)['normalization']
    model.load_state_dict(state['model'],strict=True);model=model.cuda().eval()
    metadata=json.loads((ablation.cache_root()/'parameters.json').read_text())
    groups={};summaries={};record_rows=[]
    for split in (['train','validation','familiar_holdout','familiar_no_unseen_templates'] if event_probe else ['train','validation']):
        selected=frame[frame.split==split];dataset=(components.Images if component_probe else ablation.Images)(selected,metadata,norm,robust,context)
        if component_probe:dataset.local_capacity=(arm=='robust_local_capacity')
        hist=np.zeros((2,65536),np.int64);per_cell={};per_record={};families={}
        with torch.no_grad():
            for row,(x,y,v) in zip(dataset.rows,dataset):
                y=y[0].numpy().astype(bool);v=v[0].numpy()
                score=model(x[None].cuda()).sigmoid()[0,0].cpu().numpy();h=ref.histogram(score,y,v)
                hist+=h
                for collection,key in [(per_cell,cell(row)),(per_record,int(row.recording_id)),(families,row.family)]:
                    collection.setdefault(key,np.zeros_like(h))[:]+=h
        expected=json.loads(((trial if original else public_trial)/'metrics.json').read_text())
        target=expected['train_ap'] if original and split=='train' else expected['ap'] if original else expected.get(split,{}).get('ap')
        measured=average_precision(hist[0],hist[1])
        if target is not None:assert abs(measured-target)<1e-10
        summaries[split]=dict(ap=measured,positive_pixels=int(hist[0].sum()),valid_pixels=int(hist.sum()),family_ap={k:average_precision(h[0],h[1]) for k,h in families.items()})
        for recording,h in per_record.items():
            r=selected[selected.recording_id==recording].iloc[0]
            record_rows.append(dict(split=split,recording_hash=__import__('hashlib').sha256(str(recording).encode()).hexdigest()[:12],family=r.family,
                strength=r.reference_power_ratio,ap=average_precision(h[0],h[1]),positive_pixels=int(h[0].sum()),valid_pixels=int(h.sum())))
        groups[split]=per_cell
        np.savez_compressed(out/f'{split}_cells.npz',**{k:h for k,h in per_cell.items()})
        print(arm,split,measured,flush=True)
    # Standardize the TRAIN histogram to validation family/strength/class counts.
    train=np.zeros((2,65536),np.float64);validation=np.zeros_like(train);cells=[]
    for key,val in groups['validation'].items():
        if key not in groups['train']:continue
        source=groups['train'][key];usable=True
        for j in (0,1):
            if val[j].sum()>0 and source[j].sum()==0:usable=False
        if not usable:continue
        for j in (0,1):
            if source[j].sum()>0:train[j]+=source[j].astype(float)*(val[j].sum()/source[j].sum())
        validation+=val;cells.append(key)
    coverage=float(validation[0].sum()/summaries['validation']['positive_pixels'])
    familiar_match=None
    if event_probe:
        fh=np.zeros_like(train);vh=np.zeros_like(train)
        for key,val in groups['validation'].items():
            source=groups['familiar_holdout'].get(key)
            if source is None or any(val[j].sum()>0 and source[j].sum()==0 for j in (0,1)):continue
            for j in (0,1):
                if source[j].sum()>0:fh[j]+=source[j].astype(float)*(val[j].sum()/source[j].sum())
            vh+=val
        familiar_match=dict(standardized_familiar_ap=weighted_ap(fh[0],fh[1]),matched_unseen_ap=weighted_ap(vh[0],vh[1]),validation_positive_coverage=float(vh[0].sum()/summaries['validation']['positive_pixels']))
    template_match=None
    if event_probe:
        fh=np.zeros_like(train);vh=np.zeros_like(train)
        for key,val in groups['validation'].items():
            source=groups['familiar_no_unseen_templates'].get(key)
            if source is None or any(val[j].sum()>0 and source[j].sum()==0 for j in (0,1)):continue
            for j in (0,1):
                if source[j].sum()>0:fh[j]+=source[j].astype(float)*(val[j].sum()/source[j].sum())
            vh+=val
        template_match=dict(standardized_familiar_ap=weighted_ap(fh[0],fh[1]),matched_unseen_ap=weighted_ap(vh[0],vh[1]),validation_positive_coverage=float(vh[0].sum()/summaries['validation']['positive_pixels']))
    write_json(out/'summary.json',dict(arm=arm,checkpoint_sha256=sha256(trial/'best.pt'),original_scores_reproduced=True,scores=summaries,
        matched_cells=cells,familiar_match=familiar_match,familiar_template_control=template_match,validation_positive_coverage=coverage,
        standardized_training_ap=weighted_ap(train[0],train[1]),matched_validation_ap=weighted_ap(validation[0],validation[1]),
        interpretation='Post-hoc family/recording-strength and class-mixture standardization, not a new benchmark or causal proof. Within-bin morphology, occupancy and event differences remain.',test_used=False))
    pd.DataFrame(record_rows).to_csv(out/'per_recording.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=['original_global_plain','robust_plain','global_context','robust_context','event_holdout',*components.ARMS]);run(p.parse_args().arm)
