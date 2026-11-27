"""Independent count/AP/checkpoint audit of completed two-feed scaling runs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
import pandas as pd
from cs163_rfi import paths
from cs163_rfi.models import SegmentationModel
from cs163_rfi.real_scaling import SIZES, sha256, write_json, assert_source_isolation


def sklearn_ap(positive,negative):
    bins=positive.size
    labels=np.r_[np.ones(bins),np.zeros(bins)]
    scores=np.tile(np.arange(bins),2)
    weights=np.r_[positive,negative]
    keep=weights>0
    return float(average_precision_score(labels[keep],scores[keep],sample_weight=weights[keep]))


def check_result(output,n,protocol):
    run=output/f'n_{n:04d}';result=json.loads((run/'result.json').read_text())
    selection=json.loads((run/'frozen_selection.json').read_text())
    assert result['status']=='validation_plateau'
    assert result['training_images']==n and result['protocol_sha256']==sha256(output/'protocol.json')
    assert selection['cut']==result['cut'] and selection['best_epoch']==result['best_epoch']
    history=json.loads((run/'status.json').read_text())
    assert history['status']=='validation_plateau' and history['epoch']==result['epochs']
    curve=pd.read_csv(run/'history.csv')
    assert np.isfinite(curve[['train_loss','validation_loss','validation_ap']].to_numpy()).all()
    assert curve.epoch.tolist()==list(range(1,result['epochs']+1))
    anchor=-1.;anchor_epoch=0;stops=[]
    for row in curve.itertuples():
        if row.validation_ap>anchor+.001:
            anchor=float(row.validation_ap);anchor_epoch=int(row.epoch)
        if row.epoch>=20 and row.epoch-anchor_epoch>=10:stops.append(int(row.epoch))
    assert stops==[result['epochs']],'History does not stop at the first validation plateau.'
    best_row=curve.loc[curve.validation_ap.idxmax()]
    assert int(best_row.epoch)==result['best_epoch'] and abs(float(best_row.validation_ap)-result['validation_ap'])<1e-12
    checkpoint=paths.CHECKPOINT_DIR/run.resolve().relative_to(paths.RESULTS_DIR.resolve())/'best.pt'
    assert sha256(checkpoint)==selection['checkpoint_sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['protocol_sha256']==result['protocol_sha256']
    assert state['epoch']==result['best_epoch'] and abs(state['validation_ap']-result['validation_ap'])<1e-12
    assert state['normalization']==json.loads((run/'normalization.json').read_text())
    model=SegmentationModel(8,False,2,2);model.load_state_dict(state['model'])
    assert sum(p.numel() for p in model.parameters())==26522
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with torch.no_grad():assert model(torch.zeros(1,2,32,40)).shape==(1,2,32,40)
    h=np.load(run/'histograms.npz')
    for split,key in [('validation','val'),('test','test')]:
        ph=h[split+'_positive'];nh=h[split+'_negative']
        assert ph.shape==nh.shape==(2,65536)
        assert (ph>=0).all() and (nh>=0).all()
        assert ph.sum(1).tolist()==protocol['statistics'][key]['positive_pixels_per_pol']
        assert (ph+nh).sum(1).tolist()==protocol['statistics'][key]['valid_pixels_per_pol']
        pooled=sklearn_ap(ph.sum(0),nh.sum(0))
        expected=result['validation_ap'] if split=='validation' else result['test_pooled']['ap']
        assert abs(pooled-expected)<1e-12
        if split=='validation':
            positive=ph.sum(0);negative=nh.sum(0);bins=positive.size
            labels=np.r_[np.ones(bins),np.zeros(bins)];scores=np.tile(np.arange(bins),2);weights=np.r_[positive,negative];keep=weights>0
            precision,recall,_=precision_recall_curve(labels[keep],scores[keep],sample_weight=weights[keep])
            f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
            cut=result['cut'];tp=int(positive[cut:].sum());fp=int(negative[cut:].sum())
            selected_f1=2*tp/(int(positive.sum())+tp+fp)
            assert abs(selected_f1-float(f1.max()))<1e-12
        if split=='test':
            assert abs(sklearn_ap(ph[0],nh[0])-result['test_per_polarisation'][0]['ap'])<1e-12
            assert abs(sklearn_ap(ph[1],nh[1])-result['test_per_polarisation'][1]['ap'])<1e-12
            for p,reported in [(None,result['test_pooled']),*enumerate(result['test_per_polarisation'])]:
                positive=ph.sum(0) if p is None else ph[p]
                negative=nh.sum(0) if p is None else nh[p]
                cut=result['cut'];tp=int(positive[cut:].sum());fp=int(negative[cut:].sum())
                fn=int(positive.sum())-tp;tn=int(negative.sum())-fp
                assert [reported[k] for k in ['tp','fp','fn','tn']]==[tp,fp,fn,tn]
                for name,num,den in [('precision',tp,tp+fp),('recall',tp,tp+fn),('f1',2*tp,2*tp+fp+fn),('fpr',fp,fp+tn)]:
                    expected=num/den if den else None
                    assert reported[name]==expected
    return dict(training_images=n,passed=True,checkpoint_sha256=selection['checkpoint_sha256'],
                checks=['plateau','checkpoint hash/shape/finite weights','frozen protocol and threshold',
                        'validation/test counts','independent sklearn AP and validation-F1 cutoff','best historical validation checkpoint','confusion counts and rates'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=paths.RESULTS_DIR/'real_polarisation_scaling')
    parser.add_argument('--require-all',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    protocol=json.loads((args.results/'protocol.json').read_text())
    assert_source_isolation({s:{k:set(v) for k,v in groups.items()} for s,groups in protocol['source_isolation'].items()})
    checked=[]
    for n in SIZES:
        if not (args.results/f'n_{n:04d}'/'result.json').exists():continue
        checked.append(check_result(args.results,n,protocol))
    if args.require_all:assert len(checked)==5,'Not all five scaling runs are complete.'
    report=dict(completed=len(checked),required=5,all_complete=len(checked)==5,runs=checked)
    write_json(args.results/'verification.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
