"""Longer first-round continuation from the unchanged historical weak-learning run.

The original checkpoints, normalization, pseudo masks and ten-epoch reports are
read-only. Both continuation policies share this first round. Human controls
receive exactly the corresponding SSL optimizer-update budget. Test access is
separate and requires a frozen selection and an explicit command.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from .capacity_training import build_model
from .real_scaling import BINS, SEED, average_precision, atomic_checkpoint, histograms, sha256, write_json
from .weak_data import HumanDataset, assert_isolation
from .weak_learning import PseudoDataset, calibration, cycle, loss_on_valid, make_loader, set_order

RULE = dict(minimum_epochs=20, initial_cap=50, extended_cap=100, patience=10, significant_ap_delta=.001)
ARCHITECTURES = ('cnn', 'unet')


def plateau(epoch, anchor_epoch, rule=RULE):
    """A cap is not convergence; only the predefined validation plateau stops early."""
    return epoch >= rule['minimum_epochs'] and epoch-anchor_epoch >= rule['patience']


def stopping_state(epoch, anchor_epoch, rule=RULE):
    if plateau(epoch, anchor_epoch, rule): return 'validation_plateau'
    if epoch >= rule['extended_cap']: return 'budget_capped_not_converged'
    return 'continue'


def historical_paths(args, architecture, branch):
    relative = Path(architecture)/branch/'round_01'
    return args.historical_reports/relative, args.historical_checkpoints/relative


def setup():
    torch.set_num_threads(1); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.use_deterministic_algorithms(True)
    # Preserve the historical weak-learning runtime, not the later AI-grid flags.
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True


def recipe(args):
    old=json.loads((args.historical_reports/'recipe.json').read_text())
    protocol=json.loads((args.data/'protocol_private.json').read_text()); assert_isolation(protocol)
    if sha256(args.data/'protocol_private.json') != old['data_sha256']:
        raise ValueError('Historical human cohort or normalization changed.')
    inputs={}
    for architecture in ARCHITECTURES:
        for branch in ('ssl','control'):
            reports, weights=historical_paths(args,architecture,branch)
            for file in [reports/'result.json', reports/'history.csv', reports/'validation_histograms.npz', weights/'last.pt', weights/'best.pt']:
                inputs[str(file)]=sha256(file)
            result=json.loads((reports/'result.json').read_text())
            if result['epochs']!=10 or result['steps_per_epoch']!=100 or result['fingerprint']!=old['fingerprint']:
                raise ValueError('Require the unchanged historical first-round ten-epoch trajectories.')
            if sha256(weights/'best.pt')!=result['checkpoint_sha256']: raise ValueError('Historical weights differ.')
    manifest_file=args.data/'pseudo/round_01/manifest.json'
    manifest=json.loads(manifest_file.read_text())
    if manifest['fingerprint']!=old['fingerprint'] or len(manifest['items'])!=100 or not manifest['training_enabled']:
        raise ValueError('Require the exact larger-model first-round pseudo targets.')
    inputs[str(manifest_file)]=sha256(manifest_file)
    for item in manifest['items']:
        if sha256(args.data/item['pseudo_mask'])!=item['pseudo_sha256']: raise ValueError('Historical pseudo target changed.')
    sources={name:sha256(Path(__file__).with_name(name)) for name in ['capacity_convergence.py','capacity_training.py','capacity_models.py','context_models.py','models.py','weak_data.py','weak_learning.py','real_scaling.py']}
    # The primitive/model implementation must match the historical run exactly.
    for name in sources.keys()-{'capacity_convergence.py','models.py'}:
        if sources[name]!=old['implementation_sha256'][name]: raise ValueError('Historical training primitive changed: '+name)
    payload=dict(version=1, historical_fingerprint=old['fingerprint'], protocol_sha256=sha256(args.data/'protocol_private.json'),
        historical_models_source_sha256=old['implementation_sha256'].get('models.py'),current_models_source_sha256=sources['models.py'],
        model_source_compatibility_gate='Current source is pinned; imported checkpoints must reproduce historical validation histograms exactly before training.',
        normalization=protocol['normalization'], normalization_policy='Unchanged historical training-negative fixed per-feed statistics',
        first_round=dict(pseudo_images=100,pseudo_policy='intersection',pseudo_weight=.25), rule=RULE,
        match_controls='Same actual SSL epochs and optimizer updates per architecture; control validation does not choose its budget.',
        test_selection='Validation only; no test labels opened during training or stop decisions.',
        planned_outer_study=dict(max_rounds=8,minimum_rounds=4,patience_rounds=3,status='Gated on validation-only pilot and independent 800-candidate source-isolation audit; not launched.'),
        source_sha256=sources,historical_inputs_sha256=inputs, runtime=dict(torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu='NVIDIA H200',tf32_cudnn=True,tf32_matmul=False))
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    record=dict(**payload,fingerprint=fingerprint)
    args.output.mkdir(parents=True,exist_ok=True)
    file=args.output/'recipe.json'
    if file.exists() and json.loads(file.read_text())!=record: raise ValueError('Frozen continuation recipe changed.')
    if not file.exists():write_json(file,record)
    return record,protocol,manifest,old


def nested_equal(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(nested_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return type(a)==type(b) and len(a)==len(b) and all(nested_equal(x,y) for x,y in zip(a,b))
    return a==b


def prepare(args):
    frozen,protocol,manifest,_=recipe(args)
    for name,digest in protocol['cache_file_sha256'].items():
        if sha256(args.data/name)!=digest:raise ValueError('Frozen cached data changed.')
    if not all([args.comparison_data,args.comparison_reports,args.comparison_checkpoints]):
        raise ValueError('Provide all comparison-policy roots to prove the first round is shared.')
    if sha256(args.comparison_data/'protocol_private.json')!=frozen['protocol_sha256']:raise ValueError('Continuation-policy cohorts differ.')
    other=json.loads((args.comparison_data/'pseudo/round_01/manifest.json').read_text())
    if [i['pseudo_sha256'] for i in other['items']]!=[i['pseudo_sha256'] for i in manifest['items']]:raise ValueError('First-round pseudo targets differ across policies.')
    for item in other['items']:
        if sha256(args.comparison_data/item['pseudo_mask'])!=item['pseudo_sha256']:raise ValueError('Comparison-policy pseudo target changed.')
    pairs=[]
    for a in ARCHITECTURES:
        for branch in ('ssl','control'):
            _,source=historical_paths(args,a,branch)
            alternative=args.comparison_checkpoints/a/branch/'round_01'
            for name in ('best.pt','last.pt'):
                first=torch.load(source/name,map_location='cpu',weights_only=False)
                second=torch.load(alternative/name,map_location='cpu',weights_only=False)
                if not nested_equal(first['model'],second['model']) or not nested_equal(first['optimizer'],second['optimizer']):
                    raise ValueError('First-round policy model/optimizer trajectories differ.')
                pairs.append(dict(architecture=a,branch=branch,file=name,first_sha256=sha256(source/name),second_sha256=sha256(alternative/name)))
    gate=dict(passed=True,fingerprint=frozen['fingerprint'],cache_files_verified=len(protocol['cache_file_sha256']),
              policies_share_first_round_models_optimizers_and_targets=True,checkpoint_comparisons=pairs,test_scores_accessed=False)
    write_json(args.output/'preparation.json',gate);return gate


@torch.inference_mode()
def static_evaluation(model, batches, device):
    model.eval();ph=np.zeros((2,BINS),np.int64);nh=ph.copy();loss_sum=0.;pixels=0
    for x,y,valid in batches:
        logits=model(x.to(device));truth=y.to(device);mask=valid.to(device)
        losses=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction='none')
        loss_sum+=float(losses[mask].sum(dtype=torch.float64));pixels+=int(mask.sum())
        a,b=histograms(logits.sigmoid().cpu().numpy(),y.numpy().astype(bool),valid.numpy());ph+=a;nh+=b
    if not pixels: raise ValueError('No valid supervised pixels.')
    return dict(pixel_ap=average_precision(ph.sum(0),nh.sum(0)),bce=loss_sum/pixels,
                positive_pixels=int(ph.sum()),negative_pixels=int(nh.sum())),ph,nh


def import_checkpoint(file, architecture, old_fingerprint, fingerprint):
    state=torch.load(file,map_location='cpu',weights_only=False)
    if state['fingerprint']!=old_fingerprint or state['architecture']!=architecture or state['round']!=1:
        raise ValueError('Historical checkpoint identity differs.')
    state=copy.deepcopy(state)
    state.update(fingerprint=fingerprint, imported_from=dict(checkpoint_sha256=sha256(file), historical_fingerprint=old_fingerprint,
                 reason='Exact state import; no optimizer/model tensor is changed.'))
    return state


def continue_stage(args, architecture, branch, frozen, protocol, manifest, *, matched_epochs=None):
    device=torch.device('cuda');folder=args.output/architecture/branch;weights=args.checkpoints/architecture/branch
    folder.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    result_file=folder/'result.json'
    if result_file.exists():
        result=json.loads(result_file.read_text())
        if result['fingerprint']!=frozen['fingerprint']:raise ValueError('Stage recipe differs.')
        if sha256(weights/'best.pt')!=result['checkpoint_sha256']:raise ValueError('Completed stage checkpoint changed.')
        return result
    human=HumanDataset(args.data,protocol,'train');validation=HumanDataset(args.data,protocol,'val')
    if len(human)!=79 or len(validation)!=20:raise ValueError('Require the frozen 79/20 training/validation inputs.')
    pseudo=PseudoDataset(args.data,protocol,manifest)
    train_batches=make_loader(human,SEED,args.workers,True);val_batches=make_loader(validation,SEED+1,args.workers)
    static_train=make_loader(human,SEED+17,args.workers)
    pseudo_batches=make_loader(pseudo,SEED+2,args.workers,True) if branch=='ssl' else None
    model=build_model(architecture,device);optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    old_reports,old_weights=historical_paths(args,architecture,branch)
    if not (weights/'last.pt').exists():
        last=import_checkpoint(old_weights/'last.pt',architecture,frozen['historical_fingerprint'],frozen['fingerprint'])
        best=import_checkpoint(old_weights/'best.pt',architecture,frozen['historical_fingerprint'],frozen['fingerprint'])
        model.load_state_dict(best['model'],strict=True);best_metrics,ph,nh=static_evaluation(model,val_batches,device)
        old_hist=np.load(old_reports/'validation_histograms.npz')
        if not np.array_equal(ph,old_hist['positive']) or not np.array_equal(nh,old_hist['negative']):
            raise ValueError('Historical validation histograms fail exact reproduction under this runtime.')
        best_train,_,_=static_evaluation(model,static_train,device)
        model.load_state_dict(last['model'],strict=True);last_val,_,_=static_evaluation(model,val_batches,device)
        if abs(last_val['pixel_ap']-last['validation_ap'])>1e-12:raise ValueError('Historical last checkpoint AP differs.')
        last_train,_,_=static_evaluation(model,static_train,device)
        write_json(folder/'prefix_reproduction.json',dict(passed=True,historical_best_validation=best_metrics,historical_best_training=best_train,
                   historical_last_validation=last_val,historical_last_training=last_train,first_ten_history_preserved=True,
                   old_best_sha256=sha256(old_weights/'best.pt'),old_last_sha256=sha256(old_weights/'last.pt')))
        atomic_checkpoint(weights/'best.pt',best);atomic_checkpoint(weights/'last.pt',last)
    state=torch.load(weights/'last.pt',map_location='cpu',weights_only=False)
    if state['fingerprint']!=frozen['fingerprint']:raise ValueError('Resumed state fingerprint differs.')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
    history=state['history'];best=state['best'];best_epoch=state['best_epoch'];anchor=state['anchor'];anchor_epoch=state['anchor_epoch'];updates=state['updates']
    if history[:10]!=torch.load(old_weights/'last.pt',map_location='cpu',weights_only=False)['history']:
        raise ValueError('The historical first-ten trajectory changed.')
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    if updates!=100*len(history):raise ValueError('Optimizer-update prefix differs.')
    limit=matched_epochs if branch=='control' else RULE['extended_cap']
    if branch=='control' and (matched_epochs is None or matched_epochs<20):raise ValueError('Control requires a frozen SSL budget.')
    for epoch in range(len(history)+1,limit+1):
        if branch=='ssl' and plateau(len(history),anchor_epoch):break
        began=time.perf_counter();order_seed=SEED+10000+epoch;set_order(train_batches,order_seed)
        if pseudo_batches is not None:set_order(pseudo_batches,order_seed+1000000)
        human_iter=cycle(train_batches);pseudo_iter=cycle(pseudo_batches) if pseudo_batches is not None else None
        model.train();human_sum=0.;pseudo_sum=0.
        for _ in range(100):
            x,y,valid=(v.to(device) for v in next(human_iter));optimizer.zero_grad(set_to_none=True)
            human_loss=loss_on_valid(model(x),y,valid);loss=human_loss
            if pseudo_iter is not None:
                px,py,pv=(v.to(device) for v in next(pseudo_iter));pseudo_loss=loss_on_valid(model(px),py,pv,balanced=True)
                loss=loss+.25*pseudo_loss;pseudo_sum+=float(pseudo_loss.detach())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss.')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient.')
            optimizer.step();updates+=1;human_sum+=float(human_loss.detach())
        train,_,_=static_evaluation(model,static_train,device);val,ph,nh=static_evaluation(model,val_batches,device);ap=val['pixel_ap']
        row=dict(epoch=epoch,human_loss=human_sum/100,pseudo_loss=pseudo_sum/100,validation_ap=ap,optimizer_updates=updates,
                 train_ap=train['pixel_ap'],train_bce=train['bce'],validation_bce=val['bce'],seconds=time.perf_counter()-began)
        history.append(row)
        common=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),architecture=architecture,branch=branch,round=1,epoch=epoch,
                    validation_ap=ap,fingerprint=frozen['fingerprint'],parent_sha256=state['parent_sha256'],updates=updates,
                    historical_prefix_last_sha256=sha256(old_weights/'last.pt'))
        if ap>best:best=ap;best_epoch=epoch;atomic_checkpoint(weights/'best.pt',common)
        if ap>anchor+RULE['significant_ap_delta']:anchor=ap;anchor_epoch=epoch
        atomic_checkpoint(weights/'last.pt',dict(**common,history=history,best=best,best_epoch=best_epoch,anchor=anchor,anchor_epoch=anchor_epoch,
                          torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        write_json(folder/'status.json',dict(state='training',epoch=epoch,best_epoch=best_epoch,best_validation_ap=best,
                   cap=RULE['initial_cap'] if epoch<RULE['initial_cap'] else RULE['extended_cap'],static_train=train,static_validation=val))
        print(json.dumps(dict(architecture=architecture,branch=branch,**row)),flush=True)
        if branch=='ssl' and plateau(epoch,anchor_epoch):break
    selected=torch.load(weights/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model'],strict=True)
    train,_,_=static_evaluation(model,static_train,device);val,ph,nh=static_evaluation(model,val_batches,device)
    if abs(val['pixel_ap']-best)>1e-12:raise ValueError('Selected best checkpoint failed AP reproduction.')
    settings=dict(precision=.9,fallback_precision=.8,min_support=128,negative_fnr=.05);cuts=calibration(ph,nh,**settings)
    np.savez_compressed(folder/'validation_histograms.npz',positive=ph,negative=nh)
    reason=stopping_state(len(history),anchor_epoch) if branch=='ssl' else 'matched_ssl_budget'
    result=dict(passed=True,fingerprint=frozen['fingerprint'],architecture=architecture,branch=branch,epochs=len(history),best_epoch=best_epoch,
                checkpoint_sha256=sha256(weights/'best.pt'),optimizer_updates=updates,steps_per_epoch=100,train=train,validation=val,
                calibration=cuts,stopping_reason=reason,converged_under_predeclared_plateau=reason=='validation_plateau' if branch=='ssl' else None,
                historical_first10_preserved=True,source_best_epoch=json.load(open(old_reports/'result.json'))['best_epoch'],
                cap_extended_to_100=len(history)>50,control_budget_matches_ssl=branch=='control')
    write_json(result_file,result);write_json(folder/'status.json',dict(state='complete',**result))
    return result


def train_architecture(args):
    setup()
    if not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA H200':raise RuntimeError('Require the historical H200 numerical runtime.')
    frozen,protocol,manifest,_=recipe(args)
    gate=json.loads((args.output/'preparation.json').read_text())
    if not gate['passed'] or gate['fingerprint']!=frozen['fingerprint']:raise ValueError('Required preparation gate differs.')
    if torch.__version__!='2.6.0+cu126' or torch.version.cuda!='12.6' or torch.backends.cudnn.version()!=90501 or torch.backends.cuda.matmul.allow_tf32 or not torch.backends.cudnn.allow_tf32:
        raise RuntimeError('Historical CUDA/cuDNN/TF32 runtime differs.')
    write_json(args.output/('runtime_'+args.architecture+'.json'),dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),tf32_cudnn=torch.backends.cudnn.allow_tf32,tf32_matmul=torch.backends.cuda.matmul.allow_tf32))
    ssl=continue_stage(args,args.architecture,'ssl',frozen,protocol,manifest)
    control=continue_stage(args,args.architecture,'control',frozen,protocol,manifest,matched_epochs=ssl['epochs'])
    if ssl['optimizer_updates']!=control['optimizer_updates']:raise ValueError('Control update budget differs.')
    return dict(ssl=ssl,control=control)


def freeze(args):
    frozen,protocol,_,_=recipe(args);records=[]
    for name,digest in protocol['cache_file_sha256'].items():
        if sha256(args.data/name)!=digest:raise ValueError('Frozen cached data changed after training.')
    for a in ARCHITECTURES:
        for branch in ('ssl','control'):
            record=json.loads((args.output/a/branch/'result.json').read_text())
            if record['fingerprint']!=frozen['fingerprint']:raise ValueError('Stage recipe changed.')
            if branch=='ssl' and record['stopping_reason']=='budget_capped_not_converged':raise ValueError('Capped, nonconverged pilot requires review before test access.')
            records.append(record)
    for a in ARCHITECTURES:
        ssl=next(r for r in records if r['architecture']==a and r['branch']=='ssl')
        control=next(r for r in records if r['architecture']==a and r['branch']=='control')
        if ssl['epochs']!=control['epochs'] or ssl['optimizer_updates']!=control['optimizer_updates'] or ssl['optimizer_updates']!=100*ssl['epochs']:
            raise ValueError('Matched control optimizer-update budget differs.')
    selection=dict(passed=True,fingerprint=frozen['fingerprint'],records=records,test_used_for_selection=False,
                   full_outer_study_status='Awaiting validation-only pilot review and expanded candidate-pool audit.')
    write_json(args.output/'selection_frozen.json',selection);return selection


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','train','freeze'])
    for name in ['data','historical-reports','historical-checkpoints','output','checkpoints']:
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ['comparison-data','comparison-reports','comparison-checkpoints']:
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--architecture',choices=ARCHITECTURES);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.action=='prepare':result=prepare(args)
    elif args.action=='freeze':result=freeze(args)
    else:
        if args.architecture is None:parser.error('train requires --architecture')
        result=train_architecture(args)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
