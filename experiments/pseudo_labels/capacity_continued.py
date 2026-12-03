"""Validation-selected multi-round continuation with matched human-only controls.

Each policy requires its own data view: shared frozen cache/protocol symlinks,
with an independent pseudo directory. This keeps teacher-specific targets separate.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from .capacity_convergence import RULE, ARCHITECTURES, plateau, stopping_state, setup, static_evaluation
from .capacity_training import build_model, load_model
from .capacity_pseudo import make_pseudo
from .real_scaling import SEED, atomic_checkpoint, sha256, write_json, average_precision
from .weak_data import HumanDataset, assert_isolation, pair_key, raw_view, local_power, antenna_mean
from .weak_learning import PseudoDataset, calibration, cycle, loss_on_valid, make_loader, set_order

OUTER = dict(max_rounds=8,minimum_rounds=4,patience_rounds=3,min_ap_improvement=.001)


def expanded_candidates(protocol, catalog):
    """Preserve the original seeded 300-pair prefix; reserve all human pairs/dates."""
    assignment={x['group']:x['split'] for x in protocol['human']};reserved=set(protocol['reserved_human_pairs']);pool=[]
    for row in sorted(catalog,key=lambda x:x['id']):
        group=row['utc'][:10]
        if assignment.get(group,'train')!='train':continue
        for antenna in range(96):
            key=pair_key(row['id'],antenna)
            if key not in reserved:pool.append(dict(key=key,block=row['id'],antenna=antenna,group=group,event=row['event'],split='train'))
    if len(pool)<800:raise ValueError('Insufficient isolated candidates.')
    selected=[pool[i] for i in np.random.default_rng(SEED+1).permutation(len(pool))[:800]]
    if [{k:x[k] for k in selected[0]} for x in protocol['candidates']]!=selected[:300]:raise ValueError('Historical candidate prefix changed.')
    held=[x for x in protocol['human'] if x['split']!='train']
    for key in ('group','event'):
        if {x[key] for x in selected}&{x[key] for x in held}:raise ValueError('Expanded candidates overlap held-out sources.')
    if len({x['key'] for x in selected})!=800:raise ValueError('Duplicate candidates.')
    return selected


def prepare(args):
    """Cache new pairs on scratch while preserving every historical input/statistic."""
    old=json.loads((args.data/'protocol_private.json').read_text())
    if sha256(args.data/'blocks.csv')!=old['raw_catalog_sha256']:raise ValueError('Raw catalog changed.')
    candidates=expanded_candidates(old,list(csv.DictReader((args.data/'blocks.csv').open())))
    target=args.expanded_data;target.mkdir(parents=True,exist_ok=True);target.chmod(0o700)
    for item,digest in old['cache_file_sha256'].items():
        if sha256(args.data/item)!=digest:raise ValueError('Original cache changed.')
        destination=target/item;destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():destination.symlink_to((args.data/item).resolve())
        if sha256(destination)!=digest:raise ValueError('Imported cache changed.')
    snapshot=target/'human_snapshot'
    if not snapshot.exists():snapshot.symlink_to((args.data/'human_snapshot').resolve(),target_is_directory=True)
    cache=dict(old['cache_file_sha256']);raw=dict(old['raw_file_sha256']);by_block={}
    for item in candidates:
        item['power']=str(Path('pairs')/item['key']/'power.npy')
        item['context']=str(Path('cache')/hashlib.sha256(item['block'].encode()).hexdigest()[:20]/'mean.npy')
        by_block.setdefault(item['block'],[]).append(item)
    for number,(block,items) in enumerate(sorted(by_block.items()),1):
        missing=[x for x in items if x['power'] not in cache]
        if not missing:continue
        source=args.raw_data/(block+'.raw.npy');before=source.stat();digest=sha256(source)
        if block in raw and raw[block]!=digest:raise ValueError('Historical raw source changed.')
        raw[block]=digest;view=raw_view(source);context=items[0]['context'];path=target/context
        if context not in cache:
            path.parent.mkdir(parents=True,exist_ok=True);np.save(path,antenna_mean(view),allow_pickle=False);cache[context]=sha256(path)
        for item in missing:
            path=target/item['power'];path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,local_power(view,item['antenna']),allow_pickle=False);cache[item['power']]=sha256(path)
        after=source.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Raw source changed during caching.')
        print(json.dumps(dict(cached_block=number,total_blocks=len(by_block))),flush=True)
    protocol=dict(old,rounds=8,candidates=candidates,cache_file_sha256=cache,raw_file_sha256=raw)
    assert_isolation(protocol)
    write_json(target/'protocol_private.json',protocol)
    return dict(passed=True,candidates=800,unchanged_first300=True,unchanged_human_splits_and_normalization=True,cache_files=len(cache))


def outer_stop(round_index,stale):
    return round_index>=OUTER['minimum_rounds'] and stale>=OUTER['patience_rounds']


def train_stage(args,frozen,protocol,architecture,branch,round_index,parent,pseudo,matched_epochs=None):
    device=torch.device('cuda');run=args.output/architecture/branch/f'round_{round_index:02d}';weights=args.checkpoints/architecture/branch/f'round_{round_index:02d}'
    run.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    result_file=run/'result.json';fingerprint=frozen['fingerprint']
    if result_file.exists():
        result=json.loads(result_file.read_text())
        if result['fingerprint']!=fingerprint or sha256(weights/'best.pt')!=result['checkpoint_sha256']:raise ValueError('Completed stage changed.')
        return result
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);np.random.seed(SEED)
    human=HumanDataset(args.expanded_data,protocol,'train');val=HumanDataset(args.expanded_data,protocol,'val')
    human_batches=make_loader(human,SEED,args.workers,True);val_batches=make_loader(val,SEED+1,args.workers)
    static_train=make_loader(human,SEED+17,args.workers)
    pseudo_batches=make_loader(pseudo,SEED+2,args.workers,True) if branch=='ssl' and args.pseudo_enabled else None
    steps=max(len(human),len(pseudo));model=build_model(architecture,device);optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    parent_hash=sha256(parent);state=torch.load(parent,map_location='cpu',weights_only=False)
    if state['fingerprint']!=fingerprint or state['architecture']!=architecture:raise ValueError('Parent identity differs.')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
    history=[];best=-1.;best_epoch=0;anchor=-1.;anchor_epoch=0;updates=0
    if (weights/'last.pt').exists():
        state=torch.load(weights/'last.pt',map_location='cpu',weights_only=False)
        if state['fingerprint']!=fingerprint or state['parent_sha256']!=parent_hash:raise ValueError('Resume identity differs.')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];best_epoch=state['best_epoch'];anchor=state['anchor'];anchor_epoch=state['anchor_epoch'];updates=state['updates']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    limit=matched_epochs if branch=='control' else RULE['extended_cap']
    if branch=='control' and (matched_epochs is None or matched_epochs<RULE['minimum_epochs']):raise ValueError('Control needs frozen SSL budget.')
    for epoch in range(len(history)+1,limit+1):
        if branch=='ssl' and plateau(len(history),anchor_epoch):break
        began=time.perf_counter();seed=SEED+round_index*10000+epoch;set_order(human_batches,seed)
        if pseudo_batches is not None:set_order(pseudo_batches,seed+1000000)
        hi=cycle(human_batches);pi=cycle(pseudo_batches) if pseudo_batches is not None else None;model.train();hl=pl=0.
        for _ in range(steps):
            x,y,valid=(v.to(device) for v in next(hi));optimizer.zero_grad(set_to_none=True)
            human_loss=loss_on_valid(model(x),y,valid);loss=human_loss
            if pi is not None:
                px,py,pv=(v.to(device) for v in next(pi));pseudo_loss=loss_on_valid(model(px),py,pv,balanced=True);loss=loss+.25*pseudo_loss;pl+=float(pseudo_loss.detach())
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss.')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient.')
            optimizer.step();updates+=1;hl+=float(human_loss.detach())
        train,_,_=static_evaluation(model,static_train,device);validation,ph,nh=static_evaluation(model,val_batches,device);ap=validation['pixel_ap']
        history.append(dict(epoch=epoch,human_loss=hl/steps,pseudo_loss=pl/steps,train_ap=train['pixel_ap'],train_bce=train['bce'],validation_ap=ap,validation_bce=validation['bce'],optimizer_updates=updates,seconds=time.perf_counter()-began))
        common=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),architecture=architecture,branch=branch,round=round_index,epoch=epoch,validation_ap=ap,fingerprint=fingerprint,parent_sha256=parent_hash,updates=updates)
        if ap>best:best=ap;best_epoch=epoch;atomic_checkpoint(weights/'best.pt',common)
        if ap>anchor+RULE['significant_ap_delta']:anchor=ap;anchor_epoch=epoch
        atomic_checkpoint(weights/'last.pt',dict(**common,history=history,best=best,best_epoch=best_epoch,anchor=anchor,anchor_epoch=anchor_epoch,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
        pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        print(json.dumps(dict(architecture=architecture,branch=branch,round=round_index,**history[-1])),flush=True)
    selected=torch.load(weights/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model'])
    train,_,_=static_evaluation(model,static_train,device);validation,ph,nh=static_evaluation(model,val_batches,device)
    if abs(validation['pixel_ap']-best)>1e-12:raise ValueError('Best checkpoint AP failed reproduction.')
    np.savez_compressed(run/'validation_histograms.npz',positive=ph,negative=nh)
    result=dict(fingerprint=fingerprint,architecture=architecture,branch=branch,round=round_index,epochs=len(history),best_epoch=best_epoch,validation_ap=best,train=train,validation=validation,steps_per_epoch=steps,optimizer_updates=updates,checkpoint_sha256=sha256(weights/'best.pt'),stopping_reason=stopping_state(len(history),anchor_epoch) if branch=='ssl' else 'matched_ssl_budget',calibration=calibration(ph,nh,precision=.9,fallback_precision=.8,min_support=128,negative_fnr=.05))
    write_json(result_file,result);return result



def check_pseudo_owner(data,fingerprint):
    for file in (Path(data)/'pseudo').glob('round_*/manifest.json'):
        if json.loads(file.read_text())['fingerprint']!=fingerprint:
            raise ValueError('Pseudo labels belong to another study/policy. Use separate data views with shared cache/protocol symlinks and independent pseudo directories.')

def freeze_recipe(args):
    pilot=json.loads((args.pilot/'selection_frozen.json').read_text())
    if not pilot['passed'] or pilot['test_used_for_selection']:raise ValueError('Require frozen validation-only pilot.')
    protocol=json.loads((args.expanded_data/'protocol_private.json').read_text());assert_isolation(protocol)
    old=json.loads((args.data/'protocol_private.json').read_text())
    if protocol['human']!=old['human'] or protocol['normalization']!=old['normalization']:raise ValueError('Human setup changed.')
    if len(protocol['candidates'])!=800 or protocol['rounds']!=8:raise ValueError('Require audited 800-pair protocol.')
    sources={p.name:sha256(p) for p in [Path(__file__),*[Path(__file__).with_name(n) for n in ('capacity_convergence.py','capacity_models.py','capacity_training.py','context_models.py','models.py','weak_data.py','weak_learning.py','capacity_pseudo.py','real_scaling.py')]]}
    payload=dict(version=1,config=dict(OUTER,teacher_policy=args.policy,add_per_round=100,pseudo_policy='intersection',pseudo_precision=.9,pseudo_precision_fallback=.8,pseudo_min_positive_pixels=128,negative_false_negative_fraction=.05),within_round=RULE,source_sha256=sources,pilot_selection_sha256=sha256(args.pilot/'selection_frozen.json'),data_sha256=sha256(args.expanded_data/'protocol_private.json'),historical_recipe_sha256=sha256(args.historical_reports/'recipe.json'),normalization='Unchanged historical fixed per-feed training-negative statistics',selection='Training and selection use validation only; held-out evaluation is separate.')
    payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    check_pseudo_owner(args.expanded_data,payload['fingerprint'])
    path=args.output/'recipe.json';args.output.mkdir(parents=True,exist_ok=True)
    if path.exists() and json.loads(path.read_text())!=payload:raise ValueError('Outer recipe changed.')
    if not path.exists():write_json(path,payload)
    return payload,protocol


def import_stage(args,frozen,architecture,branch,round_index):
    relative=Path(architecture)/branch/f'round_{round_index:02d}';run=args.output/relative;weights=args.checkpoints/relative
    if round_index==0:
        source_reports=args.historical_reports/relative;source_weights=args.historical_checkpoints/relative
        result=json.loads((source_reports/'result.json').read_text());expected=result['checkpoint_sha256']
    else:
        source_reports=args.pilot/architecture/branch;source_weights=args.pilot_checkpoints/architecture/branch
        result=json.loads((source_reports/'result.json').read_text());expected=result['checkpoint_sha256']
        result=dict(result,round=1,validation_ap=result['validation']['pixel_ap'])
    if sha256(source_weights/'best.pt')!=expected:raise ValueError('Imported checkpoint changed.')
    run.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    destination=weights/'best.pt'
    if not destination.exists():
        state=torch.load(source_weights/'best.pt',map_location='cpu',weights_only=False)
        expected_fingerprint=json.loads((args.historical_reports/'recipe.json').read_text())['fingerprint'] if round_index==0 else json.loads((args.pilot/'recipe.json').read_text())['fingerprint']
        if state['fingerprint']!=expected_fingerprint or state['architecture']!=architecture or state['branch']!=branch or state['round']!=round_index:raise ValueError('Imported model/optimizer branch identity differs.')
        state.update(fingerprint=frozen['fingerprint'],imported_from_sha256=expected)
        atomic_checkpoint(destination,state)
    imported=torch.load(destination,map_location='cpu',weights_only=False)
    if imported['fingerprint']!=frozen['fingerprint'] or imported.get('imported_from_sha256')!=expected:raise ValueError('Imported wrapper identity differs.')
    result=dict(result,fingerprint=frozen['fingerprint'],checkpoint_sha256=sha256(destination),imported_source_checkpoint_sha256=expected)
    write_json(run/'result.json',result)
    return dict(architecture=architecture,branch=branch,round=round_index,relative=str(relative),validation_ap=result['validation_ap'],checkpoint_sha256=result['checkpoint_sha256'])


def record_stage(args,architecture,branch,round_index):
    relative=Path(architecture)/branch/f'round_{round_index:02d}';result=json.loads((args.output/relative/'result.json').read_text())
    if sha256(args.checkpoints/relative/'best.pt')!=result['checkpoint_sha256']:raise ValueError('Stage checkpoint changed.')
    return dict(architecture=architecture,branch=branch,round=round_index,relative=str(relative),validation_ap=result['validation_ap'],checkpoint_sha256=result['checkpoint_sha256'])


def run(args):
    setup()
    if not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA H200' or torch.__version__!='2.6.0+cu126' or torch.version.cuda!='12.6' or torch.backends.cudnn.version()!=90501:raise RuntimeError('Require historical H200 runtime.')
    frozen,protocol=freeze_recipe(args)
    for name,digest in protocol['cache_file_sha256'].items():
        if sha256(args.expanded_data/name)!=digest:raise ValueError('Frozen expanded cache changed.')
    teachers={};controls={};records=[]
    for a in ARCHITECTURES:
        baseline=import_stage(args,frozen,a,'baseline',0);teachers[a]=baseline;controls[a]=baseline;records.append(baseline)
    anchor=np.mean([teachers[a]['validation_ap'] for a in ARCHITECTURES]);stale=0
    for a in ARCHITECTURES:
        for branch,target in [('ssl',teachers),('control',controls)]:
            current=import_stage(args,frozen,a,branch,1);records.append(current)
            if args.policy=='latest_student' or current['validation_ap']>target[a]['validation_ap']:target[a]=current
    score=float(np.mean([teachers[a]['validation_ap'] for a in ARCHITECTURES]))
    if score>anchor+OUTER['min_ap_improvement']:anchor=score
    else:stale=1
    trajectory=[dict(round=1,teacher_pair_validation_ap=score,consecutive_nonimproving_rounds=stale)]
    for round_index in range(2,OUTER['max_rounds']+1):
        manifest=make_pseudo(args.expanded_data,args.output,args.checkpoints,protocol,teachers,round_index,frozen,torch.device('cuda'))
        pseudo=PseudoDataset(args.expanded_data,protocol,manifest);args.pseudo_enabled=manifest['training_enabled']
        for a in ARCHITECTURES:
            parents=dict(ssl=copy.deepcopy(teachers[a]),control=copy.deepcopy(controls[a]))
            ssl=train_stage(args,frozen,protocol,a,'ssl',round_index,args.checkpoints/parents['ssl']['relative']/'best.pt',pseudo)
            if ssl['stopping_reason']=='budget_capped_not_converged':raise RuntimeError('Nonconverged 100-epoch cap requires review before further rounds/test.')
            control=train_stage(args,frozen,protocol,a,'control',round_index,args.checkpoints/parents['control']['relative']/'best.pt',pseudo,matched_epochs=ssl['epochs'])
            if ssl['optimizer_updates']!=control['optimizer_updates']:raise ValueError('Control update budget differs.')
            for branch,target in [('ssl',teachers),('control',controls)]:
                current=record_stage(args,a,branch,round_index);records.append(current)
                if args.policy=='latest_student' or current['validation_ap']>target[a]['validation_ap']:target[a]=current
        score=float(np.mean([teachers[a]['validation_ap'] for a in ARCHITECTURES]))
        if score>anchor+OUTER['min_ap_improvement']:anchor=score;stale=0
        else:stale+=1
        trajectory.append(dict(round=round_index,teacher_pair_validation_ap=score,consecutive_nonimproving_rounds=stale,pseudo_training_enabled=manifest['training_enabled']))
        write_json(args.output/'progress.json',dict(state='training',trajectory=trajectory))
        if outer_stop(round_index,stale):break
    for name,digest in protocol['cache_file_sha256'].items():
        if sha256(args.expanded_data/name)!=digest:raise ValueError('Cache changed during training.')
    selection=dict(passed=True,fingerprint=frozen['fingerprint'],records=records,teachers=teachers,human_controls=controls,trajectory=trajectory,rounds_completed=len(trajectory),stop_reason='validation_plateau' if outer_stop(round_index,stale) else 'predeclared_round_cap',test_used_for_selection=False,teacher_policy=args.policy)
    write_json(args.output/'selection_frozen.json',selection);return selection



def evaluate_frozen(args):
    """Open test scores only after both policy selections have been frozen."""
    if args.peer_output is None:raise ValueError('Both policy selections must freeze before test access.')
    selections=[];recipes=[]
    for root in (args.output,args.peer_output):
        selection=json.loads((root/'selection_frozen.json').read_text())
        if not selection['passed'] or selection['test_used_for_selection']:raise ValueError('Invalid selection firewall.')
        recipe=json.loads((root/'recipe.json').read_text())
        if selection['fingerprint']!=recipe['fingerprint']:raise ValueError('Peer selection recipe identity differs.')
        comparable=copy.deepcopy(recipe);comparable.pop('fingerprint');comparable['config'].pop('teacher_policy')
        selections.append(selection);recipes.append(comparable)
    if recipes[0]!=recipes[1]:raise ValueError('Unrelated policy recipes cannot share a test firewall.')
    if {s['teacher_policy'] for s in selections}!={'best_teacher','latest_student'}:raise ValueError('Require both distinct frozen policies.')
    for root,selection in zip((args.output,args.peer_output),selections):
        rounds=selection['rounds_completed']
        if not OUTER['minimum_rounds']<=rounds<=OUTER['max_rounds']:raise ValueError('Incomplete outer study cannot open test data.')
        if selection['stop_reason'] not in ('validation_plateau','predeclared_round_cap'):raise ValueError('Invalid outer stopping reason.')
        if selection['stop_reason']=='predeclared_round_cap' and rounds!=OUTER['max_rounds']:raise ValueError('Incomplete outer round cap.')
        trajectory=selection['trajectory']
        if [x['round'] for x in trajectory]!=list(range(1,rounds+1)):raise ValueError('Incomplete outer trajectory.')
        if selection['stop_reason']=='validation_plateau' and not outer_stop(rounds,trajectory[-1]['consecutive_nonimproving_rounds']):raise ValueError('Outer plateau rule not met.')
        keys=[(r['architecture'],r['branch'],r['round']) for r in selection['records']]
        if len(keys)!=len(set(keys)):raise ValueError('Duplicate frozen stage records.')
        expected={(a,'baseline',0) for a in ARCHITECTURES}|{(a,b,r) for a in ARCHITECTURES for b in ('ssl','control') for r in range(1,rounds+1)}
        if set(keys)!=expected:raise ValueError('Incomplete frozen stage inventory.')
        for record in selection['records']:
            stage=json.loads((root/record['relative']/'result.json').read_text())
            if stage['fingerprint']!=selection['fingerprint'] or stage['checkpoint_sha256']!=record['checkpoint_sha256']:raise ValueError('Frozen stage identity differs.')
        for a in ARCHITECTURES:
            for round_index in range(1,selection['rounds_completed']+1):
                stages=[]
                for branch in ('ssl','control'):
                    record=next((r for r in selection['records'] if (r['architecture'],r['branch'],r['round'])==(a,branch,round_index)),None)
                    if record is None:raise ValueError('Incomplete frozen stage pair.')
                    stage=json.loads((root/record['relative']/'result.json').read_text())
                    if stage['fingerprint']!=selection['fingerprint'] or stage['checkpoint_sha256']!=record['checkpoint_sha256']:raise ValueError('Frozen stage identity differs.')
                    if stage['optimizer_updates']!=100*round_index*stage['epochs']:raise ValueError('Invalid frozen stage update budget.')
                    stages.append(stage)
                if stages[0]['epochs']!=stages[1]['epochs'] or stages[0]['optimizer_updates']!=stages[1]['optimizer_updates']:raise ValueError('Unmatched frozen controls.')
    setup()
    if not torch.cuda.is_available() or torch.cuda.get_device_name()!='NVIDIA H200' or torch.__version__!='2.6.0+cu126' or torch.version.cuda!='12.6' or torch.backends.cudnn.version()!=90501:raise RuntimeError('Require historical H200 runtime.')
    frozen,protocol=freeze_recipe(args)
    if selections[0]['fingerprint']!=frozen['fingerprint']:raise ValueError('Selection recipe differs.')
    for name,digest in protocol['cache_file_sha256'].items():
        if sha256(args.expanded_data/name)!=digest:raise ValueError('Frozen test/training inputs changed.')
    dataset=HumanDataset(args.expanded_data,protocol,'test',allow_test=True)
    if len(dataset)!=33:raise ValueError('Require the unchanged 33-pair test split.')
    batches=make_loader(dataset,SEED+3,args.workers);device=torch.device('cuda');rows=[]
    for record in selections[0]['records']:
        file=args.checkpoints/record['relative']/'best.pt'
        if sha256(file)!=record['checkpoint_sha256']:raise ValueError('Frozen test checkpoint changed.')
        model,_=load_model(file,record['architecture'],device,frozen['fingerprint'])
        metrics,positive,negative=static_evaluation(model,batches,device)
        row=dict(record,test_pixel_ap=metrics['pixel_ap'],test_bce=metrics['bce'],test_feed_pixel_ap=[average_precision(positive[i],negative[i]) for i in range(2)])
        rows.append(row);np.savez_compressed(args.output/record['relative']/'test_histograms.npz',positive=positive,negative=negative)
    write_json(args.output/'test_results.json',dict(fingerprint=frozen['fingerprint'],selection_sha256=sha256(args.output/'selection_frozen.json'),peer_selection_sha256=sha256(args.peer_output/'selection_frozen.json'),test_pairs=33,test_used_for_selection=False,records=rows))
    return dict(passed=True,records=len(rows),test_pairs=33)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','evaluate'])
    for name in ['data','expanded-data','raw-data','pilot','pilot-checkpoints','historical-reports','historical-checkpoints','output','checkpoints']:
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--policy',choices=['best_teacher','latest_student'],required=True);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--peer-output',type=Path)
    args=parser.parse_args()
    result=prepare(args) if args.action=='prepare' else evaluate_frozen(args) if args.action=='evaluate' else run(args)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
