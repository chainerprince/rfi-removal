"""Larger axial CNN/U-Net: controlled best-teacher versus sequential-student learning."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from . import paths
from .real_scaling import BINS, SEED, average_precision, metrics, sha256, write_json
from .weak_data import HumanDataset, assert_isolation, pack_masks, prepare
from .weak_learning import PseudoDataset, consensus, evaluate, make_loader
from .capacity_training import load_model, train_stage

ARCHITECTURES=('cnn','unet')
DEFAULTS=dict(seed=SEED,base=16,convolutions_per_block=4,input_channels=4,output_channels=2,antenna_mean=96,
    axial_encoder_context=True,axial_logit_mixing=True,learning_rate=3e-4,
    baseline_epochs=100,round_epochs=10,max_rounds=3,add_per_round=100,
    pseudo_policy='intersection',pseudo_weight=.25,pseudo_precision=.9,pseudo_precision_fallback=.8,
    pseudo_min_positive_pixels=128,negative_false_negative_fraction=.05,
    patience_rounds=2,min_ap_improvement=.001,pretraining='none',human_loss='unweighted masked BCE',
    metric='pixel AP against filled human boxes (proxy)',selection='validation only')


def folders(name=None):
    name=name or os.environ['RFI_CAPACITY_RUN_NAME']
    assert name.replace('_','').isalnum()
    assert paths.WEAK_DATA_DIR is not None,'Set RFI_WEAK_DATA_DIR.'
    return paths.WEAK_DATA_DIR,paths.RESULTS_DIR/name,paths.CHECKPOINT_DIR/name


def recipe(data, output, reference, config=None):
    config=dict(DEFAULTS if config is None else config)
    config['teacher_policy']=os.environ['RFI_TEACHER_POLICY']
    assert config['teacher_policy'] in ['best_teacher','latest_student']
    files=['context_models.py','models.py','weak_data.py','weak_learning.py','pseudo_learning.py','real_scaling.py','capacity_models.py','capacity_training.py','capacity_pseudo.py']
    payload=dict(version=1,config=config,data_sha256=sha256(Path(data)/'protocol_private.json'),
        reference_sha256=sha256(reference),implementation_sha256={n:sha256(Path(__file__).with_name(n)) for n in files})
    # A registered metadata-only correction preserves the identity of already trained runs.
    file=Path(output)/'recipe.json'
    if file.exists():
        existing=json.loads(file.read_text())
        key='capacity_pseudo.py'
        before=existing['implementation_sha256'][key]
        after=payload['implementation_sha256'][key]
        if before!=after:
            patch=json.loads((Path(output)/'reporting_patch.json').read_text())
            assert patch['original_controller_sha256']==before and patch['corrected_controller_sha256']==after
            assert patch['frozen_recipe_fingerprint']==existing['fingerprint']
            assert patch['nonreporting_ast_identical'] and patch['evaluation_metadata_only_correction']
            payload['implementation_sha256'][key]=before
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    record=dict(**payload,fingerprint=fingerprint)
    file=Path(output)/'recipe.json'
    if file.exists():assert json.loads(file.read_text())==record,'Frozen experiment configuration or code changed.'
    else:write_json(file,record)
    return record


def stage(output, checkpoints, architecture, branch, round_index):
    relative=Path(architecture)/branch/f'round_{round_index:02d}'
    return Path(output)/relative,Path(checkpoints)/relative


def stage_result(output, record):
    path=Path(output)/record['relative']/'result.json'
    result=json.loads(path.read_text());assert result['checkpoint_sha256']==record['checkpoint_sha256']
    return result


def record_stage(output, checkpoints, architecture, branch, round_index):
    run,ckpt=stage(output,checkpoints,architecture,branch,round_index)
    result=json.loads((run/'result.json').read_text())
    assert sha256(ckpt/'best.pt')==result['checkpoint_sha256']
    return dict(architecture=architecture,branch=branch,round=round_index,
                relative=str(run.relative_to(output)),checkpoint_sha256=result['checkpoint_sha256'],
                validation_ap=result['validation_ap'])


def make_pseudo(data, output, checkpoints, protocol, teachers, round_index, frozen, device):
    config=frozen['config'];fingerprint=frozen['fingerprint']
    folder=Path(data)/'pseudo'/f'round_{round_index:02d}';folder.mkdir(parents=True,exist_ok=True)
    manifest_file=folder/'manifest.json'
    teacher_hashes={a:teachers[a]['checkpoint_sha256'] for a in ARCHITECTURES}
    if manifest_file.exists():
        existing=json.loads(manifest_file.read_text())
        assert existing['fingerprint']==fingerprint and existing['teachers']==teacher_hashes
        for v in existing['items']:assert sha256(Path(data)/v['pseudo_mask'])==v['pseudo_sha256']
        return existing
    models={};cuts={};input_reader=HumanDataset(data,protocol,'train')
    for a in ARCHITECTURES:
        models[a],_=load_model(Path(checkpoints)/teachers[a]['relative']/'best.pt',a,device,fingerprint)
        models[a].eval();cuts[a]=stage_result(output,teachers[a])['calibration']
    items=[];positive=np.zeros(2,np.int64);valid_count=positive.copy()
    selected=protocol['candidates'][:round_index*config['add_per_round']]
    with torch.no_grad():
        for i,item in enumerate(selected):
            assert item['split']=='train'
            x=input_reader.input(item)[None].to(device)
            first=models['cnn'](x).sigmoid().cpu().numpy()[0]
            second=models['unet'](x).sigmoid().cpu().numpy()[0]
            target,valid=consensus(first,second,cuts['cnn'],cuts['unet'],config['pseudo_policy'])
            path=folder/(item['key']+'.npz');pack_masks(path,target,valid)
            positive+=target.sum((1,2));valid_count+=valid.sum((1,2))
            items.append(dict(item,pseudo_mask=str(path.relative_to(data)),pseudo_sha256=sha256(path)))
            if (i+1)%50==0:print(f'Round {round_index}: pseudo-labelled {i+1}/{len(selected)} frozen candidates.',flush=True)
    enabled=int(positive.sum())>=config['pseudo_min_positive_pixels']
    manifest=dict(fingerprint=fingerprint,round=round_index,teachers=teacher_hashes,calibration=cuts,
        policy=config['pseudo_policy'],items=items,positive_pixels_per_feed=positive.tolist(),
        valid_pixels_per_feed=valid_count.tolist(),training_enabled=enabled,
        state='confident_positive_consensus' if enabled else 'insufficient_positive_consensus_human_only')
    write_json(manifest_file,manifest)
    write_json(Path(output)/f'pseudo_round_{round_index:02d}.json',
        {k:v for k,v in manifest.items() if k not in ['items','calibration']})
    return manifest


def setup_torch():
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)


def train(data, output, checkpoints, reference, workers=2):
    setup_torch();assert torch.cuda.is_available(),'Use a GPU allocation after the preflight.'
    device=torch.device('cuda');frozen=recipe(data,output,reference);fingerprint=frozen['fingerprint'];config=frozen['config']
    gate=json.loads((Path(output)/'preflight.json').read_text())
    assert gate['passed'] and gate['fingerprint']==fingerprint,'Required preflight has not passed.'
    assert gate['gpu']==torch.cuda.get_device_name() and gate['torch']==torch.__version__
    assert gate['cuda']==torch.version.cuda and gate['cudnn']==torch.backends.cudnn.version()
    protocol=json.loads((Path(data)/'protocol_private.json').read_text());assert_isolation(protocol)
    assert protocol['rounds']==config['max_rounds'] and protocol['add_per_round']==config['add_per_round']
    if (Path(output)/'selection_frozen.json').exists():
        return json.loads((Path(output)/'selection_frozen.json').read_text())
    human=HumanDataset(data,protocol,'train');validation=HumanDataset(data,protocol,'val')
    calibration_settings=dict(precision=config['pseudo_precision'],fallback_precision=config['pseudo_precision_fallback'],
        min_support=config['pseudo_min_positive_pixels'],negative_fnr=config['negative_false_negative_fraction'])
    teachers={};controls={};records=[];trajectory=[]
    for a in ARCHITECTURES:
        run,ckpt=stage(output,checkpoints,a,'baseline',0)
        train_stage(architecture=a,branch='baseline',round_index=0,run=run,checkpoint_dir=ckpt,
            fingerprint=fingerprint,human=human,validation=validation,device=device,
            epochs=config['baseline_epochs'],workers=workers,baseline=True,calibration_settings=calibration_settings)
        teachers[a]=record_stage(output,checkpoints,a,'baseline',0);controls[a]=dict(teachers[a]);records.append(dict(teachers[a]))
    anchor=float(np.mean([teachers[a]['validation_ap'] for a in ARCHITECTURES]));stale=0
    for round_index in range(1,config['max_rounds']+1):
        parent_teachers={a:dict(teachers[a]) for a in ARCHITECTURES}
        parent_controls={a:dict(controls[a]) for a in ARCHITECTURES}
        manifest=make_pseudo(data,output,checkpoints,protocol,teachers,round_index,frozen,device)
        pseudo=PseudoDataset(data,protocol,manifest)
        for a in ARCHITECTURES:
            for branch,parent in [('ssl',parent_teachers[a]),('control',parent_controls[a])]:
                run,ckpt=stage(output,checkpoints,a,branch,round_index)
                train_stage(architecture=a,branch=branch,round_index=round_index,run=run,checkpoint_dir=ckpt,
                    fingerprint=fingerprint,human=human,validation=validation,device=device,
                    epochs=config['round_epochs'],workers=workers,
                    parent=Path(checkpoints)/parent['relative']/'best.pt',pseudo=pseudo,
                    pseudo_enabled=branch=='ssl' and manifest['training_enabled'],pseudo_weight=config['pseudo_weight'],
                    calibration_settings=calibration_settings)
                current=record_stage(output,checkpoints,a,branch,round_index);records.append(current)
                target=teachers if branch=='ssl' else controls
                if config['teacher_policy']=='latest_student' or current['validation_ap']>target[a]['validation_ap']:target[a]=current
        pair_mean=float(np.mean([teachers[a]['validation_ap'] for a in ARCHITECTURES]))
        if pair_mean>anchor+config['min_ap_improvement']:anchor=pair_mean;stale=0
        else:stale+=1
        trajectory.append(dict(round=round_index,teacher_pair_validation_ap=pair_mean,
            consecutive_nonimproving_rounds=stale,pseudo_training_enabled=manifest['training_enabled']))
        write_json(Path(output)/'progress.json',dict(state='training',round=round_index,trajectory=trajectory))
        if stale>=config['patience_rounds']:break
    # This file is the firewall: all checkpoints, rounds and selections are fixed before test access.
    selection=dict(fingerprint=fingerprint,records=records,teachers=teachers,human_controls=controls,
        trajectory=trajectory,rounds_completed=len(trajectory),
        stop_reason='validation_plateau' if stale>=config['patience_rounds'] else 'predeclared_round_budget',
        test_used_for_selection=False,teacher_policy=config['teacher_policy'])
    write_json(Path(output)/'selection_frozen.json',selection)
    return selection


def final_evaluation(data,output,checkpoints,reference,workers=2):
    setup_torch();frozen=recipe(data,output,reference);fingerprint=frozen['fingerprint']
    selection=json.loads((Path(output)/'selection_frozen.json').read_text())
    assert selection['fingerprint']==fingerprint and selection['test_used_for_selection'] is False
    selection_hash=sha256(Path(output)/'selection_frozen.json')
    protocol=json.loads((Path(data)/'protocol_private.json').read_text());assert_isolation(protocol)
    test=HumanDataset(data,protocol,'test',allow_test=True);batches=make_loader(test,SEED+2,workers)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');rows=[]
    for record in selection['records']:
        run=Path(output)/record['relative'];checkpoint=Path(checkpoints)/record['relative']/'best.pt'
        assert sha256(checkpoint)==record['checkpoint_sha256']
        result=stage_result(output,record);file=run/'test_result.json'
        if file.exists():
            measured=json.loads(file.read_text())
            assert measured['fingerprint']==fingerprint and measured['checkpoint_sha256']==record['checkpoint_sha256']
            assert measured['selection_sha256']==selection_hash
        else:
            model,_=load_model(checkpoint,record['architecture'],device,fingerprint)
            ph,nh,groups=evaluate(model,batches,device,by_date=True)
            keys=sorted(groups)
            np.savez_compressed(run/'test_histograms.npz',positive=ph,negative=nh,
                date_positive=np.stack([groups[k][0] for k in keys]),date_negative=np.stack([groups[k][1] for k in keys]))
            cut=result['calibration']['evaluation_cut']
            measured=dict(fingerprint=fingerprint,checkpoint_sha256=record['checkpoint_sha256'],selection_sha256=selection_hash,
                target_type='human_filled_box_proxy',cut=cut,pooled=metrics(ph.sum(0),nh.sum(0),cut),
                per_feed=[metrics(ph[p],nh[p],cut) for p in range(2)],test_dates=len(keys))
            write_json(file,measured)
        rows.append(dict(architecture=record['architecture'],branch=record['branch'],round=record['round'],
            validation_ap=record['validation_ap'],best_epoch=result['best_epoch'],
            pixel_ap_box_proxy=measured['pooled']['ap'],precision=measured['pooled']['precision'],
            recall=measured['pooled']['recall'],f1=measured['pooled']['f1'],fpr=measured['pooled']['fpr'],
            pseudo_training_enabled=result['pseudo_enabled'],relative=record['relative']))
    pd.DataFrame(rows).to_csv(Path(output)/'test_comparison.csv',index=False)
    write_json(Path(output)/'evaluation_complete.json',dict(fingerprint=fingerprint,selection_sha256=selection_hash,passed=True,
        stage_count=len(rows),test_paired_inputs=len(test),test_labelled_feeds=sum(len(v['labels']) for v in test.items),
        test_used_for_selection=False,teacher_policy=frozen['config']['teacher_policy']))
    return rows


def bootstrap_gain(ssl_path,control_path,seed=SEED,repeats=500):
    """Paired bootstrap of observing dates, preserving within-date antenna correlations."""
    with np.load(ssl_path) as a,np.load(control_path) as b:
        ap=a['date_positive'].sum(1);an=a['date_negative'].sum(1)
        bp=b['date_positive'].sum(1);bn=b['date_negative'].sum(1)
    assert np.array_equal(ap.sum(1),bp.sum(1)) and np.array_equal(an.sum(1),bn.sum(1))
    rng=np.random.default_rng(seed);values=[]
    for _ in range(repeats):
        indices=rng.integers(len(ap),size=len(ap))
        left=average_precision(ap[indices].sum(0),an[indices].sum(0))
        right=average_precision(bp[indices].sum(0),bn[indices].sum(0))
        if left is not None and right is not None:values.append(left-right)
    return dict(valid_resamples=len(values),resamples=repeats,
        lower95=float(np.percentile(values,2.5)) if values else None,
        upper95=float(np.percentile(values,97.5)) if values else None)


def summarize(output):
    output=Path(output);selection=json.loads((output/'selection_frozen.json').read_text())
    table=pd.read_csv(output/'test_comparison.csv');gains=[]
    for a in ARCHITECTURES:
        ssl=selection['teachers'][a];control=selection['human_controls'][a]
        x=json.loads((output/ssl['relative']/'test_result.json').read_text())['pooled']['ap']
        y=json.loads((output/control['relative']/'test_result.json').read_text())['pooled']['ap']
        interval=bootstrap_gain(output/ssl['relative']/'test_histograms.npz',output/control['relative']/'test_histograms.npz')
        gains.append(dict(architecture=a,selected_ssl_round=ssl['round'],selected_control_round=control['round'],
            ssl_pixel_ap_box_proxy=x,control_pixel_ap_box_proxy=y,gain=x-y,**interval))
    pd.DataFrame(gains).to_csv(output/'selected_comparison.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for a,color in [('cnn','tab:blue'),('unet','tab:orange')]:
        base=table[(table.architecture==a)&(table.branch=='baseline')]
        for branch,style in [('ssl','o-'),('control','s--')]:
            curve=pd.concat([base,table[(table.architecture==a)&(table.branch==branch)]]).sort_values('round')
            axes[0].plot(curve['round'],curve.pixel_ap_box_proxy,style,color=color,label=f'{a.upper()} {branch}')
    axes[0].set(xlabel='Predeclared round',ylabel='Test pixel AP against human box masks (proxy)',ylim=(0,1))
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].bar([v['architecture'].upper() for v in gains],[v['gain'] for v in gains])
    axes[1].axhline(0,color='black',lw=.8);axes[1].set(ylabel='Selected SSL minus human-only test AP (proxy)')
    fig.suptitle('Fixed held-out dates; selection/stopping use validation only; one seed',fontsize=10)
    fig.savefig(output/'test_comparison.png',dpi=180)
    print(pd.DataFrame(gains).to_string(index=False),flush=True)
    return gains


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run','evaluate','summarize','all'])
    parser.add_argument('--name',default=os.environ.get('RFI_CAPACITY_RUN_NAME'));parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reference',type=Path,default=os.environ.get('RFI_MODEL_REFERENCE'))
    args=parser.parse_args();data,output,checkpoints=folders(args.name)
    if args.command=='prepare':
        assert paths.ANNOTATIONS_DIR is not None and paths.UNLABELLED_DIR is not None
        prepare(paths.ANNOTATIONS_DIR,paths.UNLABELLED_DIR,data,output)
        return
    assert args.reference is not None,'Set RFI_MODEL_REFERENCE.'
    if args.command in ['run','all']:train(data,output,checkpoints,args.reference,args.workers)
    if args.command in ['evaluate','all']:final_evaluation(data,output,checkpoints,args.reference,args.workers)
    if args.command in ['summarize','all']:summarize(output)


if __name__=='__main__':main()
