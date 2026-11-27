"""Audit, execute and verify the supplied depth grid without changing its learning protocol."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
import torch
from cs163_rfi import paths
from cs163_rfi import injection_depth as reference
from cs163_rfi.real_scaling import sha256,write_json,assert_source_isolation,average_precision

NAME='injection_depth_v1'
PUBLIC=paths.RESULTS_DIR/NAME
PRIVATE=paths.CHECKPOINT_DIR/NAME
SOURCE=Path(os.environ.get('RFI_DEPTH_NOTEBOOK',str(paths.REPO_ROOT/'executed_notebooks/RFI_injection_model-depth_experiment.ipynb')))

def settings():
    notebook=json.loads(SOURCE.read_text());tree=ast.parse(''.join(notebook['cells'][2]['source']));values={}
    wanted={'POL','ANTENNAS','SEEDS','ARMS','MAX_EPOCHS','MIN_EPOCHS','PATIENCE','MIN_AP_IMPROVEMENT','LR','TARGET_FPR','GENERATE_DATASET'}
    for node in tree.body:
        if not isinstance(node,ast.Assign):continue
        try:value=ast.literal_eval(node.value)
        except (ValueError,TypeError):continue
        target=node.targets[0]
        pairs=zip([t.id for t in target.elts],value) if isinstance(target,ast.Tuple) else [(target.id,value)] if isinstance(target,ast.Name) else []
        values.update({k:v for k,v in pairs if k in wanted})
    assert set(values)==wanted and not values['GENERATE_DATASET']
    return values


def freeze():
    assert paths.INJECTION_DATA_DIR is not None,'Set RFI_INJECTION_DATA_DIR to the approved saved dataset.'
    config=settings()
    payload=dict(version=1,settings=config,provided_notebook_sha256=sha256(SOURCE),
        implementation_sha256=sha256(Path(reference.__file__)),controller_sha256=sha256(Path(__file__)),
        dataset_catalog_sha256=sha256(paths.INJECTION_DATA_DIR/'dataset.csv'),
        protocol='Exact supplied training/loss/selection; installed-kit adapter only; test disabled')
    kit_root=Path(reference.configure_kit().__file__).resolve().parent
    payload['kit_sources_sha256']={str(p.relative_to(kit_root)):sha256(p) for p in sorted(kit_root.rglob('*.py'))}
    payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    file=PUBLIC/'recipe.json'
    if file.exists():assert json.loads(file.read_text())==payload,'Frozen source/configuration changed.'
    else:write_json(file,payload)
    return payload


def assert_frozen_inputs(inventory):
    for name,info in inventory.items():
        stat=(paths.INJECTION_DATA_DIR/name).stat()
        assert stat.st_size==info['bytes'] and stat.st_mtime_ns==info['mtime_ns'],'Saved input changed.'


def prepare():
    frozen=freeze();PRIVATE.mkdir(parents=True,exist_ok=True);PRIVATE.chmod(0o700)
    if (PRIVATE/'audit.json').exists():
        audit=json.loads((PRIVATE/'audit.json').read_text());assert audit['fingerprint']==frozen['fingerprint'];assert_frozen_inputs(audit['inventory']);return
    data=paths.INJECTION_DATA_DIR.resolve();cfg=frozen['settings'];frame=reference.native_index(data,cfg['POL'],cfg['ANTENNAS'])
    frame.to_csv(PRIVATE/'resolved_manifest.csv',index=False)
    sources={s:{'background':set(),'event':set(),'rfi_event':set()} for s in ['train','val','test']}
    inventory={};counts={s:dict(images=0,valid_pixels=0,positive_pixels=0) for s in ['train','validation']}
    for number,(folder,group) in enumerate(frame.groupby('recording_path',sort=False),1):
        folder=Path(folder);meta=json.loads((folder/'recording.json').read_text());split=group.native_split.iloc[0]
        sources[split]['background'].add(str(meta['background']['id']));sources[split]['event'].add(str(meta['background']['event']))
        for event in meta['events']:
            src=event.get('source',{})
            if isinstance(src,dict):
                for key in ['event','train_event']:
                    if key in src:sources[split]['rfi_event'].add(str(src[key]))
        for name in ['recording.json','power.npy','rfi_mask.npy','ignore_mask.npy']:
            file=folder/name;stat=file.stat();digest=sha256(file);after=file.stat()
            assert (stat.st_size,stat.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
            inventory[str(file.relative_to(data))]=dict(sha256=digest,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if split!='test':
            raw=np.load(folder/'power.npy',mmap_mode='r');channels=raw.shape[2]
            y=np.unpackbits(np.load(folder/'rfi_mask.npy',mmap_mode='r')[:,:,:,cfg['POL']],axis=2,count=channels).astype(bool)
            valid=~np.unpackbits(np.load(folder/'ignore_mask.npy',mmap_mode='r')[:,:,:,cfg['POL']],axis=2,count=channels).astype(bool)
            for row in group.itertuples():
                v=valid[:,row.antenna];truth=y[:,row.antenna];assert v.any()
                if row.family=='clean':assert not (truth&v).any()
                c=counts[row.split];c['images']+=1;c['valid_pixels']+=int(v.sum());c['positive_pixels']+=int((truth&v).sum())
            row=next(group.itertuples());p,truth,v=reference.read_arrays(row)
            assert np.array_equal(p,raw[:,row.antenna,:,cfg['POL']])
            assert np.array_equal(truth,y[:,row.antenna]) and np.array_equal(v,valid[:,row.antenna])
        if number%20==0:print(f'Audited {number} native recordings.',flush=True)
    assert_source_isolation(sources)
    norm=reference.fit_normalization(frame)
    assert counts['train']['positive_pixels']>0 and counts['validation']['positive_pixels']>0
    audit=dict(fingerprint=frozen['fingerprint'],normalization=norm,inventory=inventory,
        source_isolation={s:{k:sorted(v) for k,v in sets.items()} for s,sets in sources.items()},counts=counts)
    write_json(PRIVATE/'audit.json',audit)
    split=frame.groupby('split').agg(images=('sample_id','size'),recordings=('recording_id','nunique'),backgrounds=('background_id','nunique')).to_dict('index')
    write_json(PUBLIC/'data_audit.json',dict(passed=True,fingerprint=frozen['fingerprint'],splits=split,training_validation_counts=counts,
        normalization=norm,files_hashed=len(inventory),test_labels_used_for_selection=False,joint_background_template_event_isolation=True,
        dataset='Existing frozen jointly isolated injection dataset; no generation',pol=cfg['POL'],feed=('B','A')[cfg['POL']]))
    print('Native data audit passed.',flush=True)


def setup():
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)


def preflight():
    setup();assert torch.cuda.is_available();frozen=freeze();audit=json.loads((PRIVATE/'audit.json').read_text());assert_frozen_inputs(audit['inventory'])
    subprocess.run([os.sys.executable,str(paths.REPO_ROOT/'tests/test_injection_depth.py')],check=True)
    frame=pd.read_csv(PRIVATE/'resolved_manifest.csv');train=frame[frame.split=='train'];validation=frame[frame.split=='validation']
    def positive_row(frame):
        for row in frame[frame.family!='clean'].itertuples():
            _,y,v=reference.read_arrays(row)
            if (y&v).any():return row
        raise AssertionError('Preflight requires a valid positive example.')
    row=positive_row(train);val_row=positive_row(validation);norm=audit['normalization'];sample=reference.Images(train.iloc[:3],norm)
    began=time.perf_counter()
    for i in range(len(sample)):sample[i]
    load_seconds=(time.perf_counter()-began)/len(sample)
    positive=reference.Images(train[train.sample_id==row.sample_id],norm);x,y,v=(a[None].cuda() for a in positive[0]);checks=[]
    for arm in frozen['settings']['ARMS']:
        torch.manual_seed(163);model=reference.build_model(arm).cuda();optimizer=torch.optim.Adam(model.parameters(),lr=frozen['settings']['LR'])
        losses=[];torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True);z=model(x);assert z.shape==x.shape
            loss=reference.masked_loss(z,y,v);assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step();losses.append(float(loss.detach()))
        torch.cuda.synchronize();seconds=(time.perf_counter()-began)/20
        assert min(losses[-5:])<losses[0]
        with torch.no_grad():
            clone=reference.build_model(arm).cuda();clone.load_state_dict(model.state_dict());assert torch.equal(model(x),clone(x))
        checks.append(dict(arm=arm['name'],parameters=sum(p.numel() for p in model.parameters()),input_shape=list(x.shape),
            first_loss=losses[0],last_loss=losses[-1],native_train_seconds=seconds,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model,clone,optimizer;torch.cuda.empty_cache()
    # Exercise original run_grid checkpointing, AP/FPR and image exports on a private tiny subset.
    tiny=pd.concat([train[train.family=='clean'].iloc[:1],train[train.sample_id==row.sample_id],validation[validation.sample_id==val_row.sample_id]])
    manifest=PRIVATE/'preflight_manifest.csv';tiny.to_csv(manifest,index=False)
    original_index=reference.native_index
    try:
        reference.native_index=lambda *args,**kwargs:tiny
        output=PRIVATE/'native_integration'
        if output.exists() and not list(output.glob('*/metrics.json')):
            output.rename(PRIVATE/f'interrupted_preflight_{time.time_ns()}')
        if not output.exists():reference.run_grid(paths.INJECTION_DATA_DIR,output,[frozen['settings']['ARMS'][0]],[163],epochs=2,min_epochs=1,patience=10,pol=frozen['settings']['POL'])
        metrics=json.loads(next(output.glob('*/metrics.json')).read_text());assert metrics['epochs_run']==2 and np.isfinite(metrics['ap'])
    finally:reference.native_index=original_index
    write_json(PUBLIC/'preflight.json',dict(passed=True,fingerprint=frozen['fingerprint'],native_checks=checks,loader_seconds=load_seconds,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','matplotlib']},
        training_images=len(train),validation_images=len(validation),test_enabled=False))
    print('Full-resolution GPU and native integration preflight passed.',flush=True)


def run(seed):
    setup();frozen=freeze();cfg=frozen['settings'];gate=json.loads((PUBLIC/'preflight.json').read_text())
    assert gate['passed'] and gate['fingerprint']==frozen['fingerprint'] and torch.cuda.is_available()
    assert gate['gpu']==torch.cuda.get_device_name() and gate['torch']==torch.__version__ and gate['cudnn']==torch.backends.cudnn.version()
    assert seed in cfg['SEEDS'];audit=json.loads((PRIVATE/'audit.json').read_text());assert_frozen_inputs(audit['inventory'])
    output=PRIVATE/f'seed_{seed}'
    remaining=[a for a in cfg['ARMS'] if not (output/f"{a['name']}_seed{seed}"/'metrics.json').exists()]
    if remaining:
        # The supplied code cannot resume epochs. Keep complete trials and restart
        # only unfinished arms from scratch in a new directory, with the same seed.
        attempt=output if not output.exists() else PRIVATE/f'seed_{seed}_retry_{time.time_ns()}'
        summary=reference.run_grid(paths.INJECTION_DATA_DIR,attempt,remaining,[seed],epochs=cfg['MAX_EPOCHS'],min_epochs=cfg['MIN_EPOCHS'],
            patience=cfg['PATIENCE'],min_delta=cfg['MIN_AP_IMPROVEMENT'],lr=cfg['LR'],target_fpr=cfg['TARGET_FPR'],pol=cfg['POL'],antennas=cfg['ANTENNAS'])
        assert len(summary)==len(remaining)
        if attempt!=output:
            for arm in remaining:
                name=f"{arm['name']}_seed{seed}";target=output/name
                if target.exists():target.rename(output/f'interrupted_{name}_{time.time_ns()}')
                shutil.move(str(attempt/name),str(target))
    assert_frozen_inputs(audit['inventory'])
    verify_seed(seed)


def verify_seed(seed):
    frozen=freeze();cfg=frozen['settings'];root=PRIVATE/f'seed_{seed}';records=[]
    for arm in cfg['ARMS']:
        trial=root/f"{arm['name']}_seed{seed}";metrics=json.loads((trial/'metrics.json').read_text());history=pd.read_csv(trial/'history.csv')
        checkpoint=torch.load(trial/'best.pt',map_location='cpu',weights_only=False)
        audit=json.loads((PRIVATE/'audit.json').read_text())
        assert checkpoint['normalization']==audit['normalization']
        assert checkpoint['data_config']['manifest_sha256']==frozen['dataset_catalog_sha256']
        assert len(history)==metrics['epochs_run'] and int(history.loc[history.validation_ap.idxmax(),'epoch'])==checkpoint['epoch']==metrics['best_epoch']
        assert abs(history.validation_ap.max()-metrics['ap'])<1e-10
        assert np.isfinite(history[['train_bce','validation_ap']]).all().all()
        anchor=-float('inf');stale=0
        for index,row in enumerate(history.itertuples(),1):
            if row.validation_ap>anchor+cfg['MIN_AP_IMPROVEMENT']:anchor=row.validation_ap;stale=0
            else:stale+=1
            if index<len(history):assert not (index>=cfg['MIN_EPOCHS'] and stale>=cfg['PATIENCE'])
        plateau=len(history)>=cfg['MIN_EPOCHS'] and stale>=cfg['PATIENCE']
        assert bool(metrics['plateau_reached'])==plateau
        assert plateau or len(history)==cfg['MAX_EPOCHS']
        model=reference.build_model(arm);model.load_state_dict(checkpoint['model'],strict=True)
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        with np.load(trial/'validation/score_histograms.npz') as z:
            h=z['pooled'];ap=average_precision(h[0],h[1]);assert abs(ap-metrics['ap'])<1e-12
            cut=metrics['cut'];fpr=h[1,cut:].sum()/h[1].sum();assert fpr<=cfg['TARGET_FPR'] and abs(fpr-metrics['fpr'])<1e-12
            if cut>0:assert h[1,cut-1:].sum()/h[1].sum()>cfg['TARGET_FPR']
            expected=json.loads((PRIVATE/'audit.json').read_text())['counts']['validation']
            assert int(h.sum())==expected['valid_pixels'] and int(h[0].sum())==expected['positive_pixels']
        record=dict(**metrics,checkpoint_sha256=sha256(trial/'best.pt'),fingerprint=frozen['fingerprint'])
        destination=PUBLIC/f'seed_{seed}'/trial.name;destination.mkdir(parents=True,exist_ok=True)
        shutil.copy2(trial/'history.csv',destination/'history.csv');write_json(destination/'metrics.json',record)
        family=pd.read_csv(trial/'validation/by_family.csv');family.to_csv(destination/'by_family.csv',index=False)
        records.append(record)
    write_json(PUBLIC/f'verified_seed_{seed}.json',dict(passed=True,fingerprint=frozen['fingerprint'],records=records))
    print(f'Seed {seed}: checkpoint histories, independent AP, FPR and valid-pixel counts verified.',flush=True)


def summarize():
    frozen=freeze();records=[]
    audit=json.loads((PRIVATE/'audit.json').read_text());assert_frozen_inputs(audit['inventory'])
    for name,info in audit['inventory'].items():assert sha256(paths.INJECTION_DATA_DIR/name)==info['sha256'],'Frozen input checksum changed.'
    for seed in frozen['settings']['SEEDS']:
        file=PUBLIC/f'verified_seed_{seed}.json';r=json.loads(file.read_text());assert r['passed'] and r['fingerprint']==frozen['fingerprint'];records+=r['records']
    table=pd.DataFrame(records);assert len(table)==9 and not table[['arm','seed']].duplicated().any()
    table.to_csv(PUBLIC/'summary.csv',index=False)
    table.groupby('arm')[['ap','train_ap','recall','precision','fpr','parameters','epochs_run','seconds']].agg(['mean','std']).to_csv(PUBLIC/'depth_comparison.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for seed in frozen['settings']['SEEDS']:
        curve=table[table.seed==seed].copy();curve['depth']=curve.arm.str.extract(r'plain(\d+)').astype(int);curve=curve.sort_values('depth')
        for ax,metric in zip(axes,['ap','train_ap','recall']):ax.plot(curve.depth,curve[metric],'o-',label=f'Seed {seed}');ax.set(xlabel='3×3 convolution depth',ylabel=metric,xticks=[2,4,8]);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Supplied injection depth grid: feed B, width 16, three seeds; validation only')
    fig.savefig(PUBLIC/'depth_comparison.png',dpi=180)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for r in records:
        history=pd.read_csv(PUBLIC/f"seed_{r['seed']}"/f"{r['arm']}_seed{r['seed']}"/'history.csv')
        axes[0].plot(history.epoch,history.validation_ap,label=f"{r['arm']} / {r['seed']}")
        axes[1].plot(history.epoch,history.train_bce)
    axes[0].set(xlabel='Epoch',ylabel='Validation pixel AP');axes[0].legend(fontsize=6,ncol=2)
    axes[1].set(xlabel='Epoch',ylabel='Training valid-pixel BCE');fig.savefig(PUBLIC/'learning_curves.png',dpi=180)
    write_json(PUBLIC/'verification.json',dict(passed=True,fingerprint=frozen['fingerprint'],trials_verified=len(records),
        test_evaluated=False,all_plateau_reached=bool(table.plateau_reached.all()),source_array_inventory_sha256=sha256(PRIVATE/'audit.json')))
    print(table[['arm','seed','ap','recall','plateau_reached']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','preflight','run','verify','summarize']);parser.add_argument('--seed',type=int);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='preflight':preflight()
    elif args.command=='run':run(args.seed)
    elif args.command=='verify':verify_seed(args.seed)
    else:summarize()
