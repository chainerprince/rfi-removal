"""Controlled depth sweep with the frozen robust/axial/antenna-context recipe.

Only convolution depth changes. Feed B, width 16, native resolution and all
training/selection rules match the completed eight-layer contextual model.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from . import paths, depth_ablation as frozen, injection_depth as original
from .real_scaling import sha256, write_json

ANCHOR_SHA = '67871ef79c446ec970521b56ce0dd6b5df771163d1b31fb5a07110b21be39f82'
DEPTHS = (2, 4, 8)


def model(depth):
    if depth not in DEPTHS:
        raise ValueError('Depth must be 2, 4 or 8')
    result = frozen.ContextCNN()
    if depth != 8:
        layers = []
        for i in range(depth):
            layers.extend([nn.Conv2d(2 if i == 0 else 16, 16, 3, padding=1), nn.ReLU()])
        result.features = nn.Sequential(*layers)
    return result


def folders():
    return paths.CHECKPOINT_DIR/'context_depth_v1', paths.RESULTS_DIR/'context_depth_v1'


def anchor():
    private = paths.CHECKPOINT_DIR/'injection_depth_ablation_v1/robust_context/best.pt'
    public = paths.RESULTS_DIR/'injection_depth_ablation_v1/robust_context/metrics.json'
    if sha256(private) != ANCHOR_SHA:
        raise ValueError('Frozen eight-layer checkpoint identity differs')
    result = json.loads(public.read_text())
    state = torch.load(private, map_location='cpu', weights_only=False)
    cfg = state['config']
    required = dict(seed=163, robust_normalization=True, axial_pooling=True,
                    retained_antenna_mean=True, antenna_counts=[10], feed='B',
                    train_images=2000, validation_images=200, epochs=100,
                    min_epochs=20, patience=10, min_delta=.001, learning_rate=3e-4,
                    loss='Unweighted valid-pixel BCE', test_used=False)
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f'Anchor recipe mismatch: {key}')
    if result['checkpoint_sha256'] != ANCHOR_SHA or result['config'] != cfg:
        raise ValueError('Anchor public metrics/configuration differs')
    if cfg['source_sha256'] != sha256(Path(frozen.__file__)):
        raise ValueError('Frozen contextual implementation changed')
    if state['validation'] != result['validation']:
        raise ValueError('Anchor validation metrics differ from checkpoint')
    return result


def prepare():
    anchor_metrics = anchor()
    frozen.prepare()  # Rechecks existing context arrays against native power.
    private, public = folders()
    private.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    manifest = paths.CHECKPOINT_DIR/'injection_depth_v1/resolved_manifest.csv'
    frame = pd.read_csv(manifest)
    train = frame[frame.split == 'train']; val = frame[frame.split == 'validation']
    if len(train) != 2000 or len(val) != 200 or set(frame.pol) != {0}:
        raise ValueError('Unexpected frozen B-feed dataset')
    if set(train.recording_id) & set(val.recording_id):
        raise ValueError('Training/validation recordings overlap')
    metadata = frozen.cache_root()/'parameters.json'
    meta = json.loads(metadata.read_text())
    if sorted(set(meta['retained_good_antennas'].values())) != [10]:
        raise ValueError('Require ten retained good antennas')
    if meta['dataset_catalog_sha256'] != anchor_metrics['config']['dataset_catalog_sha256']:
        raise ValueError('Anchor dataset differs')
    recipe = dict(source_sha256=sha256(Path(__file__)), frozen_source_sha256=sha256(Path(frozen.__file__)),
                  manifest_sha256=sha256(manifest), context_metadata_sha256=sha256(metadata),
                  dataset_catalog_sha256=sha256(paths.INJECTION_DATA_DIR/'dataset.csv'),
                  anchor_sha256=ANCHOR_SHA, depths=list(DEPTHS), seed=163,
                  selection='Maximum validation pixel AP; no test inference or selection',
                  epochs=100, min_epochs=20, patience=10, min_delta=.001,
                  learning_rate=3e-4, width=16, feed='B', train_images=2000, validation_images=200)
    output = public/'recipe.json'
    if output.exists() and json.loads(output.read_text()) != recipe:
        raise ValueError('Existing recipe differs; use a new experiment namespace')
    write_json(output, recipe)
    return recipe


def inputs():
    _, public = folders()
    recipe = json.loads((public/'recipe.json').read_text())
    manifest = paths.CHECKPOINT_DIR/'injection_depth_v1/resolved_manifest.csv'
    metadata = frozen.cache_root()/'parameters.json'
    expected = dict(source_sha256=sha256(Path(__file__)), frozen_source_sha256=sha256(Path(frozen.__file__)),
                    manifest_sha256=sha256(manifest), context_metadata_sha256=sha256(metadata),
                    dataset_catalog_sha256=sha256(paths.INJECTION_DATA_DIR/'dataset.csv'), anchor_sha256=ANCHOR_SHA)
    if any(recipe[k] != v for k, v in expected.items()):
        raise ValueError('Prepared source or input fingerprint changed')
    anchor()
    frame = pd.read_csv(manifest); meta = json.loads(metadata.read_text())
    datasets = {s: frozen.Images(frame[frame.split == s], meta, None, True, True)
                for s in ['train', 'validation']}
    return recipe, datasets


def setup():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    random.seed(163); np.random.seed(163); torch.manual_seed(163); torch.cuda.manual_seed_all(163)
    if not torch.cuda.is_available():
        raise RuntimeError('A GPU allocation is required')


def preflight():
    setup(); recipe, datasets = inputs()
    # Exact depth-eight state layout, forward and gradient parity to frozen code.
    torch.manual_seed(163); a = frozen.ContextCNN()
    torch.manual_seed(163); b = model(8)
    if any(not torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict()):
        raise ValueError('Eight-layer initialization differs')
    x = torch.randn(1, 2, 32, 48)
    a(x).sum().backward(); b(x).sum().backward()
    if not torch.equal(a(x), b(x)) or any(not torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters())):
        raise ValueError('Eight-layer forward/gradient parity failed')
    x, y, valid = datasets['train'][0]
    if x.shape != (2, 4096, 384) or y.shape != (1, 4096, 384) or not torch.isfinite(x).all():
        raise ValueError('Native input/target geometry differs')
    for depth in DEPTHS:
        m = model(depth).cuda()
        with torch.no_grad():
            z = m(x[None].cuda())
        if z.shape != (1, 1, 4096, 384) or not torch.isfinite(z).all():
            raise ValueError('Native-resolution output invalid')
        # Small deterministic optimization gate; no held-out labels used.
        patch = x[None, :, :64, :64].cuda()
        truth = y[None, :, :64, :64].cuda(); mask = valid[None, :, :64, :64].cuda()
        if not mask.any():
            raise ValueError('Preflight patch has no valid training pixels')
        opt = torch.optim.Adam(m.parameters(), lr=3e-4)
        before = float(original.masked_loss(m(patch), truth, mask).detach())
        for _ in range(5):
            opt.zero_grad(set_to_none=True); loss = original.masked_loss(m(patch), truth, mask)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in m.parameters()):
                raise ValueError('Nonfinite optimization')
            opt.step()
        if float(original.masked_loss(m(patch), truth, mask).detach()) >= before:
            raise ValueError('Optimization gate did not decrease loss')
        del m, opt; torch.cuda.empty_cache()
    write_json(folders()[1]/'preflight.json', dict(passed=True, recipe_sha256=sha256(folders()[1]/'recipe.json'),
               gpu=torch.cuda.get_device_name(), source_sha256=recipe['source_sha256'], native_shape=list(x.shape)))


def run(depth):
    if depth not in (2, 4):
        raise ValueError('Train only new depths 2/4; frozen depth8 is a checked anchor')
    setup(); recipe, datasets = inputs(); private, public = folders()
    gate = json.loads((public/'preflight.json').read_text())
    recipe_sha = sha256(public/'recipe.json')
    if not gate['passed'] or gate['recipe_sha256'] != recipe_sha or gate['gpu'] != torch.cuda.get_device_name():
        raise ValueError('Matching GPU preflight is required')
    private = private/f'depth_{depth}'; public = public/f'depth_{depth}'
    private.mkdir(parents=True, exist_ok=True); public.mkdir(parents=True, exist_ok=True)
    if (public/'metrics.json').exists():
        existing = json.loads((public/'metrics.json').read_text())
        if existing['recipe_sha256'] != recipe_sha or existing['checkpoint_sha256'] != sha256(private/'best.pt'):
            raise ValueError('Existing completion differs')
        return
    m = model(depth).cuda(); optimizer = torch.optim.Adam(m.parameters(), lr=3e-4)
    sampler = torch.Generator().manual_seed(163)
    loader = DataLoader(datasets['train'], batch_size=1, shuffle=True, generator=sampler, num_workers=0)
    config=dict(depth=depth, seed=163, robust_normalization=True, axial_pooling=True,
                retained_antenna_mean=True, antenna_counts=[10], feed='B',
                train_images=2000, validation_images=200, epochs=100, min_epochs=20,
                patience=10, min_delta=.001, learning_rate=3e-4,
                loss='Unweighted valid-pixel BCE', test_used=False,
                parameters=sum(p.numel() for p in m.parameters()), recipe_sha256=recipe_sha)
    history=[]; best=-float('inf'); anchor_ap=-float('inf'); stale=0; start=1
    if (private/'last.pt').exists():
        state=torch.load(private/'last.pt', map_location='cpu', weights_only=False)
        if state['recipe_sha256'] != recipe_sha or state['depth'] != depth:
            raise ValueError('Resume state differs')
        m.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for k, v in values.items():
                if isinstance(v, torch.Tensor): values[k]=v.cuda()
        history=state['history']; best=state['best']; anchor_ap=state['anchor_ap']; stale=state['stale']; start=state['epoch']+1
        sampler.set_state(state['sampler']); torch.set_rng_state(state['rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    if not (start > 20 and stale >= 10):
        for epoch in range(start, 101):
            m.train(); total=0.; pixels=0
            for x,y,v in loader:
                x,y,v=x.cuda(),y.cuda(),v.cuda(); optimizer.zero_grad(set_to_none=True)
                loss=original.masked_loss(m(x),y,v)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward(); optimizer.step(); n=int(v.sum()); total+=float(loss.detach())*n; pixels+=n
            val=frozen.evaluate(m,datasets['validation'],'cuda')
            if val['ap'] > best:
                best=val['ap']; torch.save(dict(model=m.state_dict(),epoch=epoch,validation=val,depth=depth,config=config,recipe_sha256=recipe_sha),private/'best.pt')
            if val['ap'] > anchor_ap+.001: anchor_ap=val['ap']; stale=0
            else: stale+=1
            history.append(dict(epoch=epoch,online_train_bce=total/pixels,**{'validation_'+k:v for k,v in val.items()}))
            pd.DataFrame(history).to_csv(public/'history.csv',index=False)
            state=dict(model=m.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best,anchor_ap=anchor_ap,stale=stale,
                       epoch=epoch,depth=depth,recipe_sha256=recipe_sha,sampler=sampler.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(state,private/'last.tmp'); os.replace(private/'last.tmp',private/'last.pt')
            print(depth,epoch,val,flush=True)
            if epoch>=20 and stale>=10: break
    state=torch.load(private/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(state['model'])
    write_json(public/'metrics.json',dict(depth=depth,parameters=sum(p.numel() for p in m.parameters()),best_epoch=state['epoch'],epochs_run=len(history),
               train=frozen.evaluate(m,datasets['train'],'cuda'),validation=frozen.evaluate(m,datasets['validation'],'cuda'),
               checkpoint_sha256=sha256(private/'best.pt'),recipe_sha256=recipe_sha,test_used=False,config=config))


def summarize():
    recipe, datasets = inputs(); private, public = folders(); rows=[]
    gate=json.loads((public/'preflight.json').read_text())
    if not gate['passed'] or gate['recipe_sha256'] != sha256(public/'recipe.json'):
        raise ValueError('Preflight gate differs')
    if len(datasets['train']) != 2000 or len(datasets['validation']) != 200:
        raise ValueError('Dataset population differs')
    for depth in (2,4):
        v=json.loads((public/f'depth_{depth}/metrics.json').read_text())
        if v['recipe_sha256'] != sha256(public/'recipe.json') or v['checkpoint_sha256'] != sha256(private/f'depth_{depth}/best.pt'):
            raise ValueError('Completed run identity differs')
        if v['test_used'] or v['config']['depth'] != depth or v['config']['train_images'] != 2000 or v['config']['validation_images'] != 200:
            raise ValueError('Completed metrics recipe differs')
        if any(not np.isfinite(v[split][metric]) for split in ['train','validation'] for metric in ['ap','bce','positive_bce','background_bce']):
            raise ValueError('Nonfinite completed metrics')
        rows.append(dict(depth=depth,parameters=v['parameters'],train_ap=v['train']['ap'],validation_ap=v['validation']['ap'],best_epoch=v['best_epoch'],reused_anchor=False))
    v=anchor();rows.append(dict(depth=8,parameters=v['config']['parameters'],train_ap=v['train']['ap'],validation_ap=v['validation']['ap'],best_epoch=v['best_epoch'],reused_anchor=True))
    frame=pd.DataFrame(rows);frame['ap_gap']=frame.train_ap-frame.validation_ap
    frame.to_csv(public/'comparison.csv',index=False)
    selected=frame.sort_values(['validation_ap','depth'],ascending=[False,True]).iloc[0]
    depth=int(selected.depth)
    checkpoint=(paths.CHECKPOINT_DIR/'injection_depth_ablation_v1/robust_context/best.pt' if depth==8
                else private/f'depth_{depth}/best.pt')
    selection=dict(selected_depth=depth,depth=depth,checkpoint_sha256=sha256(checkpoint),
                   validation_ap=float(selected.validation_ap),selection_metric='validation pixel AP',
                   tie_break='Shallower depth wins exact AP ties',test_used_for_selection=False,selected_on='synthetic_validation_only',
                   recipe_sha256=sha256(public/'recipe.json'))
    write_json(private/'selection.json',dict(selection,checkpoint=str(checkpoint)))
    write_json(public/'selection.json',selection)
    write_json(public/'complete.json',dict(passed=True,depths=list(DEPTHS),seed=163,test_used=False,
               selected_depth=depth,recipe_sha256=sha256(public/'recipe.json'),
               limitation='Single seed; depth also changes parameter count. The eight-layer anchor was evaluated on test previously; no new test-based selection.'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','preflight','run','summarize']);parser.add_argument('--depth',type=int,choices=DEPTHS)
    args=parser.parse_args()
    if args.action=='run': run(args.depth)
    else: globals()[args.action]()
