"""Validation-selected architecture grid on frozen, normalized AI-label caches.

The data adapter owns provenance, source isolation and label rasterization.
This controller never opens human evaluation records before selection freezes.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from .capacity_models import CapacitySegmentationModel
from .context_models import AxialContext, LogitAxialMix
from .real_scaling import BINS, average_precision, atomic_checkpoint, histograms, metrics, sha256, write_json

NATIVE_SHAPE = (4096, 384)


def candidates(plan):
    grid = plan['grid']
    return {f'{"unet" if skips else "cnn"}_b{base}_d{depth}':
            dict(use_skips=skips, base=base, convolutions_per_block=depth)
            for skips, base, depth in itertools.product(
                grid['use_skips'], grid['base'], grid['convolutions_per_block'])}


def setup(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def identity(protocol_file, plan_file):
    """Bind resumable checkpoints to the exact data, plan and executing source."""
    folder = Path(__file__).parent
    sources = {name: sha256(folder/name) for name in (
        'ai_label_training.py', 'capacity_models.py', 'context_models.py',
        'models.py', 'ai_label_data.py', 'real_scaling.py')}
    return dict(protocol_sha256=sha256(protocol_file), plan_sha256=sha256(plan_file),
                source_sha256=sources, runtime=dict(torch=torch.__version__, numpy=np.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()))


class CachedImages(Dataset):
    def __init__(self, protocol_file, split, *, allow_human=False, shape=NATIVE_SHAPE):
        if split == 'human_test' and not allow_human:
            raise ValueError('Human evaluation requires a frozen final selection.')
        if split not in ('train', 'validation', 'human_test'): raise ValueError('Unknown split.')
        self.root = Path(protocol_file).resolve().parent
        protocol = json.loads(Path(protocol_file).read_text())
        if not protocol.get('passed'): raise ValueError('Data preflight has not passed.')
        self.items = [r for r in protocol['records'] if r['split'] == split]
        self.shape = tuple(shape)
        if not self.items: raise ValueError(f'Empty {split} split.')
        all_rows = protocol['records']
        if len({r['key'] for r in all_rows}) != len(all_rows): raise ValueError('Duplicate cache keys.')
        train_groups = {r['group'] for r in all_rows if r['split'] == 'train'}
        val_groups = {r['group'] for r in all_rows if r['split'] == 'validation'}
        if train_groups & val_groups: raise ValueError('Train/validation source-group leakage.')
        for r in self.items:
            for key in ('input', 'mask'):
                if not (self.root/r[key]).resolve().is_relative_to(self.root):
                    raise ValueError('Cache paths must stay inside the frozen cache root.')
        self.verify()

    def verify(self):
        for row in self.items:
            for kind in ('input', 'mask'):
                if sha256(self.root/row[kind]) != row[kind+'_sha256']:
                    raise ValueError('Frozen cache checksum differs.')

    def __len__(self): return len(self.items)

    def __getitem__(self, index):
        row = self.items[index]
        x = np.load(self.root/row['input'], allow_pickle=False)
        with np.load(self.root/row['mask'], allow_pickle=False) as masks:
            expected = (2, self.shape[0], (self.shape[1]+7)//8)
            if any(masks[k].shape != expected or masks[k].dtype != np.uint8 for k in ('target', 'valid')):
                raise ValueError('Invalid packed mask geometry or dtype.')
            y = np.unpackbits(masks['target'], axis=-1, count=self.shape[1]).astype(bool)
            valid = np.unpackbits(masks['valid'], axis=-1, count=self.shape[1]).astype(bool)
        if x.shape != (4, *self.shape) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError('Invalid normalized feature cache.')
        if y.shape != valid.shape or y.shape != (2, *self.shape) or not valid.any():
            raise ValueError('Invalid local-feed targets or validity.')
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)), torch.from_numpy(valid)


def batches(dataset, *, workers=0, seed=163, shuffle=False):
    return DataLoader(dataset, batch_size=1, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def build(config, device):
    model = CapacitySegmentationModel(**config).to(device)
    if sum(isinstance(m, AxialContext) for m in model.modules()) != 3:
        raise ValueError('Every grid candidate must retain three axial context blocks.')
    if sum(isinstance(m, LogitAxialMix) for m in model.modules()) != 1:
        raise ValueError('Every candidate must retain axial logit mixing.')
    return model


def valid_loss(logits, target, valid):
    if logits.shape != target.shape or target.shape != valid.shape or not valid.any():
        raise ValueError('Invalid local output/target alignment.')
    values = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
    loss = values[valid].mean()
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite valid-pixel BCE.')
    return loss


@torch.inference_mode()
def evaluate(model, loader, device):
    """Comparable static train/validation BCE and pooled native-pixel AP."""
    model.eval(); ph = np.zeros((2, BINS), np.int64); nh = ph.copy()
    loss_sum = np.zeros(2, np.float64); counts = np.zeros(2, np.int64)
    predicted_positive = 0
    for x, y, valid in loader:
        x, y, valid = (v.to(device) for v in (x, y, valid))
        z = model(x)
        if z.shape != y.shape or not torch.isfinite(z).all(): raise ValueError('Invalid logits.')
        losses = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')
        for label in (0, 1):
            take = valid & (y == label)
            counts[label] += int(take.sum())
            loss_sum[label] += float(losses[take].sum())
        probability = z.sigmoid()
        predicted_positive += int(((probability >= .5) & valid).sum())
        a, b = histograms(probability.cpu().numpy(), y.cpu().numpy().astype(bool), valid.cpu().numpy())
        ph += a; nh += b
    if not counts.sum(): raise ValueError('No valid evaluation pixels.')
    report = dict(pixel_ap=average_precision(ph.sum(0), nh.sum(0)),
                  bce=float(loss_sum.sum()/counts.sum()),
                  negative_bce=float(loss_sum[0]/counts[0]) if counts[0] else None,
                  positive_bce=float(loss_sum[1]/counts[1]) if counts[1] else None,
                  positive_pixels=int(counts[1]), negative_pixels=int(counts[0]),
                  predicted_positive_fraction=float(predicted_positive/counts.sum()),
                  per_feed_pixel_ap=[average_precision(ph[p], nh[p]) for p in (0, 1)])
    return report, ph, nh


def calibrate_fpr(ph, nh, cap=.001):
    """Lowest binned cutoff satisfying AI-validation negative FPR <= cap."""
    if nh.sum() == 0: raise ValueError('Calibration requires validation negatives.')
    fp = np.r_[np.cumsum(nh[::-1])[::-1], 0]
    cut = int(np.flatnonzero(fp <= cap*nh.sum())[0])
    return dict(cut_bin=cut, probability=cut/(BINS-1), maximum_fpr=cap,
                validation=metrics(ph, nh, cut))


def checked_state(file, expected, config, device='cpu'):
    state = torch.load(file, map_location=device, weights_only=False)
    if state['identity'] != expected or state['config'] != config:
        raise ValueError('Checkpoint data, plan, source or configuration differs.')
    return state


def train_candidate(protocol_file, plan_file, run, checkpoints, candidate, *, phase='screen',
                    device='cuda', workers=2, shape=NATIVE_SHAPE):
    plan = json.loads(Path(plan_file).read_text()); configs = candidates(plan)
    if candidate not in configs or phase not in ('screen', 'final'): raise ValueError('Unknown candidate/phase.')
    run, checkpoints = Path(run), Path(checkpoints)
    run.mkdir(parents=True, exist_ok=True); checkpoints.mkdir(parents=True, exist_ok=True)
    bound = identity(protocol_file, plan_file); config = configs[candidate]
    if phase == 'final':
        selection = json.loads((run/'finalists.json').read_text())
        if selection['identity'] != bound or candidate not in selection['candidates']:
            raise ValueError('Final continuation must use frozen validation-selected finalists.')
    seed = int(plan['fixed']['seed']); setup(seed)
    model = build(config, device); optimizer = torch.optim.Adam(model.parameters(), lr=plan['fixed']['learning_rate'])
    datasets = {s: CachedImages(protocol_file, s, shape=shape) for s in ('train', 'validation')}
    static = {s: batches(ds, workers=workers, seed=seed) for s, ds in datasets.items()}
    folder, weights = run/candidate, checkpoints/candidate
    folder.mkdir(exist_ok=True); weights.mkdir(exist_ok=True)
    history = []; best = -1.; best_epoch = 0; anchor = -1.; anchor_epoch = 0; updates = 0; start = 1
    if (weights/'last.pt').exists():
        state = checked_state(weights/'last.pt', bound, config)
        model.load_state_dict(state['model'], strict=True); optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value): values[key] = value.to(device)
        history = state['history']; best = state['best']; best_epoch = state['best_epoch']
        anchor = state['anchor']; anchor_epoch = state['anchor_epoch']; updates = state['updates']; start = state['epoch']+1
        if phase == 'screen' and state['epoch'] > plan['screen']['epochs_per_candidate']:
            raise ValueError('Cannot rerun screening after finalist continuation.')
        torch.set_rng_state(state['torch_rng'])
        np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        if str(device).startswith('cuda'): torch.cuda.set_rng_state_all(state['cuda_rng'])
    stop = plan['finalists']; limit = plan['screen']['epochs_per_candidate'] if phase == 'screen' else stop['max_total_epochs']
    stopped = phase == 'final' and history and history[-1]['epoch'] >= stop['minimum_total_epochs'] and history[-1]['epoch']-anchor_epoch >= stop['patience']
    for epoch in ([] if stopped else range(start, limit+1)):
        began = time.perf_counter(); model.train(); total = 0.; pixels = 0
        training = batches(datasets['train'], workers=workers, seed=seed+epoch, shuffle=True)
        for x, y, valid in training:
            x, y, valid = (v.to(device) for v in (x, y, valid))
            optimizer.zero_grad(set_to_none=True); loss = valid_loss(model(x), y, valid); loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite gradient.')
            optimizer.step(); updates += 1; count = int(valid.sum()); total += float(loss.detach())*count; pixels += count
        train, _, _ = evaluate(model, static['train'], device)
        validation, _, _ = evaluate(model, static['validation'], device)
        ap = validation['pixel_ap']
        if ap is None or not np.isfinite(ap): raise ValueError('Validation AP requires positive pixels.')
        row = dict(epoch=epoch, online_train_bce=total/pixels, updates=updates,
                   **{'train_'+k: v for k, v in train.items() if k != 'per_feed_pixel_ap'},
                   **{'validation_'+k: v for k, v in validation.items() if k != 'per_feed_pixel_ap'},
                   seconds=time.perf_counter()-began)
        history.append(row)
        common = dict(identity=bound, config=config, candidate=candidate, model=model.state_dict(),
                      optimizer=optimizer.state_dict(), epoch=epoch, updates=updates, validation=validation)
        if ap > best:
            best = ap; best_epoch = epoch; atomic_checkpoint(weights/'best.pt', common)
        if ap > anchor+stop['significant_ap_delta']: anchor = ap; anchor_epoch = epoch
        atomic_checkpoint(weights/'last.pt', dict(**common, history=history, best=best, best_epoch=best_epoch,
                          anchor=anchor, anchor_epoch=anchor_epoch, torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                          numpy_rng=np.random.get_state(), python_rng=random.getstate()))
        with (folder/'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        write_json(folder/'status.json', dict(state='training', epoch=epoch, best_epoch=best_epoch, validation_ap=best))
        print(json.dumps(dict(candidate=candidate, phase=phase, **row)), flush=True)
        if phase == 'final' and epoch >= stop['minimum_total_epochs'] and epoch-anchor_epoch >= stop['patience']:
            stopped = True; break
    if not history: raise ValueError('Missing training history.')
    selected = checked_state(weights/'best.pt', bound, config); model.load_state_dict(selected['model'], strict=True)
    val, ph, nh = evaluate(model, static['validation'], device)
    if val['pixel_ap'] != best: raise ValueError('Selected checkpoint AP did not reproduce.')
    train, _, _ = evaluate(model, static['train'], device)
    for dataset in datasets.values(): dataset.verify()
    if identity(protocol_file, plan_file) != bound: raise ValueError('Experiment identity changed while training.')
    result = dict(identity=bound, candidate=candidate, config=config, phase=phase, best_epoch=best_epoch,
                  epochs=len(history), updates=updates, train=train, validation=val,
                  parameter_count=sum(p.numel() for p in model.parameters()), checkpoint_sha256=sha256(weights/'best.pt'),
                  stopping_reason='validation_plateau' if stopped else 'epoch_budget',
                  calibration=calibrate_fpr(ph.sum(0), nh.sum(0)))
    write_json(folder/f'{phase}_result.json', result)
    write_json(folder/'status.json', dict(state='complete', **result))
    return result


def freeze_selection(protocol_file, plan_file, run, checkpoints, *, phase='screen'):
    """Freeze finalists/winner from AI validation only; never load human data."""
    run, checkpoints = Path(run), Path(checkpoints)
    plan = json.loads(Path(plan_file).read_text()); bound = identity(protocol_file, plan_file)
    if phase == 'screen':
        names = list(candidates(plan)); target = run/'finalists.json'
    elif phase == 'final':
        prior = json.loads((run/'finalists.json').read_text())
        if prior['identity'] != bound: raise ValueError('Finalist selection differs from this experiment.')
        names = prior['candidates']; target = run/'selection_frozen.json'
    else: raise ValueError('Unknown selection phase.')
    rows = []
    for name in names:
        row = json.loads((run/name/f'{phase}_result.json').read_text())
        if row['identity'] != bound or row['phase'] != phase:
            raise ValueError('Candidate results differ from frozen data/plan.')
        if sha256(checkpoints/name/'best.pt') != row['checkpoint_sha256']:
            raise ValueError('Candidate checkpoint changed.')
        rows.append(row)
    rows.sort(key=lambda r: (-r['validation']['pixel_ap'], r['candidate']))
    if phase == 'screen': chosen = [r['candidate'] for r in rows[:plan['screen']['retain_candidates']]]
    else:
        best = rows[0]['validation']['pixel_ap']; tolerance = plan['finalists']['tie_absolute_ap_tolerance']
        tied = [r for r in rows if best-r['validation']['pixel_ap'] <= tolerance]
        if len(tied) > 1:
            # Timings are generated together by pilot() on one GPU and input.
            pilot_report = json.loads((run/'pilot.json').read_text())
            if pilot_report['identity'] != bound: raise ValueError('Timing pilot provenance differs.')
            latency = {r['candidate']: r['forward_median_ms'] for r in pilot_report['candidates']}
            tied.sort(key=lambda r: (latency[r['candidate']], -r['validation']['pixel_ap']))
        chosen = [tied[0]['candidate']]
    frozen = dict(identity=bound, phase=phase, candidates=chosen,
                  test_used_for_selection=False,
                  results=[dict(candidate=r['candidate'], validation_ap=r['validation']['pixel_ap'],
                                checkpoint_sha256=r['checkpoint_sha256'], best_epoch=r['best_epoch']) for r in rows])
    if target.exists() and json.loads(target.read_text()) != frozen:
        raise FileExistsError('Existing frozen selection differs; use a new experiment.')
    write_json(target, frozen)
    return frozen


def final_test(protocol_file, plan_file, run, checkpoints, *, device='cuda', workers=2, shape=NATIVE_SHAPE):
    """Evaluate the validation-selected winner once, with its frozen validation cutoff."""
    run, checkpoints = Path(run), Path(checkpoints)
    selected = json.loads((run/'selection_frozen.json').read_text())
    bound = identity(protocol_file, plan_file)
    if selected['identity'] != bound or selected['test_used_for_selection'] or len(selected['candidates']) != 1:
        raise ValueError('A single frozen validation-only winner is required.')
    name = selected['candidates'][0]; plan = json.loads(Path(plan_file).read_text())
    result = json.loads((run/name/'final_result.json').read_text())
    model_file = checkpoints/name/'best.pt'
    expected = next(r for r in selected['results'] if r['candidate'] == name)
    if sha256(model_file) != expected['checkpoint_sha256'] or result['identity'] != bound:
        raise ValueError('Selected checkpoint changed after selection.')
    output = run/'human_test_result.json'
    if output.exists():
        previous = json.loads(output.read_text())
        if previous['selection_sha256'] != sha256(run/'selection_frozen.json'):
            raise ValueError('Existing human evaluation uses another selection.')
        return previous
    setup(plan['fixed']['seed']); model = build(candidates(plan)[name], device)
    state = checked_state(model_file, bound, candidates(plan)[name]); model.load_state_dict(state['model'], strict=True)
    dataset = CachedImages(protocol_file, 'human_test', allow_human=True, shape=shape)
    report, ph, nh = evaluate(model, batches(dataset, workers=workers), device)
    frames = int(plan['evaluation']['external_human_frames'])
    if int(ph.sum()+nh.sum()) != frames*shape[0]*shape[1]:
        raise ValueError('Human evaluation pixel population differs from the frozen 132 frames.')
    dataset.verify()
    if identity(protocol_file, plan_file) != bound: raise ValueError('Experiment identity changed during evaluation.')
    cut = result['calibration']['cut_bin']
    answer = dict(identity=bound, candidate=name, checkpoint_sha256=sha256(model_file),
                  selection_sha256=sha256(run/'selection_frozen.json'), human_frames=frames,
                  pooled=report, per_feed=[metrics(ph[p], nh[p], cut) for p in (0, 1)],
                  frozen_cut_bin=cut, pooled_threshold_metrics=metrics(ph.sum(0), nh.sum(0), cut))
    np.savez_compressed(run/'human_histograms.npz', positive=ph, negative=nh)
    write_json(output, answer)
    return answer


def pilot(protocol_file, plan_file, run, *, device='cuda', shape=NATIVE_SHAPE, overfit_steps=0):
    """Native-resolution forward/backward and common-input forward timings for all eight."""
    plan = json.loads(Path(plan_file).read_text()); setup(plan['fixed']['seed'])
    dataset = CachedImages(protocol_file, 'train', shape=shape)
    positive_index = next((i for i, row in enumerate(dataset.items)
                           if np.asarray(row.get('positive_pixels', 0)).sum() > 0), 0)
    x, y, valid = (v[None].to(device) for v in dataset[positive_index]); rows = []
    if 'positive_pixels' in dataset.items[positive_index] and not bool((y.bool() & valid).any()):
        raise ValueError('Positive pilot metadata disagrees with the cached mask.')
    for name, config in candidates(plan).items():
        setup(plan['fixed']['seed']); model = build(config, device)
        if str(device).startswith('cuda'): torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter(); z = model(x); loss = valid_loss(z, y, valid); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Pilot has nonfinite gradients.')
        if str(device).startswith('cuda'): torch.cuda.synchronize()
        backward_seconds = time.perf_counter()-began
        first_loss = float(loss.detach())
        del loss, z  # Release the warmup graph before allocating further training activations.
        optimizer = torch.optim.Adam(model.parameters(), lr=plan['fixed']['learning_rate'])
        for _ in range(overfit_steps):
            optimizer.zero_grad(set_to_none=True); loss = valid_loss(model(x), y, valid); loss.backward(); optimizer.step()
        if overfit_steps: del loss
        with torch.inference_mode():
            last_loss = float(valid_loss(model(x), y, valid))
            model.eval()
            for _ in range(5): model(x)
            if str(device).startswith('cuda'): torch.cuda.synchronize()
            timings = []
            for _ in range(20):
                began = time.perf_counter(); model(x)
                if str(device).startswith('cuda'): torch.cuda.synchronize()
                timings.append((time.perf_counter()-began)*1000)
        if overfit_steps and not last_loss < first_loss:
            raise ValueError('Repeated-image loss failed to decrease in pilot.')
        rows.append(dict(candidate=name, parameters=sum(p.numel() for p in model.parameters()),
                         forward_backward_seconds=backward_seconds, forward_median_ms=float(np.median(timings)),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
                         first_loss=first_loss, last_loss=last_loss, overfit_steps=overfit_steps,
                         output_shape=[1, 2, *shape], finite_gradients=True,
                         pilot_key=dataset.items[positive_index]['key'],
                         positive_pixels=int((y.bool() & valid).sum())))
        del model, optimizer
        if str(device).startswith('cuda'): torch.cuda.empty_cache()
    report = dict(passed=True, identity=identity(protocol_file, plan_file), candidates=rows,
                  device=torch.cuda.get_device_name() if str(device).startswith('cuda') else str(device),
                  torch=torch.__version__, cuda=torch.version.cuda, shape=list(shape),
                  timing='Median synchronized host-wall forward time on the same input/GPU, 5 warmups, 20 repeats.')
    write_json(Path(run)/'pilot.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'select', 'test', 'pilot'))
    parser.add_argument('--protocol', type=Path, required=True); parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True); parser.add_argument('--checkpoints', type=Path)
    parser.add_argument('--candidate'); parser.add_argument('--phase', choices=('screen', 'final'), default='screen')
    parser.add_argument('--device', default='cuda'); parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--overfit-steps', type=int, default=0)
    args = parser.parse_args()
    if args.action != 'pilot' and args.checkpoints is None: parser.error('--checkpoints is required.')
    if args.action == 'train':
        if not args.candidate: parser.error('--candidate is required for training.')
        result = train_candidate(args.protocol, args.plan, args.run, args.checkpoints, args.candidate,
                                 phase=args.phase, device=args.device, workers=args.workers)
    elif args.action == 'select':
        result = freeze_selection(args.protocol, args.plan, args.run, args.checkpoints, phase=args.phase)
    elif args.action == 'test':
        result = final_test(args.protocol, args.plan, args.run, args.checkpoints, device=args.device, workers=args.workers)
    else:
        result = pilot(args.protocol, args.plan, args.run, device=args.device, overfit_steps=args.overfit_steps)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__': main()
