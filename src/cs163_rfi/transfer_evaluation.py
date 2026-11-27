"""Frozen single-feed inference across injection and human-box-labelled data.

No fitting or threshold selection occurs here. A B-trained detector may be
applied to A only as explicitly reported cross-polarization transfer.
"""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
from pathlib import Path

import numpy as np
import torch

from . import paths
from .depth_ablation import ContextCNN, robust_parameters
from .injection_depth import histogram
from .real_scaling import average_precision, sha256, write_json
from .weak_data import POWER, raw_view, unpack_masks

SCALE = 1.3489795003921634


def normalize(power):
    """Same label-free median/IQR rule as the frozen robust-context model."""
    a = np.asarray(power)
    if a.ndim != 2 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Expected finite, nonnegative time/frequency power.')
    if a.dtype == np.uint8:
        stats = robust_parameters(a)
    else:
        q = np.percentile(a, [25, 50, 75])
        stats = dict(mean=float(q[1]), std=max(float((q[2]-q[0])/SCALE), 1.))
    return ((a-stats['mean'])/stats['std']).astype(np.float32), stats


def context_antennas(n_antennas, target, count=10, seed=163, available=None):
    """Deterministic station subset including the target; selection ignores labels."""
    choices = np.arange(n_antennas) if available is None else np.asarray(available, int)
    if len(set(choices)) != len(choices) or not set(choices) <= set(range(n_antennas)):
        raise ValueError('Invalid available antenna indices.')
    if target not in choices or count < 1 or count > len(choices):
        raise ValueError('Target or context count unavailable.')
    others = choices[choices != target]
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(target), n_antennas]))
    return np.sort(np.concatenate([[target], rng.choice(others, count-1, replace=False)]))


def mean_power(power, target, pol, count=10, seed=163, available=None):
    """Native power axes are time, antenna, frequency, polarization (B=0/A=1)."""
    if power.ndim != 4 or power.shape[-1] != 2 or pol not in (0, 1):
        raise ValueError('Expected native two-feed power layout.')
    ants = context_antennas(power.shape[1], target, count, seed, available)
    return power[:,:,:,pol][:,ants,:].astype(np.float32).mean(axis=1), ants


def raw_context(file, target, pol, count=10, seed=163, available=None):
    """Chunked packed-voltage power average; avoid allocating the full 96-feed cube."""
    view=raw_view(file)
    ants=context_antennas(view.shape[1],target,count,seed,available)
    result=np.empty((2*len(view),view.shape[2]),np.float32)
    for start in range(0,len(view),128):
        stop=min(start+128,len(view))
        # Native axes: integration, antenna, channel, feed, two voltage samples.
        total=POWER[view[start:stop][:,:,:,pol,:][:,ants,:,:]].sum(axis=1,dtype=np.uint32)
        result[2*start:2*stop]=total.transpose(0,2,1).reshape(2*(stop-start),view.shape[2])/np.float32(count)
    return result,ants


def frozen_model(checkpoint, device='cpu', expected_sha256=None, factory=ContextCNN):
    """Load strictly; refuse checkpoints without frozen single-feed context provenance."""
    digest = sha256(checkpoint)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Checkpoint fingerprint mismatch.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    if not (config.get('robust_normalization') and config.get('axial_pooling')
            and config.get('retained_antenna_mean') and config.get('feed') == 'B'):
        raise ValueError('Expected a frozen robust single-feed B contextual checkpoint.')
    model = factory(); model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval(), dict(sha256=digest, training_feed='B', config=config,
                                       frozen_validation=state.get('validation'))


def protocol_snapshot(data, expected_sha256=None):
    file = Path(data)/'protocol_private.json'; digest = sha256(file)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Real protocol fingerprint mismatch.')
    protocol = json.loads(file.read_text())
    items = protocol['human']; keys = [v['key'] for v in items]
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated human input.')
    counts = {s: sum(v['split'] == s for v in items) for s in ('train','val','test')}
    feeds = {str(p): sum(any(f['pol'] == p for f in v['labels']) for v in items) for p in (0,1)}
    split_feeds = {s: {('B','A')[p]: sum(any(f['pol'] == p for f in v['labels'])
                   for v in items if v['split'] == s) for p in (0,1)}
                   for s in ('train','val','test')}
    snapshot = dict(protocol_sha256=digest, paired_inputs=len(items), historical_split_counts=counts,
                    labelled_feed_counts=feeds, historical_split_feed_counts=split_feeds,
                    annotation_sha256=protocol.get('annotation_sha256', {}),
                    warning='All-human external cohort is not the historical held-out test split.')
    return protocol, snapshot


def source_overlap(protocol, injection_metadata):
    """Audit shared real source blocks/events against injection TRAIN backgrounds/templates."""
    blocks, events = set(), set()
    for meta in injection_metadata:
        if meta['background']['split'] != 'train':
            continue
        bg = meta['background']; blocks.add(str(bg['id']))
        if bg.get('event') is not None: events.add(str(bg['event']))
        for event in meta.get('events', []):
            src = event.get('source', {})
            if isinstance(src, dict):
                for name in ('event', 'train_event'):
                    if src.get(name) is not None: events.add(str(src[name]))
    rows = [dict(key=v['key'], historical_split=v['split'],
                 block_overlap=str(v['block']) in blocks, event_overlap=str(v['event']) in events)
            for v in protocol['human']]
    return dict(training_background_blocks=len(blocks), training_source_events=len(events), items=rows,
                block_overlapping_inputs=sum(v['block_overlap'] for v in rows),
                event_overlapping_inputs=sum(v['event_overlap'] for v in rows),
                overlapping_inputs=sum(v['block_overlap'] or v['event_overlap'] for v in rows),
                limitation='Identity matching only; absent event metadata cannot establish source isolation.')


@torch.no_grad()
def score_image(model, local, context, truth, valid, device='cpu'):
    x = np.stack([normalize(local)[0], normalize(context)[0]])
    truth, valid = np.asarray(truth, bool), np.asarray(valid, bool)
    if truth.shape != local.shape or valid.shape != local.shape:
        raise ValueError('Input and label geometry disagree.')
    probability = model(torch.from_numpy(x[None]).to(device)).sigmoid()[0,0].cpu().numpy()
    if probability.shape != truth.shape or not np.isfinite(probability).all():
        raise ValueError('Invalid output geometry or nonfinite probability.')
    return histogram(probability, truth, valid)


def summarize(h):
    counts = h.sum(axis=1)
    return dict(pixel_ap=float(average_precision(h[0], h[1])) if counts[0] else None,
                positive_pixels=int(counts[0]), negative_pixels=int(counts[1]),
                prevalence=float(counts[0]/counts.sum()) if counts.sum() else None)


def evaluate_real(model, data, protocol, context_loader, *, cohort='historical_test',
                  approve_all_human=False, device='cpu', source_groups=None, histogram_dir=None):
    """context_loader(item,pol) supplies a label-free native aligned antenna mean.

    Only annotated feeds contribute; never treat the unannotated partner as clean.
    """
    if cohort not in ('historical_test', 'all_human'):
        raise ValueError('Unknown real cohort.')
    if cohort == 'all_human' and not approve_all_human:
        raise ValueError('All-human external evaluation requires explicit approval.')
    pooled = {p: np.zeros((2,65536), np.int64) for p in (0,1)}; rows=[]; strata={}
    for item in protocol['human']:
        if cohort == 'historical_test' and item['split'] != 'test': continue
        local = np.load(Path(data)/item['power'], allow_pickle=False)
        truth, valid = unpack_masks(Path(data)/item['mask'])
        annotated = {int(v['pol']) for v in item['labels']}
        for pol in (0,1):
            if pol not in annotated:
                if valid[pol].any(): raise ValueError('Unannotated feed has valid target pixels.')
                continue
            h=score_image(model,local[pol],context_loader(item,pol),truth[pol],valid[pol],device)
            if histogram_dir is not None:
                folder=Path(histogram_dir);folder.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(folder/f"{item['key']}_p{pol}.npz",histogram=h)
            pooled[pol]+=h
            if source_groups is not None:
                group=source_groups[item['key']]
                strata.setdefault(group,np.zeros((2,65536),np.int64))[:] += h
            rows.append(dict(key=item['key'],historical_split=item['split'],feed=('B','A')[pol],**summarize(h)))
    return dict(cohort=cohort, training_feed='B',
                per_feed={('B','A')[p]: summarize(h) for p,h in pooled.items()},
                pooled=summarize(sum(pooled.values())), images=rows,
                source_strata={g:summarize(h) for g,h in strata.items()},
                A_interpretation='Cross-polarization transfer from a B-trained shared detector.',
                label_caveat='AP against filled human bounding boxes is a coarse-label proxy, not injected pixel truth.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=paths.WEAK_DATA_DIR)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected-protocol-sha256')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--expected-checkpoint-sha256')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--cohort',choices=['historical_test','all_human'],default='historical_test')
    parser.add_argument('--approve-all-human',action='store_true')
    parser.add_argument('--context-count',type=int,choices=[10,96],default=10)
    parser.add_argument('--raw-root',type=Path)
    parser.add_argument('--source-metadata',type=Path,nargs='*',default=[])
    args=parser.parse_args()
    if args.data is None: parser.error('Set --data or RFI_WEAK_DATA_DIR.')
    if args.output.exists(): parser.error('Output exists; choose a new frozen result path.')
    protocol,snapshot=protocol_snapshot(args.data,args.expected_protocol_sha256)
    output=dict(snapshot=snapshot)
    if args.source_metadata:
        output['source_overlap']=source_overlap(protocol,[json.loads(v.read_text()) for v in args.source_metadata])
    if args.checkpoint:
        model,provenance=frozen_model(args.checkpoint,args.device,args.expected_checkpoint_sha256)
        if args.context_count==10 and args.raw_root is None:
            parser.error('Matched10 requires --raw-root; cached real context contains all96.')
        selections={}
        def load_context(item,pol):
            if args.context_count==96:
                return np.load(args.data/item['context'],allow_pickle=False)[pol]
            value,ants=raw_context(args.raw_root/(item['block']+'.raw.npy'),item['antenna'],pol)
            selections[item['key']]=ants.tolist()
            return value
        output.update(checkpoint=provenance,context_count=args.context_count,
            evaluation=evaluate_real(model,args.data,protocol,load_context,cohort=args.cohort,
                approve_all_human=args.approve_all_human,device=args.device),selected_antennas=selections)
    write_json(args.output,output)


if __name__ == '__main__': main()
