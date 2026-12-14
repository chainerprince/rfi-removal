"""Run the final real-data CNN and reproduce its evaluation plots.

See tutorials/README.md for input formats and the full-cohort reproduction command.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from cs163_rfi.final_model import (BINS, load_model,
                                 predict, prepare_features, raw_features, sha256, frame_digest, cohort_digest)

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def metrics(counts):
    tp, fp, fn, tn = map(int, counts)
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    prevalence = (tp+fn)/(tp+fp+fn+tn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                binary_mask_pixel_ap=recall*precision+(1-recall)*prevalence)


def figure(local, probability, masks, output, truth=None, valid=None):
    columns = 4 if truth is not None else 3
    fig, axes = plt.subplots(2, columns, figsize=(3.4*columns, 5.5), layout='constrained')
    for pol, feed in enumerate(['B', 'A']):
        power = np.log1p(local[pol]); lo, hi = np.percentile(power, [1, 99.5])
        images = [(power, 'magma', f'Feed {feed}: log(1 + power)', lo, hi),
                  (probability[pol], 'viridis', 'RFI probability', 0, 1),
                  (masks[pol], 'gray_r', 'Frozen binary mask', 0, 1)]
        if truth is not None:
            if valid[pol].any():
                error = np.zeros((*truth[pol].shape, 3), np.float32) + .94
                error[masks[pol] & truth[pol] & valid[pol]] = [.15, .65, .25]
                error[masks[pol] & ~truth[pol] & valid[pol]] = [.9, .15, .12]
                error[~masks[pol] & truth[pol] & valid[pol]] = [.15, .35, .95]
                images.append((error, None, 'Errors: green TP / red FP / blue FN', None, None))
            else:
                images.append((np.zeros_like(power), 'gray', 'No annotation for this feed', 0, 1))
        for ax, (values, cmap, title, a, b) in zip(axes[pol], images):
            shown = values.transpose(1, 0, 2) if values.ndim == 3 else values.T
            ax.imshow(shown, origin='lower', aspect='auto', cmap=cmap, vmin=a, vmax=b)
            ax.set(title=title, xlabel='Time sample', ylabel='Frequency channel')
    fig.savefig(output, dpi=160); plt.close(fig)


def run_predict(args, model):
    truth = valid = None
    if args.raw:
        if args.antenna is None: raise ValueError('--raw requires --antenna.')
        local, mean = raw_features(args.raw, args.antenna)
    else:
        with np.load(args.power, allow_pickle=False) as data:
            if not np.array_equal(data['context_antennas'], np.arange(96)):
                raise ValueError('This model requires context from all 96 aligned antennas.')
            local, mean = data['local_power'], data['antenna_mean']
            if 'truth' in data:
                truth = data['truth']
                valid = data['valid'] if 'valid' in data else np.ones_like(truth, bool)
                if truth.dtype != bool or valid.dtype != bool or truth.shape != local.shape or valid.shape != local.shape:
                    raise ValueError('truth and valid must be Boolean arrays matching local power.')
    features, normalization = prepare_features(local, mean)
    logits, probabilities, masks = predict(model, features, args.device)
    np.savez_compressed(args.output/'prediction.npz', logits=logits, probability=probabilities, mask=masks)
    figure(local, probabilities, masks, args.output/'prediction.png', truth, valid)
    write_json(args.output/'prediction.json', dict(source_checkpoint_sha256=args.source_sha256,
        input_order=['local B', 'local A', 'mean B', 'mean A'], normalization=normalization,
        cut_bin=model.cut_bin, feeds=['B', 'A'], shape=list(probabilities.shape)))


def unpack(path):
    with np.load(path, allow_pickle=False) as masks:
        target, valid = [np.unpackbits(masks[k], axis=-1, count=384).astype(bool)
                         for k in ('target', 'valid')]
    if target.shape != (2, 4096, 384) or valid.shape != target.shape:
        raise ValueError('Expected native packed [2,4096,384] annotation arrays.')
    return target, valid


def evaluate(args, model):
    protocol = json.loads(args.protocol.read_text()); root = args.protocol.parent.resolve()
    if not protocol.get('passed'): raise ValueError('Protocol preflight has not passed.')
    rows = [r for r in protocol['records'] if r['split'] == args.split]
    if not rows or len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicated evaluation cohort.')
    positive = np.zeros(BINS, np.int64); negative = positive.copy(); counts = np.zeros(4, np.int64)
    # Optional exact AP needs several GiB of RAM for a full 132-frame sort.
    with tempfile.TemporaryDirectory(prefix='rfi-evaluation-') as temporary:
        score_chunks = []; target_chunks = []; fingerprints = []
        for i, row in enumerate(rows):
            paths = {k: (root/row[k]).resolve() for k in ('input', 'mask')}
            for k, path in paths.items():
                if not path.is_relative_to(root) or sha256(path) != row[k+'_sha256']:
                    raise ValueError('Evaluation cache path/checksum differs from the protocol.')
            x = np.load(paths['input'], allow_pickle=False)
            if x.shape != (4, 4096, 384): raise ValueError('Expected native normalized four-channel features.')
            y, valid = unpack(paths['mask'])
            fingerprints.append((row['key'], frame_digest(x, y, valid)))
            logits, probability, mask = predict(model, x, args.device)
            q = np.floor(probability.astype(np.float64)*(BINS-1)).astype(np.int64)
            positive += np.bincount(q[valid & y], minlength=BINS)
            negative += np.bincount(q[valid & ~y], minlength=BINS)
            counts += [np.count_nonzero(mask & y & valid), np.count_nonzero(mask & ~y & valid),
                       np.count_nonzero(~mask & y & valid), np.count_nonzero(~mask & ~y & valid)]
            if args.exact_ap:
                sf = Path(temporary)/f'{i}_scores.npy'; tf = Path(temporary)/f'{i}_truth.npy'
                np.save(sf, logits[valid]); np.save(tf, y[valid]); score_chunks.append(sf); target_chunks.append(tf)
            if i == 0:
                # The cache is normalized; these two panels are normalized features, not raw power.
                fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
                for pol, ax in enumerate(axes):
                    ax.imshow(probability[pol].T, origin='lower', aspect='auto', vmin=0, vmax=1)
                    ax.set(title=f'Feed {("B", "A")[pol]}: RFI probability', xlabel='Time sample', ylabel='Frequency channel')
                fig.savefig(args.output/'example_probabilities.png', dpi=160); plt.close(fig)
            print(f'Evaluated {i+1}/{len(rows)}', flush=True)
        tp = np.cumsum(positive[::-1]); fp = np.cumsum(negative[::-1]); positives = int(positive.sum())
        precision = np.divide(tp, tp+fp, out=np.zeros(BINS, float), where=tp+fp > 0)
        recall = tp/positives if positives else np.zeros(BINS)
        ap = float(np.dot(positive[::-1], precision)/positives) if positives else 0.
        report = dict(source_checkpoint_sha256=args.source_sha256, protocol_sha256=sha256(args.protocol),
            split=args.split, images=len(rows), positive_pixels=positives,
            valid_pixels=int(positive.sum()+negative.sum()), pixel_ap_65536_bins=ap,
            threshold_metrics=metrics(counts), cut_bin=model.cut_bin)
        if args.exact_ap:
            scores = np.concatenate([np.load(p) for p in score_chunks])
            labels = np.concatenate([np.load(p) for p in target_chunks])
            report['pixel_ap_exact_logits'] = float(average_precision_score(labels, scores)) if positives else 0.
        if args.verify_reference:
            metadata = json.loads(args.checkpoint.with_suffix('.json').read_text())
            expected = metadata['human_reference']
            if (args.split != 'human_test' or cohort_digest(fingerprints) != expected['cohort_sha256']
                or report['images'] != 132 or report['positive_pixels'] != 3713447
                or report['valid_pixels'] != 207618048 or abs(ap-expected['pixel_ap_65536_bins']) > 1e-5):
                raise ValueError('The frozen human-cohort result did not reproduce; see inputs/runtime.')
            for k in ('precision', 'recall', 'f1', 'binary_mask_pixel_ap'):
                if abs(report['threshold_metrics'][k]-expected[k]) > 1e-5:
                    raise ValueError(f'The frozen threshold metric did not reproduce: {k}')
            report['reference_verified'] = True
            # The statistical outputs are frozen benchmark measurements, not recomputed here.
            comparison = dict(metadata['statistical_baselines'])
            comparison['Global CNN'] = dict(pixel_ap=report['threshold_metrics']['binary_mask_pixel_ap'],
                **{k: report['threshold_metrics'][k] for k in ('precision', 'recall', 'f1')})
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
            for ax, key, title in zip(axes, ('pixel_ap', 'f1'), ('Pixel AP', 'F1')):
                values = [r[key] for r in comparison.values()]
                ax.barh(list(comparison), values, color=['#999999']*(len(values)-1)+['#167D87'])
                ax.invert_yaxis(); ax.set(xlabel=title, xlim=(0, 1))
            fig.savefig(args.output/'human_benchmark.png', dpi=160); plt.close(fig)
            write_json(args.output/'human_benchmark.json', dict(
                cnn_source='This evaluation', baselines_source='Frozen verified benchmark',
                score_representation='Binary mask for every method', methods=comparison))
        write_json(args.output/'metrics.json', report)
        np.savez_compressed(args.output/'precision_recall.npz', positive=positive, negative=negative)
        fig, ax = plt.subplots(figsize=(5, 4), layout='constrained')
        ax.plot(recall, precision); ax.set(xlabel='Recall', ylabel='Precision', title='Human benchmark', xlim=(0, 1), ylim=(0, 1))
        fig.savefig(args.output/'precision_recall.png', dpi=160); plt.close(fig)
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'models/final_cnn.pt')
    parser.add_argument('--retrained', action='store_true', help='Use a locally retrained inference bundle, not the frozen published model.')
    parser.add_argument('--device', default='cpu', help='cpu or cuda; CPU is portable, CUDA is faster.')
    parser.add_argument('--threads', type=int, default=1, help='CPU worker threads (positive integer).')
    parser.add_argument('--output', type=Path, required=True, help='New folder for metrics and figures.')
    sub = parser.add_subparsers(dest='command', required=True)
    prediction = sub.add_parser('predict', help='Run a raw block or a prepared power pair and save a figure.')
    inputs = prediction.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--raw', type=Path); inputs.add_argument('--power', type=Path)
    prediction.add_argument('--antenna', type=int)
    evaluation = sub.add_parser('evaluate', help='Reproduce the original frozen-cache evaluation.')
    evaluation.add_argument('--protocol', type=Path, required=True)
    evaluation.add_argument('--split', choices=['train', 'validation', 'human_test'], default='human_test')
    evaluation.add_argument('--verify-reference', action='store_true')
    evaluation.add_argument('--exact-ap', action='store_true', help='Also sort all unrounded logits; full-cohort RAM can exceed 8 GiB.')
    args = parser.parse_args()
    if args.threads < 1: parser.error('--threads must be positive')
    if args.retrained and args.command == 'evaluate' and args.verify_reference:
        parser.error('--verify-reference applies only to the frozen published model')
    model, metadata = load_model(args.checkpoint, args.device, require_original=not args.retrained)
    args.source_sha256 = metadata['source_checkpoint_sha256']
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == 'predict': run_predict(args, model)
    else: evaluate(args, model)


if __name__ == '__main__': main()
