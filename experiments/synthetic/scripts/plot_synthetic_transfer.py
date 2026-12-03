"""Plot frozen original-synthetic transfer aggregates without loading private images."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs163_rfi import paths
from cs163_rfi.synthetic_transfer import CHECKPOINT_SHA, NORMALIZATION, load_results
from cs163_rfi.real_scaling import sha256


def plot(human_results, training_results, output, injection_results=None):
    human = load_results(human_results)
    train = json.loads(Path(training_results).read_text())
    if (not train['passed'] or not train['no_training'] or train['images'] != 1000
        or train['checkpoint_sha256'] != CHECKPOINT_SHA or train['normalization'] != NORMALIZATION):
        raise ValueError('Training AP must use the same frozen Global CNN and normalization.')
    labels = ['Synthetic\ntrain', 'Synthetic\nvalidation', 'Synthetic\ntest']
    values = [train['pixel_ap'], human['synthetic_reference']['validation_ap'],
              human['synthetic_reference']['pixel_ap']]
    colors = ['#377eb8'] * 3
    if injection_results is not None:
        root = Path(injection_results)
        result = json.loads((root/'transfer_summary.json').read_text())
        verified = json.loads((root/'verification.json').read_text())
        complete = json.loads((root/'complete.json').read_text())
        if (not result['passed'] or not verified['passed'] or not complete['passed']
            or result['checkpoint_sha256'] != CHECKPOINT_SHA or result['normalization'] != NORMALIZATION
            or result['evaluated_split'] != 'test' or result['recordings'] != 20 or result['images'] != 400
            or result['context_antennas'] != 10 or not result['no_training'] or not result['no_calibration']
            or complete['summary_sha256'] != sha256(root/'transfer_summary.json')
            or complete['histograms_sha256'] != sha256(root/'injection_histograms.npz')):
            raise ValueError('Injection test report failed frozen-model or verification checks.')
        labels.append('Injection\ntest'); values.append(result['pooled']['pixel_ap']); colors.append('#55a868')
    labels.append('Human\n132 images'); values.append(human['real_external']['pooled']['pixel_ap']); colors.append('#e68632')
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(labels, values, color=colors)
    ax.bar_label(bars, fmt='%.4f', padding=3)
    ax.set(ylim=(0, 1.05), ylabel='Pixel AP', title='Transfer performance')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180); plt.close(fig)


if __name__ == '__main__':
    root = paths.RESULTS_DIR/'original_synthetic_transfer'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human-results', type=Path, default=root)
    parser.add_argument('--training-results', type=Path, default=root/'training_evaluation.json')
    parser.add_argument('--injection-results', type=Path)
    parser.add_argument('--output', type=Path, default=root/'comparison.png')
    args = parser.parse_args()
    plot(args.human_results, args.training_results, args.output, args.injection_results)
