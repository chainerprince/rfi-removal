"""Export only the final selected weights and public evaluation metadata."""
import argparse
import json
from pathlib import Path

import torch

from cs163_rfi.final_model import CONFIG, CUT_BIN, SOURCE_SHA256, sha256


def export(source, output, baseline_report, final_result, human_result, reference_comparison, human_benchmark=None):
    if sha256(source) != SOURCE_SHA256:
        raise ValueError('Source is not the frozen validation-selected real-data model.')
    # This historical training checkpoint contains optimizer/runtime metadata.
    # Its fixed fingerprint is checked before loading; the public export is weights-only.
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['config'] != CONFIG:
        raise ValueError('Historical architecture differs.')
    baseline = json.loads(Path(baseline_report).read_text())
    final = json.loads(Path(final_result).read_text())
    human = json.loads(Path(human_result).read_text())
    comparison = json.loads(Path(reference_comparison).read_text())
    if (not baseline['passed'] or baseline['checkpoint_sha256'] != SOURCE_SHA256
        or human['checkpoint_sha256'] != SOURCE_SHA256 or final['config'] != CONFIG
        or final['calibration']['cut_bin'] != CUT_BIN or human['frozen_cut_bin'] != CUT_BIN):
        raise ValueError('Result and checkpoint identities differ.')
    if baseline['images'] != 132 or baseline['valid_pixels'] != 207618048 or baseline['positive_pixels'] != 3713447:
        raise ValueError('Human evaluation population differs.')
    if (not comparison['passed'] or comparison['checkpoint_sha256'] != SOURCE_SHA256
        or comparison['provenance']['baseline_report_sha256'] != sha256(baseline_report)):
        raise ValueError('The reference-label comparison uses different baseline results.')
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Refuse to replace an existing model export.')
    output.parent.mkdir(parents=True, exist_ok=True)
    weights = {key: value.detach().cpu().clone() for key, value in state['model'].items()}
    torch.save(dict(config=CONFIG, cut_bin=CUT_BIN, model=weights), output)
    reference = baseline['results']['cnn']['pooled']
    human_benchmark = human_benchmark or Path(__file__).resolve().parents[1]/'data/human_labels/benchmark.json'
    benchmark = json.loads(Path(human_benchmark).read_text())
    if benchmark['original_protocol_sha256'] != human['identity']['protocol_sha256']:
        raise ValueError('Published human cohort differs from the historical evaluation.')
    baseline_names = {'SK': 'sk', 'Bandpass': 'bandpass', 'SK + BP': 'sk_bp',
                      'SK + BP + ST': 'sk_bp_st'}
    metadata = dict(model='Global CNN 16/4', parameters=242053, config=CONFIG,
        checkpoint_sha256=sha256(output), source_checkpoint_sha256=SOURCE_SHA256,
        inputs=['local B', 'local A', '96-antenna mean B', '96-antenna mean A'],
        outputs=['local B logits', 'local A logits'], context_antennas=96,
        normalization='Independent median/IQR per input image; scale=max(IQR/1.3489795003921634,1)',
        cut_bin=CUT_BIN, probability_bins=65536, training_source='Automated boxes on measured DSA-110 data',
        selected_by='Automated validation AP; no human-test model selection',
        human_reference=dict(protocol_sha256=human['identity']['protocol_sha256'],
            cohort_sha256=benchmark['cohort_sha256'],
            pixel_ap_65536_bins=human['pooled']['pixel_ap'],
            pixel_ap_exact_logits=baseline['cnn_full_score_pixel_ap'],
            binary_mask_pixel_ap=reference['pixel_ap'],
            **{k: reference[k] for k in ('precision', 'recall', 'f1')}),
        statistical_baselines={label: {k: comparison['metrics']['human'][name][k]
            for k in ('pixel_ap', 'precision', 'recall', 'f1')} for label, name in baseline_names.items()},
        archived_model_results={k: final[k] for k in ('train', 'validation')},
        provenance={name: sha256(path) for name, path in [('baseline_report', baseline_report),
            ('final_result', final_result), ('human_result', human_result),
            ('reference_comparison', reference_comparison)]})
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'output', 'baseline-report', 'final-result', 'human-result', 'reference-comparison'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--human-benchmark', type=Path)
    args = parser.parse_args()
    export(args.source, args.output, args.baseline_report, args.final_result, args.human_result,
           args.reference_comparison, args.human_benchmark)
