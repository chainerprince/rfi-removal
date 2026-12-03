"""Check planned architecture combinations; does not load data or launch training."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from cs163_rfi.capacity_models import CapacitySegmentationModel


def validate(plan):
    if plan['status'] not in ('planned_awaiting_dataset', 'dataset_provided_awaiting_preflight', 'audited_cache_preparation_pending', 'approved'):
        raise ValueError('This checker validates a plan, not a ready-to-launch experiment.')
    fixed = plan['fixed']
    assert fixed['input_channels'] == ['local_B', 'local_A', 'antenna_mean_B', 'antenna_mean_A']
    assert fixed['output_channels'] == ['local_B', 'local_A']
    assert fixed['axial_feature_pooling'] and fixed['axial_logit_mix']
    assert fixed['context_antennas'] == 96 and fixed['context_includes_target']
    assert fixed['normalization'] == 'per_image_per_feature_channel_median_iqr'
    assert fixed['initialization'] == 'random_seeded_no_human_label_weights'
    assert plan['evaluation']['external_human_frames'] == 132
    assert not plan['evaluation']['test_used_for_selection']
    assert not plan['screen']['selection_uses_human_132']
    torch.set_num_threads(1)
    rows = []
    grid = plan['grid']
    with torch.inference_mode():
        for skips, base, depth in itertools.product(grid['use_skips'], grid['base'], grid['convolutions_per_block']):
            model = CapacitySegmentationModel(use_skips=skips, base=base, convolutions_per_block=depth).eval()
            y = model(torch.zeros(1, 4, 64, 32))
            assert y.shape == (1, 2, 64, 32) and torch.isfinite(y).all()
            for block in [model.enc1, model.enc2, model.bottleneck, model.dec2, model.dec1]:
                assert sum(isinstance(v, torch.nn.Conv2d) for v in block.layers) == depth
            rows.append(dict(use_skips=skips, base=base, convolutions_per_block=depth,
                             parameters=sum(p.numel() for p in model.parameters())))
    assert len(rows) == 8
    return dict(status='plan_checks_passed_not_training_ready', candidates=rows,
                launch_gates=plan['launch_requires'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path(__file__).resolve().parents[1] / 'configs/ai_label_grid.json')
    args = parser.parse_args()
    print(json.dumps(validate(json.loads(args.plan.read_text())), indent=2))
