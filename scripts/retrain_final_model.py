"""Retrain the selected CNN architecture with validation-only checkpoint selection."""
import argparse
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def retrain(protocol, plan, output, device='cuda', workers=2, shape=(4096,384)):
    # Training receives explicit paths; these defaults only satisfy legacy module imports.
    os.environ.setdefault('RFI_NAME','retrain')
    os.environ.setdefault('RFI_DATA_DIR',str(ROOT/'data/starter-v1.0'))
    os.environ.setdefault('RFI_CHECKPOINTS_ROOT',str(ROOT/'model_checkpoints'))
    from cs163_rfi.ai_label_training import train_candidate, freeze_selection
    checkpoints=output/'checkpoints';run=output/'reports';candidate='cnn_b16_d4'
    for phase in ('screen','final'):
        train_candidate(protocol,plan,run,checkpoints,candidate,phase=phase,device=device,workers=workers,shape=shape)
        freeze_selection(protocol,plan,run,checkpoints,phase=phase)
    import torch
    from cs163_rfi.final_model import sha256
    source=checkpoints/candidate/'best.pt'
    state=torch.load(source,map_location='cpu',weights_only=False)
    result=json.loads((run/candidate/'final_result.json').read_text())
    cutoff=result['calibration']['cut_bin'];bundle=output/'inference.pt'
    torch.save(dict(config=state['config'],cut_bin=cutoff,model=state['model']),bundle)
    bundle.with_suffix('.json').write_text(json.dumps(dict(
        model='Retrained Global CNN 16/4',checkpoint_sha256=sha256(bundle),
        source_checkpoint_sha256=sha256(source),cut_bin=cutoff,
        validation=result['validation'],test_used_for_selection=False),indent=2)+'\n')
    print('Validation-selected weights:',source)
    print('Portable inference bundle:',bundle)
    print('No human-test evaluation or test-based selection was performed.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=ROOT/'data/training_cache/protocol.json')
    p.add_argument('--plan',type=Path,default=ROOT/'configs/final_cnn_retrain.json')
    p.add_argument('--output',type=Path,default=ROOT/'results/retrain')
    p.add_argument('--device',default='cuda');p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();retrain(a.protocol,a.plan,a.output,a.device,a.workers)
