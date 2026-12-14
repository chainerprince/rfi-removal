"""Build repo-local native model caches from raw blocks and published boxes."""
import argparse
import json
from pathlib import Path

import numpy as np
from cs163_rfi.ai_label_data import split_source_groups
from cs163_rfi.final_model import raw_features, prepare_features, frame_digest, cohort_digest, sha256

ROOT = Path(__file__).resolve().parents[1]


def human_mask(boxes):
    target = np.zeros((4096, 384), bool)
    t, f = np.arange(4096)+.5, np.arange(384)+.5
    for x0,y0,x1,y1 in boxes:
        if not (0 <= x0 < x1 <= 4096 and 0 <= y0 < y1 <= 384):
            raise ValueError('Human box outside native frame.')
        target |= ((t >= x0)&(t < x1))[:,None] & ((f >= y0)&(f < y1))[None,:]
    return target


def prepare(raw_root, labels, output, automated_frames=None, automated_boxes=None):
    benchmark = json.loads(labels.read_text())
    if benchmark['count'] != 132: raise ValueError('Expected the frozen 132-frame benchmark.')
    frames = [dict(r, kind='human') for r in benchmark['frames']]
    if bool(automated_frames) != bool(automated_boxes):
        raise ValueError('Supply both automated frame manifest and boxes.')
    if automated_frames:
        af = json.loads(automated_frames.read_text())['frames']
        boxes = json.loads(automated_boxes.read_text())
        reserved_blocks = {r['block_id'] for r in frames}
        reserved_events = {r['block_id'].split('_')[0] for r in frames}
        if any(f['block_id'] in reserved_blocks or f['block_id'].split('_')[0] in reserved_events for f in af):
            raise ValueError('Automated training data overlap human benchmark source blocks/events.')
        split = split_source_groups([dict(frame_id=f"ai_{f['id']:04d}",block=f['block_id'],
            source_group=f['utc'][:10]) for f in af])
        for f in af:
            name=f"{f['id']:04d}.png";key=f"ai_{f['id']:04d}"
            frames.append(dict(f,filename=name,key=key,split=split['assignments'][key],
                               boxes=boxes[name],kind='automated'))
    if output.exists(): raise FileExistsError('Use a new cache directory.')
    output.mkdir(parents=True); rows=[]; fingerprints=[]
    for i, f in enumerate(frames):
        block=f['block_id']
        if Path(block).name != block: raise ValueError('Invalid raw block identifier.')
        local, mean = raw_features(raw_root/(block+'.raw.npy'), int(f['antenna']))
        x, _ = prepare_features(local, mean)
        y=np.zeros((2,4096,384),bool);v=np.zeros_like(y);pol=int(f['pol'])
        if pol not in (0,1): raise ValueError('Invalid polarization.')
        v[pol]=True
        if f['kind']=='human':
            y[pol]=human_mask(f['boxes'])
            fingerprint=frame_digest(x,y,v)
            if fingerprint != f['array_sha256']: raise ValueError('Rebuilt human input/mask differs from the frozen arrays.')
            fingerprints.append((f['key'],fingerprint))
        else:
            for entry in f['boxes']:
                x0,y0,x1,y1=entry['box']
                if not(0<=x0<=x1<4096 and 0<=y0<=y1<384):raise ValueError('Invalid inclusive automatic box.')
                y[pol,x0:x1+1,y0:y1+1]=True
        folder=output/'records'/f['key'];folder.mkdir(parents=True)
        np.save(folder/'input.npy',x,allow_pickle=False)
        np.savez_compressed(folder/'mask.npz',target=np.packbits(y,axis=-1),valid=np.packbits(v,axis=-1))
        rows.append(dict(key=f['key'],split=f['split'],group=f['utc'][:10],
            input=str((folder/'input.npy').relative_to(output)),mask=str((folder/'mask.npz').relative_to(output)),
            input_sha256=sha256(folder/'input.npy'),mask_sha256=sha256(folder/'mask.npz')))
        print(f'Prepared {i+1}/{len(frames)}',flush=True)
    if cohort_digest(fingerprints) != benchmark['cohort_sha256']:raise ValueError('Frozen benchmark cohort differs.')
    result=dict(passed=True,records=rows,shape=[4,4096,384],context_antennas=96,
                human_cohort_sha256=benchmark['cohort_sha256'])
    (output/'protocol.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',type=Path,default=ROOT/'data/unlabelled-v1')
    p.add_argument('--labels',type=Path,default=ROOT/'data/human_labels/benchmark.json')
    p.add_argument('--output',type=Path,default=ROOT/'data/model_cache')
    p.add_argument('--automated-frames',type=Path);p.add_argument('--automated-boxes',type=Path)
    a=p.parse_args();prepare(a.raw_root,a.labels,a.output,a.automated_frames,a.automated_boxes)
