"""Evaluate one immutable synthetic-trained checkpoint; never fit on human labels."""
import argparse
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cs163_rfi import paths
from cs163_rfi import injection_depth
from cs163_rfi import transfer_evaluation
from cs163_rfi.real_scaling import sha256, write_json
from cs163_rfi.transfer_evaluation import (frozen_model, protocol_snapshot, source_overlap,
    mean_power, raw_context, score_image, summarize, evaluate_real, official_decoder_check)
from cs163_rfi.weak_data import raw_view, local_power


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--real-data',type=Path,default=paths.WEAK_DATA_DIR)
    p.add_argument('--raw-root',type=Path,default=paths.UNLABELLED_DIR)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--antenna-availability',type=Path,help='Optional block -> good physical antenna indices JSON.')
    p.add_argument('--approve-all-human',action='store_true')
    p.add_argument('--device',default='cuda')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--include-real-all96',action='store_true')
    p.add_argument('--context-depth',type=int,choices=[2,4,8],
                   help='Explicit depth for the controlled contextual-depth follow-up; omitted preserves the original model.')
    a=p.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    if a.output.exists():p.error('Use a new output directory; previous results are immutable.')
    if a.real_data is None or a.raw_root is None:p.error('Set real-data and raw-root paths.')
    protocol,snapshot=protocol_snapshot(a.real_data)
    if snapshot['paired_inputs']!=132 or snapshot['labelled_feed_counts']!={'0':66,'1':66}:
        raise ValueError('Expected frozen132-input,66B/66A cohort; inspect changed snapshot.')
    rows=list(csv.DictReader(a.manifest.open()))
    identities=[(v['recording_id'],v['antenna']) for v in rows]
    if len(identities)!=len(set(identities)):raise ValueError('Expected single-feed manifest without duplicate antenna records.')
    folders={v['recording_path'] for v in rows}
    metadata={folder:json.loads((Path(folder)/'recording.json').read_text()) for folder in folders}
    overlap=source_overlap(protocol,list(metadata.values()))
    availability=json.loads(a.antenna_availability.read_text()) if a.antenna_availability else {}
    # Always load/validate immutable checkpoint before an inference launch.
    factory_args={}
    if a.context_depth is not None:
        from cs163_rfi.context_depth import model as depth_model
        factory_args['factory']=lambda:depth_model(a.context_depth)
        config=torch.load(a.checkpoint,map_location='cpu',weights_only=False)['config']
        if config.get('depth',8)!=a.context_depth:
            raise ValueError('Requested depth differs from checkpoint configuration.')
    model,checkpoint=frozen_model(a.checkpoint,'cpu' if a.preflight_only else a.device,a.checkpoint_sha256,**factory_args)
    preflight=dict(passed=True,checkpoint=checkpoint,real_snapshot=snapshot,
        manifest_sha256=sha256(a.manifest),source_overlap=overlap,
        context_policy='Deterministic10 including target; synthetic all10 retained good, real physical station subset.',
        real_antenna_quality='External availability catalog' if availability else 'No quality catalog; all96 eligible, goodness unverified.',
        availability_sha256=sha256(a.antenna_availability) if a.antenna_availability else None,
        implementation_sha256={str(Path(__file__).name):sha256(__file__),
            'transfer_evaluation.py':sha256(transfer_evaluation.__file__)},
        runtime=dict(torch=torch.__version__,numpy=np.__version__,
            cudnn_benchmark=torch.backends.cudnn.benchmark,deterministic_algorithms=True,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32),
        source_metadata_sha256={str(Path(v)/'recording.json'):sha256(Path(v)/'recording.json') for v in folders})
    if a.context_depth is not None:
        from cs163_rfi import context_depth
        preflight['requested_context_depth']=a.context_depth
        preflight['implementation_sha256']['context_depth.py']=sha256(context_depth.__file__)
    for item in protocol['human']:
        if not (a.raw_root/(item['block']+'.raw.npy')).is_file():raise FileNotFoundError(item['block'])
        for name in ('power','mask'):
            file=a.real_data/item[name]
            expected=protocol['cache_file_sha256'][item[name]]
            if sha256(file)!=expected:raise ValueError('Human cached input/label fingerprint mismatch.')
    # Guard the ambiguous two-sample/two-feed raw axes against the supplied
    # complex-voltage implementation before creating outputs or scoring images.
    decoder_items=[protocol['human'][0],protocol['human'][-1]]
    preflight['official_decoder_checks']=[official_decoder_check(
        a.raw_root/(item['block']+'.raw.npy'),item['antenna']) for item in decoder_items]
    preflight['official_decoder_cohort_positions']=['first','last']
    a.output.mkdir(parents=True)
    write_json(a.output/'preflight.json',preflight)
    if a.preflight_only:return
    pooled={s:{pol:np.zeros((2,65536),np.int64) for pol in (0,1)} for s in ('validation','test')}; images=[]
    histroot=a.output/'histograms';histroot.mkdir()
    for original in rows:
        if original['split'] not in ('validation','test'):continue
        folder=Path(original['recording_path']);meta=metadata[str(folder)]
        power=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
        good=[i for i in range(power.shape[1]) if i not in meta['bad_antennas']]
        target=int(original['antenna'])
        if len(good)!=10:raise ValueError('Frozen synthetic context expected10 good antennas.')
        for pol in (0,1):
            row=dict(original);row.update(pol=pol,antenna=target,recording_id=int(row['recording_id']),
                n_time=int(row['n_time']),n_channels=int(row['n_channels']))
            local,truth,valid=injection_depth.read_arrays(SimpleNamespace(**row))
            context,ants=mean_power(power,target,pol,count=10,available=good)
            h=score_image(model,local,context,truth,valid,a.device);pooled[original['split']][pol]+=h
            histogram_file=histroot/f"synthetic_{original['split']}_{original['recording_id']}_a{target}_p{pol}.npz"
            np.savez_compressed(histogram_file,histogram=h)
            images.append(dict(sample_id=original['sample_id'],feed=('B','A')[pol],
                key=f"{original['split']}_{original['recording_id']}_{target}_{pol}",
                recording_id=int(original['recording_id']),recording_path=str(folder),antenna=target,pol=pol,
                split=original['split'],histogram_file=str(histogram_file.relative_to(a.output)),
                physical_context_antennas=[meta['antenna_index'][i] for i in ants],**summarize(h)))
    for split in ('validation','test'):
        write_json(a.output/f'synthetic_{split}.json',dict(per_feed={('B','A')[i]:summarize(h) for i,h in pooled[split].items()},
            pooled=summarize(sum(pooled[split].values())),images=[v for v in images if v['split']==split],
            training_feed='B',A_interpretation='B-trained to A transfer'))
    expected_validation=checkpoint.get('frozen_validation',{}).get('ap')
    observed_validation=summarize(pooled['validation'][0])['pixel_ap']
    if expected_validation is not None and abs(observed_validation-expected_validation)>1e-6:
        raise ValueError(f'Frozen validation B AP failed reproduction: {observed_validation} vs {expected_validation}')
    compact={}
    for item in images:
        with np.load(a.output/item['histogram_file'],allow_pickle=False) as archive:
            compact[item['key']]=archive['histogram']
    np.savez_compressed(a.output/'synthetic_histograms.npz',**compact)
    del compact
    write_json(a.output/'synthetic_histogram_manifest.json',dict(checkpoint_sha256=a.checkpoint_sha256,
        rows=[{k:item[k] for k in ('key','split','recording_id','recording_path','antenna','pol','positive_pixels','negative_pixels')}
              for item in images]))
    selections={}
    def context(item,pol):
        source=a.raw_root/(item['block']+'.raw.npy')
        actual=local_power(raw_view(source),item['antenna'])[pol]
        if not np.array_equal(actual,np.load(a.real_data/item['power'],allow_pickle=False)[pol]):
            raise ValueError('Raw source and frozen cached local power differ.')
        mean,ants=raw_context(source,item['antenna'],pol,
                              available=availability.get(item['block']))
        selections[item['key']]=ants.tolist()
        return mean
    real=evaluate_real(model,a.real_data,protocol,context,cohort='all_human',
                       approve_all_human=a.approve_all_human,device=a.device,
                       source_groups={v['key']: 'source_event_seen' if v['event_overlap'] else 'source_event_unseen'
                                      for v in overlap['items']},histogram_dir=histroot/'real_matched10')
    write_json(a.output/'real_external.json',dict(**real,physical_context_antennas=selections))
    if a.include_real_all96:
        def cached_context(item,pol):
            file=a.real_data/item['context']
            if sha256(file)!=protocol['cache_file_sha256'][item['context']]:
                raise ValueError('Cached96-antenna context fingerprint mismatch.')
            return np.load(file,allow_pickle=False)[pol]
        secondary=evaluate_real(model,a.real_data,protocol,cached_context,cohort='all_human',
            approve_all_human=a.approve_all_human,device=a.device,histogram_dir=histroot/'real_all96')
        write_json(a.output/'real_external_all96_secondary.json',secondary)
    if sha256(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Checkpoint changed during inference.')
    write_json(a.output/'complete.json',dict(passed=True,checkpoint_sha256=a.checkpoint_sha256,
        preflight_sha256=sha256(a.output/'preflight.json'),synthetic_sha256=sha256(a.output/'synthetic_test.json'),
        real_sha256=sha256(a.output/'real_external.json')))


if __name__=='__main__':main()
