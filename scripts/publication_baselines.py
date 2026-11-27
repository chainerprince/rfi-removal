"""Reproduce frozen injections exactly, then save official compact SK/BP masks.

No data are modified. Each output is accepted only after an exact comparison
with the existing power, truth, ignore mask and injection metadata. This is a
preparation step; no model is trained and no threshold is selected on test data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from cs163_rfi.statistical_comparison import verify_regenerated_recording


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def run(args):
    # Set before importing the kit, whose module constants resolve this root.
    os.environ['DSA110_RFI_BACKGROUNDS']=str(args.backgrounds.resolve(strict=True))
    import dsa110_rfi as kit
    from dsa110_rfi import baselines
    kit_root=Path(kit.__file__).parent
    recipe=json.loads(args.recipe.read_text())
    actual={name:digest(kit_root/name) for name in recipe['kit_sources_sha256']}
    if actual != recipe['kit_sources_sha256']:
        raise ValueError('Installed kit sources differ from the frozen experiment recipe')
    if digest(args.dataset/'dataset.csv') != recipe['dataset_catalog_sha256']:
        raise ValueError('Dataset catalog differs from the frozen experiment recipe')
    if not (args.backgrounds/'alignment.json').is_file():
        raise ValueError('Require the original joint-source-aligned background catalog')
    provenance=dict(baselines_sha256=actual['baselines.py'],flagging_sha256=actual['flagging.py'],
        kit_sources_sha256=actual,dataset_catalog_sha256=recipe['dataset_catalog_sha256'],
        background_catalog_sha256=digest(args.backgrounds/'backgrounds.csv'),
        background_alignment=json.loads((args.backgrounds/'alignment.json').read_text()),
        settings=baselines.DEPLOYED,continuous_scores_available=False,
        method='Official autos(raw,device=cpu), sk(autos), bandpass(autos); retained antenna subset after full96 moments')
    catalog=pd.read_csv(args.dataset/'dataset.csv')
    selected=catalog[catalog.split.isin(['val','test'])].copy()
    if args.probe:
        selected=selected[(selected.split=='val') & (selected.rfi_type=='mixed')].head(1)
    if args.sample_id is not None:selected=selected[selected.sample_id==args.sample_id]
    if selected.empty:raise ValueError('No matching frozen validation/test recordings')
    if args.probe and len(selected)!=1:raise ValueError('Probe must select exactly one recording')
    torch.set_num_threads(args.threads)
    report=dict(status='running',probe=args.probe,provenance=provenance,records=[],
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),selected_sample_ids=selected.sample_id.astype(int).tolist())
    write_json(args.report,report)
    accepted={}
    if args.resume_from:
        previous=json.loads(args.resume_from.read_text())
        if previous.get('status')!='complete' or previous.get('provenance')!=provenance:
            raise ValueError('Resume report is incomplete or its provenance differs')
        accepted={int(item['sample_id']):item for item in previous['records']}
    start=time.perf_counter()
    for row in selected.itertuples():
        folder=args.dataset/row.path
        metadata=json.loads((folder/'recording.json').read_text())
        target=args.output/f'{int(row.sample_id):05d}.npz'
        if target.exists():
            previous=accepted.get(int(row.sample_id))
            if (not previous or not previous.get('verification',{}).get('verified')
                or previous['output_sha256']!=digest(target)
                or previous['input_recording_metadata_sha256']!=digest(folder/'recording.json')
                or previous['retained_antenna_index']!=metadata['antenna_index']
                or previous['split']!=row.split):
                raise ValueError(f'Existing masks lack matching verified resume evidence: {target}')
            record=dict(previous,resumed_from=str(args.resume_from))
            report['records'].append(record);write_json(args.report,report)
            continue
        generator=dict(metadata['generator']);generator.pop('families',None)
        if generator.get('positions') is not None:
            raise ValueError('Positions-based generation needs an explicitly verified original path')
        generator['antennas']=len(metadata['antenna_index'])
        generator['backgrounds']=args.backgrounds
        generator['baselines']=False
        before=time.perf_counter()
        rec=kit.simulate_recording(**generator)
        generation_s=time.perf_counter()-before
        check=verify_regenerated_recording(rec,folder)
        before=time.perf_counter()
        moments=baselines.autos(rec['raw'],device='cpu')
        masks={name:getattr(baselines,name)(moments) for name in ('sk','bandpass')}
        keep=metadata['antenna_index']
        masks={name:mask[keep] for name,mask in masks.items()}
        baseline_s=time.perf_counter()-before
        if any(mask.dtype!=bool or mask.shape != (len(keep),384,2) for mask in masks.values()):
            raise ValueError('Unexpected official native-v2 compact mask geometry')
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,**masks)
        with np.load(temporary,allow_pickle=False) as saved:
            if any(not np.array_equal(saved[name],mask) for name,mask in masks.items()):
                raise ValueError('Compact-mask readback failed')
        temporary.replace(target)
        record=dict(sample_id=int(row.sample_id),split=row.split,rfi_type=row.rfi_type,
            verification=check,generation_seconds=generation_s,baseline_seconds=baseline_s,
            output=str(target),output_sha256=digest(target),retained_antenna_index=keep,
            input_recording_metadata_sha256=digest(folder/'recording.json'))
        report['records'].append(record);write_json(args.report,report)
        print(json.dumps(record),flush=True)
        del rec,moments,masks
    report.update(status='complete',elapsed_seconds=time.perf_counter()-start)
    write_json(args.report,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','backgrounds','recipe','output','report'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--resume-from',type=Path)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--sample-id',type=int)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    try:run(args)
    except Exception as error:
        report=json.loads(args.report.read_text()) if args.report.exists() else {}
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        write_json(args.report,report)
        raise


if __name__=='__main__':main()
