"""Official v2 SK/bandpass wall latency on one exactly regenerated native block."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from .inference_benchmark import latency_statistics
from .statistical_comparison import verify_regenerated_recording


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def array_digest(array):
    a=np.asarray(array)
    if not a.flags.c_contiguous:raise ValueError('Expected contiguous native raw input.')
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def measure(function, *, synchronize=lambda:None, iterations=20, warmup=5, validate=lambda result:None):
    """Synchronized host-wall latency: includes official API transfers/host returns."""
    if iterations<5 or warmup<2:raise ValueError('Require at least five timings and two warmups.')
    for _ in range(warmup):validate(function())
    synchronize();values=[];result=None
    for _ in range(iterations):
        result=None  # release prior output outside the measured call
        synchronize();start=time.perf_counter();result=function();synchronize()
        values.append((time.perf_counter()-start)*1000)
        validate(result)
    return dict(latency_statistics(values),samples_ms=values),result


def summarize_time(stats, images):
    if images<=0:raise ValueError('A positive native feed-image count is required.')
    return dict(full_block=stats,amortized_ms_per_polarized_image=stats['median_ms']/images,
        normalization='Full-block median / (96 antennas * 2 feeds); throughput equivalent, NOT isolated-image latency.')


def check_mask(mask):
    a=np.asarray(mask)
    if a.dtype!=bool or a.shape!=(96,384,2):
        raise ValueError('Official compact mask must be bool (96,384,2).')
    return a


def align_model_input(power, model_input, expected_sha):
    """Confirm this block contains the native image used by the CNN benchmark."""
    from .transfer_evaluation import normalize
    if digest(model_input)!=expected_sha:raise ValueError('CNN benchmark input fingerprint differs.')
    reference=np.load(model_input,allow_pickle=False)
    if reference.shape==(1,2,4096,384):reference=reference[0]
    if reference.shape!=(2,4096,384) or reference.dtype!=np.float32:
        raise ValueError('Unexpected frozen CNN input geometry/dtype.')
    mean=power[:,:,:,0].astype(np.float32).mean(axis=1)
    context=normalize(mean)[0]
    for antenna in range(power.shape[1]):
        local=normalize(power[:,antenna,:,0])[0]
        if np.array_equal(np.stack([local,context]),reference):return antenna
    raise ValueError('Selected test block does not reproduce the CNN benchmark image.')


def regenerate(args):
    os.environ['DSA110_RFI_BACKGROUNDS']=str(args.backgrounds.resolve(strict=True))
    import dsa110_rfi as kit
    from dsa110_rfi import baselines
    source=Path(kit.__file__).parent;recipe=json.loads(args.recipe.read_text())
    actual={name:digest(source/name) for name in recipe['kit_sources_sha256']}
    if actual!=recipe['kit_sources_sha256']:raise ValueError('Installed kit sources differ from frozen recipe.')
    if digest(args.dataset/'dataset.csv')!=recipe['dataset_catalog_sha256']:
        raise ValueError('Frozen dataset catalog differs.')
    catalog=pd.read_csv(args.dataset/'dataset.csv');rows=catalog[catalog.split=='test']
    if args.sample_id is not None:rows=rows[rows.sample_id==args.sample_id]
    if rows.empty:raise ValueError('No requested frozen test recording.')
    row=rows.iloc[0];folder=args.dataset/row['path']
    meta=json.loads((folder/'recording.json').read_text())
    generator=dict(meta['generator']);generator.pop('families',None)
    if generator.get('positions') is not None:raise ValueError('Unsupported unverified positions path.')
    generator.update(antennas=len(meta['antenna_index']),backgrounds=args.backgrounds,baselines=False)
    rec=kit.simulate_recording(**generator)
    verified=verify_regenerated_recording(rec,folder)
    # CNN inference consumed the stored uint8 representation. The generator
    # returns equal-valued float32 power, whose normalization can round differently.
    frozen_power=np.load(folder/'power.npy',mmap_mode='r',allow_pickle=False)
    provenance=dict(sample_id=int(row.sample_id),split='test',verification=verified,
        dataset_catalog_sha256=digest(args.dataset/'dataset.csv'),recording_metadata_sha256=digest(folder/'recording.json'),
        kit_sources_sha256=actual,background_catalog_sha256=digest(args.backgrounds/'backgrounds.csv'),
        raw_sha256=array_digest(rec['raw']),raw_shape=list(rec['raw'].shape),raw_dtype=str(rec['raw'].dtype),
        retained_power_shape=list(rec['power'].shape),regenerated_power_dtype=str(rec['power'].dtype),
        stored_power_dtype=str(frozen_power.dtype),stored_power_sha256=digest(folder/'power.npy'),
        retained_antenna_index=meta['antenna_index'])
    if args.model_input is not None:
        if not args.model_input_sha256:raise ValueError('Provide the frozen CNN input checksum.')
        target=align_model_input(frozen_power,args.model_input,args.model_input_sha256)
        provenance.update(cnn_input_sha256=args.model_input_sha256,cnn_matching_retained_antenna=target,
            cnn_matching_physical_antenna=meta['antenna_index'][target],cnn_matching_pol='B')
    else:provenance['cnn_input_alignment']='not checked; no strict input-matched CNN claim'
    return rec,baselines,provenance


def run(args):
    if args.output.exists():raise FileExistsError('Use a new result path; old measurements are immutable.')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('A CUDA allocation is required.')
    if args.threads!=1:raise ValueError('This protocol fixes torch CPU threads to one.')
    torch.set_num_threads(args.threads)
    rec,b,provenance=regenerate(args)
    raw=rec['raw'];del rec['power'],rec['rfi_mask'],rec['ignore_mask']
    synchronize=torch.cuda.synchronize if args.device=='cuda' else lambda:None
    reference_moments=b.autos(raw,device='cpu')
    reference={name:check_mask(getattr(b,name)(reference_moments)) for name in ('sk','bandpass')}
    del reference_moments
    moments=b.autos(raw,device=args.device)
    actual={name:check_mask(getattr(b,name)(moments)) for name in ('sk','bandpass')}
    parity={name:dict(exact=bool(np.array_equal(actual[name],reference[name])),
        differing_channels=int(np.count_nonzero(actual[name]!=reference[name])),
        output_sha256=array_digest(np.ascontiguousarray(actual[name])),cpu_reference_sha256=array_digest(np.ascontiguousarray(reference[name]))) for name in actual}
    if not all(v['exact'] for v in parity.values()):
        raise ValueError('Device masks differ from the CPU baseline used for accuracy; inspect numerics before timing.')
    def both_raw():
        a=b.autos(raw,device=args.device)
        return b.sk(a),b.bandpass(a)
    functions=dict(moments=lambda:b.autos(raw,device=args.device),
        sk_rules=lambda:b.sk(moments),bandpass_rules=lambda:b.bandpass(moments),
        raw_to_sk=lambda:b.sk(raw,device=args.device),
        raw_to_bandpass=lambda:b.bandpass(raw,device=args.device),raw_to_both=both_raw)
    stages={}
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    for name,function in functions.items():
        def validate(result):
            names=('sk','bandpass') if name=='raw_to_both' else (('sk',) if name in ('sk_rules','raw_to_sk') else (('bandpass',) if name in ('bandpass_rules','raw_to_bandpass') else ()))
            values=result if name=='raw_to_both' else (result,)
            for method,mask in zip(names,values):
                if not np.array_equal(check_mask(mask),reference[method]):
                    raise ValueError('Repeated baseline mask differs from CPU reference: '+name)
        stats,_=measure(function,synchronize=synchronize,iterations=args.iterations,warmup=args.warmup,validate=validate)
        stages[name]=summarize_time(stats,192)
        print(json.dumps(dict(stage=name,median_full_block_ms=stats['median_ms'],samples=stats['samples'])),flush=True)
    dependencies={}
    for name in ('dsart.rfi.sk','dsart.rfi.bandpass_outlier','dsart.common.constants',b.AutoSpectra.__module__):
        module=importlib.import_module(name)
        if getattr(module,'__file__',None):dependencies[name]=digest(module.__file__)
    cpu_model=platform.processor()
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        cpu_model=next((line.split(':',1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith('model name')),cpu_model)
    drivers=[]
    if args.device=='cuda':
        drivers=sorted(set(subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()))
    result=dict(passed=True,device=args.device,gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
        cpu=cpu_model,cpu_affinity_count=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,machine=platform.machine(),python=platform.python_version(),torch=torch.__version__,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),drivers=drivers,cpu_threads=torch.get_num_threads(),
        native_images_per_block=192,image_shape=[4096,384],compact_output_shape=[96,384,2],output_semantics='One channel flag per antenna/feed, broadcast unchanged across4096 time bins; not a dense CNN logit map.',
        input_provenance=provenance,mask_parity_with_cpu=parity,settings=b.DEPLOYED,
        warmup=args.warmup,iterations=args.iterations,stages=stages,
        timing='Synchronized host perf_counter wall time. Raw already in host RAM. CUDA autos includes host-to-device transfer; sk/bandpass return host NumPy masks.',
        exclusions='Disk IO, simulation, validation, CNN normalization/context construction, and expanding compact flags over time are outside timers.',
        comparison_caveat='Official full-array methods process96 antennas and2feeds together. /192 is amortized throughput, not batch-one image latency. CNN forward-only numbers have different input/output boundaries.',
        baseline_source_sha256=digest(b.__file__),implementation_sha256=digest(__file__),dependency_sources_sha256=dependencies,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','backgrounds','recipe','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--model-input',type=Path);p.add_argument('--model-input-sha256')
    p.add_argument('--sample-id',type=int);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--warmup',type=int,default=5);p.add_argument('--iterations',type=int,default=20)
    run(p.parse_args())


if __name__=='__main__':main()
