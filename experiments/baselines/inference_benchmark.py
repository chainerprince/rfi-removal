"""Batch-one CUDA latency for the frozen contextual detector on a real input."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time
import numpy as np
import torch
from .depth_ablation import ContextCNN
from . import paths


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def latency_statistics(milliseconds):
    values=np.asarray(milliseconds,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Latency samples must be finite, positive and one-dimensional')
    return dict(samples=len(values),mean_ms=float(values.mean()),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),std_ms=float(values.std()),min_ms=float(values.min()),max_ms=float(values.max()))


def load_input(path):
    x=np.load(path,allow_pickle=False)
    if x.shape not in [(2,4096,384),(1,2,4096,384)] or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 normalized [local_feed, antenna_mean] input (2,4096,384)')
    return torch.from_numpy(np.ascontiguousarray(x if x.ndim==4 else x[None]))


def run(checkpoint,input_path,expected_sha,output=None,iterations=100,warmup=20,expected_input_sha=None):
    if iterations<20 or warmup<5:raise ValueError('Use at least 20 measurements and five warmup calls')
    if output is not None and Path(output).exists():raise FileExistsError('Use a new benchmark output path')
    if expected_input_sha is not None and file_sha256(input_path)!=expected_input_sha:raise ValueError('Benchmark input fingerprint mismatch')
    if file_sha256(checkpoint)!=expected_sha:raise ValueError('Checkpoint fingerprint differs from frozen model')
    if not torch.cuda.is_available():raise RuntimeError('A CUDA allocation is required; CPU timing is not substituted')
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=state['config']
    if not (cfg['robust_normalization'] and cfg['axial_pooling'] and cfg['retained_antenna_mean'] and cfg['feed']=='B'):
        raise ValueError('This benchmark expects the frozen robust contextual single-feed model')
    model=ContextCNN();model.load_state_dict(state['model'],strict=True);model=model.cuda().eval()
    x=load_input(input_path).cuda();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warmup):y=model(x)
        torch.cuda.synchronize()
        if y.shape!=(1,1,4096,384) or not torch.isfinite(y).all():raise ValueError('Invalid model output')
        samples=[];host_started=time.perf_counter()
        for _ in range(iterations):
            start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
            start.record();y=model(x);stop.record();stop.synchronize();samples.append(float(start.elapsed_time(stop)))
        host_ms=(time.perf_counter()-host_started)*1000/iterations
        output_stats=dict(mean=float(y.double().mean()),min=float(y.min()),max=float(y.max()))
    gpu=torch.cuda.get_device_name();prop=torch.cuda.get_device_properties(0)
    driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()
    result=dict(checkpoint_sha256=expected_sha,input_sha256=file_sha256(input_path),gpu=gpu,device_memory_bytes=prop.total_memory,
        python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),drivers=sorted(set(driver)),
        batch_size=1,input_shape=list(x.shape),output_shape=list(y.shape),parameters=sum(p.numel() for p in model.parameters()),
        precision='FP32 weights/inputs; TF32 disabled; no AMP',cudnn_benchmark=False,deterministic_algorithms=True,
        timing='CUDA events around forward only; synchronized each call; excludes loading, preprocessing, context formation and device transfer',
        unit='one polarized 4096x384 image with local-power and antenna-mean feature channels',warmup=warmup,latency=latency_statistics(samples),
        host_dispatch_and_sync_ms=host_ms,peak_allocated_bytes=torch.cuda.max_memory_allocated(),logit_summary=output_stats,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),samples_ms=samples,source_sha256=file_sha256(__file__))
    if output is None:output=paths.RESULTS_DIR/'publication_v1/runtime'/(re.sub('[^a-z0-9]+','_',gpu.lower())+'.json')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['gpu','checkpoint_sha256','latency','peak_allocated_bytes']}),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--input-sha256',required=True);p.add_argument('--output',type=Path);p.add_argument('--iterations',type=int,default=100);p.add_argument('--warmup',type=int,default=20)
    a=p.parse_args();run(a.checkpoint,a.input,a.checkpoint_sha256,a.output,a.iterations,a.warmup,a.input_sha256)
