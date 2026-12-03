"""Frozen FP32 CNN batch scaling; each size runs in an isolated CUDA process."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch
from .depth_ablation import ContextCNN
from .inference_benchmark import file_sha256, latency_statistics, load_input


def batch_metrics(samples, batch_size):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('Batch size must be a positive integer')
    stats = latency_statistics(samples)
    return dict(batch_latency=stats, amortized_ms_per_image=stats['median_ms']/batch_size,
                images_per_second=1000*batch_size/stats['median_ms'])


def worker(a):
    if a.iterations < 20 or a.warmup < 5 or a.batch_size < 1:
        raise ValueError('Require positive batch size, >=20 measurements and >=5 warmups')
    if a.output.exists():
        raise FileExistsError(a.output)
    if file_sha256(a.checkpoint) != a.checkpoint_sha256 or file_sha256(a.input) != a.input_sha256:
        raise ValueError('Frozen checkpoint/input hash mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    if not all(cfg[k] for k in ['robust_normalization', 'axial_pooling', 'retained_antenna_mean']) or cfg['feed'] != 'B':
        raise ValueError('Require frozen contextual B-feed model')
    model = ContextCNN().cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    one = load_input(a.input).cuda()
    report = dict(batch_size=a.batch_size, gpu=torch.cuda.get_device_name(),
        device_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        checkpoint_sha256=a.checkpoint_sha256, input_sha256=a.input_sha256,
        source_sha256=file_sha256(__file__), python=platform.python_version(),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines(),
        parameters=sum(p.numel() for p in model.parameters()), warmup=a.warmup, iterations=a.iterations,
        precision='FP32; TF32 disabled; no AMP', deterministic_algorithms=True, cudnn_benchmark=False,
        input_policy='Repeated frozen native-resolution image; identical shape, content and weights across batch sizes. Performance microbenchmark, not additional independent data.',
        timing='CUDA events, forward only; preallocated contiguous GPU batch; excludes loading, normalization, antenna context formation, transfers, output validation and batching wait.',
        input_shape=[a.batch_size,2,4096,384], output_shape=[a.batch_size,1,4096,384],
        unit='batch of polarized 4096x384 images; local and antenna-mean feature channels',
        slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    phase = 'reference'
    try:
        with torch.inference_mode():
            reference = model(one).detach().cpu()
            torch.cuda.synchronize()
            phase = 'input allocation'
            x = one.repeat(a.batch_size, 1, 1, 1)
            del one
            torch.cuda.reset_peak_memory_stats()
            phase = 'warmup'
            for _ in range(a.warmup):
                y = model(x)
                del y
            torch.cuda.synchronize()
            phase = 'measurement'
            samples=[]
            start=torch.cuda.Event(enable_timing=True); stop=torch.cuda.Event(enable_timing=True)
            host_start=time.perf_counter()
            for _ in range(a.iterations):
                start.record(); y=model(x); stop.record(); stop.synchronize()
                samples.append(float(start.elapsed_time(stop)))
                del y
            host_ms=1000*(time.perf_counter()-host_start)/a.iterations
            peak=torch.cuda.max_memory_allocated()
            phase = 'correctness'
            y=model(x)
            if y.shape != (a.batch_size,1,4096,384):
                raise ValueError('Output axes changed')
            max_error=0.0
            for i in range(a.batch_size):
                value=y[i:i+1].cpu()
                if not torch.isfinite(value).all() or not torch.allclose(value, reference, atol=1e-4, rtol=1e-4):
                    raise ValueError('Batched logits disagree with single-image logits')
                max_error=max(max_error,float((value-reference).abs().max()))
            report.update(status='passed', **batch_metrics(samples,a.batch_size), samples_ms=samples,
                host_dispatch_and_sync_ms_per_batch=host_ms, peak_allocated_bytes=peak,
                correctness=dict(all_images_checked=True, single_image_max_absolute_error=max_error, atol=1e-4, rtol=1e-4))
    except torch.cuda.OutOfMemoryError:
        report.update(status='out_of_memory', phase=phase,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if file_sha256(a.checkpoint) != a.checkpoint_sha256 or file_sha256(a.input) != a.input_sha256:
        raise ValueError('Frozen files changed during benchmark')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['gpu','batch_size','status']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--input',type=Path,required=True); p.add_argument('--input-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,20,50,100,200,500])
    p.add_argument('--iterations',type=int,default=100); p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--batch-size',type=int)
    a=p.parse_args()
    if a.batch_size is not None:
        worker(a); return
    if a.output.exists():
        raise FileExistsError('Use a fresh output directory')
    if len(set(a.batch_sizes)) != len(a.batch_sizes) or any(b<1 for b in a.batch_sizes):
        raise ValueError('Batch sizes must be distinct and positive')
    a.output.mkdir(parents=True)
    for b in a.batch_sizes:
        subprocess.run([sys.executable,'-m',__spec__.name,'--checkpoint',str(a.checkpoint),
            '--checkpoint-sha256',a.checkpoint_sha256,'--input',str(a.input),
            '--input-sha256',a.input_sha256,'--output',str(a.output/f'batch_{b:04d}.json'),
            '--batch-size',str(b),'--warmup',str(a.warmup),'--iterations',str(a.iterations)],check=True)
    (a.output/'complete.json').write_text(json.dumps(dict(passed=True,batch_sizes=a.batch_sizes,
        checkpoint_sha256=a.checkpoint_sha256,input_sha256=a.input_sha256),indent=2)+'\n')

if __name__=='__main__':
    main()
